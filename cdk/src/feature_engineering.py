"""
RFM feature engineering: raw events -> one-row-per-customer training table.

This script takes the raw event stream (``data/events.json``) defined by the
Localytics-style schema (``data/dataset_schema.json``) and engineers a
**customer-level** feature table suitable for training a churn classification
model. Each output row corresponds to one ``customer_id``.

The schema defines an as-of timestamp (e.g. ``2024-06-01T12:00:00Z``) to anchor
all observation windows and requires that we engineer **RFM (Recency,
Frequency, Monetary)** features from the raw events. We also add a ---
explicitly justified --- set of engagement-derived features.

Leakage discipline
    The dataset ships without a churn label, so we define one. A customer is
    labeled ``churned = 1`` when they produce *no meaningful activity* in the
    ``label_window_days`` leading up to the as-of timestamp (a
    campaign-targeting definition: someone we would not include in an upcoming
    campaign because they have already gone quiet).

    To keep features and label disjoint we compute features **only** from
    events *before* the label window begins::

        cutoff        = as_of - 60d        # feature horizon (end of history)
        label window  = [cutoff, as_of]    # what defines churn
        lookbacks     = 30d / 90d / 180d, each ending at ``cutoff``

    If we instead measured "frequency over the last 90d before as_of", a
    churned customer (quiet for 60d+) would mechanically look low-frequency
    purely because the feature window overlaps the label window. Offline scores
    would look excellent and degrade in production -- exactly the failure the
    README warns about. So all RFM lookbacks terminate at ``cutoff``, never at
    as-of.

    All output columns are numeric and missing values are filled neutrally so
    the frame drops straight into sklearn / xgboost / lightgbm. The only
    non-numeric column is ``customer_id`` (the grouping key), which is *not* a
    model input.

Usage::

    python src/feature_engineering.py --events data/events.json \\
        --schema data/dataset_schema.json --output data/features.csv

Public API: :func:`load_events`, :func:`build_features`,
:func:`write_training_table`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


# Event types that count as *customer activity* for the churn label.
# ``push_sent`` is delivery initiated by us (not a signal of customer
# engagement) and ``support_ticket`` is reactive support volume -- both are
# useful *features* but not evidence of an actively engaged customer.
ACTIVITY_EVENTS = frozenset(
    {"session", "purchase", "in_app_event", "push_open", "campaign_click"}
)

# Defaults mirroring data/dataset_schema.json. All configurable via CLI / args.
DEFAULT_AS_OF = "2024-06-01T12:00:00Z"
DEFAULT_LABEL_WINDOW_DAYS = 60   # no activity in [as_of-60d, as_of] => churned
DEFAULT_HISTORY_WINDOWS_DAYS = (30, 90, 180)
DEFAULT_ENGAGEMENT_WINDOW_DAYS = 90


# --------------------------------------------------------------------------- #
# I/O
#
# Ingestion is always S3 in this codebase (the local/dev run targets the same
# ``s3://`` keys through LocalStack). The ONLY thing that changes between a
# local run and an AWS deployment is the *connection*: ``_s3_client`` resolves
# ``LOCALSTACK_ENDPOINT_URL`` -> LocalStack, otherwise real AWS -- mirroring
# ``upload_data.py``. A local-filesystem fallback is retained for unit tests.
# --------------------------------------------------------------------------- #

def _is_s3_uri(path: str | Path) -> bool:
    """True when ``path`` is an ``s3://bucket/key`` URI rather than a local path."""
    return isinstance(path, str) and path.startswith("s3://")


def _split_s3_uri(uri: str) -> tuple[str, str]:
    """Return ``(bucket, key)`` for an ``s3://bucket/key`` URI."""
    rest = uri[len("s3://"):]
    bucket, _, key = rest.partition("/")
    if not bucket:
        raise ValueError(f"malformed S3 URI (missing bucket): {uri!r}")
    return bucket, key


def _s3_client():
    """Build an S3 client that targets LocalStack or real AWS via env vars.

    Imported lazily so ``boto3`` is only required when S3 I/O is actually used.
    The local dev run targets LocalStack when ``LOCALSTACK_ENDPOINT_URL`` is
    set; a deployed Lambda / SageMaker container omits that var and hits real
    AWS through its IAM role. Mirrors ``upload_data.py`` endpoint handling.
    """
    import boto3  # local import: S3 support stays optional for pure unit tests

    region = os.getenv("AWS_REGION", "us-east-1")
    endpoint_url = os.getenv("LOCALSTACK_ENDPOINT_URL")
    if endpoint_url:
        return boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "test"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "test"),
        )
    return boto3.client("s3", region_name=region)


def load_events(path: str | Path) -> pd.DataFrame:
    """Load the raw events JSON array into a normalized, tz-aware frame.

    ``path`` is normally an ``s3://bucket/key`` URI (LocalStack or real AWS);
    a local filesystem path is also accepted for unit tests. Returns columns
    ``event_id``, ``customer_id``, ``event_type``, ``timestamp`` plus one
    column per ``properties`` key found in the data.
    """
    if _is_s3_uri(path):
        bucket, key = _split_s3_uri(str(path))
        try:
            obj = _s3_client().get_object(Bucket=bucket, Key=key)
        except Exception as exc:
            raise FileNotFoundError(f"events object not found in S3: {path}") from exc
        events = json.loads(obj["Body"].read().decode("utf-8"))
    else:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"events file not found: {path}")
        with path.open() as fh:
            events = json.load(fh)

    if not isinstance(events, list) or not events:
        raise ValueError(f"{path} does not contain a non-empty JSON array of events")

    frame = pd.json_normalize(events)
    required = {"event_id", "customer_id", "event_type", "timestamp"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"events missing required columns: {sorted(missing)}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    frame.rename(
        columns={
            c: c.replace("properties.", "")
            for c in frame.columns
            if c.startswith("properties.")
        },
        inplace=True,
    )
    return frame


def load_as_of(schema_path: str | Path | None) -> pd.Timestamp:
    """Read the as-of timestamp from ``dataset_schema.json`` if available."""
    if not schema_path:
        return _utc(DEFAULT_AS_OF)
    if _is_s3_uri(schema_path):
        bucket, key = _split_s3_uri(str(schema_path))
        try:
            obj = _s3_client().get_object(Bucket=bucket, Key=key)
        except Exception as exc:
            raise FileNotFoundError(f"schema not found in S3: {schema_path}") from exc
        schema = json.loads(obj["Body"].read().decode("utf-8"))
    else:
        schema_path = Path(schema_path)
        if not schema_path.exists():
            raise FileNotFoundError(f"schema not found: {schema_path}")
        with schema_path.open() as fh:
            schema = json.load(fh)
    as_of = schema.get("as_of_timestamp")
    return _utc(str(as_of)) if as_of else _utc(DEFAULT_AS_OF)
# --------------------------------------------------------------------------- #
# Feature / label construction helpers
# --------------------------------------------------------------------------- #
def _window_start(cutoff: pd.Timestamp, window_days: int) -> pd.Timestamp:
    return cutoff - pd.Timedelta(days=window_days)


def _days_before(cutoff: pd.Timestamp, ts: pd.Timestamp) -> float:
    """Non-negative days from ``ts`` back to ``cutoff`` (0 if ``ts >= cutoff``)."""
    diff = (cutoff - ts) / pd.Timedelta(days=1)
    return float(diff if diff > 0 else 0.0)


def _customer_features(
    cust: str,
    events: pd.DataFrame,
    cutoff: pd.Timestamp,
    history_windows: tuple[int, ...],
    engagement_window_days: int,
) -> dict:
    """Derive the full feature vector for a single customer.

    Only events with ``timestamp < cutoff`` are considered, so nothing from the
    label window can leak into the features.
    """
    hist = events[(events["timestamp"] < cutoff)]

    # Neutral defaults for a customer with no pre-cutoff history.
    zero = {"customer_id": cust}
    for w in history_windows:
        zero[f"sessions_{w}d"] = 0
        zero[f"activity_events_{w}d"] = 0
        zero[f"purchases_{w}d"] = 0
        zero[f"revenue_{w}d"] = 0.0
    zero.update({
        "days_since_last_activity": float(history_windows[-1]),
        "days_since_last_session": float(history_windows[-1]),
        "tenure_days": 0.0,
        "distinct_active_days": 0,
        "total_events_all": 0,
        "purchases_all": 0,
        "revenue_all": 0.0,
        "avg_purchase_amt": 0.0,
        "push_sent": 0,
        "push_opened": 0,
        "push_open_rate": 0.0,
        "campaign_clicks": 0,
        "in_app_events": 0,
        "support_tickets": 0,
        "avg_session_dur_sec": 0.0,
    })
    if hist.empty:
        return zero

    sessions = hist[hist["event_type"] == "session"]
    purchases = hist[hist["event_type"] == "purchase"]
    activity = hist[hist["event_type"].isin(ACTIVITY_EVENTS)]
    sent = hist[hist["event_type"] == "push_sent"]
    opened = hist[hist["event_type"] == "push_open"]
    clicks = hist[hist["event_type"] == "campaign_click"]
    inapp = hist[hist["event_type"] == "in_app_event"]
    support = hist[hist["event_type"] == "support_ticket"]

    feat = {
        "customer_id": cust,
        # ---- Recency ----
        "days_since_last_activity": _days_before(cutoff, activity["timestamp"].max()),
        "days_since_last_session": (
            _days_before(cutoff, sessions["timestamp"].max())
            if not sessions.empty
            else float(history_windows[-1])
        ),
        # ---- Tenure / breadth ----
        "tenure_days": float(
            (hist["timestamp"].max() - hist["timestamp"].min()) / pd.Timedelta(days=1)
        ),
        "distinct_active_days": int(activity["timestamp"].dt.normalize().nunique()),
        "total_events_all": int(len(hist)),
    }

    # ---- Frequency: session and any-activity counts per lookback ----
    for w in history_windows:
        lo = _window_start(cutoff, w)
        feat[f"sessions_{w}d"] = int((sessions["timestamp"] >= lo).sum())
        feat[f"activity_events_{w}d"] = int((activity["timestamp"] >= lo).sum())

    # ---- Monetary: purchase count + revenue per lookback ----
    for w in history_windows:
        lo = _window_start(cutoff, w)
        masked = purchases[purchases["timestamp"] >= lo]
        feat[f"purchases_{w}d"] = int(len(masked))
        feat[f"revenue_{w}d"] = float(np.sum(masked["amount_usd"]))
    feat["purchases_all"] = int(len(purchases))
    feat["revenue_all"] = float(np.sum(purchases["amount_usd"]))
    feat["avg_purchase_amt"] = float(np.mean(purchases["amount_usd"])) if len(purchases) else 0.0

    # ---- Engagement-derived features ----
    lo = _window_start(cutoff, engagement_window_days)
    sent_n = int((sent["timestamp"] >= lo).sum())
    opened_n = int((opened["timestamp"] >= lo).sum())
    feat["push_sent"] = sent_n
    feat["push_opened"] = opened_n
    feat["push_open_rate"] = (opened_n / sent_n) if sent_n else 0.0
    feat["campaign_clicks"] = int((clicks["timestamp"] >= lo).sum())
    feat["in_app_events"] = int((inapp["timestamp"] >= lo).sum())
    feat["support_tickets"] = int((support["timestamp"] >= lo).sum())
    dur = sessions.loc[sessions["timestamp"] >= lo, "duration_sec"]
    feat["avg_session_dur_sec"] = float(np.mean(dur)) if len(dur) else 0.0

    return feat
# --------------------------------------------------------------------------- #
# Label
# --------------------------------------------------------------------------- #
def make_churn_label(
    events: pd.DataFrame, as_of: pd.Timestamp, label_days: int
) -> pd.DataFrame:
    """Define the binary churn label (one row per ``customer_id``).

    ``churned = 1`` when the customer's last *meaningful activity* occurred
    more than ``label_days`` before ``as_of`` (no activity inside the label
    window). ``label_days_since_last_activity`` is a QC helper; it is derived
    from the same future window as the label and must **not** be used as a
    model feature (that would be target leakage).
    """
    if "timestamp" not in events or "event_type" not in events:
        raise ValueError("events must contain event_type and timestamp columns")
    if "customer_id" not in events.columns:
        raise ValueError("events must contain a customer_id column")

    activity = events[events["event_type"].isin(ACTIVITY_EVENTS)]
    last = activity.groupby("customer_id")["timestamp"].max()
    cutoff = as_of - pd.Timedelta(days=label_days)

    def _row(cust: str) -> dict:
        raw = last.get(cust, pd.NaT)
        if pd.isna(raw):
            # A customer present in the raw sample but with no *activity*
            # events at all counts as inactive / early churn.
            days = float("inf")
        else:
            days = float((as_of - raw) / pd.Timedelta(days=1))
        return {
            "customer_id": cust,
            "churned": int(days > label_days),
            "label_days_since_last_activity": days,
        }

    # Union of customers with *any* activity events and all customers seen in
    # the raw stream (so inactive-only customers still get a label).
    customers = last.index.union(pd.Index(events["customer_id"].unique()))
    labels = pd.DataFrame([_row(c) for c in customers])
    return labels.set_index("customer_id")


# --------------------------------------------------------------------------- #
# Main public builder
# --------------------------------------------------------------------------- #
def build_features(
    events: pd.DataFrame,
    as_of: str | pd.Timestamp = DEFAULT_AS_OF,
    label_window_days: int = DEFAULT_LABEL_WINDOW_DAYS,
    history_windows: tuple[int, ...] = DEFAULT_HISTORY_WINDOWS_DAYS,
    engagement_window_days: int = DEFAULT_ENGAGEMENT_WINDOW_DAYS,
) -> pd.DataFrame:
    """Turn normalized events into a one-row-per-customer training table.

    Parameters
    ----------
    events:
        Frame from :func:`load_events` (must include ``customer_id``,
        ``event_type``, ``timestamp``, ``amount_usd`` for purchases,
        ``duration_sec`` for sessions).
    as_of:
        Observation timestamp anchoring label + feature windows.
    label_window_days:
        Length of the churn label window immediately preceding ``as_of``.
    history_windows:
        Frequency / monetary lookback windows (days), each ending at the
        feature horizon ``cutoff = as_of - label_window_days``.
    engagement_window_days:
        Lookback for engagement-derived features.

    Returns
    -------
    ``pd.DataFrame`` indexed by ``customer_id`` with the binary ``churned``
    target plus the engineered RFM and engagement features.
    """
    as_of = _utc(str(as_of)) if isinstance(as_of, str) else as_of
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    if label_window_days <= 0:
        raise ValueError("label_window_days must be positive")

    history_windows = tuple(sorted(history_windows))
    cutoff = as_of - pd.Timedelta(days=int(label_window_days))

    labels = make_churn_label(events, as_of, int(label_window_days))

    rows = []
    for cust, group in events.groupby("customer_id"):
        rows.append(
            _customer_features(cust, group, cutoff, history_windows, engagement_window_days)
        )
    feat = pd.DataFrame(rows).set_index("customer_id")

    table = feat.join(labels)
    table = table.sort_index()
    return table


# --------------------------------------------------------------------------- #
# Persist (local filesystem or S3)
# --------------------------------------------------------------------------- #
def _parquet_sibling_key(key: str) -> str:
    """Sibling Parquet key for a CSV key (``features.csv`` -> ``features.parquet``)."""
    base = key[: -len(".csv")] if key.endswith(".csv") else key
    return f"{base}.parquet"


def _write_training_table_s3(frame: pd.DataFrame, uri: str) -> None:
    """Write the training frame (CSV + optional Parquet) to an S3 object."""
    bucket, key = _split_s3_uri(uri)
    client = _s3_client()
    client.put_object(Bucket=bucket, Key=key, Body=frame.to_csv(index=True).encode("utf-8"))
    try:
        import pyarrow  # noqa: F401  (optional)
        buf = io.BytesIO()
        frame.reset_index().to_parquet(buf, index=False)
        client.put_object(Bucket=bucket, Key=_parquet_sibling_key(key), Body=buf.getvalue())
    except Exception:  # pyarrow optional
        pass


def write_training_table(frame: pd.DataFrame, out_path: str | Path) -> None:
    """Write the training frame to CSV, plus Parquet when ``pyarrow`` is present.

    ``out_path`` may be a local filesystem path or an ``s3://bucket/key`` URI.
    """
    if _is_s3_uri(out_path):
        _write_training_table_s3(frame, str(out_path))
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=True)
    try:
        import pyarrow  # noqa: F401
        frame.reset_index().to_parquet(out_path.with_suffix(".parquet"), index=False)
    except Exception:  # pyarrow optional
        pass
# --------------------------------------------------------------------------- #
# Agnostic pipeline entry point
# --------------------------------------------------------------------------- #
def _print_qc(table: pd.DataFrame, output_path: str | Path) -> None:
    """Compact QC summary so a run is self-checking."""
    n_churned = int(table["churned"].sum())
    feature_cols = [
        c for c in table.columns
        if c not in ("churned", "label_days_since_last_activity")
    ]
    print(f"rows (customers):      {len(table)}")
    print(f"feature columns:       {len(feature_cols)}")
    print(f"churned label counts:  {n_churned} churned / {len(table) - n_churned} active")
    print(f"base churn rate:       {n_churned / len(table):.1%}")
    print(f"NaN features:          {int(table[feature_cols].isna().sum().sum())}")
    print(f"written:               {output_path}")


def run_pipeline(
    events_source: str | Path,
    schema_path: str | Path | None,
    output_path: str | Path,
    *,
    as_of: str | None = None,
    label_window_days: int = DEFAULT_LABEL_WINDOW_DAYS,
    history_windows: tuple[int, ...] = DEFAULT_HISTORY_WINDOWS_DAYS,
    engagement_window_days: int = DEFAULT_ENGAGEMENT_WINDOW_DAYS,
    print_qc: bool = True,
) -> int:
    """Run the full raw-events -> RFM training-table transform.

    The same function is used by the local runner (LocalStack S3) and the
    SageMaker Processing entry (real AWS S3): the only difference between the
    two is ``_s3_client``'s endpoint resolution via ``LOCALSTACK_ENDPOINT_URL``.
    Sources/outputs may be ``s3://`` URIs or local paths.
    """
    events = load_events(events_source)
    as_of_ts = _utc(as_of) if as_of else load_as_of(schema_path)
    windows = tuple(sorted(int(w) for w in history_windows))

    table = build_features(
        events,
        as_of=as_of_ts,
        label_window_days=int(label_window_days),
        history_windows=windows,
        engagement_window_days=int(engagement_window_days),
    )
    write_training_table(table, output_path)

    if print_qc:
        _print_qc(table, output_path)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Engineer a one-row-per-customer RFM training table with a churn "
            "label from raw events (see data/dataset_schema.json)."
        )
    )
    parser.add_argument("--events", default="data/events.json",
                        help="Raw events JSON array: local path or s3://bucket/key.")
    parser.add_argument("--schema", default="data/dataset_schema.json",
                        help="dataset_schema.json (reads as-of timestamp): local path or s3://.")
    parser.add_argument("--output", default="data/features.csv",
                        help="Where to write the training table (CSV): local path or s3://.")
    parser.add_argument("--as-of", default=None,
                        help="Override the as-of timestamp (ISO-8601).")
    parser.add_argument("--label-days", type=int, default=DEFAULT_LABEL_WINDOW_DAYS,
                        help="Churn label window length in days (default 60).")
    parser.add_argument("--windows", default=",".join(map(str, DEFAULT_HISTORY_WINDOWS_DAYS)),
                        help="Comma-separated frequency lookbacks in days e.g. 30,90,180.")
    parser.add_argument("--engagement-days", type=int, default=DEFAULT_ENGAGEMENT_WINDOW_DAYS,
                        help="Lookback window (days) for engagement features.")
    args = parser.parse_args(argv)

    try:
        windows = tuple(int(x) for x in args.windows.split(",") if x.strip())
    except ValueError:
        parser.error("--windows must be comma-separated integers, e.g. 30,90,180")
    if not windows or any(w <= 0 for w in windows):
        parser.error("--windows must be positive integers")
    if args.label_days <= 0:
        parser.error("--label-days must be positive")

    return run_pipeline(
        events_source=args.events,
        schema_path=args.schema,
        output_path=args.output,
        as_of=args.as_of,
        label_window_days=args.label_days,
        history_windows=windows,
        engagement_window_days=args.engagement_days,
    )


if __name__ == "__main__":
    sys.exit(main())
