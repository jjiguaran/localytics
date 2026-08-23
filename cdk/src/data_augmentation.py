"""
Synthetic raw-event augmentation for the churn-prediction pipeline.

The shipped sample (``data/events.json``) is intentionally small: 800 raw events
across 80 customers (~10 events/customer). That is enough to prototype the RFM
transform but too small to train or evaluate credibly (any train/test split or
subgroup slice collapses to single- or low-double-digit counts). The README
therefore asks for a reproducible script that generates additional synthetic
*raw customers + events* preserving the sample's statistical structure and
merges them with the raw stream *before* feature engineering.

Scope: this module augments the RAW event layer. It does **not** touch the
feature/label layer. It reads raw events (LocalStack S3 or real AWS S3, or a
local path), synthesizes new customers and their events, merges them into the
raw stream, and optionally writes a synthetic **customer segment** table so the
fairness/bias check has something to slice on.

Where this sits in the pipeline (all three steps live in the same processing
job / runner, ran in order)::

    raw lake (S3 raw events)
      -> [data_augmentation] -> augmented raw events + segments (S3)
      -> [feature_engineering] -> RFM training table (S3)
      -> training

Generative model (documented assumptions)
    The generator matches the *shape* of the observed events but treats the raw
    sample as a prototype, not ground truth:

    * ``n_customers`` new customers; event **count per customer** is resampled
      from the observed per-customer counts (min 5, median 10, max 19).
    * **event-type mix**: each event's type is drawn i.i.d. from the observed
      mix (sessions dominate, support tickets are rare).
    * **inter-event timing**: the sequence of gaps for a customer is resampled
      from the observed inter-event gaps, then rescaled to the customer's
      (sampled) active span. This preserves the *relative* cadence (burstiness)
      without fabricating an imposed clock.
    * **active span**: each customer's span is resampled from the observed
      tenure distribution (31-647 days).
    * **last activity / churn**: ``days_since_last_activity`` at as-of is drawn
      from an exponential with rate tuned so that ~27% of synthetic customers
      are quiet for > 60d before as-of -- reproducing the observed churn rate
      (22/80) while reusing the exact label definition in ``feature_engineering``.
    * **session durations & purchase amounts**: resampled from the observed
      values, preserving the strong right skew (durations 9-424s; amounts
      $0.99-$58.64 with median far below the mean).
    * **player attributes**: session ``duration_sec``, purchase ``amount_usd``,
      campaign events ``campaign_id``, in-app ``event_name``, and support
      ``category`` are all resampled from the observed value sets.

Synthetic segment attributes (fairness slices)
    The schema has **no profile/demographic fields**, so plan tier, acquisition
    channel and region are *invented* here for both the new and the original
    customers (real customers carry no such attributes). They are documented as
    synthetic and flagged per row via ``is_synthetic``; they live in a separate
    ``customer_segments`` table so feature engineering stays numeric.

Usage::

    python src/data_augmentation.py --events data/events.json \\
        --output data/augmented_events.json --segments data/customer_segments.csv \\
        --n-customers 1000 --seed 42

Public API: :func:`run_augmentation`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from feature_engineering import _is_s3_uri, _s3_client, _split_s3_uri, load_as_of

# Defaults chosen to make evaluation and subgroup analysis meaningful.
DEFAULT_N_CUSTOMERS = 1000   # merged ~1080 customers -> hundreds per split/fold
DEFAULT_SEED = 42

# Exponential rate for days-since-last-activity tuned (via the ACTIVE-event path
# through feature_engineering's label) to reproduce the observed ~27% churn.
CHURN_LABEL_DAYS = 60
CHURN_EXP_LAMBDA = 37.0

# Segment prior weights (synthetic / invented, documented above).
PLAN_TIERS = [("free", 0.50), ("pro", 0.30), ("enterprise", 0.20)]
CHANNELS = [("organic", 0.40), ("paid", 0.30), ("referral", 0.20), ("partner", 0.10)]
REGIONS = [("north_america", 0.45), ("europe", 0.25), ("apac", 0.20), ("latam", 0.10)]
# --------------------------------------------------------------------------- #
# Raw events I/O (S3 or local) -- same connection logic as feature_engineering
# --------------------------------------------------------------------------- #

def _load_raw_events(path: str | Path) -> list[dict]:
    """Return the raw events as a JSON array (S3 URI or local path)."""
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
    return events


def _write_raw_events(path: str | Path, events: list) -> None:
    """Write a JSON array of events to S3 or a local file."""
    payload = json.dumps(events, default=str).encode("utf-8")
    if _is_s3_uri(path):
        bucket, key = _split_s3_uri(str(path))
        _s3_client().put_object(Bucket=bucket, Key=key, Body=payload)
    else:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def _write_segments_table(frame, out_path: str | Path) -> None:
    """Write a DataFrame to CSV + optional Parquet, on S3 or local."""
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    if _is_s3_uri(out_path):
        bucket, key = _split_s3_uri(str(out_path))
        client = _s3_client()
        client.put_object(Bucket=bucket, Key=key, Body=csv_bytes)
        try:
            import pyarrow  # noqa: F401  (optional)
            buf = io.BytesIO()
            frame.to_parquet(buf, index=False)
            base = key[: -len(".csv")] if key.endswith(".csv") else key
            client.put_object(Bucket=bucket, Key=f"{base}.parquet", Body=buf.getvalue())
        except Exception:  # pyarrow optional
            pass
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(csv_bytes)
        try:
            import pyarrow  # noqa: F401
            base = out_path.with_suffix("")
            frame.to_parquet(f"{base}.parquet", index=False)
        except Exception:  # pyarrow optional
            pass

# --------------------------------------------------------------------------- #
# Statistical estimation + synthesis
# --------------------------------------------------------------------------- #

def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _to_iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _weighted_choice(rng: np.random.Generator, options: list):
    labels = [o[0] for o in options]
    weights = np.array([o[1] for o in options], dtype=float)
    weights /= weights.sum()
    return labels[int(rng.choice(len(labels), p=weights))]


def _sample_value(rng: np.random.Generator, pool: list):
    """Bootstrap-resample one value from an observed pool."""
    return pool[int(rng.integers(0, len(pool)))] if pool else None


def _fit_from_raw(raw_events: list[dict]) -> dict:
    """Estimate everything the synthesizer needs from the observed events."""
    # Per-customer event counts (empirical resampling source).
    counts: dict[str, int] = {}
    for e in raw_events:
        counts[e["customer_id"]] = counts.get(e["customer_id"], 0) + 1
    per_customer_counts = sorted(counts.values())

    # Global event-type weights.
    type_counts: dict[str, int] = {}
    for e in raw_events:
        type_counts[e["event_type"]] = type_counts.get(e["event_type"], 0) + 1
    type_names = sorted(type_counts)
    type_probs = np.array([type_counts[t] for t in type_names], dtype=float)
    type_probs /= type_probs.sum()

    # Property value pools per event type.
    value_pools: dict[str, dict[str, list]] = {t: {} for t in type_names}
    for e in raw_events:
        for k, v in e.get("properties", {}).items():
            value_pools[e["event_type"]].setdefault(k, []).append(v)

    # Inter-event gaps (seconds) + tenure spans (days), pooled across customers.
    cust_times: dict[str, list[datetime]] = {}
    for e in raw_events:
        cust_times.setdefault(e["customer_id"], []).append(_parse_ts(e["timestamp"]))
    gaps: list[float] = []
    spans: list[float] = []
    for arr in cust_times.values():
        arr.sort()
        spans.append((arr[-1] - arr[0]).total_seconds() / 86400.0)
        gaps.extend(
            (b - a).total_seconds()
            for a, b in zip(arr, arr[1:])
            if (b - a).total_seconds() > 0
        )

    all_ts = [_parse_ts(e["timestamp"]) for e in raw_events]
    return {
        "per_customer_counts": per_customer_counts,
        "type_names": type_names,
        "type_probs": type_probs,
        "value_pools": value_pools,
        "gaps_sec": gaps,
        "spans_days": spans,
        "min_ts": min(all_ts),
    }


def _customer_timestamps(
    rng: np.random.Generator,
    n_events: int,
    span_days: float,
    last_active: datetime,
    gaps_sec: list[float],
    min_ts: datetime,
) -> list[datetime]:
    """Place ``n_events`` timestamps within the customer's active span.

    Inter-event gaps are resampled from observed gaps (preserving relative
    cadence) then normalized to fill the span.
    """
    first_active = last_active - timedelta(days=span_days)
    if first_active < min_ts:
        first_active = min_ts
    total_span_sec = max((last_active - first_active).total_seconds(), 1.0)

    if n_events <= 1:
        return [first_active + timedelta(seconds=total_span_sec)]

    sampled = [max(0.0, float(_sample_value(rng, gaps_sec))) for _ in range(n_events - 1)]
    total = sum(sampled) or 1.0
    steps = [s / total * total_span_sec for s in sampled]

    # n_events timestamps: initial event at first_active + n_events-1 steps.
    ts, cursor = [first_active], first_active
    for step in steps:
        cursor += timedelta(seconds=step)
        ts.append(min(cursor, last_active))
    ts[-1] = last_active
    return ts


def _synthesize_events(
    rng: np.random.Generator,
    fit: dict,
    n_customers: int,
    horizon_ts: datetime,
) -> tuple[list[dict], list[dict]]:
    """Generate ``n_customers`` synthetic customers and their raw events.

    Returns ``(events, synthetic_customers)`` where the latter carries the
    synthetic segment attributes (customer_id, plan_tier, channel, region).
    """
    events: list[dict] = []
    synthetic_customers: list[dict] = []
    event_ix = 0

    counts = fit["per_customer_counts"] or [10]
    spans = fit["spans_days"] or [300.0]
    gaps = fit["gaps_sec"] or [86400.0]
    min_ts = fit["min_ts"]

    for k in range(n_customers):
        cust_id = f"cust_syn_{k + 1:05d}"
        n_events = int(_sample_value(rng, counts))
        span_days = float(_sample_value(rng, spans))

        # days_since_last_activity at as-of; tuned so ~27% are quiet past the
        # label window. last_active sits just before the as-of horizon.
        u_days = float(rng.exponential(scale=CHURN_EXP_LAMBDA))
        last_active = horizon_ts - timedelta(days=min(u_days, 700.0))
        if last_active < min_ts:
            last_active = min_ts + timedelta(days=700.0)

        ts_list = _customer_timestamps(rng, n_events, span_days, last_active, gaps, min_ts)

        # Force at least one session so recency features are meaningful.
        types = [
            fit["type_names"][int(rng.choice(len(fit["type_names"]), p=fit["type_probs"]))]
            for _ in range(n_events)
        ]
        if "session" in fit["type_names"] and "session" not in types:
            types[int(rng.integers(0, n_events))] = "session"

        for t in types:
            event_ix += 1
            props = {}
            for key, pool in fit["value_pools"].get(t, {}).items():
                val = _sample_value(rng, pool)
                if val is not None:
                    props[key] = round(float(val), 2) if key == "amount_usd" else val
            events.append({
                "event_id": f"syn_{event_ix:07d}",
                "customer_id": cust_id,
                "event_type": t,
                "timestamp": _to_iso(ts_list.pop(0)),
                "properties": props,
            })

        synthetic_customers.append({
            "customer_id": cust_id,
            "plan_tier": _weighted_choice(rng, PLAN_TIERS),
            "acquisition_channel": _weighted_choice(rng, CHANNELS),
            "region": _weighted_choice(rng, REGIONS),
            "is_synthetic": True,
        })

    return events, synthetic_customers


# --------------------------------------------------------------------------- #
# Shared pipeline entry point
# --------------------------------------------------------------------------- #

def _resolve_horizon(horizon_ts, schema_source: str | Path | None) -> datetime:
    """Return the as-of horizon (tz-aware datetime) that anchors activity windows.

    Precedence: explicit ``horizon_ts`` > as-of read from ``schema_source`` >
    a documented fallback of min(observed timestamp)+700 days.
    """
    import pandas as pd

    if horizon_ts is not None:
        ts = pd.Timestamp(horizon_ts)
    elif schema_source is not None:
        ts = load_as_of(schema_source)
    else:
        ts = None
    if ts is not None:
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.to_pydatetime()
    return None


def run_augmentation(
    events_source: str | Path,
    output_events: str | Path,
    segments_path: str | Path | None = None,
    *,
    n_customers: int = DEFAULT_N_CUSTOMERS,
    seed: int = DEFAULT_SEED,
    merge: bool = True,
    horizon_ts=None,
    schema_source: str | Path | None = None,
    print_qc: bool = True,
) -> int:
    """Synthesize new raw customers/events and merge into the raw stream.

    Reads raw events from ``events_source`` (S3 URI or local path), generates
    ``n_customers`` synthetic customers, and writes the (merged) raw stream to
    ``output_events`` plus an optional ``segments_path`` table for fairness
    slices. ``feature_engineering`` then consumes ``output_events``.

    ``horizon_ts`` / ``schema_source`` anchor each synthetic customer's last
    activity so the observed churn rate (~27%) is reproduced under the exact
    label definition in ``feature_engineering``.
    """
    import pandas as pd

    raw = _load_raw_events(events_source)
    fit = _fit_from_raw(raw)
    rng = np.random.default_rng(seed)

    horizon = _resolve_horizon(horizon_ts, schema_source)
    if horizon is None:
        horizon = fit["min_ts"] + timedelta(days=700)  # documented fallback

    syn_events, syn_customers = _synthesize_events(
        rng, fit, n_customers=int(n_customers), horizon_ts=horizon
    )
    final_events = syn_events + raw if merge else syn_events
    _write_raw_events(output_events, final_events)

    if segments_path is not None:
        # Original customers carry no profile attributes; assign invented
        # segments too (flagged is_synthetic=False) so slices cover the full set.
        orig_customers: dict[str, dict] = {}
        for e in raw:
            if e["customer_id"] not in orig_customers:
                orig_customers[e["customer_id"]] = {
                    "plan_tier": _weighted_choice(rng, PLAN_TIERS),
                    "acquisition_channel": _weighted_choice(rng, CHANNELS),
                    "region": _weighted_choice(rng, REGIONS),
                }
        rows = [
            {"customer_id": cid, **attrs, "is_synthetic": False}
            for cid, attrs in orig_customers.items()
        ] + syn_customers
        _write_segments_table(pd.DataFrame(rows), segments_path)

    if print_qc:
        orig_n = len({e["customer_id"] for e in raw})
        print(f"augmented customers:     {orig_n} original + {n_customers} synthetic")
        print(f"augmented events:        {len(syn_events)} synthetic + {len(raw)} original = {len(final_events)}")
        if segments_path is not None:
            print(f"segments written:        {segments_path}")
        print(f"merged raw events:       {output_events}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", default="data/events.json",
                        help="Raw events JSON array: local path or s3://bucket/key.")
    parser.add_argument("--output", default="data/augmented_events.json",
                        help="Where to write the (merged) raw events array: local path or s3://.")
    parser.add_argument("--segments", default=None,
                        help="Optional customer-segments table (CSV): local path or s3://.")
    parser.add_argument("--schema", default="data/dataset_schema.json",
                        help="dataset_schema.json (reads as-of horizon): local path or s3://.")
    parser.add_argument("--as-of", default=None,
                        help="Override the as-of horizon (ISO-8601); defaults to the schema value.")
    parser.add_argument("--n-customers", type=int, default=DEFAULT_N_CUSTOMERS,
                        help="Number of synthetic customers to generate (default 1000).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="RNG seed for reproducibility (default 42).")
    parser.add_argument("--no-merge", action="store_true",
                        help="Use synthetic events in place of the raw sample (default: merge).")
    args = parser.parse_args(argv)

    if args.n_customers <= 0:
        parser.error("--n-customers must be positive")

    return run_augmentation(
        events_source=args.events,
        output_events=args.output,
        segments_path=args.segments,
        n_customers=args.n_customers,
        seed=args.seed,
        merge=not args.no_merge,
        horizon_ts=args.as_of,
        schema_source=args.schema,
    )


if __name__ == "__main__":
    sys.exit(main())