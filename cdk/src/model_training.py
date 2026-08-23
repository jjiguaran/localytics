"""
Churn model training: RFM training table -> baseline + tuned XGBoost + artifacts.

This module consumes the **training table** produced by ``feature_engineering.py``
(the one-row-per-customer CSV/Parquet layer in the pipeline, including the
``churned`` label) and produces a pickled production model plus a suite of model
artefacts in a **separate** S3 prefix.

Position in the pipeline (all steps run in the same Processing job, in order)::

    raw lake (S3 raw events)
      -> [data_augmentation]   -> augmented raw events + customer segments (S3)
      -> [feature_engineering] -> RFM training table with churn label (S3)
      -> [model_training]      -> model.pkl + model_artifacts/ (S3)   <-- this module

Evaluation metric (why ROC AUC)
    Churn is imbalanced (~27% in this dataset) and the model feeds *campaign
    audience selection*: we rank customers by churn probability and pick the top
    fraction. That is a **ranking** problem, so the primary metric is **ROC AUC**
    (rank-based, prior-independent). The randomized hyper-parameter search
    therefore maximises the mean stratified-k-fold ROC AUC, and the final
    test-set report also carries PR-AUC (average precision), log-loss, and a
    top-fraction targeting summary (precision/recall/lift over the score
    deciles a campaign would actually target). Accuracy is reported for
    completeness only -- it is not the decision metric.

Models
    * **Baseline** -- logistic regression imputing NaNs with the median, on
      standard-scaled features, ``class_weight='balanced'`` to cope with the
      imbalance. A simple, explainable model with a score to beat.
    * **Winner** -- XGBoost (gradient-boosted trees). Justified because the
      features are right-skewed counts / revenue / sparse engagement with
      non-linear interactions; trees handle that shape (and native NaN) without
      extra feature work. A cheap randomized grid search (``ParameterSampler`` +
      stratified k-fold CV) over the key hyper-parameters (learning rate,
      depth, estimators, row/column sampling, ``min_child_weight``, ``gamma``,
      ``scale_pos_weight``) is run; the best configuration is **refit on the
      whole training split** and evaluated once on the held-out test split.

Leakage discipline
    ``label_days_since_last_activity`` is the QC helper produced from the label
    window by ``feature_engineering``; it is exactly the label expressed in days
    and is always dropped before modelling (target leakage).

Artifacts layout (``output_dir`` prefix on S3, or a local directory)
    ``<output_dir>/model.pkl``                          pickled XGBoost classifier
    ``<output_dir>/baseline_model.pkl``                 pickled logistic regression
    ``<output_dir>/model_artifacts/hyperparameters.json``   best params + search config
    ``<output_dir>/model_artifacts/performance.json``       test-split eval (baseline + XGBoost)
    ``<output_dir>/model_artifacts/metadata.json``          training date, model size, versions
    ``<output_dir>/model_artifacts/feature_importance.csv`` gain/weight importances
    ``<output_dir>/model_artifacts/feature_importance.png`` horizontal bar chart
    ``<output_dir>/model_artifacts/bias_report.json``     subgroup/bias metrics (structured)
    ``<output_dir>/model_artifacts/bias_report.csv``      subgroup/bias metrics (table)
    ``<output_dir>/model_artifacts/training_report.md``    human-readable report (embeds plot)
    ``<output_dir>/model_artifacts/test_predictions.csv``   test predictions for downstream use

Bias / subgroup check
    When the ``customer_segments`` table produced by ``data_augmentation`` is
    passed (``segments_source``), the test split is sliced on the **synthetic**
    segment attributes (``plan_tier``, ``acquisition_channel``, ``region``,
    ``is_synthetic``) and each subgroup is scored for ranking quality within the
    group (ROC-AUC), the share of its churned customers a campaign targeting the
    global top fraction would capture (recall-at-top / equal opportunity), and
    the share of the group that campaign would reach (selection rate /
    statistical parity). A subgroup with ``n >= 30`` whose ROC-AUC or recall-at-top
    falls meaningfully below the overall test set is flagged as *worse*
    (thresholds in ``BIAS_AUC_GAP_THRESHOLD`` / ``BIAS_RECALL_GAP_THRESHOLD``).
    Results are persisted as ``bias_report.json`` / ``bias_report.csv`` and
    summarised in the training report. The attributes are synthetic by design --
    this proves the framework rather than a real-world demographic analysis.

Environment-agnostic, like ``feature_engineering.py``: a single :func:`run_pipeline`
is called both by ``sagemaker_processing.py`` (real AWS S3, container IAM role)
and ``local_processing.py`` (LocalStack S3); the only difference is the S3 client
resolved by ``_s3_client()`` via ``LOCALSTACK_ENDPOINT_URL``. ``training_source``
and ``output_dir`` may be ``s3://`` URIs or local paths.

Usage::

    python src/model_training.py --train data/features.csv --output-dir data_churn_run

Env vars used when invoked from the processing entries::

    ML_MODEL_OUTPUT        output dir/prefix  (default ``s3://<bucket>/models/churn/<timestamp>``)
    ML_TEST_FRACTION       held-out test fraction        (default 0.2)
    ML_TUNE_TRIALS         number of random-search trials (default 20)
    ML_CV_FOLDS            stratified CV folds            (default 5)
    ML_TARGETING_FRACTION  top fraction a campaign targets (default 0.2)
    ML_SEED                RNG seed                       (default 42)

Public API: :func:`run_pipeline`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import _is_s3_uri, _s3_client, _split_s3_uri

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

TARGET_COL = "churned"
LABEL_COL = "label_days_since_last_activity"  # QC helper -> always dropped

DEFAULT_TEST_FRACTION = 0.2
DEFAULT_TUNE_TRIALS = 20
DEFAULT_CV_FOLDS = 5
DEFAULT_TARGETING_FRACTION = 0.2
DEFAULT_SEED = 42

ARTIFACTS_DIR = "model_artifacts"

# Objective shared by every candidate XGBoost model (binary churn).
XGB_FIXED = {"objective": "binary:logistic"}

# Synthetic segment attributes used for the bias check (see data_augmentation.py).
SEGMENT_ATTRIBUTES = ("plan_tier", "acquisition_channel", "region", "is_synthetic")

# Bias-check thresholds. A subgroup is flagged as *meaningfully worse* when it
# has at least ``min_group_n`` customers AND either its within-group ROC-AUC is
# ``auc_gap_threshold`` points below the overall test AUC, or its recall-at-top
# (share of the group's churned customers captured by the campaign's global top
# fraction) falls ``recall_gap_threshold`` points below overall.
BIAS_MIN_GROUP_N = 30
BIAS_AUC_GAP_THRESHOLD = -0.05
BIAS_RECALL_GAP_THRESHOLD = -0.10


def _param_space(imbalance: float) -> dict:
    """Random-search grid over the key churn-boost hyper-parameters.

    ``scale_pos_weight`` candidates: ``1.0`` (no rebalancing) and the observed
    training negative/positive ratio (counter-act the ~27% base rate).
    """
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0.0, 0.1, 0.5],
        "scale_pos_weight": [1.0, imbalance],
    }


# --------------------------------------------------------------------------- #
# I/O (S3 or local filesystem -- same connection logic as feature_engineering)
# --------------------------------------------------------------------------- #

def _read_bytes(path: str | Path) -> bytes:
    """Read raw bytes from an ``s3://`` URI or a local path."""
    if _is_s3_uri(str(path)):
        bucket, key = _split_s3_uri(str(path))
        try:
            return _s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as exc:
            raise FileNotFoundError(f"object not found in S3: {path}") from exc
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    return path.read_bytes()


def _write_bytes(base: str | Path, rel_path: str, data: bytes) -> None:
    """Write ``data`` under ``base/rel_path``; ``base`` may be an S3 URI or local dir."""
    if _is_s3_uri(str(base)):
        bucket, prefix = _split_s3_uri(str(base))
        key = f"{prefix.rstrip('/')}/{rel_path}"
        _s3_client().put_object(Bucket=bucket, Key=key, Body=data)
        return
    out = Path(base) / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)


def _write_json(base: str | Path, rel_path: str, payload: dict) -> None:
    payload = json.dumps(payload, indent=2, default=str) + "\n"
    _write_bytes(base, rel_path, payload.encode("utf-8"))


def load_training_table(path: str | Path) -> pd.DataFrame:
    """Load the one-row-per-customer training table (CSV) from S3 or disk.

    ``feature_engineering.write_training_table`` persists ``customer_id`` as the
    index (``index=True``), so it is restored via ``index_col=0``. The CSV is the
    canonical artifact in this pipeline (``pyarrow`` is optional there).
    """
    if _is_s3_uri(str(path)):
        return pd.read_csv(io.BytesIO(_read_bytes(str(path))), index_col=0)
    return pd.read_csv(path, index_col=0)


def _prepare_xy(table: pd.DataFrame, target_col: str = TARGET_COL):
    """Split a training table into ``(X, y, feature_columns)``.

    Drops the ``label_days_since_last_activity`` QC helper (target leakage) and
    coerces features to float so both sklearn and xgboost get a clean numeric
    frame.
    """
    feature_cols = [c for c in table.columns if c not in (target_col, LABEL_COL)]
    X = table[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    y = table[target_col].astype(int)
    return X, y, list(X.columns)


def load_segments(path: str | Path | None) -> pd.DataFrame | None:
    """Load the customer-segments table (CSV) from S3 or disk; ``None`` when absent.

    Produced by ``data_augmentation`` with columns ``customer_id``,
    ``plan_tier``, ``acquisition_channel``, ``region``, ``is_synthetic`` -- the
    synthetic attributes the bias check slices on.
    """
    if path is None:
        return None
    if _is_s3_uri(str(path)):
        seg = pd.read_csv(io.BytesIO(_read_bytes(str(path))))
    else:
        seg = pd.read_csv(path)
    if "customer_id" not in seg.columns:
        raise ValueError(f"segments table missing customer_id column: {path}")
    seg["customer_id"] = seg["customer_id"].astype(str)
    return seg


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def score_model(y_true, y_prob: np.ndarray, targeting_fraction: float) -> dict:
    """Full churn/campaign evaluation suite for one model's test predictions.

    ROC-AUC is the primary (ranking) metric; PR-AUC, log-loss, a 0.5-threshold
    block and a top-``targeting_fraction`` summary (precision/recall/lift vs
    base rate) are reported so the campaign-targeting "so what?" is explicit.
    """
    import sklearn.metrics as sm

    y_true = np.asarray(y_true, dtype="int8").ravel()
    y_prob = np.asarray(y_prob, dtype="float64").ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    base_rate = float(y_true.mean())
    has_both_classes = 0 < int(y_true.sum()) < len(y_true)
    n_top = max(1, int(round(len(y_true) * float(targeting_fraction))))
    top_idx = np.argsort(-y_prob)[:n_top]
    top_true = y_true[top_idx]
    return {
        "n": int(len(y_true)),
        "base_churn_rate": base_rate,
        "accuracy": float(sm.accuracy_score(y_true, y_pred)),
        "precision": float(sm.precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(sm.recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(sm.f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(sm.roc_auc_score(y_true, y_prob)) if has_both_classes else None,
        "pr_auc": float(sm.average_precision_score(y_true, y_prob)) if has_both_classes else None,
        "log_loss": float(sm.log_loss(y_true, y_prob)),
        "targeting_top_fraction": float(targeting_fraction),
        "targeting_precision": float(top_true.mean()),
        "targeting_recall": float(top_true.sum() / max(int(y_true.sum()), 1)),
        "targeting_lift": float(top_true.mean() / base_rate) if base_rate > 0 else 0.0,
    }


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #

def _baseline_classifier(seed: int = DEFAULT_SEED):
    """Logistic-regression baseline: median impute -> standardise -> balanced LR."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )


def _make_xgb(seed: int = DEFAULT_SEED, **params):
    """Build an XGBClassifier with the fixed churn objective; tolerate old API."""
    import xgboost as xgb

    cfg = dict(params)
    cfg.update(XGB_FIXED)
    try:
        return xgb.XGBClassifier(**cfg, n_jobs=-1, random_state=int(seed), verbosity=0)
    except TypeError:
        # very old xgboost without n_jobs/verbosity kwargs
        return xgb.XGBClassifier(**cfg, random_state=int(seed))


def randomized_grid_search(X, y, trials: int, cv_folds: int, seed: int) -> dict:
    """Randomized search over the XGBoost grid, scoring mean stratified-CV ROC AUC.

    Uses the *same* stratified folds for every candidate so the comparison is
    fair and the CV AUCs are comparable. Returns ``best_params`` (for a final
    refit on the whole training split) and per-trial CV scores.
    """
    import sklearn.metrics as sm
    from sklearn.model_selection import ParameterSampler, StratifiedKFold

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    imbalance = n_neg / max(n_pos, 1)

    samples = list(ParameterSampler(_param_space(imbalance), n_iter=int(trials), random_state=int(seed)))
    skf = StratifiedKFold(n_splits=int(cv_folds), shuffle=True, random_state=int(seed))
    folds = list(skf.split(X, y))

    best_score, best_params, trials_log = -1.0, None, []
    for i, cand in enumerate(samples, start=1):
        rocs, prcs = [], []
        for tr_idx, va_idx in folds:
            try:
                clf = _make_xgb(**cand, seed=seed)
            except Exception as exc:
                print(f"[model_training] skip trial {i}: {exc}", flush=True)
                continue
            clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            proba = clf.predict_proba(X.iloc[va_idx])[:, 1]
            rocs.append(float(sm.roc_auc_score(y.iloc[va_idx], proba)))
            prcs.append(float(sm.average_precision_score(y.iloc[va_idx], proba)))
        mean_auc = float(np.mean(rocs)) if rocs else 0.0
        mean_pr = float(np.mean(prcs)) if prcs else 0.0
        trials_log.append({"params": cand, "cv_roc_auc": mean_auc, "cv_pr_auc": mean_pr})
        print(
            f"[model_training] trial {i:>2}/{len(samples)}  "
            f"CV AUC={mean_auc:.4f}  PR-AUC={mean_pr:.4f}  "
            f"lr={cand['learning_rate']} depth={cand['max_depth']} "
            f"n_est={cand['n_estimators']} spw={cand['scale_pos_weight']:.2f}",
            flush=True,
        )
        if mean_auc > best_score:
            best_score, best_params = mean_auc, cand

    if best_params is None:
        raise ValueError("randomized grid search produced no usable trials")
    return {"best_params": best_params, "best_cv_roc_auc": best_score, "trials": trials_log}


def _fit_xgb(params: dict, X, y, seed: int):
    """Fit an XGBClassifier on (X, y) with the given hyper-parameters."""
    import xgboost as xgb

    cfg = dict(params)
    cfg.update(XGB_FIXED)
    try:
        clf = xgb.XGBClassifier(**cfg, n_jobs=-1, random_state=int(seed), verbosity=0)
    except TypeError:
        clf = xgb.XGBClassifier(**cfg, random_state=int(seed))
    clf.fit(X, y)
    return clf


def _feature_importance(clf, feature_cols) -> pd.DataFrame:
    """Gain + weight importances from the fitted XGBoost booster, desc by gain."""
    gain = dict(zip(feature_cols, clf.feature_importances_))
    weight = clf.get_booster().get_score(importance_type="weight")
    frame = pd.DataFrame(
        {
            "feature": [f for f in feature_cols],
            "gain_importance": [float(gain.get(f, 0.0)) for f in feature_cols],
            "weight_importance": [int(weight.get(f, 0)) for f in feature_cols],
        }
    )
    return frame.sort_values("gain_importance", ascending=False).reset_index(drop=True)


def plot_feature_importance(base: str | Path, importance: pd.DataFrame, top_n: int = 20) -> bool:
    """Render the top features as a horizontal bar chart PNG into ``base``.

    ``matplotlib`` is optional: when unavailable the CSV importance is still
    written and a warning is printed (never breaks the pipeline).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on image on image env
        print(f"[model_training] matplotlib unavailable; skipping PNG plot ({exc})", flush=True)
        return False

    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.4 * len(top) + 1.5)))
    ax.barh(top["feature"], top["gain_importance"], color="#2a6df4")
    ax.set_title("XGBoost feature importance (gain)")
    ax.set_xlabel("Gain importance")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    _write_bytes(base, f"{ARTIFACTS_DIR}/feature_importance.png", buf.getvalue())
    return True


# --------------------------------------------------------------------------- #
# Bias / subgroup analysis (synthetic segment attributes)
# --------------------------------------------------------------------------- #

def bias_check(
    test_preds: pd.DataFrame,
    segments: pd.DataFrame,
    overall_metrics: dict,
    targeting_fraction: float,
    *,
    min_group_n: int = BIAS_MIN_GROUP_N,
    auc_gap_threshold: float = BIAS_AUC_GAP_THRESHOLD,
    recall_gap_threshold: float = BIAS_RECALL_GAP_THRESHOLD,
) -> dict:
    """Evaluate the fitted model per subgroup on the synthetic segment attributes.

    ``test_preds`` must have ``customer_id``, the target column and
    ``predicted_churn_probability`` (the frame written to ``test_predictions.csv``).
    It is joined to ``segments`` (``plan_tier``, ``acquisition_channel``,
    ``region``, ``is_synthetic``) and, for every attribute value, reports:

    * ``n`` / ``base_churn_rate`` -- group size and label mix
    * ``roc_auc`` / ``pr_auc``    -- ranking quality *within* the group
    * ``selection_rate``          -- share of the group taken by a campaign that
                                    selects the global top-``targeting_fraction``
                                    of scores (statistical-parity view)
    * ``recall_at_top``           -- share of the group's churned customers that
                                    campaign would capture (equal-opportunity
                                    view); overall value is ``targeting_recall``
    * ``auc_gap`` / ``recall_gap``-- deviation vs the overall test set
    * ``flagged``                 -- meaningfully worse when the group has
                                    ``n >= min_group_n`` and either
                                    ``auc_gap <= auc_gap_threshold`` or
                                    ``recall_gap <= recall_gap_threshold``

    Returns a dict ready to be persisted as ``bias_report.json``.
    """
    import sklearn.metrics as sm

    n_total = int(len(test_preds))
    n_top = max(1, int(round(n_total * float(targeting_fraction))))
    top_ids = set(test_preds.head(n_top)["customer_id"])

    merged = test_preds.copy()
    merged["customer_id"] = merged["customer_id"].astype(str)
    merged = merged.merge(segments, on="customer_id", how="left")
    merged["in_top_campaign"] = merged["customer_id"].isin(top_ids)
    matched = int(merged["customer_id"].isin(segments["customer_id"]).sum())

    overall_auc = overall_metrics.get("roc_auc")
    overall_recall = overall_metrics.get("targeting_recall")

    attrs = [a for a in SEGMENT_ATTRIBUTES if a in merged.columns]
    groups: list[dict] = []
    for attr in attrs:
        for grp, g in merged.groupby(attr, dropna=True):
            n = int(len(g))
            pos = int((g[TARGET_COL] == 1).sum())
            neg = n - pos
            base_rate = float(pos / n) if n else 0.0
            sel_rate = float(g["in_top_campaign"].mean()) if n else 0.0
            recall = (
                float(g.loc[g[TARGET_COL] == 1, "in_top_campaign"].mean())
                if pos > 0 else None
            )
            auc = pr_auc = None
            if pos >= 1 and neg >= 1:
                auc = float(sm.roc_auc_score(g[TARGET_COL].astype(int), g["predicted_churn_probability"]))
                pr_auc = float(sm.average_precision_score(g[TARGET_COL].astype(int), g["predicted_churn_probability"]))
            auc_gap = (auc - overall_auc) if (auc is not None and overall_auc is not None) else None
            recall_gap = (recall - overall_recall) if (recall is not None and overall_recall is not None) else None

            insufficient = n < min_group_n or pos < 1 or neg < 1
            reasons: list[str] = []
            if not insufficient:
                if auc_gap is not None and auc_gap <= float(auc_gap_threshold):
                    reasons.append(f"auc_gap {auc_gap:+.3f} (<= {float(auc_gap_threshold):+.3f})")
                if recall_gap is not None and recall_gap <= float(recall_gap_threshold):
                    reasons.append(f"recall_gap {recall_gap:+.3f} (<= {float(recall_gap_threshold):+.3f})")
            groups.append(
                {
                    "attribute": str(attr),
                    "group": str(grp),
                    "n": n,
                    "base_churn_rate": base_rate,
                    "roc_auc": auc,
                    "pr_auc": pr_auc,
                    "selection_rate": sel_rate,
                    "recall_at_top": recall,
                    "auc_gap": auc_gap,
                    "recall_gap": recall_gap,
                    "insufficient_data": bool(insufficient),
                    "flagged": bool(not insufficient and reasons),
                    "flag_reasons": reasons,
                }
            )

    flagged = [g for g in groups if g["flagged"]]
    return {
        "targeting_fraction": float(targeting_fraction),
        "overall": {
            "n_test": n_total,
            "segments_matched": matched,
            "n_top_campaign": n_top,
            "roc_auc": overall_auc,
            "recall_at_top": overall_recall,
        },
        "min_group_n": int(min_group_n),
        "auc_gap_threshold": float(auc_gap_threshold),
        "recall_gap_threshold": float(recall_gap_threshold),
        "attributes": attrs,
        "groups": groups,
        "flagged_groups": flagged,
    }


# --------------------------------------------------------------------------- #
# Agnostic pipeline entry point
# --------------------------------------------------------------------------- #

def run_pipeline(
    training_source: str | Path,
    output_dir: str | Path,
    *,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    tune_trials: int = DEFAULT_TUNE_TRIALS,
    cv_folds: int = DEFAULT_CV_FOLDS,
    targeting_fraction: float = DEFAULT_TARGETING_FRACTION,
    random_seed: int = DEFAULT_SEED,
    segments_source: str | Path | None = None,
) -> int:
    """Train baseline + tuned XGBoost on the feature-engineering training table.

    Used identically by ``local_processing.py`` (LocalStack S3) and
    ``sagemaker_processing.py`` (real AWS S3); only ``_s3_client()``'s endpoint
    differs via ``LOCALSTACK_ENDPOINT_URL``. ``training_source`` is the CSV from
    ``feature_engineering.run_pipeline``; ``output_dir`` receives ``model.pkl``
    and ``model_artifacts/`` (``s3://`` URI or local path). When
    ``segments_source`` is given (the ``customer_segments.csv`` written by
    ``data_augmentation``), the test split is sliced on the synthetic segment
    attributes and a bias/subgroup report is persisted with the artifacts.

    Flow: stratified train/test split -> logistic-regression baseline ->
    randomized grid search over XGBoost (stratified k-fold CV, ROC AUC) -> refit
    best config on the whole training split -> evaluate on the held-out test
    split -> bias/subgroup check -> persist model.pkl, baseline_model.pkl and
    the model_artifacts/ dir.
    """
    import sklearn
    import xgboost as xgb

    start = datetime.now(timezone.utc)
    print(f"[model_training] training_source -> {training_source}", flush=True)
    print(f"[model_training] output_dir      -> {output_dir}", flush=True)
    if segments_source is not None:
        print(f"[model_training] segments        -> {segments_source}", flush=True)

    table = load_training_table(training_source)
    segments = load_segments(segments_source)
    X, y, feature_cols = _prepare_xy(table)
    base_rate = float(y.mean())
    print(
        f"[model_training] customers={len(table)}  churn_rate={base_rate:.1%}  "
        f"features={len(feature_cols)}",
        flush=True,
    )
    if len(feature_cols) == 0:
        raise ValueError("no feature columns found in the training table")

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_fraction), stratify=y, random_state=int(random_seed)
    )
    print(
        f"[model_training] split         : train={len(X_train)}  test={len(X_test)}  "
        f"(test {test_fraction:.0%}, seed {random_seed})",
        flush=True,
    )

    # ---- 1. Baseline: simple logistic regression ---------------------------- #
    print("[model_training] fitting baseline (logistic regression)", flush=True)
    baseline = _baseline_classifier(seed=random_seed)
    baseline.fit(X_train, y_train)
    baseline_test = score_model(y_test, baseline.predict_proba(X_test)[:, 1], targeting_fraction)

    # ---- 2. Randomized grid search over the XGBoost hyper-parameters -------- #
    print(
        f"[model_training] random search  : {int(tune_trials)} trials x {int(cv_folds)} "
        f"stratified CV folds (metric=roc_auc_cv, seed={int(random_seed)})",
        flush=True,
    )
    search = randomized_grid_search(X_train, y_train, int(tune_trials), int(cv_folds), int(random_seed))
    best_params = search["best_params"]
    print(f"[model_training] best params: {json.dumps(best_params, default=str)}", flush=True)

    # ---- 3. Refit the best configuration on the WHOLE training split -------- #
    print("[model_training] refitting best XGBoost on the full training split", flush=True)
    best_xgb = _fit_xgb(best_params, X_train, y_train, seed=int(random_seed))
    xgb_test = score_model(y_test, best_xgb.predict_proba(X_test)[:, 1], targeting_fraction)

    print("[model_training] artifacts:", flush=True)
    model_bytes = pickle.dumps(best_xgb, protocol=pickle.HIGHEST_PROTOCOL)
    baseline_bytes = pickle.dumps(baseline, protocol=pickle.HIGHEST_PROTOCOL)
    _write_bytes(output_dir, "model.pkl", model_bytes)
    _write_bytes(output_dir, "baseline_model.pkl", baseline_bytes)
    hyperparams = {
        "model": "xgboost.XGBClassifier",
        "objective": XGB_FIXED["objective"],
        "best_hyperparameters": best_params,
        "random_search": {
            "metric": "roc_auc (mean stratified CV)",
            "trials": int(tune_trials),
            "cv_folds": int(cv_folds),
            "seed": int(random_seed),
            "best_mean_cv_roc_auc": float(search["best_cv_roc_auc"]),
        },
        "baseline": {"model": "logistic_regression", "class_weight": "balanced",
                 "imputer": "median", "scaler": "standard"},
        }
    _write_json(output_dir, f"{ARTIFACTS_DIR}/hyperparameters.json", hyperparams)

    performance = {
        "selection_metric": "roc_auc",
        "best_mean_cv_roc_auc": float(search["best_cv_roc_auc"]),
        "xgboost": xgb_test,
        "baseline": baseline_test,
        "note": "xgboost evaluated after refit on the whole training split; "
                "baseline from the baseline logistic regression.",
    }
    _write_json(output_dir, f"{ARTIFACTS_DIR}/performance.json", performance)

    metadata = {
        "training_date": start.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model_size_bytes": len(model_bytes),
        "baseline_model_size_bytes": len(baseline_bytes),
        "training_source": str(training_source),
        "output_dir": str(output_dir),
        "segments_source": str(segments_source) if segments_source is not None else None,
        "dataset": {"customers": int(len(table)), "features": len(feature_cols),
                    "base_churn_rate": base_rate},
        "split": {"test_fraction": float(test_fraction),
                  "train_customers": int(len(y_train)),
                  "test_customers": int(len(y_test))},
        "feature_columns": feature_cols,
        "python": sys.version.split()[0],
        "versions": {"pandas": pd.__version__, "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__, "xgboost": xgb.__version__},
    }
    _write_json(output_dir, f"{ARTIFACTS_DIR}/metadata.json", metadata)

    # ---- 4. Feature importance (CSV + PNG plot) ----------------------------- #
    importance = _feature_importance(best_xgb, feature_cols)
    _write_bytes(output_dir, f"{ARTIFACTS_DIR}/feature_importance.csv",
                 importance.to_csv(index=False).encode("utf-8"))
    plotted = plot_feature_importance(output_dir, importance)
    print(f"[model_training]   {ARTIFACTS_DIR}/"
          f"{'feature_importance.png' if plotted else 'feature_importance.csv'}", flush=True)

    # ---- 5. Test predictions (downstream scoring / campaign selection) ------ #
    test_preds = pd.DataFrame({
        "customer_id": X_test.index,
        TARGET_COL: y_test.values,
        "predicted_churn_probability": best_xgb.predict_proba(X_test)[:, 1],
    }).sort_values("predicted_churn_probability", ascending=False)
    _write_bytes(output_dir, f"{ARTIFACTS_DIR}/test_predictions.csv",
                 test_preds.to_csv(index=False).encode("utf-8"))

    # ---- 6. Bias / subgroup check on the synthetic segment attributes ------- #
    bias = None
    if segments is not None and len(segments):
        bias = bias_check(test_preds, segments, xgb_test, targeting_fraction)
        _write_json(output_dir, f"{ARTIFACTS_DIR}/bias_report.json", bias)
        bias_csv = pd.DataFrame(bias["groups"]).copy()
        bias_csv["flag_reasons"] = bias_csv["flag_reasons"].map("; ".join)
        _write_bytes(output_dir, f"{ARTIFACTS_DIR}/bias_report.csv",
                     bias_csv.to_csv(index=False).encode("utf-8"))
        print(f"[model_training]   {ARTIFACTS_DIR}/bias_report.json + bias_report.csv", flush=True)
        if bias["flagged_groups"]:
            print(f"[model_training]   !! {len(bias['flagged_groups'])} subgroup(s) flagged as "
                  f"meaningfully worse than overall", flush=True)
        else:
            print(f"[model_training]   bias check OK: no subgroup with n>={int(bias['min_group_n'])} "
                  f"shows a meaningful gap", flush=True)
    else:
        print("[model_training] skipping bias check (no customer-segments table provided)", flush=True)

    # ---- 7. Human-readable Markdown report ---------------------------------- #
    _write_training_report(
        output_dir,
        start=start,
        training_source=training_source,
        table=table,
        feature_cols=feature_cols,
        base_rate=base_rate,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_fraction=test_fraction,
        random_seed=random_seed,
        baseline_test=baseline_test,
        xgb_test=xgb_test,
        best_params=best_params,
        search=search,
        tune_trials=tune_trials,
        cv_folds=cv_folds,
        targeting_fraction=targeting_fraction,
        model_bytes=model_bytes,
        baseline_bytes=baseline_bytes,
        importance=importance,
        plotted=plotted,
        bias=bias,
    )
    print(f"[model_training]   {ARTIFACTS_DIR}/training_report.md", flush=True)

    _print_qc(baseline_test, xgb_test)
    print(f"[model_training] DONE -> {output_dir}/model.pkl + {output_dir}/{ARTIFACTS_DIR}/", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Training report (.md)
# --------------------------------------------------------------------------- #

_METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "log_loss": "Log loss",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "targeting_lift": "Lift (top fraction)",
    "targeting_precision": "Precision (top fraction)",
    "targeting_recall": "Recall (top fraction)",
}


def _fmt_metric(value) -> str:
    """Render a metric value (``None`` -> 'n/a', else 4-decimal float)."""
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def _metrics_table_row(model_name: str, metrics: dict) -> str:
    cols = [model_name]
    for key in ("roc_auc", "pr_auc", "log_loss", "accuracy", "precision", "recall", "f1"):
        cols.append(_fmt_metric(metrics.get(key)))
    cols.append(f"{_fmt_metric(metrics.get('targeting_lift'))}x")
    return "| " + " | ".join(cols) + " |"


def _build_report_body(
    output_dir,
    start,
    training_source,
    table,
    feature_cols,
    base_rate,
    X_train,
    X_test,
    y_train,
    y_test,
    test_fraction,
    random_seed,
    baseline_test,
    xgb_test,
    best_params,
    search,
    tune_trials,
    cv_folds,
    targeting_fraction,
    model_bytes,
    baseline_bytes,
    importance,
    plotted,
    bias,
) -> str:
    """Compose the human-readable Markdown training report.

    Sits in ``model_artifacts/`` next to ``feature_importance.png`` and the JSON
    sidecar files, so relative links/images resolve when the prefix is viewed
    (GitHub / S3 browser / local editor).
    """
    line = "---"
    rows = []
    rows.append("# Churn Model Training Report")
    rows.append("")
    rows.append(f"*Generated: {start.isoformat()}*")
    rows.append(f"*Training source: `{training_source}`*")
    rows.append("")
    rows.append(line)
    rows.append("")
    rows.append("## 1. Dataset")
    rows.append("")
    rows.append("| Metric | Value |")
    rows.append("| --- | --- |")
    rows.append(f"| Customers | {len(table)} |")
    rows.append(f"| Features | {len(feature_cols)} |")
    rows.append(f"| Base churn rate | {base_rate:.2%} |")
    rows.append(f"| Train size | {len(X_train)} |")
    rows.append(f"| Test size | {len(X_test)} |")
    rows.append(f"| Test fraction | {test_fraction:.0%} |")
    rows.append(f"| Random seed | {random_seed} |")
    rows.append("")

    rows.append("## 2. Test-set performance")
    rows.append("")
    rows.append("Selection metric: **mean stratified-CV ROC-AUC** (imbalanced churn = ranking problem).")
    rows.append("")
    header = ("| Model | ROC-AUC | PR-AUC | Log loss | Accuracy | Precision | Recall | F1 | "
              f"Lift (top {targeting_fraction:.0%}) |")
    rows.append(header)
    rows.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    rows.append(_metrics_table_row("Logistic regression (baseline)", baseline_test))
    rows.append(_metrics_table_row("XGBoost (tuned)", xgb_test))
    rows.append("")
    rows.append("**Campaign targeting (XGBoost):** taking the top "
                f"{targeting_fraction:.0%} by predicted score would reach "
                f"precision {xgb_test['targeting_precision']:.2f}, recall "
                f"{xgb_test['targeting_recall']:.2f} and a "
                f"{xgb_test['targeting_lift']:.2f}x lift over the "
                f"{xgb_test['base_churn_rate']:.1%} base rate.")
    rows.append("")
    rows.append(line)
    rows.append("")

    rows.append("## 3. Best hyper-parameters (XGBoost)")
    rows.append("")
    rows.append(f"Randomized search: **{int(tune_trials)} trials x {int(cv_folds)} stratified CV folds** "
                f"(best mean CV ROC-AUC = {float(search['best_cv_roc_auc']):.4f}).")
    rows.append("")
    rows.append("| Hyper-parameter | Value |")
    rows.append("| --- | --- |")
    for key in sorted(best_params.keys()):
        rows.append(f"| {key} | {best_params[key]} |")
    rows.append("")
    rows.append(line)
    rows.append("")

    rows.append("## 4. Feature importance")
    rows.append("")
    if plotted:
        rows.append("![Feature importance](feature_importance.png)")
        rows.append("")
    rows.append("Top features by gain:")
    rows.append("")
    rows.append("| Feature | Gain importance | Weight |")
    rows.append("| --- | ---: | ---: |")
    for _, r in importance.head(20).iterrows():
        rows.append(f"| {r['feature']} | {r['gain_importance']:.4f} | {int(r['weight_importance'])} |")
    rows.append("")
    rows.append(line)
    rows.append("")

    rows.append("## 5. Artifacts")
    rows.append("")
    rows.append(f"| Model pickle size | {len(model_bytes)} bytes |")
    rows.append(f"| Baseline model pickle size | {len(baseline_bytes)} bytes |")
    rows.append("")
    rows.append("This directory:")
    rows.append("")
    rows.append("| File | Description |")
    rows.append("| --- | --- |")
    rows.append("| `model.pkl` | Pickled XGBoost classifier |")
    rows.append("| `baseline_model.pkl` | Pickled logistic-regression baseline |")
    rows.append("| `model_artifacts/hyperparameters.json` | Best params + search config |")
    rows.append("| `model_artifacts/performance.json` | Full test-split metrics (baseline + XGBoost) |")
    rows.append("| `model_artifacts/metadata.json` | Training date, sizes, versions |")
    rows.append("| `model_artifacts/feature_importance.csv` | Gain/weight importances |")
    rows.append("| `model_artifacts/feature_importance.png` | Importance bar chart |")
    rows.append("| `model_artifacts/bias_report.json` | Bias / subgroup metrics (structured) |")
    rows.append("| `model_artifacts/bias_report.csv` | Bias / subgroup metrics (table) |")
    rows.append("| `model_artifacts/training_report.md` | This report |")
    rows.append("| `model_artifacts/test_predictions.csv` | Test predictions |")
    rows.append("")
    rows.append(line)
    rows.append("")

    if bias is not None:
        rows.append("## 6. Bias / subgroup performance (synthetic segments)")
        rows.append("")
        rows.append("The segment attributes (`plan_tier`, `acquisition_channel`, `region`, "
                    "`is_synthetic`) are **synthetic** -- they were invented by "
                    "`data_augmentation.py` for fairness slicing, so treat these findings as "
                    "illustrative of the framework rather than real-world demographic facts.")
        rows.append("")
        rows.append("Metrics per subgroup:")
        rows.append("")
        rows.append("* **ROC-AUC** -- ranking quality *within* the group (gap vs "
                    f"overall {_fmt_metric(bias['overall']['roc_auc'])} on the test set).")
        rows.append(f"* **Rec@top** -- share of the group's churned customers a campaign "
                    f"targeting the global top {bias['targeting_fraction']:.0%} of scores would "
                    f"capture (overall {_fmt_metric(bias['overall']['recall_at_top'])}).")
        rows.append("* **Sel rate** -- share of the group a campaign would reach "
                    "(statistical parity; globally it equals the targeting fraction).")
        rows.append("")
        rows.append("A subgroup is flagged as **meaningfully worse** when "
                    f"n >= {int(bias['min_group_n'])} and either its AUC gap "
                    f"<= {bias['auc_gap_threshold']:.2f} or its recall-at-top gap "
                    f"<= {bias['recall_gap_threshold']:.2f}.")
        rows.append("")
        for attr in bias["attributes"]:
            rows.append(f"### `{attr}`")
            rows.append("")
            rows.append("| Group | n | Base churn | AUC | Rec@top | Sel rate | AUC gap | Rec gap | Status |")
            rows.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for g in [row for row in bias["groups"] if row["attribute"] == attr]:
                status = "ok"
                if g["flagged"]:
                    status = "; ".join(g["flag_reasons"])
                elif g["insufficient_data"]:
                    status = "insufficient n"
                rows.append(
                    f"| {g['group']} | {g['n']} | {g['base_churn_rate']:.1%} | "
                    f"{_fmt_metric(g['roc_auc'])} | {_fmt_metric(g['recall_at_top'])} | "
                    f"{g['selection_rate']:.1%} | {_fmt_metric(g['auc_gap'])} | "
                    f"{_fmt_metric(g['recall_gap'])} | {status} |"
                )
            rows.append("")
        if bias["flagged_groups"]:
            rows.append("**Findings:** the following subgroup(s) perform meaningfully worse than "
                        "the overall test set:")
            rows.append("")
            for g in bias["flagged_groups"]:
                rows.append(f"* `{g['attribute']}={g['group']}` -- " + ", ".join(g["flag_reasons"]))
        else:
            rows.append(f"**Findings:** no subgroup with n >= {int(bias['min_group_n'])} showed a "
                        "meaningful performance gap (ROC-AUC or recall-at-top) relative to the "
                        "overall test set.")
        rows.append("")
        rows.append(line)
    else:
        rows.append("## 6. Bias / subgroup performance")
        rows.append("")
        rows.append("_Skipped -- no `customer_segments` table was provided (run data "
                    "augmentation so the synthetic segment attributes exist for slicing).")
        rows.append("")
        rows.append(line)
        rows.append("")
    rows.append("")
    return "\n".join(rows) + "\n"


def _write_training_report(output_dir, **body_kwargs) -> None:
    """Build and persist ``model_artifacts/training_report.md`` under ``output_dir``."""
    body = _build_report_body(output_dir, **body_kwargs)
    _write_bytes(output_dir, f"{ARTIFACTS_DIR}/training_report.md", body.encode("utf-8"))


def _print_qc(baseline_metrics: dict, xgb_metrics: dict) -> None:
    """Compact QC summary so a run is self-checking."""
    print("[model_training] ---- test-set comparison ----", flush=True)
    print(f"[model_training] baseline : AUC={baseline_metrics['roc_auc']:.4f}  "
          f"PR-AUC={baseline_metrics['pr_auc']:.4f}  F1={baseline_metrics['f1']:.4f}", flush=True)
    print(f"[model_training] xgboost  : AUC={xgb_metrics['roc_auc']:.4f}  "
          f"PR-AUC={xgb_metrics['pr_auc']:.4f}  F1={xgb_metrics['f1']:.4f}  "
          f"logloss={xgb_metrics['log_loss']:.4f}", flush=True)
    print(f"[model_training] targeting: top {xgb_metrics['targeting_top_fraction']:.1%} by score -> "
          f"precision={xgb_metrics['targeting_precision']:.2f}  "
          f"recall={xgb_metrics['targeting_recall']:.2f}  "
          f"lift={xgb_metrics['targeting_lift']:.2f}x (base churn "
          f"{xgb_metrics['base_churn_rate']:.1%})", flush=True)
# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train baseline + tuned XGBoost churn model from the feature-engineering training table."
    )
    parser.add_argument("--train", default="data/features.csv",
                        help="Training table from feature_engineering (CSV): local path or s3://")
    parser.add_argument("--segments", default=None,
                        help="Customer-segments table (CSV) from data_augmentation: local path or s3://; "
                             "enables the bias/subgroup check.")
    parser.add_argument("--output-dir", default="data_churn_run",
                        help="Where to write model.pkl + model_artifacts/ (local dir or s3:// prefix).")
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION,
                        help="Held-out test fraction (default 0.2).")
    parser.add_argument("--tune-trials", type=int, default=DEFAULT_TUNE_TRIALS,
                        help="Random-search trials (default 20).")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS,
                        help="Stratified CV folds for the random search (default 5).")
    parser.add_argument("--targeting-fraction", type=float, default=DEFAULT_TARGETING_FRACTION,
                        help="Top fraction of scores a campaign would target (default 0.2).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"RNG seed (default {DEFAULT_SEED}).")
    args = parser.parse_args(argv)

    if not 0.0 < args.test_fraction < 1.0:
        parser.error("--test-fraction must be in (0, 1)")
    if args.tune_trials <= 0:
        parser.error("--tune-trials must be positive")

    try:
        return run_pipeline(
            training_source=args.train,
            output_dir=args.output_dir,
            test_fraction=args.test_fraction,
            tune_trials=args.tune_trials,
            cv_folds=args.cv_folds,
            targeting_fraction=args.targeting_fraction,
            random_seed=args.seed,
            segments_source=args.segments,
        )
    except Exception as exc:
        print(f"[model_training] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
