"""
Local runner for the churn-prediction pipeline (LocalStack S3).

LocalStack does not emulate SageMaker, so this script is the **local** analog of
``sagemaker_processing.py``: it runs the *exact same* steps against **LocalStack
S3** instead of real AWS. The only thing that changes between the two is the S3
connection (``LOCALSTACK_ENDPOINT_URL`` is set locally; it is absent inside a
deployed SageMaker container, which uses its IAM role against real AWS).

Pipeline (all in one run)::

    raw events (S3)
      -> [data_augmentation] -> augmented raw events + customer segments (S3)
      -> [feature_engineering] -> RFM training table (S3)
      -> [model_training] -> model.pkl + model_artifacts/ (S3)

The small sample (80 customers) is too small to train/evaluate credibly, so by
default each run first synthesizes ``--n-customers`` synthetic raw customers
(see ``data_augmentation.py``) and merges them into the raw stream before
feature engineering. Pass ``--no-augment`` to feature-engineer the raw sample
directly. Training is the last step and can be skipped with ``--no-train`` /
``ML_TRAIN=0``.

Because ingestion is always S3 in this codebase, the defaults read the raw
events and schema from the ``s3://`` keys that ``upload_data.py`` already pushed
into LocalStack, and write artifacts back to the same bucket's ``data/`` prefix.

Prerequisites
    * LocalStack is running (S3 available).
    * ``LOCALSTACK_ENDPOINT_URL`` is exported.
    * ``data/events.json`` and ``data/dataset_schema.json`` are already in S3
      (see ``upload_data.py``).

Usage::

    python src/local_processing.py                          # augment 1000 syn + RFM + train (LocalStack S3)
    python src/local_processing.py --no-augment             # RFM + train over the raw sample
    python src/local_processing.py --n-customers 2000 --seed 7
    python src/local_processing.py --no-train               # data layer only (no model)
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from data_augmentation import DEFAULT_N_CUSTOMERS, DEFAULT_SEED, run_augmentation
from feature_engineering import (
    DEFAULT_ENGAGEMENT_WINDOW_DAYS,
    DEFAULT_HISTORY_WINDOWS_DAYS,
    DEFAULT_LABEL_WINDOW_DAYS,
    run_pipeline,
)
from model_training import (
    DEFAULT_CV_FOLDS,
    DEFAULT_SEED as DEFAULT_TRAIN_SEED,
    DEFAULT_TARGETING_FRACTION,
    DEFAULT_TEST_FRACTION,
    DEFAULT_TUNE_TRIALS,
    run_pipeline as run_training_pipeline,
)

DEFAULT_BUCKET = "interview-ml-pipeline-bucket"
EVENTS_KEY = "data/events.json"
SCHEMA_KEY = "data/dataset_schema.json"
OUTPUT_KEY = "data/features.csv"
AUG_EVENTS_KEY = "data/augmented_events.json"
SEGMENTS_KEY = "data/customer_segments.csv"
MODEL_PREFIX = "models/churn"


def default_model_key() -> str:
    """Versioned model output key, e.g. models/churn/20260601T120000Z."""
    return f"{MODEL_PREFIX}/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _resolve_source(cli_value, env_var, bucket, default_key):
    """Precedence: CLI arg > env var > bucket/key default URI. Accepts s3:// or local paths."""
    if cli_value:
        return cli_value
    val = os.getenv(env_var) if env_var else None
    if val:
        return val
    return f"s3://{bucket}/{default_key}"


def _parse_windows(raw):
    default = ",".join(map(str, DEFAULT_HISTORY_WINDOWS_DAYS))
    values = (raw or default).split(",")
    return tuple(sorted(int(v) for v in values if v.strip()))


def _augment_enabled(no_augment):
    """Augmentation is on by default; disable via ``--no-augment`` or ML_AUGMENT=0."""
    env = os.getenv("ML_AUGMENT")
    if env is not None:
        return env.lower() not in ("0", "no", "false", "")
    return not no_augment


def _train_enabled(no_train):
    """Training is on by default; disable via ``--no-train`` or ML_TRAIN=0."""
    env = os.getenv("ML_TRAIN")
    if env is not None:
        return env.lower() not in ("0", "no", "false", "")
    return not no_train


def _train_kwargs():
    """Read model-training knobs from environment variables (LocalStack run)."""
    return {
        "test_fraction": float(os.getenv("ML_TEST_FRACTION", DEFAULT_TEST_FRACTION)),
        "tune_trials": int(os.getenv("ML_TUNE_TRIALS", DEFAULT_TUNE_TRIALS)),
        "cv_folds": int(os.getenv("ML_CV_FOLDS", DEFAULT_CV_FOLDS)),
        "targeting_fraction": float(os.getenv("ML_TARGETING_FRACTION", DEFAULT_TARGETING_FRACTION)),
        "random_seed": int(os.getenv("ML_SEED", DEFAULT_TRAIN_SEED)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", default=None, help="Raw events source (s3:// URI or local path).")
    parser.add_argument("--schema", default=None, help="Dataset schema source (s3:// URI or local path).")
    parser.add_argument("--output", default=None, help="Features output (s3:// URI or local path).")
    parser.add_argument("--as-of", default=None, help="Override as-of timestamp (ISO-8601).")
    parser.add_argument("--label-days", type=int, default=DEFAULT_LABEL_WINDOW_DAYS,
                        help="Churn label window in days.")
    parser.add_argument("--windows", default=",".join(map(str, DEFAULT_HISTORY_WINDOWS_DAYS)),
                        help="Comma-separated lookbacks, e.g. 30,90,180.")
    parser.add_argument("--engagement-days", type=int, default=DEFAULT_ENGAGEMENT_WINDOW_DAYS,
                        help="Engagement lookback in days.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Skip data augmentation (feature-engineer the raw sample directly).")
    parser.add_argument("--n-customers", type=int, default=None,
                        help=f"Number of synthetic customers (default {DEFAULT_N_CUSTOMERS}).")
    parser.add_argument("--aug-seed", type=int, default=None,
                        help=f"RNG seed for augmentation (default {DEFAULT_SEED}).")
    parser.add_argument("--segments", default=None,
                        help="Customer-segments output (s3:// URI or local path).")
    parser.add_argument("--model-output", default=None,
                        help="Model output dir/prefix (s3:// URI or local path).")
    parser.add_argument("--no-train", action="store_true",
                        help="Skip model training (feature-engineering only).")
    args = parser.parse_args(argv)

    bucket = os.getenv("ML_BUCKET", DEFAULT_BUCKET)
    events_source = _resolve_source(args.events, "ML_EVENTS_SOURCE", bucket, EVENTS_KEY)
    schema_source = _resolve_source(args.schema, "ML_SCHEMA_SOURCE", bucket, SCHEMA_KEY)
    features_output = _resolve_source(args.output, "ML_OUTPUT_SOURCE", bucket, OUTPUT_KEY)

    if not os.getenv("LOCALSTACK_ENDPOINT_URL"):
        print("[local_processing] WARNING: LOCALSTACK_ENDPOINT_URL is not set; this "
              "will connect to real AWS, not LocalStack.", file=sys.stderr)

    segments_source = None  # only set when augmentation actually writes a fresh segments table
    if _augment_enabled(args.no_augment):
        aug_events_output = _resolve_source(None, "ML_AUGMENTED_SOURCE", bucket, AUG_EVENTS_KEY)
        segments_output = _resolve_source(args.segments, "ML_SEGMENTS_SOURCE", bucket, SEGMENTS_KEY)
        segments_source = segments_output
        n_customers = args.n_customers if args.n_customers is not None else int(
            os.getenv("ML_N_CUSTOMERS", DEFAULT_N_CUSTOMERS))
        seed = args.aug_seed if args.aug_seed is not None else int(os.getenv("ML_AUG_SEED", DEFAULT_SEED))
        print(f"[local_processing] augment -> {n_customers} synthetic customers (seed {seed})", flush=True)
        run_augmentation(
            events_source=events_source,
            output_events=aug_events_output,
            segments_path=segments_output,
            n_customers=n_customers,
            seed=seed,
            horizon_ts=args.as_of,
            schema_source=schema_source,
        )
        feature_source = aug_events_output
    else:
        feature_source = events_source
        print("[local_processing] skipping augmentation (feature-engineering raw sample)", flush=True)

    print(f"[local_processing] features -> {features_output}", flush=True)
    rc = run_pipeline(
        events_source=feature_source,
        schema_path=schema_source,
        output_path=features_output,
        as_of=args.as_of,
        label_window_days=args.label_days,
        history_windows=_parse_windows(args.windows),
        engagement_window_days=args.engagement_days,
    )

    if not _train_enabled(args.no_train):
        print("[local_processing] skipping model training (ML_TRAIN=0 / --no-train)", flush=True)
        return rc

    model_output = _resolve_source(args.model_output, "ML_MODEL_OUTPUT", bucket, default_model_key())
    print(f"[local_processing] training  -> {model_output}", flush=True)
    return run_training_pipeline(
        training_source=features_output,
        output_dir=model_output,
        segments_source=segments_source,
        **_train_kwargs(),
    )


if __name__ == "__main__":
    sys.exit(main())
