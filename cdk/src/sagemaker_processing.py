"""
SageMaker Processing job entry point for the churn-prediction pipeline.

This is the **deployable** version. It is packaged into a SageMaker Processing
image and runs the same steps as the local dev path, but against **real AWS
S3** (no ``LOCALSTACK_ENDPOINT_URL`` is set in the container, so the shared
modules use the container's IAM role to reach real S3). The only difference from
``local_processing.py`` is the S3 *connection*; the steps are identical.

Pipeline (all in one Processing job, ran in order)::

    raw lake (S3 raw events)
      -> [data_augmentation] -> augmented raw events + customer segments (S3)
      -> [feature_engineering] -> RFM training table (S3)
      -> [model_training] -> model.pkl + model_artifacts/ (S3)

The small sample is too small to train/evaluate credibly on, so by default each
job synthesizes ``ML_N_CUSTOMERS`` synthetic raw customers (see
``data_augmentation.py``) into the augmented raw stream before feature
engineering. Augmentation can be disabled with ``--no-augment`` /
``ML_AUGMENT=0``. Training is the last step and can be disabled with
``--no-train`` / ``ML_TRAIN=0`` (e.g. smoke-testing only the data layer).

Configuration is read from environment variables (standard for injecting
settings into a Processing job). All ``*_SOURCE`` vars may be ``s3://`` URIs or
local paths.

    ML_BUCKET              default bucket (default interview-ml-pipeline-bucket)
    ML_EVENTS_SOURCE       raw events      (default s3://<bucket>/data/events.json)
    ML_SCHEMA_SOURCE       dataset schema  (default s3://<bucket>/data/dataset_schema.json)
    ML_OUTPUT_SOURCE       features output (default s3://<bucket>/data/features.csv)
    ML_AUGMENTED_SOURCE    augmented raw events (default s3://<bucket>/data/augmented_events.json)
    ML_SEGMENTS_SOURCE     customer segments    (default s3://<bucket>/data/customer_segments.csv)
    ML_AUGMENT             '0'/'false' to skip augmentation (default on)
    ML_N_CUSTOMERS         synthetic customers to generate (default 1000)
    ML_AUG_SEED            RNG seed (default 42)
    ML_AS_OF               override as-of timestamp, optional
    ML_LABEL_DAYS          churn label window in days (default 60)
    ML_WINDOWS             comma-separated lookbacks, e.g. "30,90,180"
    ML_ENGAGEMENT_DAYS     engagement lookback in days (default 90)
    ML_TRAIN               '0'/'false' to skip model training (default on)
    ML_MODEL_OUTPUT        model output dir/prefix (default s3://<bucket>/models/churn/<timestamp>)
    ML_TEST_FRACTION       held-out test fraction for training (default 0.2)
    ML_TUNE_TRIALS         random-search trials for XGBoost (default 20)
    ML_CV_FOLDS            stratified CV folds for the search (default 5)
    ML_TARGETING_FRACTION  top fraction a campaign targets (default 0.2)
    ML_SEED                RNG seed for train/test + search (default 42)

Usage (also works outside SageMaker for a smoke run):::

    python src/sagemaker_processing.py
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


def s3_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def _resolve_source(cli_value, env_var, bucket, default_key):
    """Precedence: CLI arg > env var > bucket/key default URI."""
    if cli_value:
        return cli_value
    val = os.getenv(env_var) if env_var else None
    if val:
        return val
    return s3_uri(bucket, default_key)


def _parse_windows(raw):
    default = ",".join(map(str, DEFAULT_HISTORY_WINDOWS_DAYS))
    values = (raw or default).split(",")
    return tuple(sorted(int(v) for v in values if v.strip()))


def _train_enabled(no_train):
    """Training is on by default; disable via ``--no-train`` or ML_TRAIN=0."""
    env = os.getenv("ML_TRAIN")
    if env is not None:
        return env.lower() not in ("0", "no", "false", "")
    return not no_train


def _train_kwargs(args):
    """Read model-training knob from env vars (CLI overrides via args if present)."""
    return {
        "test_fraction": float(os.getenv("ML_TEST_FRACTION", DEFAULT_TEST_FRACTION)),
        "tune_trials": int(os.getenv("ML_TUNE_TRIALS", DEFAULT_TUNE_TRIALS)),
        "cv_folds": int(os.getenv("ML_CV_FOLDS", DEFAULT_CV_FOLDS)),
        "targeting_fraction": float(os.getenv("ML_TARGETING_FRACTION", DEFAULT_TARGETING_FRACTION)),
        "random_seed": int(os.getenv("ML_SEED", DEFAULT_TRAIN_SEED)),
    }


def _augment_enabled(no_augment):
    """Augmentation is on by default; disable via ``--no-augment`` or ML_AUGMENT=0."""
    env = os.getenv("ML_AUGMENT")
    if env is not None:
        return env.lower() not in ("0", "no", "false", "")
    return not no_augment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", default=None, help="Raw events source (s3:// URI or local path).")
    parser.add_argument("--schema", default=None, help="Dataset schema source (s3:// URI or local path).")
    parser.add_argument("--output", default=None, help="Features output (s3:// URI or local path).")
    parser.add_argument("--as-of", default=None, help="Override as-of timestamp (ISO-8601).")
    parser.add_argument("--label-days", type=int, default=None, help="Churn label window in days.")
    parser.add_argument("--windows", default=None, help="Comma-separated lookbacks, e.g. 30,90,180.")
    parser.add_argument("--engagement-days", type=int, default=None, help="Engagement lookback in days.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Skip data augmentation (feature-engineer the raw sample directly).")
    parser.add_argument("--n-customers", type=int, default=None,
                        help=f"Number of synthetic customers (default {DEFAULT_N_CUSTOMERS}).")
    parser.add_argument("--aug-seed", type=int, default=None,
                        help=f"RNG seed for augmentation (default {DEFAULT_SEED}).")
    parser.add_argument("--segments", default=None, help="Customer-segments output (s3:// URI or local path).")
    parser.add_argument("--model-output", default=None,
                        help="Model output dir/prefix (s3:// URI or local path).")
    parser.add_argument("--no-train", action="store_true",
                        help="Skip model training (feature-engineering only).")
    args = parser.parse_args(argv)

    bucket = os.getenv("ML_BUCKET", DEFAULT_BUCKET)
    events_source = _resolve_source(args.events, "ML_EVENTS_SOURCE", bucket, EVENTS_KEY)
    schema_source = _resolve_source(args.schema, "ML_SCHEMA_SOURCE", bucket, SCHEMA_KEY)
    features_output = _resolve_source(args.output, "ML_OUTPUT_SOURCE", bucket, OUTPUT_KEY)

    if os.getenv("SM_PROCESSING_JOB_NAME"):
        print(f"[sagemaker_processing] running under SageMaker job {os.getenv('SM_PROCESSING_JOB_NAME')}", flush=True)

    segments_source = None  # only set when augmentation actually writes a fresh segments table
    if _augment_enabled(args.no_augment):
        aug_events_output = _resolve_source(None, "ML_AUGMENTED_SOURCE", bucket, AUG_EVENTS_KEY)
        segments_output = _resolve_source(args.segments, "ML_SEGMENTS_SOURCE", bucket, SEGMENTS_KEY)
        segments_source = segments_output
        n_customers = args.n_customers if args.n_customers is not None else int(
            os.getenv("ML_N_CUSTOMERS", DEFAULT_N_CUSTOMERS))
        seed = args.aug_seed if args.aug_seed is not None else int(os.getenv("ML_AUG_SEED", DEFAULT_SEED))
        print(f"[sagemaker_processing] events     -> {events_source}", flush=True)
        print(f"[sagemaker_processing] augment    -> {n_customers} synthetic customers (seed {seed})", flush=True)
        run_augmentation(
            events_source=events_source,
            output_events=aug_events_output,
            segments_path=segments_output,
            n_customers=n_customers,
            seed=seed,
            horizon_ts=args.as_of or os.getenv("ML_AS_OF"),
            schema_source=schema_source,
        )
        feature_source = aug_events_output
    else:
        feature_source = events_source
        print("[sagemaker_processing] skipping augmentation", flush=True)

    print(f"[sagemaker_processing] schema     -> {schema_source}", flush=True)
    print(f"[sagemaker_processing] features   -> {features_output}", flush=True)
    rc = run_pipeline(
        events_source=feature_source,
        schema_path=schema_source,
        output_path=features_output,
        as_of=args.as_of or os.getenv("ML_AS_OF"),
        label_window_days=args.label_days if args.label_days is not None else int(
            os.getenv("ML_LABEL_DAYS", DEFAULT_LABEL_WINDOW_DAYS)),
        history_windows=_parse_windows(args.windows or os.getenv("ML_WINDOWS")),
        engagement_window_days=args.engagement_days if args.engagement_days is not None else int(
            os.getenv("ML_ENGAGEMENT_DAYS", DEFAULT_ENGAGEMENT_WINDOW_DAYS)),
    )

    if not _train_enabled(args.no_train):
        print("[sagemaker_processing] skipping model training (ML_TRAIN=0 / --no-train)", flush=True)
        return rc

    model_output = _resolve_source(args.model_output, "ML_MODEL_OUTPUT", bucket, default_model_key())
    print(f"[sagemaker_processing] training   -> {model_output}", flush=True)
    return run_training_pipeline(
        training_source=features_output,
        output_dir=model_output,
        segments_source=segments_source,
        **_train_kwargs(args),
    )


if __name__ == "__main__":
    sys.exit(main())
