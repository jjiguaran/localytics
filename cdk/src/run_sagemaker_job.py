"""
Launch the churn-prediction pipeline as a real SageMaker Processing job.

Reads the infrastructure coordinates from the CDK stack outputs (bucket name,
execution-role ARN, ECR image URI) and submits a ProcessingJob that runs
``sagemaker_processing.py`` inside the image built by
``scripts/build_and_push.sh``.

The pipeline code is packaged fresh on every launch: the entry script and all
sibling modules are uploaded under ``s3://<bucket>/system/code/<job-name>/``
and mounted into the container (entry script via the SDK's ``code`` input,
modules via a second input + ``PYTHONPATH``), so Python-side changes do NOT
require rebuilding or re-pushing the image -- only dependency changes
(``docker/requirements.txt``) do.

Prerequisites
    * ``cdk deploy`` has been run (stack outputs exist);
    * the processing image was pushed to ECR (scripts/build_and_push.sh);
    * raw events + schema are in the bucket (see ``upload_data.py``).

After a successful (waited) run, the launcher copies the freshly produced
``model_artifacts/`` back from S3 into ``./model_artifacts/`` (or the
``--artifacts-dir`` you pass), equivalent to::

    aws s3 sync s3://<bucket>/models/churn/<UTC stamp>/model_artifacts/ ./model_artifacts/

The timestamped prefix is chosen inside the container, so the launcher
discovers the newest ``models/churn/<stamp>/`` run in the bucket after the
job completes. Disable the copy with ``--no-sync-artifacts``.

Usage::

    python src/run_sagemaker_job.py                          # all defaults
    python src/run_sagemaker_job.py --n-customers 5000       # more synthetic data
    python src/run_sagemaker_job.py --no-train               # data layer only
    python src/run_sagemaker_job.py --instance-type ml.m5.large
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

DEFAULT_STACK_NAME = "MlPipelineStack"
DEFAULT_INSTANCE_TYPE = "ml.m5.xlarge"
DEFAULT_IMAGE_TAG = "latest"
DEFAULT_MAX_RUNTIME_SECONDS = 3 * 3600

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = BASE_DIR  # this file lives next to the pipeline modules in cdk/src/

# Container mount points. The SDK mounts the ``code`` input at
# /opt/ml/processing/input/code and invokes ``python3`` on it (verified against
# the installed SDK's _set_entrypoint); the sibling modules ride along in a
# second input and are put on sys.path via PYTHONPATH.
CONTAINER_CODE_DIR = "/opt/ml/processing/input/code"
CONTAINER_MODULES_DIR = "/opt/ml/processing/input/modules"
ENTRY_SCRIPT = "sagemaker_processing.py"

# Versioned model output layout produced inside the container (see
# default_model_key() in sagemaker_processing.py).
MODELS_PREFIX = "models/churn"
ARTIFACTS_SUBDIR = "model_artifacts"
DEFAULT_ARTIFACTS_DIR = "model_artifacts"

REQUIRED_OUTPUTS = ("BucketName", "SageMakerRoleArn", "EcrRepositoryUri")


def resolve_region(explicit: str | None) -> str | None:
    """Region precedence: --region > $AWS_REGION/$AWS_DEFAULT_REGION > AWS config."""
    if explicit:
        return explicit
    env = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    if env:
        return env
    # Reads ~/.aws/config ([default] / active profile); None when unconfigured.
    return boto3.session.Session().region_name or None


def get_stack_outputs(stack_name: str, region: str) -> dict[str, str]:
    """Fetch BucketName / SageMakerRoleArn / EcrRepositoryUri from CloudFormation."""
    try:
        cfn = boto3.client("cloudformation", region_name=region)
        response = cfn.describe_stacks(StackName=stack_name)
    except NoCredentialsError:
        raise SystemExit(
            "No AWS credentials found. Run 'aws configure', 'aws sso login' or "
            "export credentials before launching the job."
        )
    except ClientError as exc:
        if "does not exist" in str(exc):
            raise SystemExit(
                f"stack {stack_name!r} not found in {region!r}; run 'cdk deploy' first"
            ) from exc
        raise
    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in response["Stacks"][0].get("Outputs", [])
    }
    missing = [key for key in REQUIRED_OUTPUTS if not outputs.get(key)]
    if missing:
        raise SystemExit(
            f"stack {stack_name!r} has no/malformed outputs for {missing}; "
            "run 'cdk deploy' first"
        )
    return outputs


def _pipeline_code_files() -> list[str]:
    """Sibling modules packaged alongside the entry script in every job."""
    excluded = {"__init__.py", os.path.basename(__file__), ENTRY_SCRIPT}
    return sorted(
        name for name in os.listdir(SRC_DIR)
        if name.endswith(".py") and name not in excluded
    )


def _upload_pipeline_code(bucket: str, job_name: str, region: str) -> tuple[str, str, int]:
    """Upload the entry script and sibling modules to the job's code prefix.

    Layout (two prefixes so they can mount to separate container dirs)::

        s3://<bucket>/system/code/<job>/sagemaker_processing.py
        s3://<bucket>/system/code/<job>/modules/<module>.py

    Returns ``(entry_script_s3_uri, modules_s3_prefix, module_count)``.
    """
    client = boto3.client("s3", region_name=region)
    base = f"system/code/{job_name}"

    entry_key = f"{base}/{ENTRY_SCRIPT}"
    client.upload_file(os.path.join(SRC_DIR, ENTRY_SCRIPT), bucket, entry_key)

    modules_prefix = f"{base}/modules"
    count = 0
    for name in _pipeline_code_files():
        client.upload_file(os.path.join(SRC_DIR, name), bucket, f"{modules_prefix}/{name}")
        count += 1
    return f"s3://{bucket}/{entry_key}", f"s3://{bucket}/{modules_prefix}/", count


def _latest_model_prefix(bucket: str, region: str | None) -> str | None:
    """Newest ``models/churn/<UTC stamp>/`` run prefix in the bucket.

    The stamp is generated *inside* the container (``default_model_key`` in
    ``sagemaker_processing.py``), so the launcher discovers it after the fact.
    UTC stamps sort lexically, so ``max()`` is the most recent run.
    """
    client = boto3.client("s3", region_name=region)
    paginator = client.get_paginator("list_objects_v2")
    stamps: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{MODELS_PREFIX}/", Delimiter="/"):
        stamps.extend(
            common["Prefix"][len(MODELS_PREFIX) + 1:].rstrip("/")
            for common in page.get("CommonPrefixes", [])
        )
    stamps = [s for s in stamps if s]
    if not stamps:
        return None
    return f"{MODELS_PREFIX}/{max(stamps)}"


def _download_prefix(bucket: str, region: str | None, s3_prefix: str,
                     dest_dir: str) -> list[str]:
    """Mirror every object under ``s3://<bucket>/<s3_prefix>`` into ``dest_dir``.

    Same end state as ``aws s3 sync s3://<bucket>/<s3_prefix>/ <dest_dir>/``
    (relative keys preserved), implemented with boto3 so it works wherever the
    launcher runs -- no awscli required. Returns the local paths written.
    """
    client = boto3.client("s3", region_name=region)
    paginator = client.get_paginator("list_objects_v2")
    os.makedirs(dest_dir, exist_ok=True)
    downloaded: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=s3_prefix):
        for obj in page.get("Contents", []):
            rel_key = obj["Key"][len(s3_prefix):]
            if not rel_key or obj["Key"].endswith("/"):
                continue  # zero-byte folder marker
            local_path = os.path.join(dest_dir, rel_key)
            parent = os.path.dirname(local_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            client.download_file(bucket, obj["Key"], local_path)
            downloaded.append(local_path)
    return downloaded


def _sync_latest_model_artifacts(bucket: str, region: str | None, dest_dir: str) -> None:
    """Copy the newest run's ``model_artifacts/`` from S3 to a local directory.

    Best-effort: prints a warning instead of failing when nothing can be found
    or downloaded -- the pipeline itself has already succeeded at this point.
    """
    try:
        model_prefix = _latest_model_prefix(bucket, region)
        if model_prefix is None:
            print(f"[run_sagemaker_job] WARNING: no runs found under "
                  f"s3://{bucket}/{MODELS_PREFIX}/; skipping artifact copy.",
                  file=sys.stderr)
            return
        artifacts_prefix = f"{model_prefix}/{ARTIFACTS_SUBDIR}/"
        source_uri = f"s3://{bucket}/{artifacts_prefix}"
        print(f"[run_sagemaker_job] syncing   : {source_uri} -> {os.path.abspath(dest_dir)}/")
        downloaded = _download_prefix(bucket, region, artifacts_prefix, dest_dir)
    except (ClientError, NoCredentialsError) as exc:
        print(f"[run_sagemaker_job] WARNING: could not copy artifacts locally ({exc}). "
              "Sync manually with 'aws s3 sync'.", file=sys.stderr)
        return
    if not downloaded:
        print(f"[run_sagemaker_job] WARNING: {source_uri} is empty; nothing to copy.",
              file=sys.stderr)
        return
    print(f"[run_sagemaker_job] copied {len(downloaded)} artifact file(s):")
    for path in downloaded:
        print(f"[run_sagemaker_job]             {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME,
                        help=f"CDK stack with the outputs (default {DEFAULT_STACK_NAME}).")
    parser.add_argument("--region", default=None,
                        help="AWS region (defaults to your ambient AWS config).")
    parser.add_argument("--bucket", default=None,
                        help="Override bucket name (default: stack output BucketName).")
    parser.add_argument("--role-arn", default=None,
                        help="Override execution role (default: stack output SageMakerRoleArn).")
    parser.add_argument("--image-uri", default=None,
                        help="Full ECR image URI incl. tag (default: <EcrRepositoryUri>:<tag>).")
    parser.add_argument("--image-tag", default=DEFAULT_IMAGE_TAG,
                        help=f"Tag appended to the stack's ECR URI (default {DEFAULT_IMAGE_TAG}).")
    parser.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE,
                        help=f"Processing instance type (default {DEFAULT_INSTANCE_TYPE}).")
    parser.add_argument("--max-runtime", type=int, default=DEFAULT_MAX_RUNTIME_SECONDS,
                        help="Max job runtime in seconds.")
    parser.add_argument("--no-wait", action="store_true",
                        help="Submit the job and return without streaming logs.")
    parser.add_argument("--n-customers", type=int, default=None,
                        help="Synthetic customers to augment (ML_N_CUSTOMERS).")
    parser.add_argument("--no-train", action="store_true",
                        help="Skip model training (ML_TRAIN=0).")
    parser.add_argument("--no-augment", action="store_true",
                        help="Skip data augmentation (ML_AUGMENT=0).")
    parser.add_argument("--artifacts-dir", default=DEFAULT_ARTIFACTS_DIR,
                        help=f"Local directory for the post-run copy of model_artifacts/ "
                             f"(default ./{DEFAULT_ARTIFACTS_DIR}).")
    parser.add_argument("--no-sync-artifacts", action="store_true",
                        help="Skip copying model_artifacts/ back from S3 after the run.")
    args = parser.parse_args(argv)

    if os.getenv("LOCALSTACK_ENDPOINT_URL"):
        print("[run_sagemaker_job] WARNING: LOCALSTACK_ENDPOINT_URL is set in your "
              "shell; this launcher talks to REAL AWS and ignores it.",
              file=sys.stderr)

    region = resolve_region(args.region)
    if region is None:
        raise SystemExit(
            "No AWS region configured. Do one of:\n"
            "  * re-run with --region <region> (e.g. --region us-east-1)\n"
            "  * export AWS_DEFAULT_REGION=<region>\n"
            "  * add 'region = <region>' under [default] in ~/.aws/config"
        )

    outputs = get_stack_outputs(args.stack_name, region)
    bucket = args.bucket or outputs["BucketName"]
    role_arn = args.role_arn or outputs["SageMakerRoleArn"]
    image_uri = args.image_uri or f"{outputs['EcrRepositoryUri']}:{args.image_tag}"

    env = {"ML_BUCKET": bucket, "PYTHONPATH": CONTAINER_MODULES_DIR}
    if args.no_train:
        env["ML_TRAIN"] = "0"
    if args.no_augment:
        env["ML_AUGMENT"] = "0"
    if args.n_customers is not None:
        env["ML_N_CUSTOMERS"] = str(args.n_customers)

    print(f"[run_sagemaker_job] image   : {image_uri}")
    print(f"[run_sagemaker_job] role    : {role_arn}")
    print(f"[run_sagemaker_job] bucket  : {bucket}")
    print(f"[run_sagemaker_job] region  : {region}")
    print(f"[run_sagemaker_job] instance: {args.instance_type}")
    print(f"[run_sagemaker_job] env     : {env}")

    import sagemaker
    from sagemaker.processing import (  # lazily so --help works without the SDK
        ProcessingInput,
        ScriptProcessor,
    )

    session = boto3.session.Session(region_name=region)
    processor = ScriptProcessor(
        image_uri=image_uri,
        role=role_arn,
        instance_count=1,
        instance_type=args.instance_type,
        command=["python3"],
        max_runtime_in_seconds=args.max_runtime,
        env=env,
        sagemaker_session=sagemaker.Session(boto_session=session),
    )

    job_name = f"churn-pipeline-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    entry_s3_uri, modules_s3_prefix, module_count = _upload_pipeline_code(
        bucket, job_name, region
    )
    print(f"[run_sagemaker_job] code     : {entry_s3_uri} (+{module_count} modules)")

    # Sibling modules mount at their own destination; PYTHONPATH (see env above)
    # puts them on sys.path next to the entry script.
    inputs = [ProcessingInput(
        input_name="modules",
        source=modules_s3_prefix,
        destination=CONTAINER_MODULES_DIR,
    )]

    # `code` accepts an S3 URI: used as-is (no re-upload), mounted under
    # /opt/ml/processing/input/code, and the container entrypoint becomes
    # ["python3", <that path>] (verified against the installed SDK source).
    processor.run(
        code=entry_s3_uri,
        inputs=inputs,
        wait=not args.no_wait,
        logs=True,
        job_name=job_name,
    )

    print(f"[run_sagemaker_job] submitted/ran job: {job_name}")

    if args.no_sync_artifacts:
        print("[run_sagemaker_job] --no-sync-artifacts: skipping local artifact copy.")
    elif args.no_wait:
        print("[run_sagemaker_job] --no-wait: job still running; skipping artifact copy "
              "(sync manually once it completes, e.g. 'aws s3 sync').")
    elif args.no_train:
        print("[run_sagemaker_job] --no-train: no model artifacts to copy.")
    else:
        _sync_latest_model_artifacts(bucket, region, args.artifacts_dir)

    print(f"[run_sagemaker_job] features   -> s3://{bucket}/data/features.csv")
    print(f"[run_sagemaker_job] models     -> "
          f"s3://{bucket}/{MODELS_PREFIX}/<UTC timestamp>/model.pkl (+ model_artifacts/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())