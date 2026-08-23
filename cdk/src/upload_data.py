"""
Upload the raw dataset inputs to S3 (LocalStack or real AWS).

Pushes both files the Processing job expects by default:

    data/events.json          -> s3://<bucket>/data/events.json
    data/dataset_schema.json  -> s3://<bucket>/data/dataset_schema.json

Targets LocalStack when ``LOCALSTACK_ENDPOINT_URL`` is set; otherwise real AWS
using ambient credentials (profile / env / SSO). Bucket precedence:
--bucket > ML_BUCKET env > interview-ml-pipeline-bucket (LocalStack default).
After a real ``cdk deploy``, pass the stack's ``BucketName`` output.

Usage::

    python src/upload_data.py                     # LocalStack dev bucket
    python src/upload_data.py --bucket <name>     # real AWS bucket from cdk deploy
"""

from __future__ import annotations

import argparse
import os
import sys

import boto3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))
DEFAULT_BUCKET = "interview-ml-pipeline-bucket"

# (local file name under --data-dir, destination S3 key)
FILES: tuple[tuple[str, str], ...] = (
    ("events.json", "data/events.json"),
    ("dataset_schema.json", "data/dataset_schema.json"),
)


def _s3_client():
    """S3 client targeting LocalStack when LOCALSTACK_ENDPOINT_URL is set."""
    endpoint_url = os.getenv("LOCALSTACK_ENDPOINT_URL")
    if endpoint_url:
        return boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "test"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "test"),
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        )
    return boto3.client("s3")


def upload_file(local_path: str, bucket_name: str, s3_key: str) -> None:
    _s3_client().upload_file(local_path, bucket_name, s3_key)
    print(f"Uploaded {local_path} -> s3://{bucket_name}/{s3_key}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket",
                        default=os.getenv("ML_BUCKET", DEFAULT_BUCKET),
                        help=f"Target bucket (default {DEFAULT_BUCKET}, or $ML_BUCKET).")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help=f"Directory holding the input files (default {DEFAULT_DATA_DIR}).")
    args = parser.parse_args(argv)

    rc = 0
    for filename, key in FILES:
        local_path = os.path.join(args.data_dir, filename)
        if not os.path.exists(local_path):
            print(f"ERROR: not found: {local_path}", file=sys.stderr)
            rc = 1
            continue
        upload_file(local_path, args.bucket, key)
    return rc


if __name__ == "__main__":
    sys.exit(main())