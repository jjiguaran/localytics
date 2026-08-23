#!/usr/bin/env bash
# Build the SageMaker Processing image and push it to the ECR repository
# created by the CDK stack (default name: churn-prediction-processing).
#
# Usage:
#   ./scripts/build_and_push.sh [REPO_NAME] [TAG]
#
# Requires: docker running, AWS credentials configured (aws CLI v2).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_DIR="$(dirname "$SCRIPT_DIR")/docker"

REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REPO_NAME="${1:-churn-prediction-processing}"
TAG="${2:-latest}"
ECR_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPO_NAME}"

echo "== Building ${ECR_URI}:${TAG} from ${DOCKER_DIR} =="
docker build -t "${ECR_URI}:${TAG}" "${DOCKER_DIR}"

echo "== Logging into ECR (${REGION}) =="
aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com" >/dev/null

echo "== Pushing ${ECR_URI}:${TAG} =="
docker push "${ECR_URI}:${TAG}"

echo "== Done. Launch the pipeline with: python src/run_sagemaker_job.py =="