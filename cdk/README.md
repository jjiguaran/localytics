# Churn-Prediction ML — AWS deployment (CDK + SageMaker)

Infrastructure-as-code and pipeline tooling for running the churn-prediction
pipeline on **real AWS SageMaker Processing**.

## Architecture

```
 cdk deploy                    scripts/build_and_push.sh       python src/upload_data.py
      │                                   │                               │
      ▼                                   ▼                               ▼
 ┌────────────────────────────── AWS ──────────────────────────────────────────┐
 │  CloudFormation stack "MlPipelineStack"                                     │
 │   ├─ S3 bucket          (data/events.json, data/features.csv,               │
 │   │                      models/churn/<ts>/model.pkl + artifacts/)           │
 │   ├─ ECR repository     (churn-prediction-processing: processing image)     │
 │   └─ IAM execution role (scoped: bucket R/W, /aws/sagemaker/* logs,         │
 │                          cloudwatch metrics, ECR pull)                      │
 └─────────────────────────────────────────────────────────────────────────────┘
      ▲
      │  python src/run_sagemaker_job.py  → submits a SageMaker ProcessingJob
      │    (packages cdk/src/ fresh on every launch; runs sagemaker_processing.py)
```

The pipeline code is **not baked into the image**: the launcher tars `src/`
and uploads it with every job, so Python changes need no image rebuild. Only
dependency changes (`docker/requirements.txt`) require re-running
`build_and_push.sh`.

## Prerequisites

* Node.js ≥ 22, AWS CDK CLI (`npm i -g aws-cdk`), AWS CLI v2, Docker
* Python 3.9+ (3.11/3.12 recommended)
* AWS credentials **and a default region** configured — `aws configure`
  (sets both), or export `AWS_DEFAULT_REGION=<region>` alongside your
  credentials. Every command below (`cdk deploy`, the uploader and the job
  launcher) resolves account/region from this configuration; you can also
  pass an explicit `--region` to the Python tools.

## One-time setup

```bash
cd cdk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cdk bootstrap aws://<ACCOUNT_ID>/<REGION>     # first CDK use in the account only
```

## Deploy → build → seed → run

```bash
# 1. Provision bucket + ECR repo + execution role; note the printed outputs
cdk deploy
#    Outputs: BucketName, SageMakerRoleArn, EcrRepositoryUri

# 2. Build and push the Processing image (reads account/region via aws CLI)
./scripts/build_and_push.sh

# 3. Seed the raw data (events.json + dataset_schema.json)
python src/upload_data.py --bucket <BucketName output>

# 4. Run the full pipeline: augmentation → feature engineering → training
python src/run_sagemaker_job.py
#    useful knobs: --n-customers 5000 | --no-train | --no-augment
#                  --instance-type ml.m5.large | --image-tag <tag>
```

Artifacts land in the bucket:

| Path | Content |
| --- | --- |
| `s3://<bucket>/data/features.csv` | RFM training table with churn label |
| `s3://<bucket>/models/churn/<ts>/model.pkl` | Pickled XGBoost classifier |
| `s3://<bucket>/models/churn/<ts>/model_artifacts/` | Performance, importances, bias report, training report, predictions |

Job logs: CloudWatch → Log group `/aws/sagemaker/ProcessingJobs`.

## Cleanup

```bash
cdk destroy     # bucket is emptied automatically (auto_delete_objects)
```

## Local development (LocalStack)

The same pipeline runs locally against LocalStack S3 — SageMaker itself is not
emulated:

```bash
export LOCALSTACK_ENDPOINT_URL=http://localhost:4566
python src/upload_data.py                 # seeds the default dev bucket
python src/local_processing.py            # same steps as the Processing job
```

## Tests

```bash
pytest tests/          # CDK template assertions (bucket, ECR, role, outputs)
```

## Useful CDK commands

* `cdk ls` — list stacks
* `cdk synth` — emit the CloudFormation template
* `cdk diff` — compare deployed stack with current state
* `cdk deploy` — deploy to the account/region resolved from your credentials
* `cdk destroy` — tear everything down