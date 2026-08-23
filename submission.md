# Submission — Churn Prediction Model (Explainability & Bias Check)

This document explains what this repository does, how it is structured, and how
each script fits into the whole. It covers the function of every script, the
way they are invoked, and the end-to-end data flow.

---

## 1. What this project does

This repository is a complete, production-style **customer-churn prediction
pipeline** built for the Localytics ML Engineer take-home assignment. Starting
from **raw behavioral events only** (sessions, purchases, push notifications,
in-app events, campaign clicks, support tickets), it:

1. **Scales the tiny shipped sample** (800 events / 80 customers) by generating
   reproducible *synthetic* customers and events that preserve the sample's
   statistical structure, plus synthetic segment attributes so fairness checks
   have something to slice on.
2. **Engineers RFM features** (Recency, Frequency, Monetary) plus engagement
   features into a one-row-per-customer training table, with an explicit,
   leakage-safe churn label definition.
3. **Trains and evaluates two models** — a logistic-regression baseline and a
   tuned XGBoost classifier — selected by cross-validated ROC-AUC because churn
   scoring here feeds *campaign audience selection* (a ranking problem).
4. **Explains the model** (feature importances) and **checks for bias**
   across synthetic subgroups (plan tier, acquisition channel, region),
   producing structured reports.
5. **Deploys the pipeline to AWS** as a SageMaker Processing job whose
   infrastructure (S3 data-lake bucket, ECR image repository, least-privilege
   IAM execution role) is provisioned with **AWS CDK**, while remaining fully
   runnable locally against LocalStack.

Everything is orchestrated as repeatable scripts rather than notebooks, and the
same three processing steps (augmentation → feature engineering → training) run
identically whether executed locally or inside SageMaker — only the S3
connection changes.

---

## 2. Repository structure

```
Churn-Prediction-ML/
├── README.md                     # Original assignment brief (scenario, rules)
├── LICENSE                       # Apache License 2.0
├── submission.md                 # This document
└── cdk/                          # ← All deliverable code lives here
    ├── README.md                 # Deployment & operations guide
    ├── app.py                    # CDK application entry point
    ├── cdk.json                  # CDK CLI configuration
    ├── requirements.txt          # CDK + SageMaker SDK dependencies
    ├── requirements-dev.txt      # Test dependencies (pytest)
    ├── source.bat                # Windows venv helper
    │
    ├── cdk/                      # Infrastructure-as-code package
    │   ├── __init__.py
    │   └── cdk_stack.py          # MlPipelineStack: S3 bucket + ECR repo + IAM role
    │
    ├── docker/
    │   ├── Dockerfile            # SageMaker Processing image (dependencies only)
    │   └── requirements.txt      # Runtime ML dependencies baked into the image
    ├── scripts/
    │   └── build_and_push.sh     # Builds the image and pushes it to ECR
    │
    ├── src/                      # ← The actual pipeline (pure Python)
    │   ├── upload_data.py           # Step 0: seed S3 with raw events + schema
    │   ├── data_augmentation.py     # Step 1: synthetic customers/events/segments
    │   ├── feature_engineering.py   # Step 2: RFM table + churn label
    │   ├── model_training.py        # Step 3: baseline + XGBoost + artifacts
    │   ├── sagemaker_processing.py  # AWS entry point (runs all steps, real S3)
    │   ├── local_processing.py      # Local entry point (same steps, LocalStack)
    │   └── run_sagemaker_job.py     # Submits/waits the SageMaker ProcessingJob
    │
    ├── data/                     # Input dataset (read-only assignment material)
    │   ├── events.json           # Raw sample: 800 events, 80 customers
    │   ├── dataset_schema.json   # Field/event-type definitions, as-of timestamp
    │   ├── features.csv          # Example engineered training table
    │   └── README.md             # Dataset walkthrough (part of the assignment)
    │
    ├── model_artifacts/          # Outputs of the latest training run (synced from S3)
    │   ├── training_report.md    # Human-readable report (metrics, params, bias)
    │   ├── performance.json      # Baseline vs XGBoost test metrics
    │   ├── hyperparameters.json  # Best search configuration
    │   ├── metadata.json         # Training date, versions, sizes
    │   ├── feature_importance.csv/.png
    │   ├── bias_report.json/.csv # Subgroup fairness metrics
    │   └── test_predictions.csv
    │
    ├── tests/
    │   └── unit/test_cdk_stack.py   # CDK template assertions (pytest)
    └── cdk.out/                  # Generated CloudFormation template (build output)
```

---

## 3. End-to-end pipeline

### 3.1 Deployment & execution flow (AWS)

```
 cdk deploy                 scripts/build_and_push.sh        python src/upload_data.py
      │                              │                                │
      ▼                              ▼                                ▼
 ┌─────────────────────────────── AWS ─────────────────────────────────────────┐
 │  CloudFormation stack "MlPipelineStack"                                     │
 │   ├─ S3 bucket          data/events.json, data/features.csv,                │
 │   │                     models/churn/<ts>/model.pkl (+ model_artifacts/)    │
 │   ├─ ECR repository     churn-prediction-processing  (Processing image)     │
 │   └─ IAM execution role least-privilege: bucket R/W, SageMaker logs,        │
 │                          CloudWatch metrics, ECR pull                       │
 └─────────────────────────────────────────────────────────────────────────────┘
       ▲
       │  python src/run_sagemaker_job.py  → submits a SageMaker ProcessingJob
       │    (packages cdk/src/ fresh on every launch; runs sagemaker_processing.py)
```

A key design choice: **the pipeline code is not baked into the Docker image.**
The launcher tars `src/` and uploads it with every job, so Python-side changes
need no image rebuild — only dependency changes (`docker/requirements.txt`) do.

### 3.2 Data flow inside a processing run

Every run (local or SageMaker) executes the same three steps, in order:

```
 raw lake (S3 raw events)
   → [data_augmentation]    → augmented raw events + customer segments (S3)
   → [feature_engineering]  → RFM training table with churn label (S3)
   → [model_training]       → model.pkl + model_artifacts/ (S3)
```

| Stage | Input | Output |
| --- | --- | --- |
| Augmentation | `data/events.json` | `data/augmented_events.json`, `data/customer_segments.csv` |
| Feature engineering | augmented events + schema | `data/features.csv` (and `.parquet` sibling when pyarrow is present) |
| Training | `features.csv` (+ segments) | `models/churn/<UTC-stamp>/model.pkl`, `baseline_model.pkl`, `model_artifacts/*` |

Augmentation can be skipped (`--no-augment` / `ML_AUGMENT=0`) to feature-engineer
the raw sample directly; training can be skipped (`--no-train` / `ML_TRAIN=0`)
for a data-layer-only smoke test.

---

## 4. Infrastructure layer

### 4.1 `cdk/app.py` — CDK application entry point

* **Function:** Bootstraps the AWS CDK application and instantiates the single
  stack, `MlPipelineStack`.
* **Details:** The deployment environment (account/region) is resolved from the
  ambient AWS credentials (`CDK_DEFAULT_ACCOUNT` / `CDK_DEFAULT_REGION`,
  defaulting to `us-east-1`) rather than being hardcoded, so `cdk deploy`
  targets whichever account/region you are authenticated against.
* **Used by:** The CDK CLI. You rarely run it directly; commands such as
  `cdk synth`, `cdk deploy`, `cdk diff`, `cdk destroy` execute it through
  `cdk.json` (`"app": "python3 app.py"`).

### 4.2 `cdk/cdk/cdk_stack.py` — `MlPipelineStack`

* **Function:** Declares all cloud resources the pipeline needs:
  * **S3 bucket** (`MlDataBucket`) — the data lake for raw events, engineered
    features, and versioned model outputs. CDK generates a globally-unique
    name (avoids collisions); the resolved name is passed down to the pipeline
    via the `ML_BUCKET` environment variable. It blocks all public access,
    enforces SSL and SSE-S3 encryption, and is emptied+deleted with the stack.
  * **ECR repository** (`churn-prediction-processing`) — hosts the Processing
    job's Docker image, with vulnerability scanning on push.
  * **IAM execution role** — assumed by `sagemaker.amazonaws.com`; scoped to
    exactly what the job needs: read/write on the pipeline bucket, log-group
    writes under `/aws/sagemaker/*`, `cloudwatch:PutMetricData`, and pull on
    the ECR repo (no broad managed policies).
  * **CloudFormation outputs** — `BucketName`, `SageMakerRoleArn`,
    `EcrRepositoryUri`, which the downstream scripts consume.
* **Used by:** `app.py` (synthesis/deployment) and `tests/unit/test_cdk_stack.py`
  (assertions).

### 4.3 `cdk/docker/Dockerfile` + `cdk/docker/requirements.txt` — Processing image

* **Function:** Defines the SageMaker Processing container image
  (`python:3.11-slim`) with **runtime dependencies only**: boto3, numpy,
  pandas, scikit-learn, xgboost, matplotlib (for the importance plot), pyarrow
  (optional Parquet output).
* **Design:** No pipeline code is copied in — code arrives per-job via S3 (see
  §4.5). Rebuild/push is only needed when `docker/requirements.txt` changes.

### 4.4 `cdk/scripts/build_and_push.sh` — image build & push

* **Function:** One-shot script that builds the image from `docker/` and pushes
  it to the ECR repository created by the stack.
* **How it works:** Resolves account ID via `aws sts get-caller-identity` and
  region from `$AWS_REGION`/`$AWS_DEFAULT_REGION` (default `us-east-1`),
  builds, logs into ECR, pushes.
* **Usage:**

  ```bash
  ./scripts/build_and_push.sh [REPO_NAME] [TAG]   # defaults: churn-prediction-processing latest
  ```

---

## 5. Pipeline layer (`cdk/src/`)

All modules share two conventions:

* **Environment-agnostic I/O.** Every source/destination accepts an
  `s3://bucket/key` URI *or* a local path. The S3 client targets **LocalStack**
  when `LOCALSTACK_ENDPOINT_URL` is set, and real AWS otherwise — this is the
  only difference between the local and SageMaker execution paths.
* **CLI + importable API.** Each module has an `argparse` CLI for standalone
  use and a public function (`run_augmentation`, `run_pipeline`, …) used by the
  orchestrating entry points.

### 5.1 `upload_data.py` — seed the data lake

* **Function:** Uploads the two raw inputs the pipeline expects into S3:
  `data/events.json → s3://<bucket>/data/events.json` and
  `data/dataset_schema.json → s3://<bucket>/data/dataset_schema.json`.
* **Bucket precedence:** `--bucket` flag > `$ML_BUCKET` env >
  `interview-ml-pipeline-bucket` (LocalStack dev default).
* **Usage:**

  ```bash
  python src/upload_data.py                     # LocalStack dev bucket
  python src/upload_data.py --bucket <name>     # real bucket from `cdk deploy`
  ```

### 5.2 `data_augmentation.py` — synthetic data generator

* **Function:** The shipped sample is too small to train or evaluate credibly,
  so this module synthesizes additional **raw** customers + events that
  preserve the sample's statistical structure, merges them with the original
  stream, and writes a synthetic **customer-segments** table so the bias check
  has something real to slice on.
* **Generative model (documented assumptions):**
  * events-per-customer resampled from observed counts (min 5 / median 10 / max 19);
  * event-type mix drawn i.i.d. from the observed mix;
  * inter-event gaps resampled from observed gaps, rescaled to each customer's
    sampled active span (tenure distribution: 31–647 days);
  * last-activity drawn from an exponential tuned so ~27% of synthetic
    customers are quiet >60d before as-of — reproducing the observed churn rate
    while reusing the exact label definition of `feature_engineering`;
  * session durations and purchase amounts resampled from observed values.
* **Synthetic segments:** the raw schema has no demographic fields, so
  `plan_tier`, `acquisition_channel` and `region` are invented here for *all*
  customers (originals flagged `is_synthetic=False`) and kept in a separate
  table so feature engineering stays numeric.
* **Public API / CLI:**

  ```bash
  python src/data_augmentation.py --events data/events.json \
      --output data/augmented_events.json --segments data/customer_segments.csv \
      --n-customers 1000 --seed 42          # --no-merge to replace instead of merge
  ```

### 5.3 `feature_engineering.py` — RFM features + churn label

* **Function:** Transforms the raw event stream into a one-row-per-`customer_id`
  training table (~27 numeric columns) with the binary `churned` target.
* **Label definition:** `churned = 1` when the customer produces no
  *meaningful activity* during the 60 days before as-of
  (`2024-06-01T12:00:00Z`, read from `dataset_schema.json`). "Meaningful
  activity" = session, purchase, in-app event, push open, or campaign click —
  deliberately excluding `push_sent` (we initiated it) and `support_ticket`
  (reactive).
* **Leakage discipline (the core methodological decision):** all feature
  lookbacks terminate at `cutoff = as_of − 60d`, never at as-of itself. The
  label window `[cutoff, as_of]` and the feature windows are therefore fully
  disjoint; otherwise churned customers would mechanically look low-frequency
  and offline scores would be inflated. A QC helper column
  `label_days_since_last_activity` is emitted but always dropped before
  modelling (it *is* the label in disguise).
* **Features produced per customer:**
  * *Recency:* `days_since_last_activity`, `days_since_last_session`;
  * *Frequency:* per lookback window (30/90/180d): `sessions_Xd`,
    `activity_events_Xd`; plus `distinct_active_days`, `tenure_days`,
    `total_events_all`;
  * *Monetary:* per window: `purchases_Xd`, `revenue_Xd`; plus lifetime
    `purchases_all`, `revenue_all`, `avg_purchase_amt`;
  * *Engagement (90d):* `push_sent`, `push_opened`, `push_open_rate`,
    `campaign_clicks`, `in_app_events`, `support_tickets`,
    `avg_session_dur_sec`.
* **Output:** CSV written to S3 or disk (plus a `.parquet` sibling when pyarrow
  is available), and a QC summary printed (row count, churn rate, NaN check).
* **Public API / CLI:**

  ```bash
  python src/feature_engineering.py --events data/events.json \
      --schema data/dataset_schema.json --output data/features.csv \
      [--as-of ...] [--label-days 60] [--windows 30,90,180] [--engagement-days 90]
  ```

### 5.4 `model_training.py` — baseline vs tuned XGBoost + artifacts

* **Function:** Consumes the training table and produces the pickled models
  plus a full evaluation/explainability/fairness artifact suite.
* **Models:**
  * **Baseline** — logistic regression (median impute → standard scale →
    `class_weight='balanced'`): a simple, explainable score to beat.
  * **Winner** — XGBoost gradient-boosted trees, justified because the features
    are right-skewed counts/revenue/sparse engagement with non-linear
    interactions that trees handle (including native NaNs) without extra work.
    Hyper-parameters are found by randomized search (default 20 trials over a
    grid of `n_estimators`, `max_depth`, `learning_rate`, `subsample`,
    `colsample_bytree`, `min_child_weight`, `gamma`, `scale_pos_weight`) scored
    by mean stratified-k-fold ROC-AUC on identical folds; the best config is
    refit on the whole training split and evaluated once on the held-out test
    set.
* **Metric rationale:** churn is imbalanced (~27%) and scores feed *campaign
  audience selection* — a ranking problem. Primary metric: **ROC AUC**;
  additionally PR-AUC, log-loss, and a top-fraction targeting summary
  (precision / recall / **lift** at the top 20% of scores). Accuracy is
  reported for completeness only.
* **Bias / subgroup check:** when segments are supplied, the test split is
  sliced by `plan_tier`, `acquisition_channel`, `region`, `is_synthetic`. Each
  subgroup gets within-group ROC-AUC, recall-at-top (equal opportunity) and
  selection rate (statistical parity); groups with n ≥ 30 whose AUC gap ≤ −0.05
  or recall gap ≤ −0.10 are flagged as meaningfully worse. Results go to
  `bias_report.json/.csv` and the training report (clearly labelled synthetic).

* **Artifacts written** under `models/churn/<UTC-stamp>/`:

  | File | Content |
  | --- | --- |
  | `model.pkl` | Pickled XGBoost classifier |
  | `baseline_model.pkl` | Pickled logistic-regression baseline |
  | `model_artifacts/hyperparameters.json` | Best params + full search log |
  | `model_artifacts/performance.json` | Baseline + XGBoost test metrics |
  | `model_artifacts/metadata.json` | Training date, sizes, library versions |
  | `model_artifacts/feature_importance.csv` / `.png` | Gain/weight importances + bar chart |
  | `model_artifacts/bias_report.json` / `.csv` | Subgroup fairness metrics |
  | `model_artifacts/training_report.md` | Human-readable report (embeds plot) |
  | `model_artifacts/test_predictions.csv` | Per-customer test predictions |

* **Public API / CLI:**

  ```bash
  python src/model_training.py --train data/features.csv --output-dir data_churn_run \
      [--test-fraction 0.2] [--tune-trials 20] [--cv-folds 5] \
      [--targeting-fraction 0.2] [--seed 42] [--segments data/customer_segments.csv]
  ```

### 5.5 `sagemaker_processing.py` — deployable entry point

* **Function:** The entry script executed **inside** the SageMaker Processing
  container. It chains the three steps above against **real AWS S3** using the
  container's IAM role (`LOCALSTACK_ENDPOINT_URL` absent), reading its entire
  configuration from environment variables (standard for Processing jobs) with
  sensible S3 defaults in `ML_BUCKET`.
* **Behavior:** augmentation (on/off via `ML_AUGMENT`) → feature engineering →
  training (on/off via `ML_TRAIN`), writing every output back to the bucket.
  Also runnable standalone for smoke tests.
* **Key env vars:** `ML_BUCKET`, `ML_EVENTS_SOURCE`, `ML_SCHEMA_SOURCE`,
  `ML_OUTPUT_SOURCE`, `ML_AUGMENTED_SOURCE`, `ML_SEGMENTS_SOURCE`,
  `ML_N_CUSTOMERS`, `ML_AS_OF`, `ML_LABEL_DAYS`, `ML_WINDOWS`,
  `ML_ENGAGEMENT_DAYS`, `ML_TRAIN`, `ML_MODEL_OUTPUT`, `ML_TEST_FRACTION`,
  `ML_TUNE_TRIALS`, `ML_CV_FOLDS`, `ML_TARGETING_FRACTION`, `ML_SEED`.
  (You normally never set these yourself — `run_sagemaker_job.py` injects them.)

### 5.6 `local_processing.py` — local runner (LocalStack)

* **Function:** The local analog of `sagemaker_processing.py`: runs the *exact
  same three steps*, but against **LocalStack S3**. LocalStack does not emulate
  SageMaker itself; only the S3 connection differs between the two scripts.
* **Prerequisites:** LocalStack running, `LOCALSTACK_ENDPOINT_URL` exported,
  raw events/schema already uploaded (via `upload_data.py`). It warns if the
  endpoint var is missing, since it would then hit real AWS.

  ```bash
  export LOCALSTACK_ENDPOINT_URL=http://localhost:4566
  python src/upload_data.py                 # seed dev bucket once
  python src/local_processing.py            # augment + RFM + train
  # knobs: --no-augment | --n-customers N | --seed N | --no-train | ...
  ```

### 5.7 `run_sagemaker_job.py` — SageMaker job launcher

* **Function:** The client-side orchestrator. It:
  1. resolves region (`--region` > `$AWS_REGION`/`$AWS_DEFAULT_REGION` > AWS
     config) and fetches the stack outputs (`BucketName`, `SageMakerRoleArn`,
     `EcrRepositoryUri`) from CloudFormation for stack `MlPipelineStack`;
  2. tars the current `src/` modules and uploads them to
     `s3://<bucket>/system/code/<job-name>/` so every run ships fresh code;
  3. submits a `ScriptProcessor` ProcessingJob running
     `sagemaker_processing.py` inside the ECR image (entry script mounted as
     the SDK `code` input, sibling modules on `PYTHONPATH`), passing pipeline
     settings as `ML_*` env vars;
  4. streams logs, waits (unless `--no-wait`), then syncs the newest
     `models/churn/<stamp>/model_artifacts/` back into the local
     `./model_artifacts/` directory (unless `--no-sync-artifacts`).
* **Usage:**

  ```bash
  python src/run_sagemaker_job.py                        # all defaults
  python src/run_sagemaker_job.py --n-customers 5000     # more synthetic data
  python src/run_sagemaker_job.py --no-train             # data layer only
  python src/run_sagemaker_job.py --instance-type ml.m5.large
  # also: --no-augment | --image-tag <tag> | --stack-name <name>
  #       --bucket <name> | --role-arn <arn> | --image-uri <uri>
  #       --max-runtime <sec> | --artifacts-dir <dir> | --no-wait | --no-sync-artifacts
  ```

---

## 6. Tests

### `cdk/tests/unit/test_cdk_stack.py`

* **Function:** Pytest unit tests asserting the *synthesized* CDK template is
  correct, without deploying anything:
  * S3 bucket exists with full public-access block and `Delete` removal policy;
  * ECR repository `churn-prediction-processing` exists with scan-on-push;
  * a SageMaker-trusted execution role exists **without** broad managed
    policies (least-privilege check);
  * role policies cover `s3:`, `logs:`, `cloudwatch:` and `ecr:` actions;
  * the three stack outputs (`BucketName`, `SageMakerRoleArn`,
    `EcrRepositoryUri`) are exposed.
* **Usage:**

  ```bash
  cd cdk && pip install -r requirements-dev.txt
  pytest tests/
  ```

---

## 7. How to run everything

### 7.1 Full AWS deployment

```bash
cd cdk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cdk bootstrap aws://<ACCOUNT_ID>/<REGION>    # first CDK use only

cdk deploy                       # 1. bucket + ECR + role (note the outputs)
./scripts/build_and_push.sh      # 2. build/push the Processing image
python src/upload_data.py --bucket <BucketName output>   # 3. seed raw data
python src/run_sagemaker_job.py  # 4. run augmentation → features → training

cdk destroy                      # tear down (bucket auto-emptied)
```

Artifacts land in the bucket under `data/features.csv` and
`models/churn/<timestamp>/`; job logs go to CloudWatch log group
`/aws/sagemaker/ProcessingJobs`. The launcher also copies the latest
`model_artifacts/` locally so results can be reviewed without touching S3.

### 7.2 Local development (LocalStack)

```bash
export LOCALSTACK_ENDPOINT_URL=http://localhost:4566
python src/upload_data.py        # seed the dev bucket
python src/local_processing.py   # same steps as the Processing job, local S3
```

### 7.3 Standalone scripts

Each pipeline module also runs standalone against local paths — useful for
iterating without any AWS dependency:

```bash
python src/data_augmentation.py  --events data/events.json \
                                 --output data/augmented_events.json \
                                 --segments data/customer_segments.csv
python src/feature_engineering.py --events data/augmented_events.json \
                                  --schema data/dataset_schema.json \
                                  --output data/features.csv
python src/model_training.py     --train data/features.csv \
                                 --output-dir model_artifacts \
                                 --segments data/customer_segments.csv
```

---

## 8. Results of the latest run (reference)

The committed `cdk/model_artifacts/` captures one complete run (1,080 customers,
27 features, 27.6% base churn rate, seed 42):

| Model | ROC-AUC | PR-AUC | Lift @ top-20% |
| --- | ---: | ---: | ---: |
| Logistic regression (baseline) | 0.710 | 0.470 | 1.59x |
| XGBoost (tuned) | **0.735** | **0.541** | **2.01x** |

Best search config: CV ROC-AUC 0.769 (`learning_rate=0.05`, `max_depth=3`,
`n_estimators=300`, ...). Top drivers by gain: `total_events_all`,
`activity_events_30d`, `tenure_days`. The bias report slices the test set by
the synthetic plan tier / acquisition channel / region attributes.

---

## 9. Production architecture (proposal)

Kept deliberately high-level — technology names and flows only; the depth behind
each box is better covered live than in prose. Platform fixtures are assumed as
given: event ingestion, Keycloak, the service mesh, and the OTel collector +
central dashboard.

**Key choices**

* **Serving:** batch-only. Campaign audience selection is a ranking problem, so a
  nightly job scores the whole base into the lake — there is no scoring API to
  build or operate; consumers just read the latest scores table.
* **Auth (platform standard):** Keycloak OIDC/JWT for people and agents, mesh
  mTLS between services, IAM-scoped prefixes guarding everything in the lake.
* **Reuse:** featurization (`feature_engineering.py`) and training
  (`model_training.py`) run unchanged as SageMaker Processing/Training jobs.
* **Refresh:** weekly plus on-drift; every promotion still passes the registry
  gate (ROC-AUC, lift, subgroup bias report).

---

### 9.1 From lake events to campaign decisions (batch)

```
                    ingestion (existing platform)
                              │  raw events
                              ▼
                  ┌─────────────────────────┐
                  │      S3 DATA LAKE       │   Parquet · IAM-scoped prefixes · audited
                  └─────────────────────────┘
                    │                     │
     every night ───┘                     └─── weekly + on-drift
                    ▼                           ▼
                 DQ gate                 training (SageMaker Training)
           fail → quarantine + page      (features + labels matured @T+60d)
                    │ pass                        │ candidate model
                    ▼                             ▼
              featurization                registry gate
              (SageMaker Processing,       (ROC-AUC · lift · bias report)
               this repo's code)                    │ champion model
                    │ features                      │
                    ▼                               │
                 batch scorer ◄─────────────────────┘
                 (whole customer base, nightly)
                              │  scores + deciles
                              ▼
                  audience selection
                  (Athena · top fraction · min-lift guardrail)
                              │
                              ▼
                      Localytics campaigns
```

* Every step is an Airflow task; a DQ failure quarantines the partition, so bad
  data never reaches features, models, or audiences.
* Featurization and training run this repo's modules unchanged
  (`feature_engineering.py`, `model_training.py`).
* Audiences = customers ranked by churn score; top fraction subject to a
  minimum-lift guardrail — the "so what?" made operational.

### 9.2 Drift & quality signals

* **Data quality:** partition checks run *before* featurization; failures
  quarantine the data and page on-call.
* **Drift:** PSI on feature distributions and on the score distribution vs. the
  training baseline (Airflow + Model Monitor).
* **Ground truth:** predictions joined with matured labels at T+60d (Athena);
  decay past thresholds auto-triggers a challenger run — which must still pass
  the registry gate.
* **Observability:** freshness, volume and score-distribution metrics ship via
  the OTel collector to the central platform dashboard.

### 9.3 Security & auditing essentials

* **Lake:** deny-by-default IAM per prefix (jobs touch only their own layer;
  analysts read-only via Athena); KMS-encrypted, TLS-only, CloudTrail data
  events on every object.
* **Results access:** scores and audiences are just more lake tables — consumed
  only through Keycloak-authenticated identities mapped to scoped roles; nobody
  bypasses the lake's controls.
* **Logged:** every score run and audience export (who, when, which model
  version) to a WORM bucket, plus all lake object reads/writes via CloudTrail.

### 9.4 Agent access over MCP

```
LLM agent ──MCP──► "churn-tools" server ──► lake reads via scoped role (Keycloak client credentials)
                  tools: get_churn_score · explain_score · query_audience
```

Agents never hold lake or AWS credentials — they get governed, authenticated,
fully logged access through the same controls as every other consumer.

---

*Intentionally high-level — happy to open any box above and go deep during the
discussion.* *(Working assumptions: platform fixtures exist as described; churn
labels are only trustworthy once their 60-day window matures; nightly full-base
scoring comfortably covers current scale.)*

---

*Generated for submission; see `README.md` (assignment brief),
`cdk/README.md` (operations guide) and `cdk/data/README.md` (dataset notes)
for the original supporting documentation.*
