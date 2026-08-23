# Churn Model Training Report

*Generated: 2026-08-22T04:39:30.799261+00:00*
*Training source: `s3://mlpipelinestack-mldatabucketf2b60cf7-kusfo0duiwuz/data/features.csv`*

---

## 1. Dataset

| Metric | Value |
| --- | --- |
| Customers | 1080 |
| Features | 27 |
| Base churn rate | 27.59% |
| Train size | 864 |
| Test size | 216 |
| Test fraction | 20% |
| Random seed | 42 |

## 2. Test-set performance

Selection metric: **mean stratified-CV ROC-AUC** (imbalanced churn = ranking problem).

| Model | ROC-AUC | PR-AUC | Log loss | Accuracy | Precision | Recall | F1 | Lift (top 20%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (baseline) | 0.7100 | 0.4698 | 0.6371 | 0.6157 | 0.3883 | 0.6667 | 0.4908 | 1.5907x |
| XGBoost (tuned) | 0.7351 | 0.5408 | 0.5178 | 0.7361 | 0.5319 | 0.4167 | 0.4673 | 2.0093x |

**Campaign targeting (XGBoost):** taking the top 20% by predicted score would reach precision 0.56, recall 0.40 and a 2.01x lift over the 27.8% base rate.

---

## 3. Best hyper-parameters (XGBoost)

Randomized search: **20 trials x 5 stratified CV folds** (best mean CV ROC-AUC = 0.7688).

| Hyper-parameter | Value |
| --- | --- |
| colsample_bytree | 0.7 |
| gamma | 0.5 |
| learning_rate | 0.05 |
| max_depth | 3 |
| min_child_weight | 5 |
| n_estimators | 300 |
| scale_pos_weight | 1.0 |
| subsample | 1.0 |

---

## 4. Feature importance

![Feature importance](feature_importance.png)

Top features by gain:

| Feature | Gain importance | Weight |
| --- | ---: | ---: |
| total_events_all | 0.1051 | 93 |
| activity_events_30d | 0.0764 | 10 |
| tenure_days | 0.0691 | 323 |
| activity_events_180d | 0.0634 | 34 |
| distinct_active_days | 0.0515 | 64 |
| sessions_180d | 0.0438 | 4 |
| days_since_last_activity | 0.0413 | 150 |
| revenue_180d | 0.0374 | 28 |
| campaign_clicks | 0.0351 | 1 |
| purchases_all | 0.0347 | 7 |
| activity_events_90d | 0.0342 | 21 |
| days_since_last_session | 0.0320 | 130 |
| purchases_180d | 0.0315 | 3 |
| avg_session_dur_sec | 0.0305 | 45 |
| revenue_all | 0.0305 | 15 |
| sessions_30d | 0.0299 | 8 |
| avg_purchase_amt | 0.0299 | 15 |
| revenue_90d | 0.0298 | 17 |
| in_app_events | 0.0284 | 6 |
| support_tickets | 0.0284 | 12 |

---

## 5. Artifacts

| Model pickle size | 282893 bytes |
| Baseline model pickle size | 2988 bytes |

This directory:

| File | Description |
| --- | --- |
| `model.pkl` | Pickled XGBoost classifier |
| `baseline_model.pkl` | Pickled logistic-regression baseline |
| `model_artifacts/hyperparameters.json` | Best params + search config |
| `model_artifacts/performance.json` | Full test-split metrics (baseline + XGBoost) |
| `model_artifacts/metadata.json` | Training date, sizes, versions |
| `model_artifacts/feature_importance.csv` | Gain/weight importances |
| `model_artifacts/feature_importance.png` | Importance bar chart |
| `model_artifacts/bias_report.json` | Bias / subgroup metrics (structured) |
| `model_artifacts/bias_report.csv` | Bias / subgroup metrics (table) |
| `model_artifacts/training_report.md` | This report |
| `model_artifacts/test_predictions.csv` | Test predictions |

---

## 6. Bias / subgroup performance (synthetic segments)

The segment attributes (`plan_tier`, `acquisition_channel`, `region`, `is_synthetic`) are **synthetic** -- they were invented by `data_augmentation.py` for fairness slicing, so treat these findings as illustrative of the framework rather than real-world demographic facts.

Metrics per subgroup:

* **ROC-AUC** -- ranking quality *within* the group (gap vs overall 0.7351 on the test set).
* **Rec@top** -- share of the group's churned customers a campaign targeting the global top 20% of scores would capture (overall 0.4000).
* **Sel rate** -- share of the group a campaign would reach (statistical parity; globally it equals the targeting fraction).

A subgroup is flagged as **meaningfully worse** when n >= 30 and either its AUC gap <= -0.05 or its recall-at-top gap <= -0.10.

### `plan_tier`

| Group | n | Base churn | AUC | Rec@top | Sel rate | AUC gap | Rec gap | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| enterprise | 50 | 24.0% | 0.6601 | 0.2500 | 18.0% | -0.0751 | -0.1500 | auc_gap -0.075 (<= -0.050); recall_gap -0.150 (<= -0.100) |
| free | 98 | 26.5% | 0.7863 | 0.4231 | 18.4% | 0.0512 | 0.0231 | ok |
| pro | 68 | 32.4% | 0.7125 | 0.4545 | 23.5% | -0.0227 | 0.0545 | ok |

### `acquisition_channel`

| Group | n | Base churn | AUC | Rec@top | Sel rate | AUC gap | Rec gap | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| organic | 89 | 28.1% | 0.7606 | 0.4000 | 15.7% | 0.0255 | 0.0000 | ok |
| paid | 63 | 31.7% | 0.7407 | 0.4500 | 23.8% | 0.0055 | 0.0500 | ok |
| partner | 20 | 20.0% | 0.5938 | 0.2500 | 25.0% | -0.1414 | -0.1500 | insufficient n |
| referral | 44 | 25.0% | 0.7383 | 0.3636 | 20.5% | 0.0031 | -0.0364 | ok |

### `region`

| Group | n | Base churn | AUC | Rec@top | Sel rate | AUC gap | Rec gap | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| apac | 51 | 17.6% | 0.7169 | 0.1111 | 5.9% | -0.0182 | -0.2889 | recall_gap -0.289 (<= -0.100) |
| europe | 48 | 27.1% | 0.6505 | 0.4615 | 27.1% | -0.0846 | 0.0615 | auc_gap -0.085 (<= -0.050) |
| latam | 23 | 34.8% | 0.9000 | 0.3750 | 13.0% | 0.1649 | -0.0250 | insufficient n |
| north_america | 94 | 31.9% | 0.7411 | 0.4667 | 25.5% | 0.0060 | 0.0667 | ok |

### `is_synthetic`

| Group | n | Base churn | AUC | Rec@top | Sel rate | AUC gap | Rec gap | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| False | 19 | 31.6% | 0.6410 | 0.1667 | 15.8% | -0.0941 | -0.2333 | insufficient n |
| True | 197 | 27.4% | 0.7467 | 0.4259 | 20.3% | 0.0115 | 0.0259 | ok |

**Findings:** the following subgroup(s) perform meaningfully worse than the overall test set:

* `plan_tier=enterprise` -- auc_gap -0.075 (<= -0.050), recall_gap -0.150 (<= -0.100)
* `region=apac` -- recall_gap -0.289 (<= -0.100)
* `region=europe` -- auc_gap -0.085 (<= -0.050)

---

