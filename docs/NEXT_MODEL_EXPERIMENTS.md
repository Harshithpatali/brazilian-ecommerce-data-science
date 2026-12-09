# Subsequent repeat-purchase model: next experiment protocol

## Current evidence

The frozen v6 evaluation is not production eligible. On the previously reported final chronological holdout, the multivariate model achieved PR-AUC **0.01048**, below the lifetime-frequency baseline at **0.01665**. Precision at 5%, 10% and 20% contact capacity also failed the promotion gate. The existing holdout is a historical benchmark; it must not be used repeatedly to tune features or thresholds.

## Baseline diagnostics and scoring correction

The univariate frequency/recency baseline now uses a training-only robust scale and a monotonic sigmoid score. Unlike the previous min-max normalization, it does not clip every holdout value above the training maximum to the same score, preserving the ranking of customers whose future frequency exceeds the training range. This affects baseline cross-validation scoring; it does not change the frozen v6 holdout metrics.

Run the read-only monthly and customer-segment comparison against the frozen prediction artifact:

```bash
python -m scripts.analyze_repeat_purchase_baselines --bootstrap 500
pytest -q tests/test_repeat_purchase_scoring.py tests/test_repeat_purchase_baseline_diagnostics.py
```

The report compares the saved model ranking with recency-only, recent-frequency-only and lifetime-frequency-only baselines overall, by month, and for known/unseen customers. It does not fit a model or tune against the frozen holdout.

## What changed in this iteration

- Candidate pipelines can now be built against an explicit feature subset using `build_models(feature_cols=...)`.
- `scripts/run_repeat_purchase_ablation.py` compares interpretable feature families against a lifetime-frequency-only control.
- Every ablation uses the original training period only and purged, date-grouped, expanding-window CV.
- Validation and final-test rows are not read by the ablation scoring loop.
- The ablation report is written to `reports/model_research/repeat_purchase_ablation_cv.csv`.

## Run

```bash
python scripts/run_repeat_purchase_ablation.py
# Optional additional tree candidate when installed:
python scripts/run_repeat_purchase_ablation.py --models logistic_regression hist_gradient_boosting xgboost
pytest -q tests/test_temporal_splits.py tests/test_repeat_purchase_ablation.py
```

The script requires the rebuilt `data/ml/customer_churn_dataset.parquet` produced by the existing SQL pipeline. It does not download or replace source data. It can also be launched from **GitHub Actions → Subsequent repeat-purchase temporal feature ablation** using the manual workflow; select one candidate family and download the `repeat-purchase-temporal-ablation` artifact.

## Feature hypotheses

| Group | Hypothesis |
|---|---|
| First-order profile + lifetime frequency | First-order basket, payment, delivery and review characteristics add signal beyond order count |
| Recency/frequency + lifetime frequency | Recent activity and purchase intervals improve on lifetime count |
| Transaction diversity + lifetime frequency | Product/category/seller/payment diversity adds incremental ranking value |
| Service/review + lifetime frequency | Delivery experience and review signals add incremental value |
| Revenue/value + lifetime frequency | Spend and order-value history adds incremental value |
| Full feature set | Combined features improve consistently across temporal folds |

## Promotion standard

1. Prefer a simpler candidate unless a richer feature family improves average precision consistently across purged folds.
2. Review fold-level scores and event support; do not select based on one favorable month.
3. Keep probability calibration and campaign threshold selection separate from ranking evaluation.
4. Do not promote from the previously inspected v6 holdout. A candidate selected after this investigation requires a **new, later, untouched temporal evaluation period**.
5. Require the candidate to beat lifetime frequency on PR-AUC and predefined monthly contact-capacity precision, with uncertainty intervals and subgroup diagnostics.
6. If a new future holdout cannot be obtained, retain `research_only` status. Do not state that the model beats the baseline.

## Business interpretation

The task is to rank first-time delivered customers by the likelihood of a second delivered purchase within 90 days. The operational decision is who to prioritize for a retention contact under a fixed monthly capacity. A higher PR-AUC alone does not establish incremental campaign profit; a randomized campaign or defensible causal evaluation is needed to estimate incremental impact.

## Known constraints

- Olist is a historical, observational marketplace dataset; it does not contain randomized CRM treatment assignment.
- Repeated customer snapshots are dependent; temporal folds and customer-cluster uncertainty are important.
- Customers without a fully observed 90-day outcome window must remain excluded/right-censored according to the SQL target contract.
- A model that fails the baseline comparison is still a valid research result, not a reason to tune against the final test.

## New later-period holdout (Phase 6)

The v6 model's historical test window ends at the final snapshot date recorded in
`models/model_metadata.json` (`2018-07-01`). The frozen model can be evaluated
once on later, fully matured customer-month snapshots with:

```bash
python -m scripts.evaluate_future_repeat_purchase_holdout
pytest -q tests/test_future_repeat_purchase_holdout.py
```

The evaluator loads the saved v6 model and scores only snapshots strictly later
than the old test end. It does not fit, tune, recalibrate, or alter the model.
It requires at least two later monthly cohorts and 30 repeat-purchase events,
then compares PR-AUC and monthly precision at 5%, 10%, and 20% capacity against
recency, recent-frequency, and lifetime-frequency baselines. It writes a
one-time report under `reports/model_research/`.

If no later matured snapshots exist, the evaluator stops and explains that a
newer source-data period is required. Do not move the old test boundary, reuse
the old test as a new holdout, or weaken the maturity requirement to force a
result. A failed promotion gate remains a valid outcome.
