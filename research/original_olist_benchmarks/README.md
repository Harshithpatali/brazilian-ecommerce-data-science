# Original Olist raw-data benchmarks

This research experiment reads the original Olist source tables from the configured Supabase Postgres database and runs read-only SQL. It does not modify the database or export raw customer/order rows.

## Public modelling references

### First-delivery repeat-purchase prediction

Reference repository: https://github.com/bori-dori/olist-retention-prediction

It predicts a valid commercial purchase within 90 days after the customer's first delivered order. Published test metrics: Logistic Regression PR-AUC 0.01913, ROC-AUC 0.60750, test prevalence 1.23%, and top-10% lift 1.544. It compares Logistic Regression, Random Forest and XGBoost and uses first-order predictors available by first delivery; reviews are excluded.

Its split is chronological but the documented procedure does not specify a 90-day forward-label embargo at split boundaries. This experiment therefore adds a 90-day purge and cannot claim a byte-for-byte reproduction of its score.

### Approval-time late-delivery prediction (primary reference)

Reference repository: https://github.com/JustJay7/olist-late-delivery

This project uses a leakage-aware order-approval prediction point, compares models with five expanding time-series folds and a 2,000-order gap, then evaluates on an untouched April–July 2018 period. Its documented Olist population is 85,371 orders: delivered orders from January 2017 onward whose promised delivery date is no later than 1 August 2018. This censoring rule avoids treating late orders near the end of the extract as on-time simply because their outcomes were not yet observed. The target compares calendar days, so delivery on the promised date is on time.

Published result: tuned L1 Logistic Regression, test PR-AUC 0.12608, ROC-AUC 0.76064, late-event prevalence 4.11%, recall@10% 36.07%, precision@10% 14.81%. A smaller promise-window-plus-customer-state logistic baseline scores PR-AUC 0.10940 and ROC-AUC 0.73269. A paired bootstrap reports a PR-AUC gain of 0.01668 (95% interval 0.00622–0.02683). The published workflow locks the model before test scoring, then leaves the last 2,000 pre-test orders out of the final fit.

Our Supabase raw tables reproduce the same population exactly: 85,371 rows, 5,986 late events (7.01% overall); training before 1 April 2018 has 64,038 rows and 5,110 late events; the April–July test has 21,333 rows and 876 late events (4.11%). The replication uses the published feature set, censoring rule, calendar-day target, temporal CV gap and 2,000-order final-fit gap. It also adds our regularized LightGBM candidate and applies the published one-standard-error/four-of-five-fold selection rule before looking at test results.

### Secondary late-delivery reference

Reference repository: https://github.com/eQuaEnoo/olist-ecommerce-analysis

It reports test ROC-AUC 0.704 (95% interval 0.692–0.717), PR-AUC 0.091, and 23.2% of late orders captured in the highest-risk 10%. The target is whether eventually delivered orders arrive after their estimated date.

The original README says exploratory feature/split choices used the complete history including the test period and that scores were not calibrated. This experiment selects models using only pre-test data and excludes actual delivery, carrier and review fields from predictors.

The task is conditional on eventual delivery; it does not predict cancellation or non-delivery. The exact late-event prevalence differs between the published reference and raw Supabase rows, so it is reported separately rather than silently reconciled.

## Models tried

For both prediction tasks:
- Published-style Logistic Regression.
- Random Forest.
- XGBoost (when available).
- Our own regularized LightGBM candidate.

Candidates are fitted on a chronological training period and selected using validation data only. The selected model is refitted using train plus validation before final test scoring. Repeat-purchase splits have 90-day forward-label embargoes. Results include PR-AUC, ROC-AUC, Brier score, and top-1/5/10/20/30% precision, recall and lift. Repeat-purchase confidence intervals resample unique customers.

## Monthly forecasting

Monthly delivered order counts and item revenue are rebuilt from raw Olist source rows. Twenty complete months (January 2017–August 2018) are used for an expanding-window one-step backtest with eight test origins. Methods: naive last value, seasonal naive, damped Holt log trend, and Fourier Ridge log trend. Treat this as a short-history diagnostic.

## Run

Configure the same Supabase connection variables used by the project, install project requirements, and run:

    python research/original_olist_benchmarks/run_benchmarks.py

Database access is in a read-only transaction. Reports are written under reports/original_olist_benchmarks/.


## Late-delivery calibration protocol

The approval-time late-delivery benchmark now uses three chronological, disjoint partitions within the pre-test period:

1. **Base-model development:** candidate selection uses expanding-window time-series CV only on the earliest development block, with a 2,000-order fold gap.
2. **Probability calibration:** the selected base model is fitted on the development block and Platt scaling is fitted on a later calibration block. A 2,000-order embargo separates model fitting from calibration.
3. **Locked historical test:** the last 2,000 pre-test orders remain excluded, and the April–July 2018 test is scored once. No test labels are used to fit the model or calibrator.

The report now contains raw and calibrated test metrics, Brier score, equal-frequency expected calibration error, calibration intercept and slope, and monthly raw/calibrated diagnostics. The fitted estimator and calibration parameters are saved to `reports/original_olist_benchmarks/late_delivery_model.joblib`.

Calibration is not assumed to work merely because it is applied. Compare the calibrated Brier score and calibration diagnostics with the raw model and prevalence-only reference. The raw ranking metrics remain separately reported.

## Later-period external validation

The original Olist release ends in August 2018. The April–July 2018 holdout is therefore a historical temporal test, not evidence of post-2018 performance. Do not describe a resample, random split, or another copy of the same Olist release as a genuinely later test.

A frozen external evaluator is provided:

```bash
python research/original_olist_benchmarks/evaluate_late_delivery_external.py \
  --features /path/to/later_period_orders.parquet \
  --source-name "Name of the independent source" \
  --source-url "https://source.example/dataset"
```

CSV is also supported. The file must contain the trained model's feature columns plus `order_purchase_timestamp`, `order_delivered_customer_date`, and `order_estimated_delivery_date`. If present, `order_status` must be `delivered` for every row. Purchase timestamps must begin on or after 1 September 2018. Missing feature values are permitted because the fitted preprocessing pipeline imputes them; missing target timestamps are not.

The evaluator loads the frozen model and Platt parameters, calculates the outcome from actual versus promised calendar delivery dates, and reports raw and calibrated performance. It does not retrain, retune, or recalibrate. Validate that every predictor was genuinely available at approval in the external source before running it.

**Current limitation:** no qualifying independent post-August-2018 order-level dataset with approval-time predictors and both promised and actual delivery dates has been supplied or verified. Consequently, external temporal validation remains pending; the evaluator is ready, but no external result should be claimed until a suitable source is acquired and its provenance and feature lineage are audited.
