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


## Synthetic temporal stress test (portfolio-only)

Because no independent later-period order-level dataset is available, this repository also generates a **synthetic** later-period dataset. It is not presented as real external validation. The purpose is to test the feature pipeline, calibration diagnostics, and model ranking under controlled distribution changes.

Run:

```bash
python research/original_olist_benchmarks/generate_synthetic_late_delivery.py
```

The deterministic generator creates:
- 30,000 synthetic development orders and 7,000 separate calibration orders.
- 40,000 generated later-period orders (10,000 per scenario) in a compressed CSV.
- A JSON report comparing the original L1 Logistic Regression architecture, regularized LightGBM, and HistGradientBoosting.
- Raw and Platt-calibrated probability diagnostics for each scenario.

The scenarios are:
1. **Stable:** the same simulated outcome mechanism and feature distribution.
2. **Prevalence shift:** a higher simulated baseline late-delivery rate.
3. **Covariate drift:** changed state/category mix, longer-distance distribution, and a shifted baseline.
4. **Concept drift:** changed relationships between operational features and late-delivery outcomes.

### Synthetic challenger result

With seed `20261210`, the regularized LightGBM challenger beat the original L1 Logistic Regression architecture on PR-AUC in all four generated scenarios and had a lower Brier score in all four. The observed relative PR-AUC gains in the reproducible run were approximately:

| Scenario | LightGBM PR-AUC gain vs L1 Logistic | Brier score reduction |
|---|---:|---:|
| Stable | 22.2% | 0.00149 |
| Prevalence shift | 10.5% | 0.00143 |
| Covariate drift | 23.2% | 0.00574 |
| Concept drift | 25.8% | 0.00515 |



The successful GitHub Actions run (seed `20261210`) reported the following raw ranking and probability metrics:

| Scenario | L1 Logistic PR-AUC | LightGBM PR-AUC | L1 Logistic Brier | LightGBM Brier | LightGBM recall@10% |
|---|---:|---:|---:|---:|---:|
| Stable | 0.1930 | 0.2358 | 0.06817 | 0.06669 | 32.69% |
| Prevalence shift | 0.2899 | 0.3205 | 0.10886 | 0.10743 | 29.17% |
| Covariate drift | 0.3656 | 0.4504 | 0.11809 | 0.11234 | 33.16% |
| Concept drift | 0.3308 | 0.4161 | 0.11730 | 0.11215 | 31.68% |

Platt scaling was **not uniformly beneficial**: on the stable scenario the Logistic Regression Brier score moved from 0.06817 to 0.06832 and ECE from 0.0058 to 0.0107. On the three shifted scenarios its Brier/ECE diagnostics improved modestly. This is why the report retains both raw and calibrated scores rather than assuming calibration always helps.

This promotes LightGBM as the **synthetic stress-test winner**, not as a replacement for the model trained on actual Olist orders. The simulated labels are generated from an explicit mechanism, and that mechanism may favor nonlinear models. The real-data model remains selected using the original chronological Olist CV rule and untouched Olist test. Only a LightGBM challenger that also passes that real-data selection rule and improves the locked real Olist test may replace the real-data model.

### Score the frozen Olist model against the generated scenarios

The original Olist benchmark workflow now:
1. Trains and saves the model/calibrator on the actual Olist source data.
2. Generates the four synthetic later-period scenarios.
3. Scores the frozen Olist model on the generated rows without retraining or recalibrating.
4. Uploads the synthetic data, synthetic model-comparison report, and frozen-model stress report as a GitHub Actions artifact.

The frozen-model result is explicitly labelled **synthetic temporal stress test; not real external validation**. It can reveal whether the actual Olist-trained model is brittle under the simulated conditions, but it cannot establish performance on real future orders.

Calibration is also treated as an empirical question: Platt scaling is fitted on the stable synthetic calibration partition, and raw versus calibrated Brier/ECE values are reported separately in each scenario. Do not assume calibration improves under shift.

The generated CSV includes the delivery outcome label for audit, but the model feature list contains only approval-time predictors. The label is independently reconstructed from the generated actual and promised delivery dates, and the integrity tests verify that they agree.


## Latest model robustness analysis (10 December 2026)

This section records the completed GitHub Actions benchmark run. It concerns the **separate approval-time late-delivery task**, not the monthly repeat-purchase model described elsewhere in the main project README.

### Real Olist chronological model selection

The eligible Olist population contains 85,371 orders. Five expanding-window folds use a 2,000-order gap. Model selection is based on mean validation PR-AUC, with the predeclared rule that a challenger must beat Logistic Regression on at least four folds and its mean paired gain must exceed one standard error.

| Candidate | Mean CV PR-AUC | CV PR-AUC standard deviation |
|---|---:|---:|
| Published-style L1 Logistic Regression | **0.09906** | 0.05581 |
| Random Forest | 0.09703 | 0.05830 |
| HistGradientBoosting | 0.09571 | 0.05929 |
| Regularized LightGBM | 0.09423 | 0.05448 |

No challenger passed the selection rule. Logistic Regression therefore remains the model selected from actual Olist data. This is a relative selection result; the CV scores are modest and variable across folds.

### Locked historical Olist test

The untouched April–July 2018 test contains 21,333 orders and 876 late deliveries (4.11% prevalence).

| Metric | Raw Logistic Regression | Platt-calibrated |
|---|---:|---:|
| PR-AUC | **0.11792** | **0.11792** |
| ROC-AUC | **0.75249** | **0.75249** |
| Brier score | **0.03805** | **0.05877** |
| Precision at top 10% | 14.01% | 14.01% |
| Recall at top 10% | 34.13% | 34.13% |

The ranking metrics do not change under monotonic Platt scaling. In this run, calibration materially worsened the Brier score on the locked test. Therefore the raw scores are retained as the better probability-scoring result for this test; calibration is not described as an improvement.

At top-10% capacity, the raw model captured 299 of 876 late deliveries (34.13% recall), with 14.01% precision and 3.41× lift over random selection.

### Synthetic challenger comparison

A deterministic generator creates 40,000 synthetic later-period orders, 10,000 in each of four scenarios. These generated labels and features are controlled by a simulated mechanism; they are **not real external observations**.

| Scenario | L1 Logistic PR-AUC | LightGBM PR-AUC | L1 Logistic Brier | LightGBM Brier |
|---|---:|---:|---:|---:|
| Stable | 0.1930 | 0.2358 | 0.06817 | 0.06669 |
| Prevalence shift | 0.2899 | 0.3205 | 0.10886 | 0.10743 |
| Covariate drift | 0.3656 | 0.4504 | 0.11809 | 0.11234 |
| Concept drift | 0.3308 | 0.4161 | 0.11730 | 0.11215 |

LightGBM won on PR-AUC and Brier score in all four generated scenarios. It is therefore called the **synthetic challenger winner only**. The synthetic label-generation process includes nonlinear relationships and can favor a nonlinear model; these results do not justify replacing the model selected on real Olist data.

### Frozen actual-Olist model under synthetic shift

The workflow then scored the fitted Olist Logistic Regression model on the same generated scenarios, without retraining or recalibrating it.

| Synthetic scenario | Rows | Event prevalence | Frozen model PR-AUC | ROC-AUC | Brier score |
|---|---:|---:|---:|---:|---:|
| Stable | 10,000 | 7.83% | 0.09637 | 0.54376 | 0.07479 |
| Prevalence shift | 10,000 | 13.20% | 0.15538 | 0.52683 | 0.12423 |
| Covariate drift | 10,000 | 15.47% | 0.20722 | 0.57650 | 0.14030 |
| Concept drift | 10,000 | 14.68% | 0.16203 | 0.51985 | 0.13811 |

The frozen model has weak ranking discrimination in these generated populations (ROC-AUC 0.52–0.58). Its Brier skill versus a prevalence-only reference is negative in every scenario. This is a useful controlled brittleness diagnostic, but it cannot estimate performance on real future orders.

### Calibration and interpretation limits

- On the locked historical Olist test, Platt scaling left PR-AUC and ROC-AUC unchanged, as expected for a monotonic transformation, but worsened Brier score from 0.03805 to 0.05877.
- In the synthetic challenger experiment, calibration effects varied by scenario; Platt scaling was not uniformly beneficial.
- The frozen-model synthetic stress test also shows poor transfer under the simulated mechanisms. It is not evidence of real post-2018 degradation.
- The original Olist release ends in August 2018. No qualifying independent post-August-2018 order-level dataset with approval-time predictors and both actual and promised delivery dates has been verified.

**Decision:** retain L1 Logistic Regression as the actual-Olist-selected model under the stated CV rule. Keep LightGBM as a useful synthetic challenger, not a promoted replacement. Describe this work as a portfolio research experiment, not as production-ready or universally robust. Synthetic evaluation must remain clearly separated from genuine external validation.
