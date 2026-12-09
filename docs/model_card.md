# Model Card — Subsequent Repeat-Purchase Propensity (v6)

## Status

The v6 pipeline creates monthly snapshots after a customer's first delivered order and predicts whether any subsequent delivered purchase occurs within the next 90 days. The target is not limited to the customer's second order: later snapshots can predict third-or-later purchases. The model remains `research_only` because its frozen chronological holdout did not beat the lifetime-frequency baseline.

## Intended use

Portfolio demonstration of point-in-time customer propensity analytics. For each eligible monthly snapshot, rank recently active customers by their probability of a subsequent delivered purchase within 90 days.

This is not a live marketplace feed, a causal retention system or a production-ready customer-contact policy. It must not be used to deny service or make consequential decisions about customers.

## Cohort and target

A customer enters after the first order has been delivered. Monthly snapshots begin on the first day of the following calendar month and are retained only when at least one delivered order was purchased and delivered in the preceding 180 days.

The half-open label window is `[snapshot_date, snapshot_date + 90 days)`:
- `churned = 0`: at least one subsequent delivered purchase occurs in the window;
- `churned = 1`: no subsequent delivered purchase occurs in the window.

Monthly snapshots continue after previous repeat-purchase events. The event therefore may be a third-or-later delivered purchase, not only the second. Future records are used only for labels and never for predictors.

## Point-in-time predictors

The feature contract contains 57 columns for recent and prior purchase activity, lifetime delivered-order count, customer tenure, interpurchase-gap statistics, recency, revenue, first-order basket value and composition, product/category/seller diversity, freight share, payment method and installments, first-order delivery/review experience, and rolling basket/payment behaviour.

Historical purchase and delivery timestamps must precede the snapshot. Review scores are included only when `review_answer_timestamp < snapshot_date`. When orders share an identical purchase timestamp, a zero-gap share is recorded; undefined positive-gap statistics remain missing for model imputation.

## Data audit and minimum training population

The documented connected Olist source audit found 99,441 source orders, 96,470 delivered orders and 93,350 customers with delivered orders. The first-delivered cohort query found 357,413 eligible customer-month snapshots for 79,594 customers, including 2,686 repeat-purchase snapshot events (0.752%). These are historical audit counts; current rebuilt dataset counts must come from the validation output.

The automated validation requires at least 300,000 rows, 70,000 customers and 2,000 positive events to guard against stale or truncated cohort extracts.

Run `python -m scripts.audit_repeat_purchase_cohort` after rebuilding the SQL layer to independently validate first-delivered-order selection, snapshot eligibility, the 90-day target and label maturity.

## Evaluation protocol

Temporal CV is grouped by snapshot date and purges 90-day label overlap. Candidate models are selected by repeat-purchase PR-AUC. Platt calibration uses purged out-of-fold training predictions only. Validation selects the diagnostic F2 threshold. The final chronological holdout is evaluated once.

The v6 report includes ranking and baseline PR-AUC, ROC-AUC, thresholded precision/recall/F1/F2, balanced accuracy, Matthews correlation, Brier score, log-loss, expected calibration error, top-5/10/20% monthly campaign-capacity metrics for the selected approach and RFM baselines, customer-cluster bootstrap uncertainty, and separate results for customers absent from training and validation.

## Current frozen v6 result

On the historical holdout, Random Forest PR-AUC was 0.01048 versus 0.01665 for lifetime frequency. Precision at 5%, 10% and 20% contact capacity was also lower than the lifetime-frequency baseline. The model remains `research_only`; the model workflow and evaluation pipeline are not evidence of predictive superiority.

## Limitations

- Olist is historical; no live data or online monitoring is implied.
- A good ranking metric does not prove the campaign causes extra purchases. Randomized experiments are required to establish incremental lift.
- Precision@K depends on campaign size and is not a fixed model property.
- F2 is a diagnostic threshold objective, not an economic objective.
- A production deployment needs approved contact capacity, customer consent, intervention cost, a minimum precision target, monitoring and randomized impact evaluation.


## Rebuild status (2 December 2026)

The latest automated rebuild stopped at the read-only Supabase schema preflight because the configured tenant/user was rejected by the database pooler. Unit tests passed in the same workflow attempt, but source profiling, SQL refresh, training, and artifact publication did not run. The frozen historical holdout metrics above remain the only verified model-performance results; do not present them as a fresh retraining.
