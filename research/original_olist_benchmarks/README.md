# Original Olist raw-data benchmarks

This research experiment reads the original Olist source tables from the configured Supabase Postgres database and runs read-only SQL. It does not modify the database or export raw customer/order rows.

## Public modelling references

### First-delivery repeat-purchase prediction

Reference repository: https://github.com/bori-dori/olist-retention-prediction

It predicts a valid commercial purchase within 90 days after the customer's first delivered order. Published test metrics: Logistic Regression PR-AUC 0.01913, ROC-AUC 0.60750, test prevalence 1.23%, and top-10% lift 1.544. It compares Logistic Regression, Random Forest and XGBoost and uses first-order predictors available by first delivery; reviews are excluded.

Its split is chronological but the documented procedure does not specify a 90-day forward-label embargo at split boundaries. This experiment therefore adds a 90-day purge and cannot claim a byte-for-byte reproduction of its score.

### Checkout-time late-delivery prediction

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
