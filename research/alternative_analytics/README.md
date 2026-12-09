# Alternative customer prediction and time-series forecasting experiments

This research package runs independently of the existing v6 customer propensity pipeline. It does not replace, overwrite, or alter the frozen v6 model, metadata, dashboard, or evaluation artifacts.

## Customer prediction experiment

The task is the existing point-in-time task: for each eligible monthly customer snapshot, rank the probability of at least one subsequent delivered purchase in the following 90 days. The benchmark:

- Reads the committed customer snapshot parquet and frozen v6 model metadata and test predictions.
- Reproduces the exact v6 chronological train/validation/test periods and 90-day label purge. It fails rather than silently comparing mismatched data versions.
- Adds derived, point-in-time recency, frequency and revenue-rate features.
- Trains a regularized LightGBM classifier, a month-grouped LightGBM learning-to-rank model, and an unweighted histogram gradient-boosting classifier.
- Selects a candidate using validation PR-AUC only, then evaluates it on the same historical test rows as v6. It compares PR-AUC, ROC-AUC and within-month precision/recall at 5%, 10% and 20% capacity against the saved v6 Random Forest and lifetime-frequency baseline.

The v6 holdout is reused for a retrospective side-by-side experiment. It is not a new untouched holdout, and this benchmark cannot be used to claim production readiness or causal campaign lift.

## Monthly forecasting experiment

The source contains only 20 consecutive complete monthly observations, January 2017 to August 2018. Partial initial months and zero-valued September/October 2018 placeholders are excluded. Four methods are compared with an expanding-window, one-step-ahead backtest over eight origins:

- Last-value naive forecast
- Seasonal naive (same month in the previous year)
- Damped Holt trend on log-transformed targets
- Fourier seasonal-trend ridge regression on log-transformed targets

Both recorded monthly revenue and order counts are evaluated using MAE, RMSE, WAPE, sMAPE and MASE. The short history makes this a small-sample historical backtest, not a robust long-horizon or current forecast. The original project did not publish a forecasting metric, so forecasting results are compared with time-series baselines rather than the classification scores.

## Run

Install numpy, pandas, pyarrow, scikit-learn, lightgbm and statsmodels, then run:

    python research/alternative_analytics/benchmark.py

The GitHub Actions workflow runs the experiment on relevant pushes and uploads the JSON/CSV outputs as an Actions artifact. Results are written to reports/alternative_analytics/ on the runner; the normal project model artifacts are left untouched.
