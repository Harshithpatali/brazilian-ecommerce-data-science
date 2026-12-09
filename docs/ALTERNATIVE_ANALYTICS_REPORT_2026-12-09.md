# Alternative prediction and forecasting experiment report — 9 December 2026

## Executive result

A separate LightGBM ranking model improved customer repeat-purchase ranking over the original v6 Random Forest on the same historical test rows. It did **not** beat the lifetime-frequency baseline on overall PR-AUC, although it did beat that baseline at the three monthly contact-capacity cutoffs tested.

The forecasting experiment did **not** show a complex model outperforming the last-observation naive forecast. That simple baseline had the lowest WAPE for both revenue and order volume.

The original v6 model, artifacts and Streamlit dashboard were not overwritten.

## 1. Repeat-purchase prediction

### Experiment design

- Target: at least one subsequent delivered purchase in the 90 days after an eligible monthly customer snapshot.
- Cohort: snapshots after first delivered order, retained only when at least one delivered order exists in the preceding 180 days. Later snapshots can represent third-or-later purchases.
- Dataset: 357,413 customer-month snapshots in the saved project data.
- Chronological partitions and 90-day label purge reproduced the v6 metadata:
  - Train: 1 November 2016 – 1 September 2017; 67,564 rows, 569 positive events.
  - Validation: 1 December 2017 – 1 January 2018; 47,940 rows, 392 positive events.
  - Historical test: 1 April 2018 – 1 July 2018; 143,208 rows, 882 positive events.
- Candidate models: regularized LightGBM classifier, LightGBM LambdaRank, and unweighted histogram gradient boosting.
- Selection: highest validation PR-AUC. The LightGBM ranker was selected (validation PR-AUC 0.02304). The final historical test was then scored once for this experiment. The test labels and original v6 predictions were checked for exact row alignment; the reproduced v6 PR-AUC matched its saved metadata.

The ranker uses reproducible random subqueries within each snapshot month because LightGBM limits a ranking query to 10,000 rows. Its final scores were evaluated across the complete monthly cohorts, using the same top-5%, top-10% and top-20% campaign capacity rule as the original project.

### Historical test metrics

| Model | PR-AUC | ROC-AUC | Precision@5% | Precision@10% | Precision@20% |
|---|---:|---:|---:|---:|---:|
| Original v6 Random Forest | 0.01048 | 0.54939 | 1.21% | 1.01% | 0.87% |
| Lifetime-frequency baseline | **0.01665** | 0.54824 | 1.69% | 1.21% | 0.88% |
| New LightGBM monthly ranker | 0.01344 | **0.58690** | **1.86%** | **1.38%** | **1.01%** |

### Interpretation

- New ranker PR-AUC is **28.2% higher** than the original v6 Random Forest.
- New ranker ROC-AUC is higher than both comparators.
- New ranker precision at 5%, 10% and 20% monthly contact capacity is higher than both the original Random Forest and lifetime-frequency baseline.
- However, new ranker PR-AUC remains **19.3% below** the lifetime-frequency baseline. It is therefore not a full predictive-model win under the project's overall PR-AUC promotion criterion.
- The test set contains only 882 positive events (0.616% prevalence) across four monthly cohorts.

**Prediction conclusion:** promising improvement over the old Random Forest, especially for capacity-constrained customer ranking, but do not promote it as unambiguously superior. The lifetime-frequency ranking still has higher overall PR-AUC. A fresh later period with fully matured 90-day labels is required before making a production or promotion claim. This is also a retrospective comparison on the project's already-reported historical test window, not a newly untouched holdout.

## 2. Monthly revenue and order forecasting

### Evaluation design

- Source: data/dashboard/monthly_revenue.csv.
- Valid history: 20 complete consecutive months, January 2017 – August 2018.
- Incomplete early rows and zero-valued September/October 2018 placeholders were excluded.
- Expanding-window one-step-ahead backtest: 12 initial training observations and eight test origins, January – August 2018.
- Methods: last-value naive, seasonal naive (12 months), damped Holt trend on log targets, and Fourier seasonal-trend ridge on log targets.
- Targets: recorded monthly revenue and monthly order count.

### Recorded revenue forecasts

| Method | MAE (revenue units) | RMSE | WAPE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
| Last-value naive | **76,331** | 100,860 | **8.46%** | **8.76%** | **0.64** |
| Damped Holt log | 80,543 | **87,949** | 8.93% | 8.98% | 0.68 |
| Seasonal naive (12) | 528,084 | 550,189 | 58.53% | 85.98% | 4.44 |
| Fourier ridge log | 311,575 | 347,155 | 34.53% | 43.65% | 2.62 |

### Recorded monthly order forecasts

| Method | MAE (orders) | RMSE | WAPE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
| Last-value naive | **459** | 651 | **6.96%** | **7.09%** | **0.52** |
| Damped Holt log | 518 | **621** | 7.85% | 7.94% | 0.59 |
| Seasonal naive (12) | 3,848 | 4,077 | 58.32% | 85.77% | 4.36 |
| Fourier ridge log | 2,268 | 2,613 | 34.38% | 43.45% | 2.57 |

WAPE was used to select the best method for each target. Last-value naive had the lowest WAPE for both revenue and order count. Holt had slightly lower RMSE, but did not win on WAPE.

**Forecast conclusion:** the more sophisticated time-series models did not improve on the last-month baseline in this short backtest. The sample is small (eight monthly test origins); seasonal conclusions are especially uncertain. The original project did not publish an independent revenue-forecasting model or forecast metric, so there is no valid original-project forecast score to compare against. These are historical Olist sample results, not a current business forecast.

## Reproducibility

Code: research/alternative_analytics/benchmark.py  
Workflow: .github/workflows/alternative-analytics.yml  
Focused tests: tests/test_alternative_analytics.py  
Machine-readable outputs are generated under reports/alternative_analytics/ by the workflow.

## Overall decision

| Experiment | Outcome |
|---|---|
| New customer ranking vs original v6 Random Forest | Better on PR-AUC, ROC-AUC and all three contact-capacity precision metrics |
| New customer ranking vs lifetime-frequency baseline | Lower overall PR-AUC, but higher precision at 5%, 10% and 20% contact capacity |
| New revenue/order forecasting methods vs naive baseline | No improvement on WAPE; last-value naive wins both series |

Treat both as further research, not production-ready results. The next prediction gate is a new later temporal holdout, and the next forecasting gate is a materially longer monthly history.
