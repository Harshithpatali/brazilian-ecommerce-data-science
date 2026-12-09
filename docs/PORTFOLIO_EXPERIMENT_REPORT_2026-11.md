# Subsequent repeat-purchase model experiment report

**Report status:** reproducible evaluation record; no new training run is claimed by this document.  
**Target:** at least one subsequent delivered purchase within 90 days of an eligible customer-month snapshot; not restricted to the second delivered order.  
**Evaluation policy:** chronological splits with a 90-day label-window purge; final holdout is frozen.

## Current evidence (v6)

The existing investigation artifact records the following final untouched-holdout results:

| Metric | Random Forest | Lifetime-frequency baseline |
|---|---:|---:|
| PR-AUC | 0.01048 | 0.01665 |
| Precision at 5% contact capacity | 1.21% | 1.69% |
| Precision at 10% contact capacity | 1.01% | 1.21% |
| Precision at 20% contact capacity | 0.87% | 0.88% |

The selected model's temporal-CV PR-AUC was 0.01196. This did not translate into a holdout win. The artifact remains **research-only**. Do not describe it as a promoted propensity model or tune against this holdout.

Source of truth: [Model Investigation](MODEL_INVESTIGATION.md) and [Model Card](MODEL_CARD.md).

## Next experiment: candidate development without holdout reuse

1. Rebuild the SQL feature table from source using `python -m scripts.build_all` after configuring the documented database environment.
2. Run `python -m pytest -q` before training.
3. Run `python -m src.models.train_churn` (or the repository's documented training entry point) and retain the generated MLflow run, split metadata, model artifact, and baseline comparison.
4. Treat the existing final test window as a historical diagnostic only. Candidate development, feature selection, calibration and threshold selection must use training/validation periods.
5. If a candidate is selected, evaluate it on a **new, later, fully matured temporal window** with a new 90-day embargo. Do not relabel the old test set as validation.
6. Compare against the same baselines at PR-AUC and 5%, 10%, and 20% monthly contact capacity. Report prevalence and confidence intervals alongside point estimates.

## Promotion gate

A candidate can be promoted only if the new untouched temporal holdout beats the lifetime-frequency baseline on PR-AUC and precision at each predeclared contact capacity, passes leakage and calibration checks, and has stable performance across date-grouped folds. A failure is a valid research result.

## Reproducibility record

Record the following with every run:

- Git commit SHA and Python/dependency versions.
- Source data snapshot/cutoff and feature-table fingerprint.
- Target definition, horizon and 90-day purge dates.
- Fold boundaries, event prevalence and per-fold metrics.
- Candidate model/configuration, random seeds and MLflow run ID.
- Baseline results at identical evaluation rows.
- Holdout decision and whether the artifact is research-only or eligible.

**Interpretation:** the present result demonstrates temporal evaluation discipline and a meaningful baseline failure diagnosis. It does not demonstrate that the current machine-learning model improves campaign targeting.

## Data rebuild status

The latest available automated v6 rebuild attempt (2 December 2026) passed unit/regression tests but stopped at the read-only Supabase schema preflight. The database connection returned a Supabase tenant/user-not-found error; downstream source profiling, SQL rebuild, model training and artifact publication were skipped. This is an external database-connection/configuration blocker, not a model-training result. Until the database connection is repaired and a fresh source snapshot is rebuilt, no new feature-ablation metric or model promotion claim is available.

## Future independent holdout protocol

The frozen v6 test's last snapshot date is `2018-07-01`. Phase 6 is intentionally
not reported as completed until a source rebuild provides at least two later
monthly snapshot cohorts with complete 90-day labels and sufficient event
support. Run `python -m scripts.evaluate_future_repeat_purchase_holdout` to
score the saved v6 model once on those later rows.

The evaluator never refits or tunes the model and never includes snapshots on
or before the historical v6 test end. If the current Olist extract has no
qualifying later rows, no new holdout metric exists. The previous v6 metrics
remain frozen historical results, not a substitute for a future-period test.
