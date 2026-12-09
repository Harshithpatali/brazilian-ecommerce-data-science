from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "ml" / "customer_churn_dataset.parquet"
PREDICTIONS_PATH = ROOT / "models" / "test_predictions.parquet"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
MONTHLY_PATH = ROOT / "data" / "dashboard" / "monthly_revenue.csv"
OUTPUT_DIR = ROOT / "reports" / "alternative_analytics"
SEED = 43


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def chronological_split(snapshot_dates: pd.Series, horizon_days: int = 90):
    """Reproduce the frozen v6 chronological split and 90-day label purge."""
    dates = pd.to_datetime(snapshot_dates, errors="coerce").dt.normalize()
    if dates.isna().any():
        raise ValueError("snapshot_date contains null or invalid values")
    unique = pd.DatetimeIndex(sorted(dates.unique()))
    if len(unique) < 12:
        raise ValueError("At least 12 unique snapshot dates are required")
    test_start_idx = int(np.floor(len(unique) * 0.85))
    validation_start_idx = int(np.floor(len(unique) * 0.65))
    validation_start = unique[validation_start_idx]
    test_start = unique[test_start_idx]
    horizon = pd.Timedelta(horizon_days, unit="D")
    train_dates = unique[unique + horizon <= validation_start]
    validation_dates = unique[
        (unique >= validation_start) & (unique + horizon <= test_start)
    ]
    test_dates = unique[test_start_idx:]
    masks = [dates.isin(train_dates), dates.isin(validation_dates), dates.isin(test_dates)]
    indices = [np.flatnonzero(mask.to_numpy()) for mask in masks]
    if min(map(len, indices)) == 0:
        raise ValueError("A chronological partition is empty")
    periods = {
        "train_start": str(train_dates[0].date()),
        "train_end": str(train_dates[-1].date()),
        "validation_start": str(validation_dates[0].date()),
        "validation_end": str(validation_dates[-1].date()),
        "test_start": str(test_dates[0].date()),
        "test_end": str(test_dates[-1].date()),
        "label_horizon_embargo_days": str(horizon_days),
    }
    return (*indices, periods)


def engineer_features(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    X = frame[feature_columns].copy()
    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    def col(name: str, default: float = 0.0) -> pd.Series:
        if name not in frame:
            return pd.Series(default, index=frame.index, dtype=float)
        return pd.to_numeric(frame[name], errors="coerce").fillna(default).astype(float)

    orders_180 = col("orders_180d").clip(lower=0)
    orders_90 = col("orders_90d").clip(lower=0)
    lifetime = col("lifetime_delivered_orders").clip(lower=0)
    tenure = col("customer_tenure_days").clip(lower=0)
    recency = col("recency_days").clip(lower=0)
    revenue_90 = col("revenue_90d").clip(lower=0)
    revenue_prior = col("revenue_prior_180d").clip(lower=0)
    avg_gap = col("avg_interpurchase_days", default=np.nan).clip(lower=0)

    X["alt_log_lifetime_orders"] = np.log1p(lifetime)
    X["alt_orders_per_180d"] = orders_180 / 180.0
    X["alt_orders_per_tenure_day"] = lifetime / (tenure + 30.0)
    X["alt_recency_adjusted_frequency"] = orders_180 / (recency + 30.0)
    X["alt_recency_fraction_of_tenure"] = recency / (tenure + 30.0)
    X["alt_recent_order_acceleration"] = (orders_90 / 90.0) - (
        (orders_180 - orders_90).clip(lower=0) / 90.0
    )
    X["alt_log_recent_revenue"] = np.log1p(revenue_90)
    X["alt_recent_revenue_acceleration"] = np.log1p(revenue_90) - np.log1p(revenue_prior / 2.0)
    X["alt_expected_gap_pressure"] = recency / (avg_gap + 1.0)
    X["alt_active_month_share"] = col("active_months_180d").clip(0, 6) / 6.0
    return X.replace([np.inf, -np.inf], np.nan)


def capacity_metrics(y: np.ndarray, scores: np.ndarray, dates: pd.Series) -> dict[str, float | int]:
    rows: dict[str, float | int] = {}
    total_positives = int(np.asarray(y, dtype=int).sum())
    normalized_dates = pd.to_datetime(pd.Series(dates)).dt.normalize()
    date_values = normalized_dates.to_numpy()
    for pct in (0.05, 0.10, 0.20):
        selected_n = 0
        selected_positive = 0
        for date in normalized_dates.unique():
            idx = np.flatnonzero(date_values == date)
            n = max(1, int(math.ceil(len(idx) * pct)))
            chosen = idx[np.argsort(-scores[idx], kind="mergesort")[:n]]
            selected_n += len(chosen)
            selected_positive += int(np.asarray(y, dtype=int)[chosen].sum())
        rows[f"precision_at_{int(pct * 100)}pct"] = selected_positive / selected_n if selected_n else 0.0
        rows[f"recall_at_{int(pct * 100)}pct"] = selected_positive / total_positives if total_positives else 0.0
        rows[f"selected_at_{int(pct * 100)}pct"] = selected_n
    return rows


def binary_metrics(y: np.ndarray, scores: np.ndarray, dates: pd.Series) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all() or len(np.unique(y)) != 2:
        raise ValueError("Scoring data must contain finite scores and both target classes")
    return {
        "rows": int(len(y)),
        "positive_events": int(y.sum()),
        "prevalence": float(y.mean()),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        **capacity_metrics(y, scores, dates),
    }


def _ranker_query_order(
    dates: pd.Series,
    max_query_size: int = 8_000,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build deterministic random subqueries inside each month.

    LightGBM limits an individual ranking query to 10,000 rows. The full-month
    campaign ranking is still used for final evaluation; training/early-stopping
    queries are reproducible within-month partitions of at most 8,000 rows.
    """
    if max_query_size < 1 or max_query_size > 10_000:
        raise ValueError("max_query_size must be between 1 and 10,000")
    normalized = pd.to_datetime(pd.Series(dates), errors="coerce").dt.normalize().reset_index(drop=True)
    if normalized.isna().any():
        raise ValueError("Ranking dates contain missing or invalid values")
    rng = np.random.default_rng(seed)
    ordered_indices: list[int] = []
    groups: list[int] = []
    for date in sorted(normalized.unique()):
        cohort_indices = np.flatnonzero(normalized.to_numpy() == date)
        rng.shuffle(cohort_indices)
        for start in range(0, len(cohort_indices), max_query_size):
            chunk = cohort_indices[start:start + max_query_size]
            ordered_indices.extend(chunk.tolist())
            groups.append(len(chunk))
    order = np.asarray(ordered_indices, dtype=int)
    sizes = np.asarray(groups, dtype=int)
    if len(order) != len(normalized) or sizes.sum() != len(normalized):
        raise RuntimeError("Ranking query partitions do not cover every row exactly once")
    if (sizes > 10_000).any():
        raise RuntimeError("A LightGBM ranking query exceeded 10,000 rows")
    return order, sizes


def run_prediction_benchmark() -> dict[str, Any]:
    for path in (DATA_PATH, PREDICTIONS_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required frozen project artifact is missing: {path}")

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    feature_columns = list(metadata["feature_columns"])
    frame = pd.read_parquet(DATA_PATH)
    required = {"customer_unique_id", "snapshot_date", "churned", *feature_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in frozen snapshot dataset: {missing}")
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce").dt.normalize()
    frame = frame.dropna(subset=["snapshot_date", "customer_unique_id", "churned"])
    frame["churned"] = frame["churned"].astype(int)
    frame["customer_unique_id"] = frame["customer_unique_id"].astype(str)
    frame = frame.sort_values(["snapshot_date", "customer_unique_id"]).reset_index(drop=True)
    if frame.duplicated(["customer_unique_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer/snapshot rows in frozen dataset")

    train_idx, validation_idx, test_idx, periods = chronological_split(frame["snapshot_date"])
    if periods != metadata["periods"]:
        raise ValueError(
            "The frozen dataset no longer reproduces the v6 split. "
            f"Computed={periods}; recorded={metadata['periods']}"
        )
    train = frame.iloc[train_idx].reset_index(drop=True)
    validation = frame.iloc[validation_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)
    y_train = 1 - train["churned"].to_numpy(dtype=int)
    y_validation = 1 - validation["churned"].to_numpy(dtype=int)
    y_test = 1 - test["churned"].to_numpy(dtype=int)

    if int(y_test.sum()) != int(metadata["class_distribution"]["test"]["0"]):
        raise ValueError("The frozen test target count does not match v6 metadata")

    old_predictions = pd.read_parquet(PREDICTIONS_PATH)
    key = ["customer_unique_id", "snapshot_date"]
    old_predictions["customer_unique_id"] = old_predictions["customer_unique_id"].astype(str)
    old_predictions["snapshot_date"] = pd.to_datetime(old_predictions["snapshot_date"], errors="coerce").dt.normalize()
    scored_test = test[key + ["churned"]].merge(
        old_predictions[key + ["actual_churned", "repeat_purchase_probability"]],
        on=key, how="left", validate="one_to_one", indicator=True,
    )
    if not scored_test["_merge"].eq("both").all():
        raise ValueError("Saved v6 test predictions do not align with the frozen feature rows")
    if not scored_test["churned"].astype(int).eq(scored_test["actual_churned"].astype(int)).all():
        raise ValueError("Saved v6 holdout labels do not match the frozen dataset")
    old_scores = scored_test["repeat_purchase_probability"].to_numpy(dtype=float)
    reproduced_old_ap = float(average_precision_score(y_test, old_scores))
    recorded_old_ap = float(metadata["test_metrics"]["pr_auc"])
    if not np.isclose(reproduced_old_ap, recorded_old_ap, rtol=0.0, atol=1e-8):
        raise ValueError(
            "Saved v6 holdout predictions do not reproduce the recorded v6 PR-AUC: "
            f"saved_predictions={reproduced_old_ap:.12f}, metadata={recorded_old_ap:.12f}"
        )

    X_train = engineer_features(train, feature_columns)
    X_validation = engineer_features(validation, feature_columns)
    X_test = engineer_features(test, feature_columns)

    from lightgbm import LGBMClassifier, LGBMRanker, early_stopping

    candidates: dict[str, tuple[Any, bool]] = {
        "lightgbm_shallow_classifier": (
            LGBMClassifier(
                objective="binary", n_estimators=700, learning_rate=0.02,
                num_leaves=7, max_depth=3, min_child_samples=120,
                reg_alpha=1.0, reg_lambda=10.0, colsample_bytree=0.85,
                subsample=0.85, subsample_freq=1, random_state=SEED,
                n_jobs=2, verbosity=-1,
            ), False,
        ),
        "lightgbm_monthly_ranker": (
            LGBMRanker(
                objective="lambdarank", metric="ndcg", n_estimators=700,
                learning_rate=0.025, num_leaves=7, max_depth=3,
                min_child_samples=100, reg_alpha=1.0, reg_lambda=10.0,
                colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
                label_gain=[0, 1], random_state=SEED, n_jobs=2, verbosity=-1,
            ), True,
        ),
        "hist_gradient_boosting_unweighted": (
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.035, max_leaf_nodes=7,
                    min_samples_leaf=150, l2_regularization=10.0,
                    early_stopping=False, random_state=SEED,
                ),
            ), False,
        ),
    }

    validation_results: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    train_dates = train["snapshot_date"]
    validation_dates = validation["snapshot_date"]
    for name, (model, is_ranker) in candidates.items():
        if is_ranker:
            train_order, train_groups = _ranker_query_order(train_dates, seed=SEED)
            validation_order, validation_groups = _ranker_query_order(
                validation_dates, seed=SEED + 1
            )
            model.fit(
                X_train.iloc[train_order],
                y_train[train_order],
                group=train_groups,
                eval_set=[(
                    X_validation.iloc[validation_order],
                    y_validation[validation_order],
                )],
                eval_group=[validation_groups],
                eval_at=[5, 10, 20],
                callbacks=[early_stopping(80, verbose=False)],
            )
            ordered_scores = np.asarray(
                model.predict(X_validation.iloc[validation_order]), dtype=float
            )
            scores = np.empty(len(validation), dtype=float)
            scores[validation_order] = ordered_scores
        elif name == "lightgbm_shallow_classifier":
            model.fit(
                X_train, y_train,
                eval_set=[(X_validation, y_validation)],
                eval_metric="average_precision",
                callbacks=[early_stopping(80, verbose=False)],
            )
            scores = np.asarray(model.predict_proba(X_validation)[:, 1], dtype=float)
        else:
            model.fit(X_train, y_train)
            scores = np.asarray(model.predict_proba(X_validation)[:, 1], dtype=float)
        fitted[name] = model
        metrics = binary_metrics(y_validation, scores, validation_dates)
        validation_results.append({"model": name, **metrics})

    validation_frame = pd.DataFrame(validation_results).sort_values(
        ["pr_auc", "precision_at_5pct", "model"], ascending=[False, False, True]
    ).reset_index(drop=True)
    selected_name = str(validation_frame.iloc[0]["model"])
    selected_model = fitted[selected_name]
    selected_is_ranker = candidates[selected_name][1]
    selected_test_scores = (
        np.asarray(selected_model.predict(X_test), dtype=float)
        if selected_is_ranker else np.asarray(selected_model.predict_proba(X_test)[:, 1], dtype=float)
    )

    lifetime_scores = pd.to_numeric(test["lifetime_delivered_orders"], errors="coerce").fillna(0).to_numpy(dtype=float)
    methods = {
        "original_v6_random_forest": binary_metrics(y_test, old_scores, test["snapshot_date"]),
        "lifetime_frequency_baseline": binary_metrics(y_test, lifetime_scores, test["snapshot_date"]),
        selected_name: binary_metrics(y_test, selected_test_scores, test["snapshot_date"]),
    }
    test_rows = [{"model": name, **metrics} for name, metrics in methods.items()]
    test_frame = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False)
    new_metrics = methods[selected_name]
    old_metrics = methods["original_v6_random_forest"]
    lifetime_metrics = methods["lifetime_frequency_baseline"]
    improvement = {
        "pr_auc_vs_original_v6_percent": float((new_metrics["pr_auc"] / old_metrics["pr_auc"] - 1.0) * 100.0),
        "pr_auc_vs_lifetime_frequency_percent": float((new_metrics["pr_auc"] / lifetime_metrics["pr_auc"] - 1.0) * 100.0),
        "beats_original_v6_pr_auc": bool(new_metrics["pr_auc"] > old_metrics["pr_auc"]),
        "beats_lifetime_frequency_pr_auc": bool(new_metrics["pr_auc"] > lifetime_metrics["pr_auc"]),
        "beats_original_v6_at_all_contact_capacities": bool(all(
            new_metrics[f"precision_at_{p}pct"] > old_metrics[f"precision_at_{p}pct"]
            for p in (5, 10, 20)
        )),
        "beats_lifetime_frequency_at_all_contact_capacities": bool(all(
            new_metrics[f"precision_at_{p}pct"] > lifetime_metrics[f"precision_at_{p}pct"]
            for p in (5, 10, 20)
        )),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_frame.to_csv(OUTPUT_DIR / "prediction_validation_model_selection.csv", index=False)
    test_frame.to_csv(OUTPUT_DIR / "prediction_test_comparison.csv", index=False)
    details = {
        "task": "monthly customer snapshot repeat-purchase ranking",
        "positive_event": "at least one subsequent delivered purchase in the 90 days after snapshot_date",
        "cohort": metadata["cohort_definition"],
        "features": "v6 point-in-time feature contract plus derived recency/frequency/revenue ratios; only fields available at snapshot_date",
        "split": periods,
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "positive_events": {"train": int(y_train.sum()), "validation": int(y_validation.sum()), "test": int(y_test.sum())},
        "selection": "candidate selected by validation PR-AUC; fitted on original training period only; final historical holdout evaluated once for this experiment",
        "original_v6_test_pr_auc_reproduced_from_saved_predictions": reproduced_old_ap,
        "candidate_validation_results": validation_results,
        "test_results": methods,
        "comparison": improvement,
        "limitations": [
            "The v6 final holdout is reused as an exploratory diagnostic, not a new untouched holdout.",
            "The existing v6 test has four monthly cohorts and rare repeat events; confidence intervals would be wide.",
            "A winning retrospective result does not demonstrate causal campaign lift or production readiness.",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "prediction_summary.json").write_text(
        json.dumps(_json_safe(details), indent=2), encoding="utf-8"
    )
    return details


def _forecast_one_step(method: str, history: np.ndarray, next_month: pd.Timestamp) -> float:
    history = np.asarray(history, dtype=float)
    if method == "naive_last":
        return max(0.0, float(history[-1]))
    if method == "seasonal_naive_12":
        if len(history) < 12:
            raise ValueError("Seasonal naive requires 12 observations")
        return max(0.0, float(history[-12]))
    if method == "holt_damped_log":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                np.log1p(history), trend="add", damped_trend=True,
                seasonal=None, initialization_method="estimated",
            ).fit(optimized=True)
            return max(0.0, float(np.expm1(np.asarray(fitted.forecast(1))[0])))
    if method == "fourier_ridge_log":
        from sklearn.linear_model import Ridge
        n = len(history)
        t = np.arange(n, dtype=float)
        month_number = np.arange(n) % 12
        X_train = np.column_stack([
            t / 12.0,
            np.sin(2 * np.pi * month_number / 12.0),
            np.cos(2 * np.pi * month_number / 12.0),
            np.sin(4 * np.pi * month_number / 12.0),
            np.cos(4 * np.pi * month_number / 12.0),
        ])
        next_t = float(n)
        next_month_number = (next_month.month - 1) % 12
        X_next = np.asarray([[
            next_t / 12.0,
            np.sin(2 * np.pi * next_month_number / 12.0),
            np.cos(2 * np.pi * next_month_number / 12.0),
            np.sin(4 * np.pi * next_month_number / 12.0),
            np.cos(4 * np.pi * next_month_number / 12.0),
        ]])
        model = Ridge(alpha=8.0)
        model.fit(X_train, np.log1p(history))
        return max(0.0, float(np.expm1(model.predict(X_next)[0])))
    raise ValueError(f"Unknown forecast method: {method}")


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray, scale: float) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = predicted - actual
    denom = np.abs(actual) + np.abs(predicted)
    smape = float(np.mean(np.divide(2 * np.abs(errors), denom, out=np.zeros_like(denom), where=denom > 0)) * 100.0)
    wape = float(np.abs(errors).sum() / max(np.abs(actual).sum(), 1e-12) * 100.0)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape_pct": wape,
        "smape_pct": smape,
        "mase": float(mean_absolute_error(actual, predicted) / max(scale, 1e-12)),
    }


def run_forecast_backtest() -> dict[str, Any]:
    if not MONTHLY_PATH.exists():
        raise FileNotFoundError(f"Monthly revenue input is missing: {MONTHLY_PATH}")
    monthly = pd.read_csv(MONTHLY_PATH, parse_dates=["month"])
    monthly["month"] = pd.to_datetime(monthly["month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    valid = monthly.loc[
        monthly["month"].notna()
        & pd.to_numeric(monthly["orders"], errors="coerce").gt(0)
        & pd.to_numeric(monthly["revenue"], errors="coerce").gt(0)
    ].copy()
    start = pd.Timestamp("2017-01-01")
    end = valid["month"].max()
    valid = valid.loc[(valid["month"] >= start) & (valid["month"] <= end)].sort_values("month")
    expected = pd.date_range(start, end, freq="MS")
    if not valid["month"].reset_index(drop=True).equals(pd.Series(expected)):
        raise ValueError("Forecast input must be a continuous monthly sequence from Jan-2017")
    if len(valid) < 18:
        raise ValueError("At least 18 complete monthly observations are required")

    methods = ("naive_last", "seasonal_naive_12", "holt_damped_log", "fourier_ridge_log")
    result_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    forecasts_next: list[dict[str, Any]] = []
    for target, label in (("revenue", "recorded_monthly_revenue"), ("orders", "monthly_orders")):
        values = pd.to_numeric(valid[target], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Forecast target {target} contains missing, infinite or negative values")
        actuals: list[float] = []
        predictions: dict[str, list[float]] = {method: [] for method in methods}
        dates: list[pd.Timestamp] = []
        initial_train = values[:12]
        scale = float(np.mean(np.abs(np.diff(initial_train))))
        for index in range(12, len(values)):
            history = values[:index]
            forecast_date = valid.iloc[index]["month"]
            actual = float(values[index])
            actuals.append(actual)
            dates.append(forecast_date)
            for method in methods:
                prediction = _forecast_one_step(method, history, forecast_date)
                predictions[method].append(prediction)
                detail_rows.append({
                    "target": label,
                    "forecast_month": str(forecast_date.date()),
                    "method": method,
                    "training_observations": index,
                    "actual": actual,
                    "forecast": prediction,
                    "absolute_error": abs(actual - prediction),
                })
        actual_array = np.asarray(actuals, dtype=float)
        metrics_for_target: dict[str, Any] = {}
        for method in methods:
            metric = forecast_metrics(actual_array, np.asarray(predictions[method]), scale)
            metrics_for_target[method] = metric
            result_rows.append({"target": label, "method": method, **metric})
        best_method = min(methods, key=lambda name: metrics_for_target[name]["wape_pct"])
        next_date = (valid.iloc[-1]["month"] + pd.offsets.MonthBegin(1)).normalize()
        next_value = _forecast_one_step(best_method, values, next_date)
        forecasts_next.append({
            "target": label,
            "next_month_after_sample": str(next_date.date()),
            "selected_method_by_walk_forward_wape": best_method,
            "forecast": next_value,
            "last_observed_month": str(valid.iloc[-1]["month"].date()),
        })
        summaries[label] = {
            "observations": int(len(values)),
            "history_start": str(valid.iloc[0]["month"].date()),
            "history_end": str(valid.iloc[-1]["month"].date()),
            "backtest_start": str(dates[0].date()),
            "backtest_end": str(dates[-1].date()),
            "backtest_origins": int(len(dates)),
            "metrics": metrics_for_target,
            "best_method_by_wape": best_method,
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(OUTPUT_DIR / "forecast_backtest_predictions.csv", index=False)
    pd.DataFrame(forecasts_next).to_csv(OUTPUT_DIR / "forecast_next_month_after_sample.csv", index=False)
    return {
        "source": "data/dashboard/monthly_revenue.csv; recorded monthly orders and revenue",
        "usable_history": "January 2017 through August 2018; incomplete/zero placeholder months excluded",
        "evaluation": "expanding-window one-step-ahead walk-forward backtest; first 12 months initialize each series; eight monthly test origins",
        "targets": summaries,
        "next_month_after_sample_forecasts": forecasts_next,
        "limitations": [
            "Only 20 complete monthly observations are available per target, with eight walk-forward test origins.",
            "This is a short-horizon historical backtest on the Olist sample, not a current business forecast.",
            "The original project had no published revenue-forecast benchmark, so there is no original forecasting score for a direct comparison.",
        ],
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction = run_prediction_benchmark()
    forecasting = run_forecast_backtest()
    report = {
        "experiment": "separate alternative customer propensity and monthly revenue forecasting models",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "prediction": prediction,
        "forecasting": forecasting,
        "overall_conclusion": {
            "prediction_better_than_original": prediction["comparison"]["beats_original_v6_pr_auc"],
            "prediction_better_than_lifetime_frequency_baseline": prediction["comparison"]["beats_lifetime_frequency_pr_auc"],
            "forecast_comparable_to_original_project": False,
            "note": "Forecast metrics are compared with time-series baselines, not the original classifier; the tasks and metrics are different.",
        },
    }
    (OUTPUT_DIR / "alternative_analytics_report.json").write_text(
        json.dumps(_json_safe(report), indent=2), encoding="utf-8"
    )
    print(json.dumps(_json_safe(report), indent=2))
    print(f"\nReports written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
