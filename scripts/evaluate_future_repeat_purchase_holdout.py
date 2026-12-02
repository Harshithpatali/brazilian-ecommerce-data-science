"""Score the frozen v6 model on a genuinely later, untouched time window.

This script never fits, tunes, calibrates or changes the saved model. It excludes
the entire historical v6 test window and scores only later matured snapshots.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features.churn_features import FEATURE_COLS

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ml" / "customer_churn_dataset.parquet"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
OUTPUT_DIR = ROOT / "reports" / "model_research"


def select_future_holdout(data: pd.DataFrame, historical_test_end: str) -> pd.DataFrame:
    """Return only matured customer snapshots strictly after the frozen v6 test."""
    required = {"snapshot_date", "customer_unique_id", "churned"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing holdout columns: {missing}")
    frame = data.copy()
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce")
    if frame["snapshot_date"].isna().any():
        raise ValueError("snapshot_date contains invalid or missing values.")
    cutoff = pd.Timestamp(historical_test_end)
    future = frame.loc[frame["snapshot_date"] > cutoff].copy()
    future = future.sort_values(["snapshot_date", "customer_unique_id"]).reset_index(drop=True)
    if future.empty:
        raise ValueError(
            f"No matured snapshots exist after the frozen v6 test end ({cutoff.date()}). "
            "A later source-data period is required; do not relabel the old holdout."
        )
    if future["snapshot_date"].nunique() < 2:
        raise ValueError("At least two later monthly snapshot cohorts are required.")
    if future.duplicated(["customer_unique_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer/snapshot keys found in future holdout.")
    if not set(future["churned"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("churned must contain only 0 and 1.")
    if int((future["churned"] == 0).sum()) < 30:
        raise ValueError("Future holdout has fewer than 30 repeat-purchase events; evidence is insufficient.")
    return future


def monthly_precision(y: np.ndarray, scores: np.ndarray, dates: pd.Series, fraction: float) -> float:
    frame = pd.DataFrame({
        "date": pd.to_datetime(dates).dt.normalize(),
        "target": np.asarray(y, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })
    selected_events = 0
    selected_rows = 0
    for _, cohort in frame.groupby("date", sort=True):
        n = max(1, int(np.ceil(len(cohort) * fraction)))
        selected = cohort.nlargest(n, "score")
        selected_events += int(selected["target"].sum())
        selected_rows += len(selected)
    return float(selected_events / selected_rows) if selected_rows else 0.0


def cluster_bootstrap_interval(
    y: np.ndarray, scores: np.ndarray, customer_ids: pd.Series, n_bootstrap: int = 500
) -> dict[str, float | int]:
    frame = pd.DataFrame({
        "customer": customer_ids.astype(str).to_numpy(),
        "target": np.asarray(y, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })
    customers = frame["customer"].unique()
    rng = np.random.default_rng(42)
    by_customer = {key: group for key, group in frame.groupby("customer", sort=False)}
    values = []
    for _ in range(n_bootstrap):
        chosen = rng.choice(customers, size=len(customers), replace=True)
        sample = pd.concat([by_customer[key] for key in chosen], ignore_index=True)
        sample_y = sample["target"].to_numpy(dtype=int)
        if len(np.unique(sample_y)) < 2:
            continue
        values.append(float(average_precision_score(sample_y, sample["score"].to_numpy())))
    if not values:
        return {"lower_95": float("nan"), "upper_95": float("nan"), "valid_replicates": 0}
    low, high = np.quantile(values, [0.025, 0.975])
    return {"lower_95": float(low), "upper_95": float(high), "valid_replicates": len(values)}


def evaluate_future_holdout(frame: pd.DataFrame, model, metadata: dict) -> tuple[dict, pd.DataFrame]:
    feature_columns = metadata.get("feature_columns", FEATURE_COLS)
    missing = sorted(set(feature_columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Future holdout is missing model features: {missing}")
    y = 1 - frame["churned"].astype(int).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Future holdout must contain both repeat and no-repeat outcomes.")
    X = frame[feature_columns].copy()
    repeat_probability = np.asarray(model.predict_proba(X)[:, 0], dtype=float)
    if len(repeat_probability) != len(y) or not np.isfinite(repeat_probability).all():
        raise ValueError("Frozen model returned invalid future-holdout probabilities.")
    scores = {
        "frozen_v6_model": repeat_probability,
        "recency_only": -frame["recency_days"].fillna(frame["recency_days"].max()).to_numpy(dtype=float),
        "recent_frequency_only": frame["orders_180d"].fillna(0).to_numpy(dtype=float),
        "lifetime_frequency_only": frame["lifetime_delivered_orders"].fillna(0).to_numpy(dtype=float),
    }
    monthly_rows = []
    metrics = {}
    dates = frame["snapshot_date"]
    for name, score in scores.items():
        metrics[name] = {
            "pr_auc": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "precision_at_5pct_monthly": monthly_precision(y, score, dates, 0.05),
            "precision_at_10pct_monthly": monthly_precision(y, score, dates, 0.10),
            "precision_at_20pct_monthly": monthly_precision(y, score, dates, 0.20),
            "customer_cluster_bootstrap_pr_auc_ci95": cluster_bootstrap_interval(
                y, score, frame["customer_unique_id"]
            ),
        }
        for month, indices in frame.groupby("snapshot_date", sort=True).groups.items():
            idx = np.asarray(list(indices), dtype=int)
            month_y, month_scores = y[idx], score[idx]
            monthly_rows.append({
                "snapshot_date": str(pd.Timestamp(month).date()),
                "method": name,
                "rows": int(len(idx)),
                "positive_events": int(month_y.sum()),
                "prevalence": float(month_y.mean()),
                "pr_auc": float(average_precision_score(month_y, month_scores))
                    if len(np.unique(month_y)) == 2 else None,
                "precision_at_5pct": monthly_precision(month_y, month_scores, pd.Series([month] * len(idx)), 0.05),
                "precision_at_10pct": monthly_precision(month_y, month_scores, pd.Series([month] * len(idx)), 0.10),
                "precision_at_20pct": monthly_precision(month_y, month_scores, pd.Series([month] * len(idx)), 0.20),
            })
    baseline = metrics["lifetime_frequency_only"]
    candidate = metrics["frozen_v6_model"]
    gate = {
        "beats_lifetime_frequency_pr_auc": candidate["pr_auc"] > baseline["pr_auc"],
        "beats_lifetime_frequency_precision_at_5pct": candidate["precision_at_5pct_monthly"] > baseline["precision_at_5pct_monthly"],
        "beats_lifetime_frequency_precision_at_10pct": candidate["precision_at_10pct_monthly"] > baseline["precision_at_10pct_monthly"],
        "beats_lifetime_frequency_precision_at_20pct": candidate["precision_at_20pct_monthly"] > baseline["precision_at_20pct_monthly"],
    }
    gate["production_eligible"] = all(gate.values())
    summary = {
        "model_version": metadata.get("model_version"),
        "historical_v6_test_end_exclusive": metadata["periods"]["test_end"],
        "future_holdout_start": str(frame["snapshot_date"].min().date()),
        "future_holdout_end": str(frame["snapshot_date"].max().date()),
        "rows": int(len(frame)),
        "customers": int(frame["customer_unique_id"].nunique()),
        "months": int(frame["snapshot_date"].nunique()),
        "repeat_purchase_events": int(y.sum()),
        "repeat_purchase_prevalence": float(y.mean()),
        "metrics": metrics,
        "promotion_gate": gate,
        "interpretation": "This is a one-time out-of-time evaluation of the frozen model. Do not tune on this window.",
    }
    return summary, pd.DataFrame(monthly_rows)


def main() -> None:
    for path in (DATA_PATH, MODEL_PATH, METADATA_PATH):
        if not path.exists():
            raise SystemExit(f"Missing required artifact: {path}")
    data = pd.read_parquet(DATA_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    historical_test_end = metadata["periods"]["test_end"]
    try:
        future = select_future_holdout(data, historical_test_end)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model = joblib.load(MODEL_PATH)
    summary, monthly = evaluate_future_holdout(future, model, metadata)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "future_repeat_purchase_holdout.json"
    csv_path = OUTPUT_DIR / "future_repeat_purchase_holdout_monthly.csv"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    monthly.to_csv(csv_path, index=False)
    print(json.dumps(summary, indent=2, default=str))
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
