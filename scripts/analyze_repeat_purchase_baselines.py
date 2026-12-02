"""Evaluate frozen holdout predictions against simple behavioural baselines.

This is a diagnostic only: it never fits a model or changes the frozen holdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ml" / "customer_churn_dataset.parquet"
PREDICTIONS_PATH = ROOT / "models" / "test_predictions.parquet"
OUTPUT_DIR = ROOT / "reports" / "model_research"
KEYS = ["customer_unique_id", "snapshot_date"]
SCORE_COLUMNS = {
    "model": "repeat_purchase_probability",
    "recency_only": "recency_score",
    "recent_frequency_only": "recent_frequency_score",
    "lifetime_frequency_only": "lifetime_frequency_score",
}


def precision_at_capacity(y_true: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1.")
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and scores must have the same non-zero length.")
    selected_count = max(1, int(np.ceil(len(y) * fraction)))
    selected = np.argsort(-p, kind="mergesort")[:selected_count]
    return float(y[selected].mean())


def monthly_capacity_precision(
    frame: pd.DataFrame, target_col: str, score_col: str, fraction: float
) -> float:
    selected_events = 0
    selected_rows = 0
    for _, cohort in frame.groupby("snapshot_date", sort=True):
        y = cohort[target_col].to_numpy(dtype=int)
        scores = cohort[score_col].to_numpy(dtype=float)
        n = max(1, int(np.ceil(len(cohort) * fraction)))
        chosen = np.argsort(-scores, kind="mergesort")[:n]
        selected_events += int(y[chosen].sum())
        selected_rows += len(chosen)
    return float(selected_events / selected_rows) if selected_rows else float("nan")


def cluster_bootstrap_pr_auc(
    frame: pd.DataFrame, target_col: str, score_col: str, n_bootstrap: int, seed: int = 42
) -> dict[str, float | int | None]:
    customers = frame["customer_unique_id"].astype(str).unique()
    if len(customers) < 2:
        return {"lower_95": None, "upper_95": None, "valid_replicates": 0}
    groups = {
        customer: frame.loc[frame["customer_unique_id"].astype(str).eq(customer)]
        for customer in customers
    }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_bootstrap):
        sampled_ids = rng.choice(customers, size=len(customers), replace=True)
        sampled = pd.concat([groups[customer] for customer in sampled_ids], ignore_index=True)
        y = sampled[target_col].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        values.append(float(average_precision_score(y, sampled[score_col].to_numpy(dtype=float))))
    if not values:
        return {"lower_95": None, "upper_95": None, "valid_replicates": 0}
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {
        "lower_95": float(lower),
        "upper_95": float(upper),
        "valid_replicates": len(values),
    }


def build_diagnostics(frame: pd.DataFrame, n_bootstrap: int = 500) -> tuple[pd.DataFrame, dict]:
    required = {
        "customer_unique_id", "snapshot_date", "actual_churned",
        "seen_in_training_or_validation", *SCORE_COLUMNS.values(),
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction/feature columns: {missing}")
    data = frame.copy()
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"]).dt.to_period("M").dt.to_timestamp()
    data["repeat_target"] = 1 - data["actual_churned"].astype(int)
    monthly_rows: list[dict] = []
    overall: dict = {
        "rows": int(len(data)),
        "customers": int(data["customer_unique_id"].nunique()),
        "months": int(data["snapshot_date"].nunique()),
        "positive_events": int(data["repeat_target"].sum()),
        "positive_prevalence": float(data["repeat_target"].mean()),
        "segments": {},
    }

    segments = {
        "all": data,
        "known_customer": data.loc[data["seen_in_training_or_validation"].astype(bool)],
        "unseen_customer": data.loc[~data["seen_in_training_or_validation"].astype(bool)],
    }
    for segment_name, segment in segments.items():
        segment_result = {
            "rows": int(len(segment)),
            "customers": int(segment["customer_unique_id"].nunique()),
            "positive_events": int(segment["repeat_target"].sum()),
            "positive_prevalence": float(segment["repeat_target"].mean()) if len(segment) else None,
            "methods": {},
        }
        if segment.empty:
            overall["segments"][segment_name] = segment_result
            continue
        for method, score_col in SCORE_COLUMNS.items():
            valid = segment.dropna(subset=["repeat_target", score_col])
            y = valid["repeat_target"].to_numpy(dtype=int)
            scores = valid[score_col].to_numpy(dtype=float)
            pr_auc = float(average_precision_score(y, scores)) if len(np.unique(y)) == 2 else None
            roc_auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None
            method_result = {
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "precision_at_5pct_monthly": monthly_capacity_precision(valid, "repeat_target", score_col, 0.05),
                "precision_at_10pct_monthly": monthly_capacity_precision(valid, "repeat_target", score_col, 0.10),
                "precision_at_20pct_monthly": monthly_capacity_precision(valid, "repeat_target", score_col, 0.20),
                "customer_cluster_bootstrap_pr_auc_ci95": cluster_bootstrap_pr_auc(
                    valid, "repeat_target", score_col, n_bootstrap
                ) if len(np.unique(y)) == 2 else {"lower_95": None, "upper_95": None, "valid_replicates": 0},
            }
            segment_result["methods"][method] = method_result

            for month, cohort in valid.groupby("snapshot_date", sort=True):
                cohort_y = cohort["repeat_target"].to_numpy(dtype=int)
                cohort_scores = cohort[score_col].to_numpy(dtype=float)
                monthly_rows.append({
                    "segment": segment_name,
                    "snapshot_month": str(month.date()),
                    "method": method,
                    "rows": int(len(cohort)),
                    "customers": int(cohort["customer_unique_id"].nunique()),
                    "positive_events": int(cohort_y.sum()),
                    "positive_prevalence": float(cohort_y.mean()),
                    "pr_auc": float(average_precision_score(cohort_y, cohort_scores))
                        if len(np.unique(cohort_y)) == 2 else None,
                    "precision_at_5pct": precision_at_capacity(cohort_y, cohort_scores, 0.05),
                    "precision_at_10pct": precision_at_capacity(cohort_y, cohort_scores, 0.10),
                    "precision_at_20pct": precision_at_capacity(cohort_y, cohort_scores, 0.20),
                })
        overall["segments"][segment_name] = segment_result
    return pd.DataFrame(monthly_rows), overall


def load_frozen_holdout() -> pd.DataFrame:
    if not DATA_PATH.exists() or not PREDICTIONS_PATH.exists():
        raise SystemExit(
            "Missing frozen holdout inputs. Rebuild data only if it is the same "
            "version used to produce models/test_predictions.parquet; do not "
            "retrain or retune against the final holdout."
        )
    data = pd.read_parquet(DATA_PATH)
    predictions = pd.read_parquet(PREDICTIONS_PATH)
    for frame in (data, predictions):
        frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce").dt.normalize()
    if data.duplicated(KEYS).any() or predictions.duplicated(KEYS).any():
        raise SystemExit("Duplicate customer/snapshot keys found in frozen holdout inputs.")
    features = [
        "customer_unique_id", "snapshot_date", "churned",
        "recency_days", "orders_180d", "lifetime_delivered_orders",
    ]
    merged = predictions.merge(
        data[features], on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    if not merged["_merge"].eq("both").all():
        raise SystemExit("Frozen predictions do not align one-to-one with the saved feature dataset.")
    if not merged["actual_churned"].astype(int).eq(merged["churned"].astype(int)).all():
        raise SystemExit("Prediction labels do not match the saved dataset; refusing mixed-version analysis.")
    merged = merged.drop(columns=["_merge"])
    merged["recency_score"] = -merged["recency_days"].fillna(merged["recency_days"].max())
    merged["recent_frequency_score"] = merged["orders_180d"].fillna(0)
    merged["lifetime_frequency_score"] = merged["lifetime_delivered_orders"].fillna(0)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be positive.")
    frame = load_frozen_holdout()
    monthly, overall = build_diagnostics(frame, n_bootstrap=args.bootstrap)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly_path = OUTPUT_DIR / "repeat_purchase_monthly_baseline_diagnostics.csv"
    summary_path = OUTPUT_DIR / "repeat_purchase_baseline_diagnostics.json"
    monthly.to_csv(monthly_path, index=False)
    summary_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print("Frozen-holdout monthly baseline diagnostics")
    print(monthly.to_string(index=False))
    print("\nOverall diagnostics")
    print(json.dumps(overall, indent=2))
    print(f"\nSaved: {monthly_path}")
    print(f"Saved: {summary_path}")
    print("Diagnostic only: do not use this report to tune the frozen holdout.")


if __name__ == "__main__":
    main()
