"""Training-only, purged temporal diagnostics for repeat-purchase propensity.

All model comparisons use the same expanding-window folds from the training
partition. The validation and final-test partitions are never scored. Customer
cluster bootstrap intervals quantify uncertainty within each validation fold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.churn_features import FEATURE_COLS
from src.models.baselines import UnivariateRepeatPurchaseBaseline
from src.models.train_churn import DATA, chronological_partition_indices, make_date_grouped_splits

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "model_research"
FOLD_OUTPUT = OUTPUT_DIR / "repeat_purchase_ablation_folds.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "repeat_purchase_ablation_summary.csv"
ANCHOR = "lifetime_delivered_orders"
CAPACITIES = (0.05, 0.10, 0.20)


def feature_groups() -> dict[str, list[str]]:
    """Interpretable feature groups; all groups retain the frequency control."""
    prefixes = {
        "first_order_profile": ("first_order_",),
        "recency_frequency": (
            "orders_", "recency_", "customer_tenure", "interpurchase_",
            "recent_vs_", "active_months_", "orders_per_active_month",
        ),
        "transaction_diversity": (
            "avg_items_", "avg_categories_", "avg_sellers_",
            "avg_distinct_products_", "avg_product_diversity_",
            "category_preference_", "dominant_category_",
            "seller_concentration_", "top_seller_", "payment_type_",
            "installment_", "credit_card_", "avg_payment_",
        ),
        "service_review": (
            "avg_review_", "avg_delivery_", "first_order_delivery_",
            "first_order_approval_", "first_order_review_",
        ),
        "revenue_value": ("revenue_", "avg_order_value_", "revenue_per_order"),
    }
    groups = {"lifetime_frequency_only": [ANCHOR]}
    for name, group_prefixes in prefixes.items():
        columns = [column for column in FEATURE_COLS if column.startswith(group_prefixes)]
        groups[f"{name}_plus_lifetime"] = sorted(set([ANCHOR, *columns]))
    groups["full_feature_set"] = list(FEATURE_COLS)
    return groups


def _build_estimator(model_name: str):
    """Fixed, deliberately modest candidates; no fold is used for tuning."""
    if model_name == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=3000,
                solver="lbfgs", random_state=42,
            )),
        ])
    if model_name == "hist_gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=7,
                min_samples_leaf=100, l2_regularization=5.0,
                class_weight="balanced", random_state=42,
            )),
        ])
    if model_name == "lifetime_frequency_only":
        return UnivariateRepeatPurchaseBaseline(
            ANCHOR, direction="higher", transform="log1p"
        )
    raise ValueError(f"Unknown model: {model_name}")


def _repeat_scores(model, X: pd.DataFrame, model_name: str) -> np.ndarray:
    probabilities = model.predict_proba(X)
    # The fitted classifiers learn SQL churned=1; repeat purchase is churned=0.
    return probabilities[:, 0] if model_name == "lifetime_frequency_only" else 1.0 - probabilities[:, 1]


def capacity_metrics(frame: pd.DataFrame, target: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Aggregate monthly top-k selection; each snapshot month gets its own cap."""
    scored = frame[["snapshot_date"]].copy()
    scored["target"] = np.asarray(target, dtype=int)
    scored["score"] = np.asarray(scores, dtype=float)
    selected_events = {capacity: 0 for capacity in CAPACITIES}
    selected_rows = {capacity: 0 for capacity in CAPACITIES}
    total_events = int(scored["target"].sum())
    for _, cohort in scored.groupby("snapshot_date", sort=True):
        n = max(1, int(np.ceil(len(cohort) * max(CAPACITIES))))
        order = np.argsort(-cohort["score"].to_numpy(), kind="mergesort")
        for capacity in CAPACITIES:
            take = max(1, int(np.ceil(len(cohort) * capacity)))
            chosen = cohort.iloc[order[:take]]
            selected_events[capacity] += int(chosen["target"].sum())
            selected_rows[capacity] += len(chosen)
    result: dict[str, float] = {}
    for capacity in CAPACITIES:
        suffix = f"{int(capacity * 100)}pct"
        result[f"precision_{suffix}"] = (
            selected_events[capacity] / selected_rows[capacity]
            if selected_rows[capacity] else float("nan")
        )
        result[f"recall_{suffix}"] = (
            selected_events[capacity] / total_events
            if total_events else float("nan")
        )
    return result


def _bootstrap_metrics(
    frame: pd.DataFrame,
    target: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float | int]:
    """Customer-cluster bootstrap, preserving all snapshots for sampled IDs."""
    data = frame[["customer_unique_id", "snapshot_date"]].copy().reset_index(drop=True)
    data["target"] = np.asarray(target, dtype=int)
    data["score"] = np.asarray(scores, dtype=float)
    customers = data["customer_unique_id"].astype(str).unique()
    if len(customers) < 2:
        return {"valid_replicates": 0}
    groups = {
        customer: data.loc[data["customer_unique_id"].astype(str).eq(customer)]
        for customer in customers
    }
    rng = np.random.default_rng(seed)
    names = ["pr_auc", *capacity_metrics(data, target, scores).keys()]
    values: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_bootstrap):
        sampled_ids = rng.choice(customers, size=len(customers), replace=True)
        sample = pd.concat([groups[customer] for customer in sampled_ids], ignore_index=True)
        y = sample["target"].to_numpy(dtype=int)
        p = sample["score"].to_numpy(dtype=float)
        if len(np.unique(y)) != 2:
            continue
        values["pr_auc"].append(float(average_precision_score(y, p)))
        cap = capacity_metrics(sample, y, p)
        for name, value in cap.items():
            values[name].append(float(value))
    output: dict[str, float | int] = {
        "valid_replicates": min((len(v) for v in values.values()), default=0)
    }
    for name, samples in values.items():
        if samples:
            low, high = np.quantile(samples, [0.025, 0.975])
            output[f"{name}_ci95_low"] = float(low)
            output[f"{name}_ci95_high"] = float(high)
        else:
            output[f"{name}_ci95_low"] = float("nan")
            output[f"{name}_ci95_high"] = float("nan")
    return output


def run(n_bootstrap: int = 200, seed: int = 20261210) -> tuple[pd.DataFrame, pd.DataFrame]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    if not DATA.exists():
        raise SystemExit(
            "Missing data/ml/customer_churn_dataset.parquet. Rebuild the SQL "
            "feature table only from the verified source snapshot before running."
        )
    frame = pd.read_parquet(DATA)
    required = {"customer_unique_id", "snapshot_date", "churned", *FEATURE_COLS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    frame = frame.dropna(subset=["customer_unique_id", "snapshot_date", "churned"]).copy()
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce").dt.normalize()
    frame = frame.dropna(subset=["snapshot_date"]).sort_values("snapshot_date").reset_index(drop=True)
    frame["churned"] = frame["churned"].astype(int)
    if not frame["churned"].isin([0, 1]).all():
        raise SystemExit("churned must contain only binary 0/1 labels.")

    train_idx, _, _, periods = chronological_partition_indices(frame["snapshot_date"])
    train = frame.iloc[train_idx].reset_index(drop=True)
    y_churned = train["churned"].astype(int)
    y_repeat = 1 - y_churned.to_numpy()
    dates = train["snapshot_date"]
    folds = make_date_grouped_splits(
        dates, y=y_churned, n_splits=min(4, dates.dt.normalize().nunique() - 5),
        min_train_repeat_events=10, min_validation_repeat_events=5,
    )

    rows: list[dict[str, object]] = []
    for group_name, columns in feature_groups().items():
        for model_name in ("lifetime_frequency_only", "logistic_regression", "hist_gradient_boosting"):
            if model_name == "lifetime_frequency_only" and columns != [ANCHOR]:
                continue
            if model_name != "lifetime_frequency_only" and group_name == "lifetime_frequency_only":
                continue
            for fold_number, (fit_idx, validation_idx) in enumerate(folds, start=1):
                X_fit = train.iloc[fit_idx][columns]
                X_validation = train.iloc[validation_idx][columns]
                y_fit = y_churned.iloc[fit_idx]
                y_validation = 1 - y_churned.iloc[validation_idx].to_numpy()
                model = _build_estimator(model_name)
                model.fit(X_fit, y_fit)
                scores = _repeat_scores(model, X_validation, model_name)
                validation_frame = train.iloc[validation_idx][
                    ["customer_unique_id", "snapshot_date"]
                ].copy()
                ap = float(average_precision_score(y_validation, scores))
                cap = capacity_metrics(validation_frame, y_validation, scores)
                boot = _bootstrap_metrics(
                    validation_frame, y_validation, scores,
                    n_bootstrap=n_bootstrap,
                    seed=seed + fold_number + len(rows),
                )
                row: dict[str, object] = {
                    "feature_group": group_name,
                    "feature_count": len(columns),
                    "model": model_name,
                    "fold": fold_number,
                    "train_rows": int(len(fit_idx)),
                    "validation_rows": int(len(validation_idx)),
                    "validation_customers": int(validation_frame["customer_unique_id"].nunique()),
                    "validation_repeat_events": int(y_validation.sum()),
                    "validation_repeat_prevalence": float(y_validation.mean()),
                    "fold_pr_auc": ap,
                    "train_start": str(train.iloc[fit_idx]["snapshot_date"].min().date()),
                    "train_end": str(train.iloc[fit_idx]["snapshot_date"].max().date()),
                    "validation_start": str(validation_frame["snapshot_date"].min().date()),
                    "validation_end": str(validation_frame["snapshot_date"].max().date()),
                    "label_horizon_embargo_days": 90,
                    "validation_and_test_partitions_used": False,
                }
                row.update(cap)
                row.update(boot)
                if model_name == "lifetime_frequency_only":
                    row["baseline_train_center"] = float(model.center_)
                    row["baseline_train_scale"] = float(model.scale_)
                rows.append(row)
                print(
                    f"{group_name} | {model_name} | fold {fold_number} | "
                    f"PR-AUC={ap:.6f} | P@10={cap['precision_10pct']:.4%} | "
                    f"R@10={cap['recall_10pct']:.4%}"
                )

    fold_results = pd.DataFrame(rows).sort_values(["feature_group", "model", "fold"])
    metric_columns = [
        "fold_pr_auc", "precision_5pct", "recall_5pct",
        "precision_10pct", "recall_10pct", "precision_20pct", "recall_20pct",
    ]
    grouped = fold_results.groupby(["feature_group", "feature_count", "model"], as_index=False)
    summary = grouped[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(str(part) for part in column if part != "")
        if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    summary["folds"] = len(folds)
    summary["training_partition_only"] = True
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(FOLD_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)
    print("\nFold-level results:")
    print(fold_results.to_string(index=False))
    print("\nAcross-fold summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved: {FOLD_OUTPUT}")
    print(f"Saved: {SUMMARY_OUTPUT}")
    print(
        "Research diagnostic only. The validation and final-test partitions were "
        "not scored; do not use these results to claim production eligibility."
    )
    return fold_results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    run(n_bootstrap=args.bootstrap, seed=args.seed)
