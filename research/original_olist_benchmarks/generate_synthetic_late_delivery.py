from __future__ import annotations

"""Generate clearly labelled synthetic orders and stress-test late-delivery models.

This is a controlled simulation, not real external evidence. It intentionally
contains stable, prevalence-shift, covariate-drift, and concept-drift periods.
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "original_olist_benchmarks"
SEED = 20261210
LATE_CAT = ["customer_state", "any_seller_state", "primary_product_category"]
LATE_LOG_NUM = [
    "total_price", "seller_count", "total_freight", "item_count",
    "distinct_product_count", "total_product_volume_cm3", "approval_lag_hours",
    "freight_to_price_ratio", "mean_product_weight_g", "max_product_weight_g",
    "mean_distance_km", "max_distance_km", "promised_days_from_approval",
]
LATE_OTHER_NUM = [
    "purchase_weekday", "purchase_hour", "same_state_item_share",
    "mean_distance_was_missing", "max_distance_was_missing",
]
FEATURES = LATE_CAT + LATE_LOG_NUM + LATE_OTHER_NUM
SCENARIOS = ("stable", "prevalence_shift", "covariate_drift", "concept_drift")
STATES = np.array(["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "GO"])
CATEGORIES = np.array([
    "bed_bath_table", "health_beauty", "sports_leisure", "furniture_decor",
    "watches_gifts", "housewares", "computers", "toys", "telephony",
    "fashion", "auto", "other",
])


def _l1_logistic() -> LogisticRegression:
    if Version(sklearn.__version__) >= Version("1.10"):
        return LogisticRegression(
            alpha=1 / 0.15728326259078687, l1_ratio=1.0,
            solver="auto", max_iter=3000, random_state=SEED,
        )
    return LogisticRegression(
        C=0.15728326259078687, penalty="l1", solver="liblinear",
        max_iter=3000, random_state=SEED,
    )


def generate_rows(
    n: int, seed: int, scenario: str, date_start: str
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate approval-time predictors and delivery timestamps with known labels."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown synthetic scenario: {scenario}")
    rng = np.random.default_rng(seed)
    state_p = (
        [0.20, 0.15, 0.13, 0.11, 0.10, 0.09, 0.11, 0.11]
        if scenario in {"covariate_drift", "concept_drift"}
        else [0.32, 0.13, 0.12, 0.09, 0.08, 0.07, 0.09, 0.10]
    )
    customer_state = rng.choice(STATES, n, p=state_p)
    mismatch = rng.binomial(1, 0.52 if scenario != "stable" else 0.43, n)
    seller_state = customer_state.copy()
    for idx in np.flatnonzero(mismatch):
        seller_state[idx] = rng.choice(STATES[STATES != customer_state[idx]])
    category_p = (
        [0.10, 0.10, 0.09, 0.17, 0.08, 0.12, 0.08, 0.08, 0.06, 0.04, 0.04, 0.04]
        if scenario in {"covariate_drift", "concept_drift"}
        else [0.15, 0.13, 0.12, 0.11, 0.10, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03]
    )
    category = rng.choice(CATEGORIES, n, p=category_p)
    purchase_time = pd.Timestamp(date_start) + pd.to_timedelta(
        rng.integers(0, 75 * 24, n), unit="h"
    )
    weekday = purchase_time.dayofweek.to_numpy()
    hour = purchase_time.hour.to_numpy()
    weekend = (weekday >= 5).astype(int)

    item_count = rng.poisson(1.3, n) + 1
    seller_count = np.minimum(5, 1 + rng.poisson(0.35, n))
    total_price = rng.lognormal(4.0, 0.85, n)
    freight_ratio = np.clip(rng.lognormal(-2.4, 0.55, n), 0.02, 1.5)
    total_freight = total_price * freight_ratio
    distance = np.clip(rng.lognormal(4.2, 0.85, n), 5, 3500)
    if scenario in {"covariate_drift", "concept_drift"}:
        distance = np.clip(distance * 1.25, 5, 4500)
    promised_days = np.clip(
        rng.normal(12 if scenario == "covariate_drift" else 15, 5, n), 2, 40
    )
    approval_hours = np.clip(rng.lognormal(1.8, 0.8, n), 0, 120)
    same_state = np.clip(1 - mismatch + rng.normal(0, 0.06, n), 0, 1)
    risky_category = np.isin(
        category, ["furniture_decor", "housewares", "computers", "auto"]
    ).astype(float)
    weight = np.clip(rng.lognormal(7.0, 0.8, n), 100, 50000)
    max_weight = weight * np.clip(rng.lognormal(0.2, 0.25, n), 1, 3)
    volume = np.clip(rng.lognormal(8.8, 1.1, n), 100, 1e7)
    distance_missing = rng.binomial(1, 0.07, n)

    features = pd.DataFrame({
        "customer_state": customer_state,
        "any_seller_state": seller_state,
        "primary_product_category": category,
        "total_price": total_price,
        "seller_count": seller_count,
        "total_freight": total_freight,
        "item_count": item_count,
        "distinct_product_count": np.minimum(item_count, rng.poisson(1.1, n) + 1),
        "total_product_volume_cm3": volume,
        "approval_lag_hours": approval_hours,
        "freight_to_price_ratio": freight_ratio,
        "mean_product_weight_g": weight,
        "max_product_weight_g": max_weight,
        "mean_distance_km": np.where(distance_missing == 1, np.nan, distance),
        "max_distance_km": np.where(
            distance_missing == 1, np.nan, distance * rng.uniform(1, 1.5, n)
        ),
        "promised_days_from_approval": promised_days,
        "purchase_weekday": weekday,
        "purchase_hour": hour,
        "same_state_item_share": same_state,
        "mean_distance_was_missing": distance_missing,
        "max_distance_was_missing": distance_missing,
    })

    # Explicit simulated delivery-risk mechanism; later scenarios alter the
    # outcome prevalence, feature distribution, or feature/outcome relationship.
    distance_z = (distance - 100) / 100
    logit = (
        -3.7 + 0.34 * distance_z + 0.65 * (freight_ratio - 0.12)
        + 0.42 * (seller_count - 1) + 0.95 * (1 - same_state)
        + 0.70 * (approval_hours > 24) + 0.55 * weekend
        + 0.62 * risky_category - 0.075 * (promised_days - 15)
        + 0.28 * distance_z * (promised_days < 12)
    )
    if scenario == "prevalence_shift":
        logit += 0.65
    elif scenario == "covariate_drift":
        logit += 0.25 + 0.18 * distance_z
    elif scenario == "concept_drift":
        logit += 0.25 + 0.58 * distance_z + 0.35 * (seller_count > 2)
        logit += 0.065 * (promised_days - 15)
    probability = 1 / (1 + np.exp(-np.clip(logit, -12, 12)))
    target = rng.binomial(1, probability).astype(int)

    approval_time = purchase_time + pd.to_timedelta(approval_hours, unit="h")
    estimated_time = approval_time + pd.to_timedelta(promised_days, unit="D")
    actual_time = estimated_time + pd.to_timedelta(target, unit="D")
    external = features.copy()
    external["order_id"] = [f"SYN-{scenario}-{seed}-{i:06d}" for i in range(n)]
    external["order_status"] = "delivered"
    external["order_purchase_timestamp"] = purchase_time
    external["order_approved_at"] = approval_time
    external["order_estimated_delivery_date"] = estimated_time
    external["order_delivered_customer_date"] = actual_time
    external["synthetic_scenario"] = scenario
    external["synthetic_seed"] = int(seed)
    external["late_target"] = target
    return external, target


def make_preprocessor() -> ColumnTransformer:
    log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=20
        )),
    ])
    return ColumnTransformer([
        ("log_num", log_pipe, LATE_LOG_NUM),
        ("other_num", other_pipe, LATE_OTHER_NUM),
        ("categorical", cat_pipe, LATE_CAT),
    ], sparse_threshold=0.0)


def fit_platt(y: np.ndarray, scores: np.ndarray) -> LogisticRegression:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    if Version(sklearn.__version__) >= Version("1.10"):
        model = LogisticRegression(
            alpha=1e-6, l1_ratio=0.0, solver="auto", max_iter=2000
        )
    else:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    return model.fit(logits, y)


def apply_platt(model: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return model.predict_proba(logits)[:, 1]


def ece(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(scores, kind="stable")
    chunks = np.array_split(order, bins)
    return float(sum(
        len(idx) / len(y) * abs(float(y[idx].mean()) - float(scores[idx].mean()))
        for idx in chunks if len(idx)
    ))


def score_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    k = max(1, int(np.ceil(0.10 * len(y))))
    top = np.argsort(-scores, kind="stable")[:k]
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
        "ece_10_equal_frequency_bins": ece(y, scores),
        "precision_at_10pct": float(y[top].mean()),
        "recall_at_10pct": float(y[top].sum() / max(int(y.sum()), 1)),
    }


def run_benchmark(rows_per_scenario: int = 10000) -> tuple[dict[str, Any], pd.DataFrame]:
    train, y_train = generate_rows(30000, SEED, "stable", "2018-01-01")
    calibration, y_cal = generate_rows(7000, SEED + 1, "stable", "2018-03-01")
    models = {
        "original_l1_logistic_architecture": Pipeline([
            ("pre", make_preprocessor()), ("clf", _l1_logistic()),
        ]),
        "lightgbm_challenger": Pipeline([
            ("pre", make_preprocessor()),
            ("clf", LGBMClassifier(
                objective="binary", n_estimators=500, learning_rate=0.025,
                num_leaves=7, max_depth=3, min_child_samples=100,
                reg_alpha=1.0, reg_lambda=10.0, colsample_bytree=0.85,
                subsample=0.85, subsample_freq=1, class_weight=None,
                n_jobs=2, verbosity=-1, random_state=SEED,
            )),
        ]),
        "hist_gradient_boosting_challenger": Pipeline([
            ("pre", make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=250, max_leaf_nodes=15,
                min_samples_leaf=100, l2_regularization=5,
                early_stopping=False, random_state=SEED,
            )),
        ]),
    }
    fitted: dict[str, Pipeline] = {}
    calibrators: dict[str, LogisticRegression] = {}
    results: dict[str, Any] = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(train[FEATURES], y_train)
        calibration_scores = model.predict_proba(calibration[FEATURES])[:, 1]
        fitted[name] = model
        calibrators[name] = fit_platt(y_cal, calibration_scores)
        results[name] = {
            "fit_seconds": round(time.perf_counter() - started, 3),
            "scenarios": {},
        }

    external_parts = []
    starts = ["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01"]
    for idx, scenario in enumerate(SCENARIOS):
        external, y = generate_rows(
            rows_per_scenario, SEED + 10 + idx, scenario, starts[idx]
        )
        external_parts.append(external)
        for name, model in fitted.items():
            raw = model.predict_proba(external[FEATURES])[:, 1]
            calibrated = apply_platt(calibrators[name], raw)
            results[name]["scenarios"][scenario] = {
                "prevalence": float(y.mean()),
                "raw": score_metrics(y, raw),
                "platt_calibrated": score_metrics(y, calibrated),
            }

    original = results["original_l1_logistic_architecture"]["scenarios"]
    challenger = results["lightgbm_challenger"]["scenarios"]
    comparisons = {}
    pr_wins = brier_wins = 0
    for scenario in SCENARIOS:
        base = original[scenario]["raw"]
        candidate = challenger[scenario]["raw"]
        pr_gain = candidate["pr_auc"] - base["pr_auc"]
        brier_gain = base["brier_score"] - candidate["brier_score"]
        pr_wins += int(pr_gain > 0)
        brier_wins += int(brier_gain > 0)
        comparisons[scenario] = {
            "pr_auc_absolute_gain": float(pr_gain),
            "pr_auc_relative_gain_pct": float(100 * pr_gain / max(base["pr_auc"], 1e-12)),
            "brier_score_reduction": float(brier_gain),
            "lightgbm_wins_pr_auc": bool(pr_gain > 0),
            "lightgbm_wins_brier": bool(brier_gain > 0),
        }
    promoted = pr_wins == len(SCENARIOS) and brier_wins >= 3
    report = {
        "experiment": "synthetic temporal stress test for approval-time late-delivery ranking",
        "data_type": "fully synthetic; generated from an explicit simulated outcome mechanism",
        "seed": SEED,
        "rows_per_scenario": rows_per_scenario,
        "training_rows": int(len(train)),
        "calibration_rows": int(len(calibration)),
        "training_prevalence": float(y_train.mean()),
        "calibration_prevalence": float(y_cal.mean()),
        "scenarios": list(SCENARIOS),
        "models": results,
        "lightgbm_vs_original_logistic": comparisons,
        "synthetic_challenger_promotion_rule": (
            "LightGBM must beat the original L1 logistic architecture in PR-AUC in all four "
            "scenarios and have a lower Brier score in at least three scenarios."
        ),
        "synthetic_challenger_promoted": promoted,
        "model_replacement_decision": (
            "LightGBM wins this synthetic stress test. This does not replace the real-Olist "
            "model: replacement requires the same challenger to pass chronological CV on "
            "actual Olist training data and improve the untouched actual Olist test."
            if promoted else "No synthetic challenger met the promotion rule."
        ),
        "limitations": [
            "The data are generated, not observed external orders.",
            "The known data-generating process may favor models able to learn its nonlinearities.",
            "This evaluates software behavior under controlled simulated shifts, not real-world transportability.",
            "Platt scaling is fitted on stable synthetic calibration data; shifted-period calibration is diagnostic only.",
        ],
    }
    return report, pd.concat(external_parts, ignore_index=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report, external = run_benchmark()
    data_path = OUTPUT / "synthetic_late_delivery_external.csv.gz"
    report_path = OUTPUT / "synthetic_late_delivery_stress_report.json"
    external.to_csv(data_path, index=False, compression="gzip")
    report["external_dataset"] = str(data_path.relative_to(ROOT))
    report["external_rows"] = int(len(external))
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Synthetic dataset: {data_path}")
    print(f"Stress report: {report_path}")


if __name__ == "__main__":
    main()
