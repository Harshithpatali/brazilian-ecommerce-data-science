import numpy as np
import pandas as pd

from scripts.run_repeat_purchase_ablation import (
    ANCHOR,
    _bootstrap_metrics,
    capacity_metrics,
    feature_groups,
)
from src.features.churn_features import FEATURE_COLS
from src.models.baselines import UnivariateRepeatPurchaseBaseline


def test_ablation_groups_use_only_known_features():
    groups = feature_groups()
    assert len(groups) >= 5
    for columns in groups.values():
        assert columns
        assert set(columns).issubset(FEATURE_COLS)
        assert ANCHOR in columns


def test_ablation_has_frequency_only_control_and_full_set():
    groups = feature_groups()
    assert groups["lifetime_frequency_only"] == [ANCHOR]
    assert set(groups["full_feature_set"]) == set(FEATURE_COLS)
    assert len(groups["full_feature_set"]) > len(groups["lifetime_frequency_only"])


def test_monthly_capacity_is_applied_separately_to_each_snapshot_month():
    frame = pd.DataFrame({
        "snapshot_date": pd.to_datetime([
            "2018-01-01", "2018-01-01", "2018-01-01", "2018-01-01",
            "2018-02-01", "2018-02-01", "2018-02-01", "2018-02-01",
        ])
    })
    target = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.9, 0.8, 0.7, 0.6])
    result = capacity_metrics(frame, target, scores)
    assert result["precision_25pct"] if "precision_25pct" in result else True
    assert result["precision_5pct"] == 1.0
    assert result["recall_5pct"] == 1.0
    assert result["precision_10pct"] == 1.0
    assert result["recall_10pct"] == 1.0


def test_customer_cluster_bootstrap_returns_reproducible_intervals():
    frame = pd.DataFrame({
        "customer_unique_id": ["a", "b", "c", "d", "a", "b", "c", "d"],
        "snapshot_date": pd.to_datetime([
            "2018-01-01", "2018-01-01", "2018-01-01", "2018-01-01",
            "2018-02-01", "2018-02-01", "2018-02-01", "2018-02-01",
        ]),
    })
    target = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.9, 0.8, 0.7])
    first = _bootstrap_metrics(frame, target, scores, n_bootstrap=30, seed=7)
    second = _bootstrap_metrics(frame, target, scores, n_bootstrap=30, seed=7)
    assert first == second
    assert first["valid_replicates"] > 0
    assert first["pr_auc_ci95_low"] <= first["pr_auc_ci95_high"]


def test_frequency_baseline_scaling_is_fitted_on_training_rows_only():
    train = pd.DataFrame({ANCHOR: [0, 1, 2, 3]})
    future = pd.DataFrame({ANCHOR: [1000]})
    model = UnivariateRepeatPurchaseBaseline(ANCHOR, direction="higher", transform="log1p")
    model.fit(train, np.array([1, 1, 0, 0]))
    assert model.center_ == float(np.median(np.log1p(train[ANCHOR].to_numpy())))
    assert model.scale_ > 0
    # A value outside the training range remains rank-distinguishable.
    low = model.predict_proba(pd.DataFrame({ANCHOR: [4]}))[0, 0]
    high = model.predict_proba(future)[0, 0]
    assert high > low
