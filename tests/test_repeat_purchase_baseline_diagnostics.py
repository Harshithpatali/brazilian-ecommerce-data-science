import numpy as np
import pandas as pd
import pytest

from scripts.analyze_repeat_purchase_baselines import (
    build_diagnostics,
    precision_at_capacity,
)


def test_precision_at_capacity_selects_highest_scored_customers():
    y = np.array([0, 1, 1, 0])
    scores = np.array([0.1, 0.9, 0.8, 0.2])
    assert precision_at_capacity(y, scores, 0.5) == 1.0


def test_precision_at_capacity_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        precision_at_capacity(np.array([0, 1]), np.array([0.2, 0.8]), 1.0)


def test_monthly_diagnostics_reports_model_and_frequency_baselines():
    frame = pd.DataFrame({
        "customer_unique_id": ["a", "b", "c", "d", "a", "b", "c", "d"],
        "snapshot_date": pd.to_datetime([
            "2018-01-01", "2018-01-01", "2018-01-01", "2018-01-01",
            "2018-02-01", "2018-02-01", "2018-02-01", "2018-02-01",
        ]),
        "actual_churned": [0, 1, 0, 1, 1, 0, 1, 0],
        "repeat_purchase_probability": [0.9, 0.1, 0.8, 0.2, 0.1, 0.9, 0.2, 0.8],
        "seen_in_training_or_validation": [True, True, False, False, True, True, False, False],
        "recency_score": [4, 1, 3, 2, 1, 4, 2, 3],
        "recent_frequency_score": [4, 1, 3, 2, 1, 4, 2, 3],
        "lifetime_frequency_score": [4, 1, 3, 2, 1, 4, 2, 3],
    })
    monthly, summary = build_diagnostics(frame, n_bootstrap=20)
    assert set(monthly["method"]) == {
        "model", "recency_only", "recent_frequency_only", "lifetime_frequency_only"
    }
    assert set(monthly["segment"]) == {"all", "known_customer", "unseen_customer"}
    assert summary["months"] == 2
    assert summary["positive_events"] == 4
