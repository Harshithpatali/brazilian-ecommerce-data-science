from __future__ import annotations

import numpy as np
import pandas as pd

from research.alternative_analytics.benchmark import (
    binary_metrics,
    chronological_split,
    forecast_metrics,
)


def test_chronological_split_is_ordered_and_purged() -> None:
    dates = pd.Series(pd.date_range("2016-10-01", periods=30, freq="MS"))
    train, validation, test, periods = chronological_split(dates)
    values = dates.dt.normalize()
    validation_start = pd.Timestamp(periods["validation_start"])
    test_start = pd.Timestamp(periods["test_start"])
    assert values.iloc[train].max() + pd.Timedelta(90, unit="D") <= validation_start
    assert values.iloc[validation].min() >= validation_start
    assert values.iloc[validation].max() + pd.Timedelta(90, unit="D") <= test_start
    assert values.iloc[test].min() == test_start


def test_binary_metrics_reports_monthly_capacity_and_ranking() -> None:
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    dates = pd.Series(pd.to_datetime([
        "2018-01-01", "2018-01-01", "2018-01-01", "2018-01-01",
        "2018-02-01", "2018-02-01", "2018-02-01", "2018-02-01",
    ]))
    result = binary_metrics(y, scores, dates)
    assert result["pr_auc"] > 0.0
    assert result["roc_auc"] > 0.0
    assert result["precision_at_5pct"] == 0.5
    assert result["selected_at_5pct"] == 2


def test_forecast_metrics_are_zero_for_perfect_predictions() -> None:
    y = np.array([100.0, 120.0, 95.0, 130.0])
    metrics = forecast_metrics(y, y.copy(), scale=10.0)
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["wape_pct"] == 0.0
    assert metrics["smape_pct"] == 0.0
    assert metrics["mase"] == 0.0
