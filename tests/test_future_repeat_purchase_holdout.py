import pandas as pd
import pytest

from scripts.evaluate_future_repeat_purchase_holdout import select_future_holdout


def test_future_holdout_excludes_all_rows_in_historical_test_window():
    frame = pd.DataFrame({
        "customer_unique_id": ["old-a", "old-b"] + [f"future-{i}" for i in range(30)],
        "snapshot_date": pd.to_datetime(
            ["2018-06-01", "2018-07-01"] + ["2018-08-01"] * 15 + ["2018-09-01"] * 15
        ),
        "churned": [0, 1] + [0] * 30,
    })
    future = select_future_holdout(frame, "2018-07-01")
    assert future["snapshot_date"].min() > pd.Timestamp("2018-07-01")
    assert future["snapshot_date"].nunique() == 2
    assert len(future) == 30


def test_future_holdout_fails_when_no_later_period_exists():
    frame = pd.DataFrame({
        "customer_unique_id": ["a", "b"],
        "snapshot_date": pd.to_datetime(["2018-06-01", "2018-07-01"]),
        "churned": [0, 1],
    })
    with pytest.raises(ValueError, match="No matured snapshots exist"):
        select_future_holdout(frame, "2018-07-01")


def test_future_holdout_requires_multiple_months_and_minimum_event_support():
    frame = pd.DataFrame({
        "customer_unique_id": [f"c{i}" for i in range(40)],
        "snapshot_date": pd.to_datetime(["2018-08-01"] * 40),
        "churned": [0] * 30 + [1] * 10,
    })
    with pytest.raises(ValueError, match="At least two later monthly"):
        select_future_holdout(frame, "2018-07-01")
