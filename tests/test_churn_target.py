import pandas as pd
import pytest

from src.features.churn_target import is_churned_in_forward_window


def test_subsequent_delivered_purchase_inside_90_day_window_is_repeat_event():
    snapshot = pd.Timestamp("2018-01-01")
    assert is_churned_in_forward_window(
        snapshot, [snapshot + pd.Timedelta(89, unit="D") + pd.Timedelta(23, unit="h")]
    ) == 0


def test_subsequent_purchase_on_snapshot_date_is_inside_window():
    assert is_churned_in_forward_window(
        "2018-01-01", ["2018-01-01 08:00:00"]
    ) == 0


def test_purchase_exactly_at_90_day_boundary_is_outside_repeat_window():
    snapshot = pd.Timestamp("2018-01-01")
    assert is_churned_in_forward_window(
        snapshot, [snapshot + pd.Timedelta(90, unit="D")]
    ) == 1


def test_purchase_before_snapshot_does_not_count_as_subsequent_repeat_event():
    assert is_churned_in_forward_window(
        "2018-01-01", ["2017-12-31 23:59:59"]
    ) == 1


def test_no_future_purchase_means_churned():
    assert is_churned_in_forward_window("2018-01-01", []) == 1


def test_null_future_timestamps_are_ignored():
    assert is_churned_in_forward_window("2018-01-01", [None, pd.NaT]) == 1


def test_horizon_must_be_positive():
    with pytest.raises(ValueError):
        is_churned_in_forward_window("2018-01-01", [], horizon_days=0)


def test_any_subsequent_delivered_purchase_qualifies_not_only_second_order():
    # Earlier delivered purchases are history; the forward event is any later purchase.
    snapshot = pd.Timestamp("2018-04-01")
    earlier_delivered_orders = [pd.Timestamp("2018-01-05"), pd.Timestamp("2018-02-10")]
    future_delivered_orders = [pd.Timestamp("2018-05-12")]
    assert max(earlier_delivered_orders) < snapshot
    assert is_churned_in_forward_window(snapshot, future_delivered_orders) == 0
