from __future__ import annotations

import numpy as np
import pandas as pd

from research.original_olist_benchmarks.run_benchmarks import (
    LATE_CAT,
    LATE_LOG_NUM,
    LATE_OTHER_NUM,
    add_late_target,
    build_repeat_dataset,
    calibration_diagnostics,
    apply_platt_calibrator,
    fit_platt_calibrator,
    validate_external_late_frame,
    purged_split,
    top_k,
)


def test_purged_split_has_full_forward_label_embargo() -> None:
    frame = pd.DataFrame({"timestamp": pd.date_range("2016-10-01", periods=100, freq="7D")})
    train, val, test, meta = purged_split(frame, "timestamp")
    dates = frame["timestamp"]
    h = pd.Timedelta(90, unit="D")
    assert dates.iloc[train].max() + h <= dates.iloc[val].min()
    assert dates.iloc[val].max() + h <= dates.iloc[test].min()
    assert meta["embargo_days"] == 90


def test_purged_split_keeps_all_partitions_on_shortened_eligible_timeline() -> None:
    # 240 two-day observations span 478 days. The former 70/85 boundaries
    # left less than the 90-day embargo for validation and produced an empty
    # partition. Wider boundaries must retain all three chronological sets.
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2017-01-01", periods=240, freq="2D")
    })

    train, val, test, meta = purged_split(frame, "timestamp")
    dates = frame["timestamp"]
    horizon = pd.Timedelta(90, unit="D")

    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert dates.iloc[train].max() + horizon <= dates.iloc[val].min()
    assert dates.iloc[val].max() + horizon <= dates.iloc[test].min()
    assert meta["embargo_days"] == 90


def test_top_k_metrics_counts_events_and_lift() -> None:
    y = np.asarray([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.asarray([.99, .95, .90, .85, .80, .70, .60, .50, .40, .30])
    result = top_k(y, scores)
    top10 = next(row for row in result if row["fraction"] == .10)
    assert top10["selected"] == 1
    assert top10["events_captured"] == 1
    assert top10["precision"] == 1.0


def test_repeat_dataset_uses_valid_next_order_after_first_delivery() -> None:
    df = pd.DataFrame([
        ["a","a-first","delivered","2018-01-01","2018-01-05"],
        ["a","a-before-delivery","delivered","2018-01-03","2018-01-04"],
        ["a","a-next","processing","2018-01-25",None],
        ["b","b-first","delivered","2018-01-02","2018-01-06"],
        ["b","b-cancelled","canceled","2018-01-20",None],
    ], columns=["customer_unique_id","order_id","order_status","order_purchase_timestamp","order_delivered_customer_date"])
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_delivered_customer_date"] = pd.to_datetime(df["order_delivered_customer_date"])
    # A long source end gives both first orders a complete 90-day follow-up window.
    later = pd.DataFrame([{
        "customer_unique_id":"c","order_id":"later-end","order_status":"delivered",
        "order_purchase_timestamp":pd.Timestamp("2018-07-01"),
        "order_delivered_customer_date":pd.Timestamp("2018-07-05"),
    }])
    base_cols = df.columns
    df = pd.concat([df,later],ignore_index=True)
    result = build_repeat_dataset(df)
    labels = dict(zip(result["customer_unique_id"],result["repeat_target"]))
    assert labels["a"] == 1
    assert labels["b"] == 0


def test_repeat_dataset_preserves_labels_when_delivery_timestamps_tie() -> None:
    rows = []
    for i in reversed(range(10)):
        customer = f"customer-{i:02d}"
        rows.append([
            customer, f"{customer}-first", "delivered",
            pd.Timestamp("2018-01-01") + pd.Timedelta(i, unit="D"),
            pd.Timestamp("2018-01-20"),
        ])
        if i % 2 == 0:
            rows.append([
                customer, f"{customer}-repeat", "processing",
                pd.Timestamp("2018-02-01") + pd.Timedelta(i, unit="D"),
                pd.NaT,
            ])

    # Extend the source window beyond 90 days without adding another eligible
    # first-order observation.
    rows.append([
        "source-end", "source-end-order", "delivered",
        pd.Timestamp("2018-07-01"), pd.Timestamp("2018-07-05"),
    ])
    frame = pd.DataFrame(
        rows,
        columns=[
            "customer_unique_id", "order_id", "order_status",
            "order_purchase_timestamp", "order_delivered_customer_date",
        ],
    )

    result = build_repeat_dataset(frame)
    labels = result.set_index("customer_unique_id")["repeat_target"].to_dict()

    assert len(result.loc[result["prediction_timestamp"].eq(pd.Timestamp("2018-01-20"))]) == 10
    for i in range(10):
        assert labels[f"customer-{i:02d}"] == int(i % 2 == 0)


def test_late_target_compares_calendar_days_not_time_of_day() -> None:
    frame = pd.DataFrame({
        "order_delivered_customer_date": pd.to_datetime([
            "2018-04-10 16:30:00", "2018-04-11 00:00:00"
        ]),
        "order_estimated_delivery_date": pd.to_datetime([
            "2018-04-10 00:00:00", "2018-04-10 00:00:00"
        ]),
    })
    assert add_late_target(frame).tolist() == [0, 1]



def test_late_delivery_predictors_exclude_post_outcome_fields() -> None:
    predictors = set(LATE_CAT + LATE_LOG_NUM + LATE_OTHER_NUM)
    forbidden = {
        "order_delivered_customer_date",
        "order_delivered_carrier_date",
        "delivery_days",
        "carrier_to_customer_days",
        "delivery_variance_days",
        "is_late_delivery",
        "review_score",
        "review_answer_timestamp",
    }
    assert predictors.isdisjoint(forbidden)
    assert "promised_days_from_approval" in predictors
    assert "approval_lag_hours" in predictors


def test_calibration_diagnostics_reports_reliability_and_prevalence_reference() -> None:
    y = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    result = calibration_diagnostics(y, scores, n_bins=4)

    assert result["expected_calibration_error"] >= 0
    assert result["brier_score"] < result["prevalence_reference_brier_score"]
    assert result["brier_skill_vs_prevalence"] > 0
    assert len(result["equal_frequency_bins"]) == 4


def test_platt_calibrator_returns_finite_probabilities_and_parameters() -> None:
    rng = np.random.default_rng(17)
    latent = rng.normal(size=5000)
    true_probability = 1.0 / (1.0 + np.exp(-(-2.0 + 0.9 * latent)))
    y = rng.binomial(1, true_probability)
    # Deliberately overconfident raw scores; calibration must learn only from
    # this supplied calibration partition.
    raw = 1.0 / (1.0 + np.exp(-2.5 * latent))
    params = fit_platt_calibrator(y, raw)
    calibrated = apply_platt_calibrator(raw, params)

    assert params["method"].startswith("Platt")
    assert params["fit_rows"] == len(y)
    assert np.isfinite(calibrated).all()
    assert ((calibrated > 0) & (calibrated < 1)).all()
    assert calibrated.min() < raw.min() or calibrated.max() > raw.max()


def test_external_validation_rejects_same_era_olist_rows_but_allows_missing_features() -> None:
    row = {column: 1.0 for column in LATE_CAT + LATE_LOG_NUM + LATE_OTHER_NUM}
    row.update({
        "order_purchase_timestamp": "2019-01-02",
        "order_delivered_customer_date": "2019-01-12",
        "order_estimated_delivery_date": "2019-01-10",
        "order_status": "delivered",
    })
    row["customer_state"] = "SP"
    row["any_seller_state"] = "RJ"
    row["primary_product_category"] = "health_beauty"
    row["mean_distance_km"] = np.nan
    accepted = validate_external_late_frame(pd.DataFrame([row]))
    assert len(accepted) == 1

    row["order_purchase_timestamp"] = "2018-08-15"
    import pytest
    with pytest.raises(ValueError, match="must start on or after"):
        validate_external_late_frame(pd.DataFrame([row]))
