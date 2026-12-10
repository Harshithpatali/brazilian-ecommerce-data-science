from __future__ import annotations

import numpy as np
import pandas as pd

from research.original_olist_benchmarks.generate_synthetic_late_delivery import (
    FEATURES,
    generate_rows,
)


def test_synthetic_delivery_labels_match_actual_and_promised_calendar_dates() -> None:
    frame, target = generate_rows(
        n=2500, seed=101, scenario="stable", date_start="2019-01-01"
    )
    actual = pd.to_datetime(frame["order_delivered_customer_date"]).dt.normalize()
    promised = pd.to_datetime(frame["order_estimated_delivery_date"]).dt.normalize()

    assert np.array_equal(target, (actual > promised).astype(int).to_numpy())
    assert np.array_equal(target, frame["late_target"].to_numpy())
    assert frame["order_status"].eq("delivered").all()
    assert frame["order_purchase_timestamp"].min() >= pd.Timestamp("2018-09-01")
    assert set(FEATURES).issubset(frame.columns)


def test_synthetic_features_exclude_post_outcome_fields() -> None:
    forbidden = {
        "late_target",
        "order_delivered_customer_date",
        "order_delivered_carrier_date",
        "delivery_days",
        "delivery_variance_days",
        "review_score",
    }
    assert set(FEATURES).isdisjoint(forbidden)


def test_synthetic_generator_is_reproducible_and_scenario_tagged() -> None:
    first, first_y = generate_rows(
        n=1000, seed=77, scenario="concept_drift", date_start="2019-10-01"
    )
    second, second_y = generate_rows(
        n=1000, seed=77, scenario="concept_drift", date_start="2019-10-01"
    )

    pd.testing.assert_frame_equal(first, second)
    np.testing.assert_array_equal(first_y, second_y)
    assert first["synthetic_scenario"].eq("concept_drift").all()
