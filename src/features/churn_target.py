from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def is_churned_in_forward_window(
    snapshot_date: str | pd.Timestamp,
    future_delivered_purchase_timestamps: Iterable[str | pd.Timestamp],
    horizon_days: int = 90,
) -> int:
    """Return 0 when any subsequent delivered purchase occurs in the half-open forward window; otherwise return 1. This is repeat-purchase, not strict second-purchase, semantics."""
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    snapshot = pd.Timestamp(snapshot_date)
    if pd.isna(snapshot):
        raise ValueError("snapshot_date must be valid.")
    end = snapshot + pd.Timedelta(horizon_days, unit="D")
    for value in future_delivered_purchase_timestamps:
        if value is None or pd.isna(value):
            continue
        purchase = pd.Timestamp(value)
        if snapshot <= purchase < end:
            return 0
    return 1
