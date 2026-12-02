"""Read-only independent audit of the repeat-purchase cohort and 90-day target."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.database.io import query_to_dataframe

AUDIT_SQL = """
WITH ranked_first_orders AS (
    SELECT customer_unique_id, order_id,
           ROW_NUMBER() OVER (PARTITION BY customer_unique_id
             ORDER BY order_delivered_customer_date, order_id) AS delivered_order_rank
    FROM ml.delivered_orders
), expected_first_orders AS (
    SELECT customer_unique_id, order_id FROM ranked_first_orders
    WHERE delivered_order_rank = 1
), first_order_audit AS (
    SELECT COUNT(*) AS first_order_selection_mismatches
    FROM ml.first_delivered_orders selected
    FULL OUTER JOIN expected_first_orders expected
      ON expected.customer_unique_id = selected.customer_unique_id
    WHERE selected.first_order_id IS DISTINCT FROM expected.order_id
), source_end AS (
    SELECT MAX(order_purchase_timestamp) AS max_observed_purchase_timestamp
    FROM analytics.order_level WHERE order_purchase_timestamp IS NOT NULL
), snapshot_audit AS (
    SELECT dataset.customer_unique_id, dataset.snapshot_date, dataset.churned,
           first_order.first_delivery_timestamp,
           COALESCE(prior.prior_delivered_orders, 0) AS prior_delivered_orders,
           future.first_future_purchase_timestamp,
           source_end.max_observed_purchase_timestamp
    FROM ml.customer_churn_dataset dataset
    JOIN ml.first_delivered_orders first_order
      ON first_order.customer_unique_id = dataset.customer_unique_id
    CROSS JOIN source_end
    LEFT JOIN LATERAL (
        SELECT COUNT(*)::integer AS prior_delivered_orders
        FROM ml.delivered_orders prior
        WHERE prior.customer_unique_id = dataset.customer_unique_id
          AND prior.order_purchase_timestamp < dataset.snapshot_date
          AND prior.order_delivered_customer_date < dataset.snapshot_date
    ) prior ON TRUE
    LEFT JOIN LATERAL (
        SELECT MIN(future_order.order_purchase_timestamp) AS first_future_purchase_timestamp
        FROM ml.delivered_orders future_order
        WHERE future_order.customer_unique_id = dataset.customer_unique_id
          AND future_order.order_purchase_timestamp >= dataset.snapshot_date
          AND future_order.order_purchase_timestamp < dataset.snapshot_date + INTERVAL '90 days'
    ) future ON TRUE
)
SELECT COUNT(*)::bigint AS snapshot_rows,
       COUNT(DISTINCT customer_unique_id)::bigint AS unique_customers,
       MIN(snapshot_date) AS first_snapshot_date,
       MAX(snapshot_date) AS last_snapshot_date,
       SUM((churned = 0)::integer)::bigint AS repeat_purchase_snapshot_rows,
       COUNT(*) FILTER (WHERE prior_delivered_orders > 1)::bigint
           AS snapshots_after_prior_repeat_purchase,
       COUNT(DISTINCT customer_unique_id) FILTER (WHERE prior_delivered_orders > 1)::bigint
           AS customers_with_snapshots_after_prior_repeat_purchase,
       COUNT(*) FILTER (WHERE prior_delivered_orders = 0)::bigint
           AS snapshots_without_prior_delivered_order,
       COUNT(*) FILTER (WHERE first_delivery_timestamp >= snapshot_date)::bigint
           AS snapshots_not_after_first_delivery,
       COUNT(*) FILTER (WHERE churned IS DISTINCT FROM
           CASE WHEN first_future_purchase_timestamp IS NULL THEN 1 ELSE 0 END)::bigint
           AS target_mismatches,
       COUNT(*) FILTER (WHERE snapshot_date + INTERVAL '90 days' >
           max_observed_purchase_timestamp)::bigint AS incomplete_label_windows,
       COUNT(*) FILTER (WHERE first_future_purchase_timestamp = snapshot_date)::bigint
           AS repeat_events_on_snapshot_date,
       (SELECT first_order_selection_mismatches FROM first_order_audit)
           AS first_order_selection_mismatches
FROM snapshot_audit;
"""

ZERO_REQUIRED = (
    "first_order_selection_mismatches",
    "snapshots_without_prior_delivered_order",
    "snapshots_not_after_first_delivery",
    "target_mismatches",
    "incomplete_label_windows",
)

def main() -> None:
    result = query_to_dataframe(AUDIT_SQL)
    if result.empty:
        raise SystemExit("Repeat-purchase cohort audit returned no summary row.")
    summary = result.iloc[0].to_dict()
    print("Independent repeat-purchase cohort audit")
    print(result.to_string(index=False))
    failures = {name: int(summary[name]) for name in ZERO_REQUIRED
                if summary.get(name) is None or int(summary[name]) != 0}
    if failures:
        raise SystemExit(f"Repeat-purchase cohort audit failed: {failures}")
    print("\nAudit passed. snapshots_after_prior_repeat_purchase is descriptive;")
    print("it confirms this is subsequent repeat-purchase propensity, not a strict")
    print("second-delivered-purchase model.")

if __name__ == "__main__":
    main()
