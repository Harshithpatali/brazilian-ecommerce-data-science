# Repeat-Purchase Propensity Methodology

## Prediction question

At each eligible monthly customer snapshot, after the customer has completed at least one delivered order, will the customer complete **at least one subsequent delivered purchase** during the next 90 days?

This is a repeat-purchase propensity problem, not a strict second-purchase prediction and not permanent subscription churn. A customer may already have made multiple delivered purchases before a later snapshot. The target asks whether another delivered purchase occurs after that snapshot.

The SQL column remains named `churned` for compatibility:
- `churned = 0`: at least one subsequent delivered purchase is observed in the forward window (the repeat-purchase event).
- `churned = 1`: no subsequent delivered purchase is observed in that window.

## Cohort entry and snapshot eligibility

- Stable customer identity is `customer_unique_id`.
- The cohort anchor is the customer's first delivered order, selected by earliest `order_delivered_customer_date`, with `order_id` as the tie-breaker.
- Monthly snapshots begin on the first day of the calendar month after that first delivery.
- A customer-month snapshot is retained only if at least one delivered order was purchased and delivered in the trailing 180-day feature window before the snapshot. This is a recently active delivered-customer population, not every customer who has ever purchased.
- Monthly snapshots continue after earlier repeat-purchase events. A later snapshot can therefore predict a third or subsequent delivered purchase.
- The unique dataset grain is `(customer_unique_id, snapshot_date)`.
- A snapshot is retained only when its full 90-day forward label window is covered by the source observation period.

## Target definition and boundary rules

The target interval is the half-open interval `[snapshot_date, snapshot_date + 90 days)`, evaluated using the order purchase timestamp of orders that are eventually marked delivered in the source data.

- `churned = 0` when at least one delivered order for the customer has a purchase timestamp greater than or equal to the snapshot and strictly less than the 90-day upper boundary.
- `churned = 1` when no such delivered order exists.
- A purchase on the snapshot date is inside the window.
- A purchase exactly at `snapshot_date + 90 days` is outside the window.
- The target is not restricted to the customer's second delivered order. Earlier delivered purchases are history; the event is any subsequent delivered purchase in the forward window.
- The SQL full-window maturity rule uses the maximum source `order_purchase_timestamp`. The independent cohort audit checks this assumption against the built dataset.

Future order outcomes are used only to construct the label, never as predictors.

## Point-in-time feature contract

For snapshot date `t`, recent order features use purchase timestamps in `[t - 180 days, t)` and require delivery to have occurred before `t`. The 90-day and 30-day order/revenue counts are nested windows inside the 180-day feature window.

Features include first-delivered-order basket and payment profile; rolling 180-day basket, category, seller and payment behaviour; lifetime delivered-order count; customer tenure; interpurchase-gap statistics; recency; revenue; delivery delay; active months; and review scores available only when `review_answer_timestamp < t`.

Every historical purchase and delivery used by these features is strictly before the snapshot. Two orders with identical purchase timestamps are represented by the zero-gap share. Positive-gap statistics remain undefined when there is no positive gap; the fitted pipeline imputes them.

## Cohort and target audit

Run the independent, read-only audit after rebuilding the SQL layer:

```bash
python -m scripts.audit_repeat_purchase_cohort
```

The audit independently ranks first delivered orders, recomputes the forward event using the earliest qualifying future delivered purchase timestamp, checks the half-open 90-day interval and label maturity, and reports how many snapshots already have more than one prior delivered order. That count makes the distinction between second-purchase and subsequent repeat-purchase snapshots measurable. The audit does not train a model or modify database tables.

## Temporal evaluation protocol

- Snapshot dates are split chronologically into training, validation and final test periods.
- A 90-day embargo separates periods so earlier label windows cannot overlap a later partition.
- Expanding-window CV splits unique snapshot dates, not individual rows. Customers from one date remain on the same side of a fold.
- Each CV fold purges training snapshots whose 90-day label windows overlap the validation block.
- Hyperparameters are selected by mean CV average precision (PR-AUC) for the repeat-purchase event (`1 - churned`).
- The final chronological test is evaluated once and is not used for model, calibration or threshold selection.

Repeated customer snapshots are dependent observations. Customer-clustered uncertainty estimates and month-level diagnostics are therefore important.

## Limitations

- Olist is a historical marketplace dataset, not a live production feed.
- Eventual delivery is used retrospectively to define delivered-purchase events; predictors remain restricted to information observable at snapshot time.
- The eligible population excludes snapshots without delivered activity in the trailing 180 days.
- The positive event is rare. Report PR-AUC relative to event prevalence and include simple recency/frequency baselines.
- Predictive propensity is not causal uplift. Olist has no randomized CRM treatment assignment, so a randomized retention experiment is required to measure incremental campaign lift and return on investment.
- The F2 threshold is a technical diagnostic, not a business-optimal contact policy. Real deployment needs campaign budget, intervention cost, minimum precision targets and randomized outcome measurement.
