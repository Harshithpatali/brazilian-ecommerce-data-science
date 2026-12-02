# Project Build Plan

## Phase 1 — Database investigation
Run the SQL under `sql/01_database_investigation`.

## Phase 2 — Data quality
Run the SQL under `sql/02_data_quality` and document the results.

## Phase 3 — Analytical data model
Create `staging`, `analytics`, and `ml` schemas and build order-grain data.

## Phase 4 — Core business analytics
Build revenue, customer, category, seller, delivery and geographic metrics.

## Phase 5 — Customer intelligence
Build RFM segmentation and cohort retention.

## Phase 6 — Statistical analysis
Use Python on analysis-ready SQL outputs. Report hypotheses, effect sizes and uncertainty.

## Phase 7 — Machine learning
Define and audit a point-in-time subsequent repeat-purchase target, then train and compare models against recency/frequency baselines. The SQL field name `churned` is retained for compatibility.

## Phase 8 — Product
Generate dashboard datasets and run Streamlit.

## Phase 9 — Portfolio
Add screenshots, final findings, SQL examples, model metrics and business recommendations to the README.
