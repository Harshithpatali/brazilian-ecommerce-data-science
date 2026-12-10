<div align="center">

# 🇧🇷 Brazilian E-Commerce Intelligence Platform

**An end-to-end, SQL-first data science platform** built on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — data modeling, business analytics, statistical analysis, machine learning (customer churn), and a live interactive dashboard.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white&style=for-the-badge)](https://olist-ecommerce-ds.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase-336791?logo=postgresql&logoColor=white)](https://supabase.com/)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#-license)

[![Last Commit](https://img.shields.io/github/last-commit/Harshithpatali/brazilian-ecommerce-data-science?color=blue)](https://github.com/Harshithpatali/brazilian-ecommerce-data-science/commits)
[![Repo Size](https://img.shields.io/github/repo-size/Harshithpatali/brazilian-ecommerce-data-science?color=informational)](https://github.com/Harshithpatali/brazilian-ecommerce-data-science)
[![Stars](https://img.shields.io/github/stars/Harshithpatali/brazilian-ecommerce-data-science?style=social)](https://github.com/Harshithpatali/brazilian-ecommerce-data-science/stargazers)

</div>

## Growth & Risk Control Tower

The **Growth & Risk Control Tower** adds a screenshot-inspired dark operations dashboard with payment/return/cancellation monitoring, anomaly review queues, campaign uplift diagnostics, dynamic pricing scenarios and a transparent intervention policy. Open **Operations → Growth & Risk Control Tower** in the Streamlit sidebar. See [the implementation and validation notes](docs/GROWTH_RISK_CONTROL_TOWER.md).

**Integrity note:** campaign, pricing and fraud demo data are synthetic. Olist has no randomized campaign assignments or verified fraud labels, and historical price associations are not automatically causal. The UI clearly labels these outputs as demonstrations rather than measured business impact or confirmed fraud.

## Advanced customer science extensions

The new [Advanced Customer Science methods guide](docs/ADVANCED_CUSTOMER_SCIENCE.md) and sidebar page add a first-order-only 180-day repeat target, optional BG/NBD + Gamma-Gamma fitting utilities, cross-fitted doubly robust observational estimation, experiment power/CUPED/bootstrap/sequential-look utilities, and BRL logistics economics. These are research tools; database-dependent models still require a fresh SQL build and evaluation. Olist contains no randomized campaign assignment, so no simulated or observational result is presented as measured uplift.

## Decision-maker brief

[Repeat-purchase and retention decision brief](docs/DECISION_BRIEF.md) — translates the customer analytics into a CRM decision workflow and explains why the current propensity model remains research-only.

## Customer intelligence and decision science

The platform is designed as a customer analytics product—not merely a churn classifier. It combines:
- **Customer analytics:** customer-level purchase frequency, value, AOV, review and delivery indicators.
- **Cohort retention:** acquisition cohorts and repeat activity by elapsed month.
- **RFM segmentation:** transparent recency/frequency/monetary quintiles with a plain-language explanation for each customer.
- **Purchase survival:** Kaplan–Meier time-to-second-delivered-purchase analysis. Customers without an observed second purchase are right-censored at the end of the observed dataset.
- **Model research:** temporal, purged evaluation against frequency baselines. The current v6 model is explicitly research-only because it did not beat the lifetime-frequency baseline on the untouched holdout.
- **Campaign decision simulator:** audience size, contact cost, assumed incremental lift, contribution margin, break-even lift and scenario net contribution. These are user-controlled assumptions, not causal estimates.

**Live dashboard:** [Olist Customer Intelligence](https://olist-ecommerce-ds.streamlit.app/) · **Decision Lab:** sidebar → Decision Lab.

> **Model integrity:** v6 final holdout PR-AUC is 0.01048 versus 0.01665 for the lifetime-frequency baseline; ROC-AUC is 0.5494. The model is not production eligible. We report this result rather than tune against the holdout or claim unsupported predictive performance.

See [Architecture](docs/ARCHITECTURE.md), [Interview Guide](docs/INTERVIEW_GUIDE.md), [Model Investigation](docs/MODEL_INVESTIGATION.md), and [Model Card](docs/MODEL_CARD.md).



---

## 📑 Table of Contents

- [Dashboard Preview](#-dashboard-preview)
- [Overview](#-overview)
- [Key Highlights](#-key-highlights)
- [Architecture](#️-architecture)
- [Live Dashboard](#️-live-dashboard)
- [Source Data](#️-source-data)
- [Data Model](#-data-model)
- [SQL Layer](#-sql-layer)
- [Machine Learning — Customer Churn](#-machine-learning--customer-churn)
- [Statistical Analysis](#-statistical-analysis)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Testing](#-testing)
- [Security](#-security)
- [What This Project Demonstrates](#-what-this-project-demonstrates)
- [Documentation](#-documentation)
- [License](#-license)
- [Author](#-author)

---

## 🖼 Dashboard Preview

<table>
<tr>
<td width="50%">

**Executive Overview**
![Executive Overview](screenshots/UI.jpeg)
Top-line revenue, order volume, AOV, and marketplace KPIs at a glance.

</td>
<td width="50%">

**Customer Intelligence**
![Customer Intelligence](screenshots/UI1.jpeg)
RFM segmentation and customer value distribution.

</td>
</tr>
<tr>
<td width="50%">

**Retention & Cohorts**
![Retention](screenshots/UI2.jpeg)
Monthly cohort retention curves and behavior over time.

</td>
<td width="50%">

**Product Analytics**
![Products](screenshots/UI3.jpeg)
Category-level revenue, volume, and review quality.

</td>
</tr>
</table>

<div align="center">

**👉 Explore it yourself: [olist-ecommerce-ds.streamlit.app](https://olist-ecommerce-ds.streamlit.app/)**

</div>

---

## 📌 Overview

This project simulates the work of a senior data scientist embedded in an e-commerce marketplace. Starting from raw relational tables hosted in **Supabase PostgreSQL**, it builds a governed analytical data model in pure SQL, layers on business KPIs, customer segmentation, cohort retention, statistical hypothesis testing, and a **leakage-safe, point-in-time customer churn model**, and finally ships all of it as an interactive **Streamlit** application.

The guiding principle throughout the project is **SQL does the heavy lifting, Python does the modeling and presentation** — raw source tables are never mutated, every derived table respects the correct grain (order-level vs. item-level vs. payment-level), and the churn label is built with strict temporal leakage control.

## ✨ Key Highlights

<div align="center">

| 🗄️ 16 | 🧮 20+ | 🤖 2 | 📊 7 | 📈 90-day |
|:---:|:---:|:---:|:---:|:---:|
| SQL build stages | analytical tables/views | ML model families compared | live dashboard pages | churn prediction horizon |

</div>

- ✅ **Zero raw-table mutation** — every transformation lives in `staging` → `analytics` → `ml` schemas
- ✅ **Leakage-safe ML** — point-in-time features + chronological holdout, not random train/test splits
- ✅ **Experiment-tracked** — every model run logged and comparable in MLflow
- ✅ **Reproducible from scratch** — one command (`python -m scripts.build_all`) rebuilds the entire analytical layer
- ✅ **Shipped, not just notebooked** — deployed as a live, public Streamlit application
- ✅ **Evaluation discipline** — date-grouped temporal CV selects models, a separate validation period selects the threshold, and the final holdout is evaluated once

## 🏗️ Architecture

```mermaid
flowchart TD
    A[("🗄️ Supabase PostgreSQL<br/>raw olist_* tables")] --> B["🧱 SQL Analytical Layer<br/>staging → analytics → ml"]
    B --> C["📊 Dashboard-ready datasets"]
    B --> D["🎯 Point-in-time ML feature dataset"]
    C --> E["🖥️ Streamlit Dashboard"]
    D --> F["🤖 scikit-learn models<br/>+ MLflow tracking"]
    F --> G["💾 best_churn_model.joblib"]
    G --> E
    E --> H(("🌐 Live App<br/>olist-ecommerce-ds.streamlit.app"))

    style A fill:#336791,color:#fff
    style B fill:#4c72b0,color:#fff
    style E fill:#FF4B4B,color:#fff
    style F fill:#0194E2,color:#fff
    style H fill:#2ea44f,color:#fff
```

**Design goals:**

1. Establish a trustworthy, well-documented understanding of the raw relational data.
2. Profile data quality and validate logical/grain relationships before building on top of them.
3. Build reusable analytical views/tables **without ever mutating** the raw `public.olist_*` tables.
4. Answer real business questions across revenue, customers, products, sellers, delivery, reviews, and geography.
5. Build RFM segmentation and cohort-retention analysis.
6. Engineer a **leakage-safe, point-in-time** customer feature table for churn modeling.
7. Compare multiple model families with proper temporal validation and track experiments in MLflow.
8. Present everything through a decision-ready Streamlit dashboard.
9. Keep SQL, Python, and documentation fully version-controlled and reproducible from a clean database.

## 🖥️ Live Dashboard

👉 **https://olist-ecommerce-ds.streamlit.app/**

The dashboard includes the following pages:

| Page | What it shows |
|---|---|
| **Executive** | Top-line revenue, order volume, AOV, and marketplace KPIs over time |
| **Customers** | RFM segmentation, customer value distribution, repeat-purchase behavior |
| **Retention** | Monthly cohort retention curves |
| **Products** | Category-level performance — revenue, volume, and review quality |
| **Sellers** | Seller performance leaderboard and revenue concentration |
| **Delivery** | Delivery time distributions and delay analysis by region/seller |
| **Churn** | Interactive churn-risk scoring powered by the trained ML pipeline |

## 🗂️ Source Data

Raw tables live in the `public` schema of a Supabase Postgres instance:

- `public.olist_customers`
- `public.olist_orders`
- `public.olist_order_items`
- `public.olist_order_payments`
- `public.olist_order_reviews`
- `public.olist_products`
- `public.olist_sellers`
- `public.olist_geolocation`
- `public.product_category_name_translation`

### ⚠️ A critical modeling rule

This project explicitly respects table **grain**:

- `olist_orders` — approximately one row per order
- `olist_order_items` — one row per order **item**
- `olist_order_payments` — one row per payment installment/sequence
- `olist_order_reviews` — review-level rows
- `olist_customers` — order-to-customer records
- `customer_unique_id` — the **stable customer identity** used for all customer-level analysis (not `customer_id`, which is per-order)

**Order items and payments are never joined directly and summed** — both are first aggregated to order grain in `analytics.order_level` to avoid many-to-many row multiplication, a common and easy-to-miss bug in e-commerce data modeling.

## 🧱 Data Model

```mermaid
flowchart LR
    RAW[("public raw tables<br/>(untouched)")] --> OL["analytics.order_level<br/><i>central order-grain fact table</i>"]

    OL --> MR[monthly_revenue]
    OL --> CM[customer_metrics]
    OL --> RFM[customer_rfm]
    OL --> COH[cohort_retention]
    OL --> CAT[category_performance]
    OL --> SEL[seller_performance]
    OL --> DEL[delivery_performance]
    OL --> DVR[delivery_vs_review]
    OL --> GEO[geographic_performance]

    OL --> DO[ml.delivered_orders]
    DO --> CMA[ml.customer_monthly_activity]
    CMA --> CCD[("ml.customer_churn_dataset")]

    style RAW fill:#336791,color:#fff
    style OL fill:#4c72b0,color:#fff
    style CCD fill:#0194E2,color:#fff
```

See [`docs/data_model.md`](docs/data_model.md) for the full breakdown.

## 🔍 SQL Layer

All analytical logic is organized as **ordered, idempotent SQL scripts**, runnable end-to-end or individually:

```text
sql/
├── 01_database_investigation/   # schema/table discovery, row counts, relationships
├── 02_data_quality/             # null checks, duplicate checks, referential integrity
├── 03_data_model/                # schemas + analytics.order_level
├── 04_kpi_layer/                 # monthly revenue, executive KPIs, customer metrics
├── 05_customer_analytics/        # RFM scoring + customer segments
├── 06_cohort_retention/          # monthly cohort retention
├── 07_product_analytics/         # category performance
├── 08_seller_analytics/          # seller performance
├── 09_delivery_analytics/        # delivery time & delay performance
├── 10_customer_experience/       # delivery delay vs. review score
├── 11_geographic_analytics/      # state-level performance
├── 12_advanced_analytics/        # month-over-month trend analysis
├── 13_statistical_analysis/      # analysis-ready dataset for Python stats
├── 14_ml_features/               # point-in-time churn feature/label dataset
├── 15_reporting/                 # final reporting views
└── 16_validation/                # post-build validation checks
```

Every script is designed to be **rerunnable against a live database** without manual cleanup — tables are dropped and rebuilt deterministically.

## 🤖 Machine Learning — Repeat-Purchase Propensity Intelligence

**Business question:** At an eligible monthly snapshot, how likely is a recently active customer to place another delivered order within the next 90 days, and which customers should receive limited campaign capacity?

### Cohort and target

- **Grain:** one row per customer-month snapshot, keyed by `customer_unique_id` and `snapshot_date`.
- **Entry:** customers become eligible after their first delivered order.
- **Positive event:** a subsequent delivered purchase in `[snapshot_date, snapshot_date + 90 days)`.
- **Label encoding:** SQL `churned=0` means at least one subsequent delivered purchase in the forward window; `churned=1` means no delivered purchase in the horizon. The model's user-facing probability is inverted accordingly.
- **Outcome completeness:** snapshots are included only when the full 90-day label window is observable.

This is a **subsequent repeat-purchase propensity** problem, not strict second-purchase prediction or conventional subscription churn. Snapshots continue after prior repeat purchases, so a later snapshot can predict a third or subsequent delivered purchase. Only snapshots with at least one delivered order in the trailing 180-day feature window are retained.

### Point-in-time feature engineering

The v6 feature contract contains **57 features**:

- First delivered-order profile: basket value, item/product/category/seller counts, freight share, payment methods/installments, delivery experience, and review information available before the snapshot.
- Rolling 180-day behaviour: order frequency, product diversity, category preference entropy, dominant category share, seller concentration (HHI and top-seller share), payment diversity, installment share, credit-card share, and freight share.
- Purchase-cycle behaviour: interpurchase gaps, variability, recency relative to expected cycle, and recent-versus-prior activity.
- Monetary and engagement behaviour: revenue, average order value, review score, delivery delay, active months, and revenue per order.

Feature availability is enforced in SQL: purchase and delivery timestamps must precede the snapshot; review features require `review_answer_timestamp < snapshot_date`. Database validation checks target recomputation, snapshot uniqueness, full label windows, feature bounds, first-order profile timing, and review timing.

### Model competition and validation

Candidates include Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, CatBoost, and LightGBM when installed. They compete against prior-probability, recency-only, recent-frequency-only, and lifetime-frequency baselines.

- **Temporal design:** chronological train, validation, and final holdout periods with a 90-day purge between periods.
- **Cross-validation:** expanding-window folds grouped by snapshot date; a date's rows remain together.
- **Selection metric:** average precision / PR-AUC for the rare subsequent repeat-purchase event.
- **Calibration:** Platt sigmoid fitted on purged out-of-fold predictions from training only.
- **Threshold:** F2 selected on the separate validation period; the final test remains untouched.
- **Generalization:** known-customer and unseen-customer holdout slices.
- **Uncertainty:** customer-clustered bootstrap interval for holdout PR-AUC.

### Business-oriented evaluation

The dashboard reports PR-AUC and ROC-AUC alongside prevalence, per-class precision/recall/F1, F2, balanced accuracy, MCC, Brier score, log loss, and calibration error. Campaign metrics rank customers within each monthly cohort and report precision, recall, captured repeat purchases, and lift at **5%, 10%, and 20% contact capacity**.

**Promotion gate:** a model is marked production-eligible only if it beats the lifetime-frequency baseline on untouched holdout PR-AUC and precision at all three contact capacities. Otherwise, its metadata is `research_only`, and the dashboard warns against production targeting. A high CV score alone is not sufficient.

### Current v6 status

**Latest v6 run (2026-11-06):** the full database rebuild, target/feature integrity checks, training, artifact fingerprint validation, and artifact commit completed successfully. The selected cross-validation model was Random Forest (CV PR-AUC 0.01196), but its untouched chronological test PR-AUC was **0.01048**, below the lifetime-frequency baseline (**0.01665**). It also failed precision at all campaign capacities: model vs. baseline was **1.21% vs. 1.69% at 5%**, **1.01% vs. 1.21% at 10%**, and **0.87% vs. 0.88% at 20%**. The artifact is therefore correctly marked **`research_only`** and is not production-eligible. This is a successful engineering/evaluation run, not a successful predictive-model promotion. See the [Model Card](docs/MODEL_CARD.md) for the full metrics and limitations.

See [Interview Guide](docs/INTERVIEW_GUIDE.md), [Model Card](docs/MODEL_CARD.md), [Churn Methodology](docs/churn_methodology.md), and [ML Modeling](docs/ml_modeling.md) for the full technical walkthrough, validation policy, and limitations.

---

## 📊 Statistical Analysis

The SQL layer prepares analysis-ready data; Python (`scipy`) performs the formal statistical testing. Priority hypotheses investigated:

1. Delivery delay is associated with lower review scores.
2. Customer segments differ materially in purchase frequency and monetary value.
3. Retention differs meaningfully across acquisition cohorts.

Analysis follows good statistical practice: hypotheses are defined before inspecting results, tests are chosen based on the data-generating assumptions, effect sizes and uncertainty are reported (not just p-values), causal language is avoided where the design doesn't support it, and multiple-comparison correction is considered where relevant. See [`docs/statistical_analysis.md`](docs/statistical_analysis.md).

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Database | PostgreSQL (Supabase) |
| Data access | SQLAlchemy, psycopg 3 |
| Data wrangling | pandas, numpy, pyarrow |
| Statistics | scipy |
| Machine learning | scikit-learn, XGBoost, CatBoost, LightGBM |
| Experiment tracking | MLflow |
| Dashboard / app | Streamlit, Plotly, Matplotlib |
| Testing | pytest |
| Config | python-dotenv |

## 📁 Project Structure

```text
brazilian-ecommerce-data-science/
├── app/                      # Streamlit application
│   ├── streamlit_app.py      # entry point
│   ├── pages/                # executive, customers, retention, products,
│   │                          # sellers, delivery, churn
│   ├── components/           # theme, charts, data loaders, UI helpers
│   └── assets/                # styling
├── sql/                      # ordered, rerunnable SQL build (see above)
├── src/
│   ├── database/              # connection + I/O helpers
│   ├── features/              # churn feature engineering
│   ├── models/                # training, prediction, MLflow utilities
│   └── visualization/         # chart helpers
├── scripts/                  # CLI entry points (see below)
├── docs/                     # data model, methodology, business questions, model card
├── data/                     # historical dashboard/scoring datasets used by the deployed demo
├── models/                   # deployed model, metadata and model-selection artifacts
├── mlflow/                   # local MLflow tracking store
├── tests/                    # pytest suite
└── requirements.txt
```

## 🚀 Getting Started

### 1. Clone and set up an environment

```bash
git clone https://github.com/Harshithpatali/brazilian-ecommerce-data-science.git
cd brazilian-ecommerce-data-science
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure database credentials

Copy `.env.example` to `.env` and provide either a full connection string:

```env
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/postgres
```

or the individual Supabase variables:

```env
SUPABASE_DB_HOST=
SUPABASE_DB_PORT=5432
SUPABASE_DB_NAME=postgres
SUPABASE_DB_USER=
SUPABASE_DB_PASSWORD=
```

`.env` is gitignored — never commit real credentials.

### 4. Validate the connection

```bash
python scripts/check_connection.py
```

### 5. Build the full SQL analytical layer + ML dataset

The simplest path is the single orchestrator script. It first performs a read-only preflight of the nine required Olist source tables/columns, then runs each SQL folder in order. If the connected database is not the expected Olist database, the build stops before any project DDL runs:

```bash
python -m scripts.build_all
```

Or run folders individually if you want more control:

```bash
python scripts/run_sql_folder.py sql/03_data_model
python scripts/run_sql_folder.py sql/04_kpi_layer
python scripts/run_sql_folder.py sql/05_customer_analytics
python scripts/run_sql_folder.py sql/06_cohort_retention
python scripts/run_sql_folder.py sql/07_product_analytics
python scripts/run_sql_folder.py sql/08_seller_analytics
python scripts/run_sql_folder.py sql/09_delivery_analytics
python scripts/run_sql_folder.py sql/10_customer_experience
python scripts/run_sql_folder.py sql/11_geographic_analytics
python scripts/run_sql_folder.py sql/12_advanced_analytics
python scripts/run_sql_folder.py sql/14_ml_features
python scripts/run_sql_folder.py sql/15_reporting
```

### 6. Build local dashboard + ML datasets

```bash
python scripts/build_dashboard_data.py   # writes data/dashboard/
python scripts/build_ml_data.py          # writes data/ml/customer_churn_dataset.parquet
```

### 7. Train the churn model

```bash
python -m scripts.run_ml
```

This builds `data/ml/customer_churn_dataset.parquet`, trains and compares the candidate models with a chronological holdout, and writes:

- `models/best_churn_model.joblib` — selected fitted pipeline
- `models/model_comparison.csv` — benchmark across model families
- `models/model_metadata.json` — features, hyperparameters, split dates, test metrics
- `models/test_predictions.parquet` — final chronological test predictions
- `models/test_classification_report.json` — thresholded class-level metrics
- `models/test_confusion_matrix.json` — final holdout confusion matrix
- `models/test_precision_recall_curve.csv` — final holdout precision-recall curve

### 8. (Optional) Explore experiments in MLflow

```bash
python -m mlflow ui --backend-store-uri ./mlruns
```

Windows helper (avoids the `file://` URI pitfall on Windows paths):

```bash
python -m scripts.start_mlflow
```

### 9. Run the dashboard locally

```bash
streamlit run app/streamlit_app.py
```

The churn dashboard is available at the **Churn** page in the sidebar (`/churn`), and predicts the probability that a customer makes no delivered purchase in the next 90 days.

## ✅ Recommended End-to-End Workflow

```bash
python -m scripts.build_all
python -m scripts.validate_churn_data
python -m scripts.run_ml
python -m scripts.start_mlflow      # optional, local experiment UI
python -m streamlit run app/streamlit_app.py
```

The churn dataset is materialized in PostgreSQL using a compact customer-month table rather than a raw snapshot × full-order-history join — this avoids repeated expensive joins and reduces the chance of Supabase statement timeouts on large builds.

## 🧪 Testing

```bash
pytest
```

The test suite includes connection and feature-contract checks, target-boundary tests, SQL target-contract checks, and date-grouped temporal split tests. Database-level integrity checks are run against the configured PostgreSQL instance.

## 🔒 Security

`.env`, credentials, raw source exports, local/intermediate data and reproducible test outputs are excluded via `.gitignore`. The small historical dashboard/scoring datasets and fitted model artifacts are intentionally tracked as Streamlit deployment assets.

## 🎯 What This Project Demonstrates

- Advanced PostgreSQL/SQL — CTEs, window functions, `LATERAL` joins, careful grain management
- Data-quality profiling and referential-integrity validation
- Analytical data modeling (staging → analytics → ML layers)
- Customer segmentation (RFM) and cohort retention analysis
- Rigorous statistical hypothesis testing
- Leakage-safe, point-in-time feature engineering for time-aware ML
- Model comparison using date-grouped temporal cross-validation optimized for minority-class repeat purchase, an untouched final holdout, a prevalence-matched prior baseline, and MLflow tracking
- Production-style project structure: reproducible SQL builds, CLI scripts, tests, docs
- End-to-end delivery as a live, interactive business dashboard (Streamlit)

## 📄 Documentation

| Doc | Contents |
|---|---|
| [`docs/project_plan.md`](docs/project_plan.md) | Phase-by-phase build plan |
| [`docs/data_model.md`](docs/data_model.md) | Raw vs. analytical layer, customer identity rules |
| [`docs/business_questions.md`](docs/business_questions.md) | Business questions answered by each analytical layer |
| [`docs/statistical_analysis.md`](docs/statistical_analysis.md) | Hypotheses and statistical approach |
| [`docs/churn_methodology.md`](docs/churn_methodology.md) | Point-in-time churn label & feature methodology |
| [`docs/ml_modeling.md`](docs/ml_modeling.md) | Model families, tuning, saved artifacts |
| [`docs/model_card.md`](docs/model_card.md) | Model intended use and limitations |

## 📜 License

This project is released under the [MIT License](LICENSE). The underlying Olist dataset is subject to its own license on Kaggle — see the [dataset page](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) for terms.


## Current scope and model status

The monthly model is a **subsequent repeat-purchase propensity** task, not strict second-purchase prediction. Each customer enters after the first delivered order. An eligible monthly snapshot requires at least one delivered purchase in the trailing 180-day feature window. The target is any subsequent delivered purchase in the next 90 days, so later snapshots may predict third-or-later purchases.

The frozen v6 Random Forest result is research-only: holdout PR-AUC 0.01048 versus 0.01665 for lifetime frequency. It did not pass the predefined 5%, 10% and 20% contact-capacity promotion gate. These are historical results and have not been refreshed by the December 2026 workflow attempt.

The home page opens on **Customer Intelligence**. The Growth & Risk Control Tower and predictive model diagnostics remain available as separate research pages.

## Database rebuild status (2 December 2026)

The latest automated rebuild passed unit/regression tests but failed at the read-only Supabase schema preflight because the configured tenant/user could not be resolved by the pooler. Source profiling, SQL refresh, retraining and artifact publication were skipped. No new model metrics were generated. Update the GitHub Actions `DATABASE_URL` or individual Supabase connection secrets to the current project host and database username, then manually rerun the rebuild workflow. Do not commit database credentials.

## 🙋 Author

**Harshith Patali**
GitHub: [@Harshithpatali](https://github.com/Harshithpatali)

If you find this project useful or have suggestions, feel free to open an issue or a pull request.

 
## Evaluation status and next experiment

**Current status: research-only.** The frozen v6 repeat-purchase model reported holdout PR-AUC 0.01048 versus 0.01665 for the lifetime-frequency baseline. It did not pass the predefined campaign-capacity promotion gate. Do not describe this model as production-ready or claim that it beats the baseline.

A training-only, purged temporal feature-ablation runner is available:

```bash
python scripts/run_repeat_purchase_ablation.py
pytest -q tests/test_temporal_splits.py tests/test_repeat_purchase_ablation.py
```

The ablation compares feature families with a lifetime-frequency control using training-period temporal CV only. It does not use validation or final-test labels and cannot establish a holdout win. Any candidate selected after this research requires a later, previously untouched temporal evaluation period.

## Model card and business interpretation

See [Model Card](docs/MODEL_CARD.md) and [Next Model Experiments](docs/NEXT_MODEL_EXPERIMENTS.md). The business question is which recently active customers to prioritize for a subsequent repeat-purchase retention contact within 90 days, subject to a fixed monthly contact capacity. Predictive ranking is not proof of incremental campaign impact; Olist has no randomized CRM treatment assignment.


## Reproducible experiment record

See [Portfolio Experiment Report](docs/PORTFOLIO_EXPERIMENT_REPORT_2026-11.md) for the frozen v6 baseline comparison, holdout guardrails and the protocol for evaluating any future candidate on a genuinely new temporal holdout. The current model remains research-only; do not quote it as beating the lifetime-frequency baseline.


### Target-definition clarification (v6)

The predictive target is **subsequent repeat purchase**, not exclusively the customer's second purchase. The SQL creates monthly snapshots after the first delivered order and retains snapshots with delivered activity in the trailing 180 days. It labels any delivered order purchased in the next 90 days. Because snapshots continue after earlier repeat purchases, later rows can represent third-or-later purchase opportunities. See [Repeat-Purchase Methodology](docs/churn_methodology.md) and run `python -m scripts.audit_repeat_purchase_cohort` after rebuilding the SQL layer to validate the cohort and target independently.



## Late-delivery model robustness study (10 December 2026)

A separate approval-time late-delivery experiment benchmarks the original Olist data with expanding chronological CV and an untouched April–July 2018 test. The selected L1 Logistic Regression achieved **CV PR-AUC 0.0991** and locked-test **PR-AUC 0.1179 / ROC-AUC 0.7525** (21,333 orders; 4.11% late-delivery prevalence). Random Forest, HistGradientBoosting and regularized LightGBM did not pass the predeclared CV replacement rule.

A controlled 40,000-row synthetic stress test favored LightGBM over L1 Logistic Regression in all four generated scenarios. However, when the **frozen actual-Olist model** was scored on those same synthetic scenarios, ROC-AUC was only **0.52–0.58**, and Brier skill versus prevalence-only prediction was negative. Platt scaling also worsened locked-test Brier score (0.03805 → 0.05877).

**Interpretation:** keep Logistic Regression as the model selected on real Olist data; treat LightGBM as a synthetic challenger only. Synthetic data is a controlled stress test, not independent future-period validation. No real post-August-2018 Olist-compatible external dataset has been verified. This is a portfolio research result, not a production-ready or universally robust model.

See the detailed [Olist model robustness analysis](research/original_olist_benchmarks/README.md#latest-model-robustness-analysis-10-december-2026) for fold metrics, scenario tables, calibration diagnostics and limitations.

See [`research/original_olist_benchmarks/README.md`](research/original_olist_benchmarks/README.md) for the original Olist late-delivery benchmark, chronological Platt calibration, and the frozen later-period evaluation protocol. The model remains a research ranking/prioritization result, not a production-ready risk-probability or intervention system.
