from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from app.components.ui import hero, metric_card, section_title
from src.features.churn_features import FEATURE_COLS, add_churn_features
from src.models.model_contract import validate_model_metadata

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "ml" / "customer_churn_dataset.parquet"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
COMPARISON_PATH = ROOT / "models" / "model_comparison.csv"


def _predict_churn_probability(model, features: pd.DataFrame):
    """Return P(SQL churned=1), independent of estimator class-column order."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ValueError("Model artifact does not expose classes_; cannot verify probability order.")
    class_values = list(classes)
    if len(class_values) != 2 or set(class_values) != {0, 1}:
        raise ValueError(f"Expected binary churn classes [0, 1]; found {class_values!r}.")
    probabilities = model.predict_proba(features)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("Model predict_proba must return exactly two class probabilities.")
    churn_index = class_values.index(1)
    return probabilities[:, churn_index]


@st.cache_data
def load_features() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Build the SQL churn dataset and run scripts.build_ml_data.")
    return pd.read_parquet(DATA_PATH)


@st.cache_resource
def load_model(model_path: str, expected_sha256: str):
    path = Path(model_path)
    if not path.exists():
        return None
    actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError("Model binary SHA-256 does not match model_metadata.json.")
    return joblib.load(path)


@st.cache_data
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_comparison() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_PATH) if COMPARISON_PATH.exists() else pd.DataFrame()


def render() -> None:
    hero(
        "Second-Purchase Propensity Intelligence",
        "Point-in-time ranking of customers after their first delivered order for a second purchase within 90 days.",
    )
    try:
        metadata = load_metadata()
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read churn model metadata: {exc}")
        return

    contract_errors = validate_model_metadata(metadata)
    if metadata.get("pipeline_status") == "research_only":
        gate = metadata.get("promotion_gate", {})
        st.warning(
            "Research-only model: the selected candidate did not beat the lifetime-frequency baseline "
            "on the untouched holdout and every campaign-capacity check. Do not use it for production targeting."
        )
        st.caption(
            f"Holdout PR-AUC: {gate.get('test_pr_auc', float('nan')):.5f}; "
            f"lifetime-frequency baseline: {gate.get('lifetime_frequency_test_pr_auc', float('nan')):.5f}."
        )
    if contract_errors:
        st.warning(
            "The churn model artifacts are missing, stale, or inconsistent. "
            "Rebuild the PostgreSQL churn dataset, run the corrected training "
            "pipeline, and redeploy the new model artifacts."
        )
        for error in contract_errors:
            st.write(f"- {error}")
        st.code(
            "python -m scripts.build_all\n"
            "python -m scripts.validate_churn_data\n"
            "python -m scripts.run_ml",
            language="bash",
        )
        return

    try:
        model = load_model(str(MODEL_PATH), metadata["model_sha256"])
    except (OSError, ValueError, AttributeError) as exc:
        st.error(f"Could not load the selected model artifact: {exc}")
        return
    if model is None:
        st.warning("The selected model artifact is missing. Run the training pipeline.")
        return

    try:
        df = load_features().copy()
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the historical churn scoring dataset: {exc}")
        return
    if df.empty:
        st.info("No historical churn snapshots are available.")
        return
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
    df = df.dropna(subset=["snapshot_date"])
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    if latest.empty:
        st.info("No latest historical snapshot is available.")
        return

    features = add_churn_features(latest)
    missing = sorted(set(FEATURE_COLS).difference(features.columns))
    if missing:
        st.error(f"Scoring dataset is missing features: {missing}")
        return
    try:
        latest["churn_probability"] = _predict_churn_probability(model, features[FEATURE_COLS])
    except (ValueError, AttributeError, KeyError) as exc:
        st.error(f"Could not score the latest historical snapshot: {exc}")
        return

    latest["repeat_purchase_probability"] = 1.0 - latest["churn_probability"]
    threshold = float(metadata["threshold"])
    st.info(
        "This is a historical Olist dataset demonstration, not a live customer feed. "
        "Predictions refer to the latest snapshot available in the sample data."
    )

    section_title(
        "Current campaign-ranking decision",
        "Training-only, purged chronological diagnostics across four folds. Lifetime frequency remains the campaign-ranking benchmark; no full-feature challenger is promoted.",
    )
    diagnostic_rows = [
        {"Candidate": "Lifetime frequency only", "Mean CV PR-AUC": 0.011066, "Mean precision @10%": 0.013138, "Mean recall @10%": 0.155448, "Decision": "Retain as ranking benchmark"},
        {"Candidate": "Revenue/value + lifetime · Logistic Regression", "Mean CV PR-AUC": 0.013201, "Mean precision @10%": 0.012025, "Mean recall @10%": 0.141277, "Decision": "Research challenger"},
        {"Candidate": "Full features · HistGradientBoosting", "Mean CV PR-AUC": 0.013280, "Mean precision @10%": 0.011352, "Mean recall @10%": 0.132383, "Decision": "Research challenger"},
        {"Candidate": "Full features · Logistic Regression", "Mean CV PR-AUC": 0.009306, "Mean precision @10%": 0.007648, "Mean recall @10%": 0.089898, "Decision": "Not selected"},
    ]
    st.dataframe(
        pd.DataFrame(diagnostic_rows).style.format({
            "Mean CV PR-AUC": "{:.5f}",
            "Mean precision @10%": "{:.2%}",
            "Mean recall @10%": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Means across four expanding-window, date-grouped folds in the training partition only. "
        "Validation and frozen final-test partitions were not used. PR-AUC alone does not determine campaign value: "
        "the frequency baseline achieved higher precision and recall at 10% contact capacity than the full-feature challengers."
    )
    st.info(
        "Decision: rank the current historical prospect list by lifetime delivered-order frequency. "
        "The trained full-feature model remains visible as an experimental comparator, not the campaign default."
    )

    columns = st.columns(4)
    cards = [
        ("Experimental Challenger", metadata.get("selected_model", "N/A"), "Existing trained artifact; not the campaign-ranking default", "blue"),
        ("Latest Snapshot", str(latest_date.date()), "Historical prediction population", "violet"),
        ("Experimental Model Avg. Probability", f"{latest['repeat_purchase_probability'].mean():.2%}", "Comparator only; not used for campaign rank", "teal"),
        ("Eligible Customers", f"{len(latest):,}", "Latest historical cohort", "amber"),
    ]
    for column, (label, value, help_text, accent) in zip(columns, cards):
        with column:
            metric_card(label, value, help_text=help_text, accent=accent)

    test_metrics = metadata["test_metrics"]
    baseline = metadata.get("dummy_baseline", {})
    section_title(
        "Existing challenger — frozen v6 holdout evaluation",
        "Historical evaluation of the previously trained full-feature artifact. This does not override the newer training-only frequency-baseline decision or use the holdout for the new diagnostics.",
    )
    metric_columns = st.columns(4)
    values = [
        ("Repeat-purchase PR-AUC", test_metrics.get("pr_auc"), "Positive class: delivered purchase within 90 days"),
        ("Dummy repeat-purchase PR-AUC", baseline.get("test_pr_auc"), "Prior-probability baseline"),
        ("Repeat-purchase ROC-AUC", test_metrics.get("roc_auc"), "Threshold independent"),
        ("Repeat-purchase F2", test_metrics.get("f2"), "Validation-selected recall/precision trade-off"),

    ]
    for column, (label, value, help_text) in zip(metric_columns, values):
        with column:
            metric_card(label, "N/A" if value is None else f"{float(value):.3f}", help_text=help_text)

    section_title(
        "Per-class test performance",
        "Evaluation focuses on the minority event: class 0 (delivered purchase within 90 days). Class 1 is no delivered purchase.",
    )
    class_report = pd.DataFrame([
        {
            "Class": "Purchase within 90 days (0)",
            "Precision": test_metrics["class_0_precision"],
            "Recall": test_metrics["class_0_recall"],
            "F1": test_metrics["class_0_f1"],
        },
        {
            "Class": "No delivered purchase (1)",
            "Precision": test_metrics["class_1_precision"],
            "Recall": test_metrics["class_1_recall"],
            "F1": test_metrics["class_1_f1"],
        },
    ])
    st.dataframe(
        class_report.style.format({
            "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True,
    )
    quality_columns = st.columns(4)
    with quality_columns[0]:
        metric_card(
            "Balanced accuracy",
            f"{test_metrics['balanced_accuracy']:.3f}",
            help_text="Average recall across both classes",
        )
    with quality_columns[1]:
        metric_card(
            "Matthews correlation",
            f"{test_metrics['matthews_corrcoef']:.3f}",
            help_text="Correlation-based score using all confusion-matrix cells",
        )
    with quality_columns[2]:
        metric_card(
            "Brier score",
            f"{test_metrics['brier_score']:.4f}",
            help_text="Lower is better; probability calibration",
        )
    with quality_columns[3]:
        metric_card(
            "Expected calibration error",
            f"{test_metrics['expected_calibration_error']:.4f}",
            help_text="Lower is better; equal-frequency reliability bins",
        )
    prevalence = baseline.get("test_positive_prevalence")
    if prevalence is not None:
        st.caption(
            f"Test second-purchase prevalence: {float(prevalence):.2%}. "
            f"Mean calibrated predicted probability: "
            f"{float(test_metrics.get('mean_predicted_repeat_probability', 0.0)):.2%} "
            f"({float(test_metrics.get('predicted_to_observed_rate_ratio', 0.0)):.2f}x observed rate)."
        )
        st.caption("Interpret PR-AUC relative to this rare-event prevalence; accuracy is not a useful standalone metric.")
    if test_metrics.get("pr_auc_lift_over_dummy") is not None:
        st.caption(
            f"PR-AUC lift over the prior-probability baseline: "
            f"{float(test_metrics['pr_auc_lift_over_dummy']):+.4f}"
        )

    section_title(
        "Class balance by partition",
        "Counts are shown separately for train, validation and final test. "
        "Class 1 is the 90-day churn label.",
    )
    distribution = metadata.get("class_distribution", {})
    distribution_rows = []
    for partition in ["train", "validation", "test"]:
        counts = distribution.get(partition, {})
        class_0 = int(counts.get("0", 0))
        class_1 = int(counts.get("1", 0))
        total = class_0 + class_1
        distribution_rows.append({
            "Partition": partition.title(),
            "Second purchase within 90 days (0)": class_0,
            "No second purchase within 90 days (1)": class_1,
            "Churn prevalence": class_1 / total if total else None,
        })
    st.dataframe(
        pd.DataFrame(distribution_rows),
        use_container_width=True,
        hide_index=True,
    )

    confusion_path = ROOT / "models" / "test_confusion_matrix.json"
    if confusion_path.exists():
        confusion = json.loads(confusion_path.read_text(encoding="utf-8"))
        matrix = confusion.get("matrix", [])
        labels = confusion.get("labels", ["purchase_within_90_days", "churned"])
        if len(matrix) == 2 and all(len(row) == 2 for row in matrix):
            section_title(
                "Final test confusion matrix",
                "Rows are actual classes and columns are predicted classes, "
                f"at threshold {float(confusion.get('threshold', threshold)):.3f}.",
            )
            confusion_frame = pd.DataFrame(
                matrix,
                index=[f"Actual: {label}" for label in labels],
                columns=[f"Predicted: {label}" for label in labels],
            )
            st.dataframe(confusion_frame, use_container_width=True)

    pr_curve_path = ROOT / "models" / "test_precision_recall_curve.csv"
    if pr_curve_path.exists():
        pr_curve = pd.read_csv(pr_curve_path)
        if {"repeat_purchase_probability_threshold", "precision", "recall"}.issubset(pr_curve.columns) and not pr_curve.empty:
            section_title(
                "Final test precision-recall curve",
                "This curve is generated from the final holdout. Use it to inspect "
                "the precision/recall trade-off across repeat-purchase probability thresholds.",
            )
            pr_curve = pr_curve.sort_values("repeat_purchase_probability_threshold")
            st.line_chart(
                pr_curve.set_index("repeat_purchase_probability_threshold")[["precision", "recall"]],
                use_container_width=True,
            )

    comparison = load_comparison()
    section_title(
        "Original v6 model-selection record",
        "This comparison belongs to the existing trained-model pipeline. The newer four-fold ablation above is the current campaign-ranking decision and keeps lifetime frequency as the benchmark.",
    )
    if not comparison.empty:
        show = [c for c in ["model", "cv_repeat_purchase_pr_auc", "selected", "best_params"] if c in comparison.columns]
        st.dataframe(comparison[show], use_container_width=True, hide_index=True)
        if "cv_repeat_purchase_pr_auc" in comparison.columns:
            baseline_rows = comparison[
                comparison["model"].astype(str).str.startswith("baseline_")
            ]
            candidate_rows = comparison[
                ~comparison["model"].astype(str).str.startswith("baseline_")
            ]
            if not baseline_rows.empty and not candidate_rows.empty:
                best_baseline = float(baseline_rows["cv_repeat_purchase_pr_auc"].max())
                best_candidate = float(candidate_rows["cv_repeat_purchase_pr_auc"].max())
                if best_candidate <= best_baseline:
                    st.warning(
                        "No trained model beats the strongest RFM baseline on temporal CV. "
                        "Treat the ranking as experimental; do not deploy it for automated campaigns."
                    )
                else:
                    st.success(
                        f"Best trained candidate exceeds the strongest temporal-CV baseline "
                        f"({best_candidate:.4f} vs {best_baseline:.4f} PR-AUC). "
                        "Confirm the untouched holdout and capacity lift before production use."
                    )

    importance_path = ROOT / "models" / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        if not importance.empty and {"feature", "importance"}.issubset(importance.columns):
            section_title(
                "Model explainability",
                "Global model importance from the selected estimator. These are predictive associations, not causal effects."
            )
            st.bar_chart(
                importance.head(15).sort_values("importance").set_index("feature"),
                use_container_width=True,
            )
            st.dataframe(importance.head(20), use_container_width=True, hide_index=True)

    section_title(
        "Campaign capacity and ranking quality",
        "Precision@K and recall@K are measured by ranking customers separately within each monthly holdout cohort.",
    )
    capacity = metadata.get("test_capacity_metrics", {})
    baseline_capacity = metadata.get("baseline_capacity_metrics", {})
    capacity_rows = []
    for label in ("5%", "10%", "20%"):
        values = capacity.get(label, {})
        row = {
            "Monthly contact capacity": label,
            "Model precision": values.get("precision"),
            "Model recall": values.get("recall"),
            "Model lift": values.get("lift_over_monthly_prevalence"),
            "Model contacts": values.get("customers_contacted"),
        }
        for baseline_name, display_name in (
            ("recency_only", "Recency"),
            ("orders_180d_only", "Recent frequency"),
            ("lifetime_frequency_only", "Lifetime frequency"),
        ):
            row[f"{display_name} precision"] = baseline_capacity.get(
                baseline_name, {}
            ).get(label, {}).get("precision")
        capacity_rows.append(row)
    st.dataframe(
        pd.DataFrame(capacity_rows).style.format({
            "Model precision": "{:.2%}",
            "Model recall": "{:.2%}",
            "Model lift": "{:.2f}x",
            "Recency precision": "{:.2%}",
            "Recent frequency precision": "{:.2%}",
            "Lifetime frequency precision": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    ci = metadata.get("customer_cluster_bootstrap_pr_auc_ci95", {})
    st.caption(
        "Customer-cluster bootstrap 95% PR-AUC interval: "
        f"{float(ci.get('lower_95', 0.0)):.4f}–{float(ci.get('upper_95', 0.0)):.4f} "
        f"({ci.get('valid_replicates', 0)} valid resamples)."
    )
    known = metadata.get("known_customer_test_metrics", {})
    st.caption(
        "Known-customer test subset: "
        f"{known.get('customers', 0):,} customers, "
        f"{known.get('positive_count', 0):,} second purchases; "
        f"PR-AUC {float(known.get('pr_auc') or 0.0):.4f}."
    )
    unseen = metadata.get("unseen_customer_test_metrics", {})
    st.caption(
        "Unseen-customer test subset: "
        f"{unseen.get('customers', 0):,} customers, "
        f"{unseen.get('positive_count', 0):,} repeat-purchase events; "
        f"PR-AUC {float(unseen.get('pr_auc') or 0.0):.4f}."
    )

    section_title(
        "Latest repeat-purchase prospects",
        "Default ranking uses lifetime delivered-order frequency, the strongest campaign-capacity baseline in the training-only diagnostics. Experimental model probability is shown only for comparison.",
    )
    capacity_view = st.slider(
        "Monthly campaign contact capacity",
        min_value=5, max_value=30, value=10, step=5,
        format="%d%%",
    )
    target_count = max(1, int(ceil(len(latest) * capacity_view / 100.0)))
    latest["lifetime_delivered_orders"] = pd.to_numeric(
        latest["lifetime_delivered_orders"], errors="coerce"
    ).fillna(0.0)
    prospects = latest.sort_values(
        ["lifetime_delivered_orders", "customer_unique_id"],
        ascending=[False, True],
        kind="mergesort",
    ).head(target_count).copy()
    prospects.insert(0, "campaign_rank", range(1, len(prospects) + 1))
    display_cols = [
        "campaign_rank", "customer_unique_id", "lifetime_delivered_orders",
        "repeat_purchase_probability",
        "first_order_gross_value",
        "first_order_item_count", "first_order_max_installments",
        "first_order_freight_share", "orders_180d", "revenue_180d",
        "avg_items_per_order_180d", "credit_card_order_share_180d",
        "recency_days", "avg_review_score_180d", "first_order_review_score",
        "avg_delivery_delay_180d",
    ]
    shown = prospects[
        [column for column in display_cols if column in prospects.columns]
    ].copy()
    if not shown.empty:
        shown["repeat_purchase_probability"] = shown[
            "repeat_purchase_probability"
        ].map(lambda value: f"{value:.2%}")
    st.caption(
        f"Showing the top {capacity_view}% of the latest snapshot "
        f"({target_count:,} prospects), sorted by lifetime delivered orders. "
        "Experimental model probability does not determine this rank. "
        "This is a historical demo, not a live customer feed."
    )
    st.dataframe(shown, use_container_width=True, hide_index=True)

    with st.expander("Evaluation and methodology"):
        st.write(metadata.get("target_definition", ""))
        st.write(metadata.get("evaluation_design", ""))
        st.write(f"PR-AUC positive class: {metadata.get('evaluation_positive_class', 'not specified')}")
        st.write(f"Repeat-purchase probability threshold: {metadata.get('repeat_purchase_probability_threshold', 'not available')}")
        st.write(
            "The F2 threshold is retained as a diagnostic operating point. For campaigns, use the top-K capacity ranking and agree a contact budget or minimum precision with the business."
        )
        st.json({
            "model_version": metadata.get("model_version"),
            "selected_model": metadata.get("selected_model"),
            "calibration": metadata.get("calibration", {}),
            "campaign_capacity_metrics": capacity,
            "threshold": metadata.get("threshold"),
            "periods": metadata.get("periods", {}),
            "class_distribution": metadata.get("class_distribution", {}),
            "test_metrics": test_metrics,
            "dummy_baseline": baseline,
            "best_params": metadata.get("best_params", {}),
            "features": metadata.get("feature_columns", []),
        })
