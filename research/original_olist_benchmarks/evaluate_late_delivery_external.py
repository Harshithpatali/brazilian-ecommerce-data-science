from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from research.original_olist_benchmarks.run_benchmarks import (
    add_late_target,
    apply_platt_calibrator,
    calibration_diagnostics,
    metrics,
    safe_json,
    validate_external_late_frame,
)


def read_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if path.name.lower().endswith(".csv.gz"):
        return pd.read_csv(path, compression="gzip")
    raise ValueError("Input must be CSV or Parquet.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen approval-time late-delivery model on later external orders."
    )
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "reports/original_olist_benchmarks/late_delivery_model.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/original_olist_benchmarks/external_late_delivery_report.json",
    )
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--source-url", required=True)
    args = parser.parse_args()

    frame = validate_external_late_frame(read_frame(args.features))
    artifact = joblib.load(args.artifact)
    feature_columns = artifact["feature_columns"]
    missing = sorted(set(feature_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"External data is missing model features: {missing}")

    y = add_late_target(frame).to_numpy(dtype=int)
    raw_scores = artifact["model"].predict_proba(frame[feature_columns])[:, 1]
    calibrated_scores = apply_platt_calibrator(
        raw_scores, artifact["platt_parameters"]
    )
    scenario_reports = {}
    if "synthetic_scenario" in frame.columns:
        for scenario, indices in frame.groupby("synthetic_scenario", sort=True).groups.items():
            idx = np.asarray(list(indices), dtype=int)
            scenario_reports[str(scenario)] = {
                "rows": int(len(idx)),
                "events": int(y[idx].sum()),
                "prevalence": float(y[idx].mean()),
                "selected_model_raw": metrics(y[idx], raw_scores[idx]),
                "selected_model_calibrated": metrics(y[idx], calibrated_scores[idx]),
                "raw_calibration": calibration_diagnostics(y[idx], raw_scores[idx]),
                "calibrated_calibration": calibration_diagnostics(y[idx], calibrated_scores[idx]),
            }
    is_synthetic = "synthetic_scenario" in frame.columns
    report = {
        "evaluation_type": (
            "synthetic temporal stress test; not real external validation"
            if is_synthetic else "frozen external temporal validation"
        ),
        "source_name": args.source_name,
        "source_url": args.source_url,
        "rows": int(len(frame)),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "purchase_start": str(frame["order_purchase_timestamp"].min()),
        "purchase_end": str(frame["order_purchase_timestamp"].max()),
        "historical_training_test_cutoff": "2018-08-31",
        "model_retrained": False,
        "calibrator_refit": False,
        "selected_model_raw": metrics(y, raw_scores),
        "selected_model_calibrated": metrics(y, calibrated_scores),
        "raw_calibration": calibration_diagnostics(y, raw_scores),
        "calibrated_calibration": calibration_diagnostics(y, calibrated_scores),
        "synthetic_scenario_results": scenario_reports,
        "synthetic_labels_match_delivery_dates": (
            bool(np.array_equal(y, frame["late_target"].to_numpy(dtype=int)))
            if is_synthetic and "late_target" in frame.columns else None
        ),
        "limitations": [
            "This script evaluates but does not retrain, retune, or recalibrate the frozen model.",
            "Synthetic data are simulated and cannot establish real-world generalization.",
            "The input must contain only delivered orders with complete actual and promised delivery dates.",
            "All model predictors must be available at order approval; validate source lineage before evaluation.",
            "A later calendar period alone does not guarantee population comparability; document source, geography, marketplace, and feature definitions.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(safe_json(report), indent=2), encoding="utf-8")
    print(json.dumps(safe_json(report), indent=2))
    print(f"External evaluation report saved to {args.output}")


if __name__ == "__main__":
    main()
