"""
generate_regression_forecasts.py — Frozen Phase 5 Regression Count Forecast Generator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Loads ONLY the frozen Phase 5 regression pipeline (models/final/regression_model.joblib).
Preserves raw floating-point predicted_event_count separately from rounded display values,
and validates finiteness & non-negativity. Never trains or refits any model.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.forecasting.forecast_metadata import (
    DATASET_DISCLOSURE,
    FORECAST_CUTOFF_DATE,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    MODELS_FINAL_DIR,
    OUTPUTS_P6_DIR,
    compute_file_sha256,
    load_json,
    save_json,
)


def run_regression_forecasts(
    prospective_features: pd.DataFrame,
    forecast_run_id: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    model_path = MODELS_FINAL_DIR / "regression_model.joblib"
    meta_path = MODELS_FINAL_DIR / "model_metadata.json"

    model_meta = load_json(meta_path)
    reg_meta = model_meta["regression_final"]

    # Verify frozen artifact integrity via SHA-256
    actual_sha = compute_file_sha256(model_path)
    expected_sha = reg_meta["artifact_info"]["sha256"]
    assert actual_sha == expected_sha, (
        f"Regression model SHA-256 mismatch! actual={actual_sha}, expected={expected_sha}"
    )

    expected_features = reg_meta["input_features"]
    model_name = str(reg_meta["selected_model_name"])
    model_version = "phase5_frozen_v1"

    model = joblib.load(model_path)
    X_pred = prospective_features[expected_features].copy()

    raw_preds = model.predict(X_pred).astype(float)
    assert np.all(np.isfinite(raw_preds)), "Non-finite regression predictions detected!"

    clipped_flags = raw_preds < 0.0
    non_neg_preds = np.maximum(raw_preds, 0.0)
    rounded_display = np.rint(non_neg_preds).astype(int)

    out_df = pd.DataFrame({
        "forecast_run_id": forecast_run_id,
        "geographic_id": prospective_features["geographic_id"].values,
        "geographic_name": prospective_features["geographic_name"].values,
        "geographic_level": prospective_features["geographic_level"].values,
        "state": prospective_features["state"].values,
        "forecast_cutoff_date": FORECAST_CUTOFF_DATE,
        "forecast_start_date": FORECAST_START_DATE,
        "forecast_end_date": FORECAST_END_DATE,
        "data_type": "PREDICTED_FORECAST",
        "predicted_event_count": np.round(non_neg_preds, 4),
        "predicted_event_count_rounded_display": rounded_display,
        "was_clipped_non_negative": clipped_flags,
        "model_name": model_name,
        "model_version": model_version,
    })

    out_dir = OUTPUTS_P6_DIR / "regression_forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "regression_forecasts.csv", index=False)

    summary = {
        "forecast_run_id": forecast_run_id,
        "data_type": "PREDICTED_FORECAST",
        "dataset_disclosure": DATASET_DISCLOSURE,
        "model_name": model_name,
        "algorithm": reg_meta["algorithm"],
        "model_version": model_version,
        "artifact_sha256": actual_sha,
        "target_variable": reg_meta["target_variable"],
        "forecast_cutoff_date": FORECAST_CUTOFF_DATE,
        "forecast_start_date": FORECAST_START_DATE,
        "forecast_end_date": FORECAST_END_DATE,
        "total_areas_forecasted": int(len(out_df)),
        "total_predicted_7d_events_national_sum": round(float(out_df["predicted_event_count"].sum()), 4),
        "negative_raw_predictions_count": int(clipped_flags.sum()),
        "count_distribution": {
            "min": round(float(out_df["predicted_event_count"].min()), 4),
            "p25": round(float(out_df["predicted_event_count"].quantile(0.25)), 4),
            "median": round(float(out_df["predicted_event_count"].median()), 4),
            "mean": round(float(out_df["predicted_event_count"].mean()), 4),
            "p75": round(float(out_df["predicted_event_count"].quantile(0.75)), 4),
            "max": round(float(out_df["predicted_event_count"].max()), 4),
        },
        "areas_predicted_ge_13_events": int((out_df["predicted_event_count"] >= 13.0).sum()),
        "display_vs_raw_note": (
            "Raw floating-point predicted_event_count values are preserved for all downstream statistical "
            "analysis, ranking, and interval construction. predicted_event_count_rounded_display is provided "
            "strictly as a human-readable integer summary helper."
        ),
        "forecasts": out_df.to_dict(orient="records"),
    }
    save_json(summary, out_dir / "regression_forecasts.json")
    return out_df, summary
