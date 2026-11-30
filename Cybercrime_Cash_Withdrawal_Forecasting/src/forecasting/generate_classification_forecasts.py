"""
generate_classification_forecasts.py — Frozen Phase 5 Classification Forecast Generator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Loads ONLY the frozen Phase 5 classification pipeline (models/final/classification_model.joblib)
and Validation-selected decision threshold (models/final/classification_threshold.json, th=0.42).
Never trains or refits any model.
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


def run_classification_forecasts(
    prospective_features: pd.DataFrame,
    forecast_run_id: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    model_path = MODELS_FINAL_DIR / "classification_model.joblib"
    thresh_path = MODELS_FINAL_DIR / "classification_threshold.json"
    meta_path = MODELS_FINAL_DIR / "model_metadata.json"

    model_meta = load_json(meta_path)
    thresh_meta = load_json(thresh_path)
    cls_meta = model_meta["classification_final"]

    # Verify frozen artifact integrity via SHA-256
    actual_sha = compute_file_sha256(model_path)
    expected_sha = cls_meta["artifact_info"]["sha256"]
    assert actual_sha == expected_sha, (
        f"Classification model SHA-256 mismatch! actual={actual_sha}, expected={expected_sha}"
    )

    expected_features = cls_meta["input_features"]
    decision_threshold = float(thresh_meta["selected_threshold"])
    tau_count = int(cls_meta["threshold_tau_train"])
    model_name = str(cls_meta["selected_model_name"])
    model_version = "phase5_frozen_v1"

    model = joblib.load(model_path)
    X_pred = prospective_features[expected_features].copy()

    probas = model.predict_proba(X_pred)[:, 1]
    assert np.all(np.isfinite(probas)), "Non-finite classification probabilities detected!"
    assert np.all((probas >= 0.0) & (probas <= 1.0)), "Probabilities outside [0, 1]!"

    pred_classes = (probas >= decision_threshold).astype(int)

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
        "predicted_class": pred_classes,
        "predicted_activity_label": np.where(
            pred_classes == 1,
            f"High Activity (Forecast >= {tau_count} events/7d)",
            f"Low/Normal Activity (Forecast < {tau_count} events/7d)",
        ),
        "predicted_probability": np.round(probas.astype(float), 6),
        "decision_threshold": decision_threshold,
        "high_activity_count_threshold_tau": tau_count,
        "model_name": model_name,
        "model_version": model_version,
    })

    out_dir = OUTPUTS_P6_DIR / "classification_forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "classification_forecasts.csv", index=False)

    summary = {
        "forecast_run_id": forecast_run_id,
        "data_type": "PREDICTED_FORECAST",
        "dataset_disclosure": DATASET_DISCLOSURE,
        "model_name": model_name,
        "algorithm": cls_meta["algorithm"],
        "model_version": model_version,
        "artifact_sha256": actual_sha,
        "decision_threshold": decision_threshold,
        "high_activity_count_threshold_tau": tau_count,
        "forecast_cutoff_date": FORECAST_CUTOFF_DATE,
        "forecast_start_date": FORECAST_START_DATE,
        "forecast_end_date": FORECAST_END_DATE,
        "total_areas_forecasted": int(len(out_df)),
        "predicted_high_activity_areas": int((out_df["predicted_class"] == 1).sum()),
        "predicted_low_activity_areas": int((out_df["predicted_class"] == 0).sum()),
        "predicted_high_activity_share_pct": round(float((out_df["predicted_class"] == 1).mean() * 100.0), 2),
        "probability_summary": {
            "min": round(float(out_df["predicted_probability"].min()), 6),
            "p25": round(float(out_df["predicted_probability"].quantile(0.25)), 6),
            "median": round(float(out_df["predicted_probability"].median()), 6),
            "mean": round(float(out_df["predicted_probability"].mean()), 6),
            "p75": round(float(out_df["predicted_probability"].quantile(0.75)), 6),
            "max": round(float(out_df["predicted_probability"].max()), 6),
        },
        "caveat": (
            "predicted_probability is a supervised logistic regression model score estimating the likelihood "
            f"of >= {tau_count} reported withdrawal events in the district during {FORECAST_START_DATE}..{FORECAST_END_DATE}. "
            "It is NOT proof of criminal activity and must be reviewed with human analytical oversight."
        ),
        "forecasts": out_df.to_dict(orient="records"),
    }
    save_json(summary, out_dir / "classification_forecasts.json")
    return out_df, summary
