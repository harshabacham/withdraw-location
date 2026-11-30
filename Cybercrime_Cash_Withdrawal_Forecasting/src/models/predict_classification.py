"""
predict_classification.py — Reusable Classification Inference Utility
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Loads a trusted local serialized classification Pipeline (.joblib) and outputs
structured district-level probability and class forecasts with forecast window metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd


TRUSTED_MODELS_ROOT = Path("Cybercrime_Cash_Withdrawal_Forecasting/models/classification").resolve()


def predict_high_activity(
    model_path: str | Path,
    features_df: pd.DataFrame,
    decision_threshold: Optional[float] = None,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """
    Generate district-level high-activity probability and class forecasts using a saved pipeline.
    Validates that model_path resides within the trusted local classification models directory.
    """
    resolved = Path(model_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    if TRUSTED_MODELS_ROOT not in resolved.parents:
        raise ValueError(f"Refusing to load model outside trusted directory: {TRUSTED_MODELS_ROOT}")

    pipe = joblib.load(resolved)
    probs = pipe.predict_proba(features_df)[:, 1]
    if decision_threshold is None:
        preds = pipe.predict(features_df).astype(int)
    else:
        preds = (probs >= float(decision_threshold)).astype(int)

    out = pd.DataFrame({
        "district": features_df["district"].astype(str) if "district" in features_df.columns else "Unknown",
        "state": features_df["state"].astype(str) if "state" in features_df.columns else "Unknown",
        "predicted_class": preds,
        "predicted_prob_high_activity": np.round(probs, 6),
    })

    if "reference_date" in features_df.columns:
        ref = pd.to_datetime(features_df["reference_date"])
        out["forecast_cutoff_date"] = ref.dt.strftime("%Y-%m-%d")
        out["forecast_period_start"] = (ref + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        out["forecast_period_end"] = (ref + pd.Timedelta(days=horizon_days)).dt.strftime("%Y-%m-%d")

    return out
