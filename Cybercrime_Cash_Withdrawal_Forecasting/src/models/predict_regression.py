"""
predict_regression.py — Reusable Regression Count Inference Utility
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Loads a trusted local serialized regression Pipeline (.joblib) and outputs
structured district-level 7-day withdrawal count forecasts with forecast window metadata.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


TRUSTED_MODELS_ROOT = Path("Cybercrime_Cash_Withdrawal_Forecasting/models/regression").resolve()


def predict_withdrawal_counts(
    model_path: str | Path,
    features_df: pd.DataFrame,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """
    Generate district-level 7-day withdrawal count forecasts using a saved pipeline.
    Does NOT silently clip negative predictions; callers inspect raw model behavior transparently.
    """
    resolved = Path(model_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    if TRUSTED_MODELS_ROOT not in resolved.parents:
        raise ValueError(f"Refusing to load model outside trusted directory: {TRUSTED_MODELS_ROOT}")

    pipe = joblib.load(resolved)
    preds = np.asarray(pipe.predict(features_df), dtype=float)

    out = pd.DataFrame({
        "district": features_df["district"].astype(str) if "district" in features_df.columns else "Unknown",
        "state": features_df["state"].astype(str) if "state" in features_df.columns else "Unknown",
        "predicted_7d_withdrawal_count": np.round(preds, 4),
    })

    if "reference_date" in features_df.columns:
        ref = pd.to_datetime(features_df["reference_date"])
        out["forecast_cutoff_date"] = ref.dt.strftime("%Y-%m-%d")
        out["forecast_period_start"] = (ref + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        out["forecast_period_end"] = (ref + pd.Timedelta(days=horizon_days)).dt.strftime("%Y-%m-%d")

    return out
