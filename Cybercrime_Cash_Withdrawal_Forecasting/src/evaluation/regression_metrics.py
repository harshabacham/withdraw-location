"""
regression_metrics.py — Comprehensive Count Regression Metrics & Diagnostics
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Computes:
- MAE, MSE, RMSE, R-squared, Mean Poisson Deviance (strictly on positive predictions)
- Weekly Top-K Activity Capture Rate (K=5, 10)
- Count Prediction Diagnostics: negative counts, fractional share, zero-prediction count,
  mean bias, median/P90/P95/max absolute errors
- Sliced performance: high-count (>= 13) vs medium-count (5..12) vs low-count (<= 4) areas
- Per-district MAE, RMSE, and mean bias breakdown
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


def compute_weekly_activity_capture(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k_values: Iterable[int] = (5, 10),
    date_col: str = "forecast_cutoff_date",
) -> Dict[str, float]:
    """Mean weekly share of actual reported withdrawal events captured in top-K predicted districts."""
    df = pd.DataFrame({
        "date": meta_df[date_col].astype(str).values,
        "district": meta_df["district"].astype(str).values if "district" in meta_df.columns else np.arange(len(y_true)),
        "y": np.asarray(y_true, dtype=float),
        "yhat": np.asarray(y_pred, dtype=float),
    })
    out: Dict[str, float] = {}
    for k in k_values:
        k_int = int(k)
        shares: List[float] = []
        for _, grp in df.groupby("date", sort=True):
            total = float(grp["y"].sum())
            if total <= 0:
                continue
            top = grp.sort_values(["yhat", "district"], ascending=[False, True]).head(k_int)
            shares.append(float(top["y"].sum()) / total)
        out[f"top_{k_int}_activity_capture_rate"] = round(float(np.mean(shares)) if shares else 0.0, 4)
    return out


def compute_count_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    high_count_threshold: float = 13.0,
) -> Dict[str, Any]:
    """Audit count-specific properties: non-negativity, fractionality, zeros, bias, and regime slices."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p  # positive => under-prediction; negative => over-prediction
    abs_err = np.abs(residuals)

    is_fractional = np.abs(y_p - np.round(y_p)) > 1e-6

    slices: Dict[str, Any] = {}
    masks = {
        "low_count_0_to_4": y_t <= 4,
        "medium_count_5_to_12": (y_t >= 5) & (y_t < high_count_threshold),
        "high_count_ge_13": y_t >= high_count_threshold,
    }
    for sname, mask in masks.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            slices[sname] = {"n": 0, "mae": None, "rmse": None, "mean_bias_pred_minus_actual": None}
        else:
            slices[sname] = {
                "n": cnt,
                "actual_mean": round(float(np.mean(y_t[mask])), 4),
                "pred_mean": round(float(np.mean(y_p[mask])), 4),
                "mae": round(float(mean_absolute_error(y_t[mask], y_p[mask])), 4),
                "rmse": round(float(root_mean_squared_error(y_t[mask], y_p[mask])), 4),
                "mean_bias_pred_minus_actual": round(float(np.mean(y_p[mask] - y_t[mask])), 4),
            }

    return {
        "negative_prediction_count": int(np.sum(y_p < 0)),
        "negative_prediction_pct": round(float(np.mean(y_p < 0) * 100.0), 3),
        "fractional_prediction_count": int(np.sum(is_fractional)),
        "fractional_prediction_pct": round(float(np.mean(is_fractional) * 100.0), 3),
        "zero_or_near_zero_pred_count": int(np.sum(y_p <= 0.5)),
        "actual_zero_count": int(np.sum(y_t == 0)),
        "min_prediction": round(float(np.min(y_p)), 4),
        "max_prediction": round(float(np.max(y_p)), 4),
        "mean_actual": round(float(np.mean(y_t)), 4),
        "mean_predicted": round(float(np.mean(y_p)), 4),
        "mean_bias_pred_minus_actual": round(float(np.mean(y_p - y_t)), 4),
        "median_residual_actual_minus_pred": round(float(np.median(residuals)), 4),
        "residual_std": round(float(np.std(residuals, ddof=1)), 4),
        "abs_error_p50": round(float(np.percentile(abs_err, 50)), 4),
        "abs_error_p90": round(float(np.percentile(abs_err, 90)), 4),
        "abs_error_p95": round(float(np.percentile(abs_err, 95)), 4),
        "abs_error_max": round(float(np.max(abs_err)), 4),
        "regime_slices": slices,
    }


def compute_geographic_error_table(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Per-district MAE, RMSE, bias, and sample count table for spatial error auditing."""
    df = pd.DataFrame({
        "district": meta_df["district"].astype(str).values,
        "state": meta_df["state"].astype(str).values if "state" in meta_df.columns else "Unknown",
        "actual": np.asarray(y_true, dtype=float),
        "predicted": np.asarray(y_pred, dtype=float),
    })
    df["error"] = df["predicted"] - df["actual"]
    df["abs_error"] = df["error"].abs()
    df["sq_error"] = df["error"] ** 2

    agg = (
        df.groupby(["district", "state"], as_index=False)
        .agg(
            n_weeks=("actual", "count"),
            actual_mean=("actual", "mean"),
            predicted_mean=("predicted", "mean"),
            mae=("abs_error", "mean"),
            mse=("sq_error", "mean"),
            mean_bias=("error", "mean"),
            max_abs_error=("abs_error", "max"),
        )
    )
    agg["rmse"] = np.sqrt(agg["mse"])
    agg = agg.drop(columns=["mse"]).sort_values("mae", ascending=False).reset_index(drop=True)
    for col in ("actual_mean", "predicted_mean", "mae", "rmse", "mean_bias", "max_abs_error"):
        agg[col] = agg[col].round(4)
    return agg


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame,
    high_count_threshold: float = 13.0,
) -> Dict[str, Any]:
    """Compute complete regression evaluation dictionary preserving raw unclipped predictions."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    mae = round(float(mean_absolute_error(y_t, y_p)), 4)
    mse = round(float(mean_squared_error(y_t, y_p)), 4)
    rmse = round(float(root_mean_squared_error(y_t, y_p)), 4)
    r2 = round(float(r2_score(y_t, y_p)), 4) if float(np.var(y_t)) > 0 else None

    if np.all(y_p > 0):
        poisson_dev: float | None = round(float(mean_poisson_deviance(y_t, y_p)), 4)
        poisson_dev_note = None
    else:
        poisson_dev = None
        poisson_dev_note = f"Undefined: {int(np.sum(y_p <= 0))} predictions are <= 0."

    capture = compute_weekly_activity_capture(meta_df, y_t, y_p, k_values=(5, 10))
    diag = compute_count_diagnostics(y_t, y_p, high_count_threshold=high_count_threshold)

    # Also compute rounded-display sensitivity (documented transparently; raw metrics remain primary)
    y_p_round = np.clip(np.round(y_p), 0.0, None)
    rounded_display_mae = round(float(mean_absolute_error(y_t, y_p_round)), 4)
    rounded_display_rmse = round(float(root_mean_squared_error(y_t, y_p_round)), 4)

    return {
        "n_samples": int(len(y_t)),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mean_poisson_deviance": poisson_dev,
        "mean_poisson_deviance_note": poisson_dev_note,
        **capture,
        "rounded_display_mae": rounded_display_mae,
        "rounded_display_rmse": rounded_display_rmse,
        "count_diagnostics": diag,
    }
