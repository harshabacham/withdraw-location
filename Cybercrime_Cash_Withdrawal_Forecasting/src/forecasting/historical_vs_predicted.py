"""
historical_vs_predicted.py — Normalized Historical Baseline vs. Prospective Forecast & Backtest Comparison
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Ensures STRICT SAME-UNIT (7-day) comparisons:
1. Prospective Forecast (2026-01-01..2026-01-07) vs:
   - Full Historical 7-Day Weekly Average (2024-01-01..2025-12-31)
   - Recent Trailing 4-Week Average (2025-12-04..2025-12-31)
   - Most Recent Observed 7-Day Window (2025-12-25..2025-12-31)
2. Most Recent Completed Test Week Backtest Verification (cutoff 2025-12-21 -> 2025-12-22..2025-12-28):
   - Compares actual observed 7-day withdrawal counts against frozen Phase 5 model predictions
     on the same 40 districts.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.forecasting.forecast_metadata import (
    BACKTEST_CUTOFF_DATE,
    BACKTEST_END_DATE,
    BACKTEST_START_DATE,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    MODELS_FINAL_DIR,
    OUTPUTS_P6_DIR,
    load_json,
    save_json,
)


def run_historical_vs_predicted_analysis(
    combined_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    out_dir = OUTPUTS_P6_DIR / "historical_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normalized 7-day Prospective Comparison Table
    comp_df = combined_df[
        [
            "geographic_id",
            "geographic_name",
            "state",
            "observed_historical_rank",
            "classification_rank",
            "regression_rank",
            "observed_weekly_avg_events",
            "observed_recent_4w_weekly_avg",
            "observed_last_7d_events",
            "predicted_event_count",
            "reg_conformal_80_lower",
            "reg_conformal_80_upper",
            "predicted_probability",
            "predicted_class",
            "forecast_minus_hist_weekly_avg",
            "forecast_minus_recent_4w_avg",
            "forecast_pct_vs_hist_weekly_avg",
            "forecast_pct_vs_recent_4w_avg",
        ]
    ].copy()

    # Classify forecast change relative to recent 4-week baseline (clearly labeled analytical shift)
    def _change_bucket(delta: float) -> str:
        if delta >= 2.0:
            return "Forecast Above Recent 4w Avg (>= +2.0 events/7d)"
        if delta <= -2.0:
            return "Forecast Below Recent 4w Avg (<= -2.0 events/7d)"
        return "Forecast Stable vs Recent 4w Avg (within +/-2.0 events/7d)"

    comp_df["forecast_shift_vs_recent_4w"] = comp_df["forecast_minus_recent_4w_avg"].apply(_change_bucket)
    comp_df = comp_df.sort_values("forecast_minus_recent_4w_avg", ascending=False).reset_index(drop=True)
    comp_df.to_csv(out_dir / "historical_vs_predicted_7d_comparison.csv", index=False)

    # 2. Latest Completed Test Week Backtest Verification (cutoff 2025-12-21 -> 2025-12-22..2025-12-28)
    model_meta = load_json(MODELS_FINAL_DIR / "model_metadata.json")
    thresh_meta = load_json(MODELS_FINAL_DIR / "classification_threshold.json")
    features = model_meta["classification_final"]["input_features"]
    th = float(thresh_meta["selected_threshold"])

    cls_model = joblib.load(MODELS_FINAL_DIR / "classification_model.joblib")
    reg_model = joblib.load(MODELS_FINAL_DIR / "regression_model.joblib")

    X_bt = backtest_df[features].copy()
    bt_probs = cls_model.predict_proba(X_bt)[:, 1]
    bt_cls_pred = (bt_probs >= th).astype(int)
    bt_reg_pred = np.maximum(reg_model.predict(X_bt).astype(float), 0.0)

    bt_actual_cnt = backtest_df["future_7d_withdrawal_count"].astype(float).values
    bt_actual_cls = backtest_df["high_activity"].astype(int).values

    bt_out = pd.DataFrame({
        "geographic_id": backtest_df["geographic_id"].values,
        "geographic_name": backtest_df["geographic_name"].values,
        "state": backtest_df["state"].values,
        "backtest_cutoff_date": BACKTEST_CUTOFF_DATE,
        "backtest_window_start": BACKTEST_START_DATE,
        "backtest_window_end": BACKTEST_END_DATE,
        "actual_7d_withdrawal_count": bt_actual_cnt.astype(int),
        "predicted_7d_withdrawal_count": np.round(bt_reg_pred, 4),
        "prediction_error_pred_minus_actual": np.round(bt_reg_pred - bt_actual_cnt, 4),
        "abs_error": np.round(np.abs(bt_reg_pred - bt_actual_cnt), 4),
        "actual_high_activity": bt_actual_cls,
        "predicted_high_activity": bt_cls_pred,
        "predicted_probability": np.round(bt_probs, 6),
    }).sort_values("actual_7d_withdrawal_count", ascending=False).reset_index(drop=True)
    bt_out.to_csv(out_dir / "latest_completed_week_backtest_comparison.csv", index=False)

    bt_mae = float(mean_absolute_error(bt_actual_cnt, bt_reg_pred))
    bt_rmse = float(root_mean_squared_error(bt_actual_cnt, bt_reg_pred))
    bt_acc = float(np.mean(bt_cls_pred == bt_actual_cls))

    # Top-10 overlap on the backtest week
    bt_top10_actual = set(bt_out.nlargest(10, "actual_7d_withdrawal_count")["geographic_id"])
    bt_top10_pred = set(bt_out.nlargest(10, "predicted_7d_withdrawal_count")["geographic_id"])
    bt_top10_hits = len(bt_top10_actual.intersection(bt_top10_pred))

    summary: Dict[str, Any] = {
        "prospective_comparison_unit": "7-day district withdrawal event count",
        "prospective_window": f"{FORECAST_START_DATE} to {FORECAST_END_DATE}",
        "national_7d_totals": {
            "observed_historical_weekly_avg_sum": round(float(comp_df["observed_weekly_avg_events"].sum()), 2),
            "observed_recent_4w_weekly_avg_sum": round(float(comp_df["observed_recent_4w_weekly_avg"].sum()), 2),
            "observed_last_7d_sum": int(comp_df["observed_last_7d_events"].sum()),
            "predicted_prospective_7d_sum": round(float(comp_df["predicted_event_count"].sum()), 2),
        },
        "shift_bucket_counts": comp_df["forecast_shift_vs_recent_4w"].value_counts().to_dict(),
        "largest_positive_forecast_deltas_vs_recent_4w": comp_df.head(5)[
            [
                "geographic_id",
                "geographic_name",
                "state",
                "observed_recent_4w_weekly_avg",
                "predicted_event_count",
                "forecast_minus_recent_4w_avg",
            ]
        ].to_dict(orient="records"),
        "largest_negative_forecast_deltas_vs_recent_4w": comp_df.tail(5)[
            [
                "geographic_id",
                "geographic_name",
                "state",
                "observed_recent_4w_weekly_avg",
                "predicted_event_count",
                "forecast_minus_recent_4w_avg",
            ]
        ].to_dict(orient="records"),
        "latest_completed_test_week_backtest": {
            "cutoff_date": BACKTEST_CUTOFF_DATE,
            "window": f"{BACKTEST_START_DATE} to {BACKTEST_END_DATE}",
            "n_districts": int(len(bt_out)),
            "actual_national_sum": int(bt_actual_cnt.sum()),
            "predicted_national_sum": round(float(bt_reg_pred.sum()), 2),
            "mae": round(bt_mae, 4),
            "rmse": round(bt_rmse, 4),
            "classification_accuracy": round(bt_acc, 4),
            "top_10_regression_district_overlap": f"{bt_top10_hits}/10",
        },
        "interpretation_disclaimer": (
            "Forecast-minus-historical deltas represent model-estimated mean-reversion or momentum shifts "
            "relative to recent 4-week reported averages; they do NOT represent confirmed increases or "
            "decreases in real-world crime."
        ),
    }
    save_json(summary, out_dir / "historical_vs_predicted_summary.json")
    return comp_df, bt_out, summary
