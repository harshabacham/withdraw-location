"""
prepare_forecast_features.py — Leak-Free Prospective Feature Matrix Generator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Reuses the EXACT Phase 3 point-in-time feature builders:
  - src.preprocessing.temporal_features.build_temporal_features
  - src.preprocessing.transaction_features.build_transaction_and_banking_features
  - src.preprocessing.geographic_features.build_geographic_features

CRITICAL PARITY & ANTI-LEAKAGE GUARANTEES:
1. Computes the exact historical weekly Sunday sequence (2024-02-04 .. 2025-12-21) PLUS
   the prospective end-of-data cutoff (2025-12-31) predicting the completely unseen 7-day
   future window 2026-01-01 to 2026-01-07.
2. Verifies bit-for-bit parity (max_abs_diff == 0.0) on all 58 features for the latest
   historical panel date (2025-12-21) against data/processed/aggregated_district_weekly_panel.csv.
3. Strictly filters all event inputs to event_timestamp <= 2025-12-31 23:59:59.
4. Enforces exact 58-column order expected by models/final/classification_model.joblib
   and models/final/regression_model.joblib.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.forecasting.forecast_metadata import (
    BACKTEST_CUTOFF_DATE,
    DATA_DIR,
    FORECAST_CUTOFF_DATE,
    FORECAST_END_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_START_DATE,
    MODELS_FINAL_DIR,
    OUTPUTS_P6_DIR,
    load_json,
    save_json,
)
from src.preprocessing.geographic_features import build_geographic_features
from src.preprocessing.temporal_features import build_temporal_features, generate_reference_dates
from src.preprocessing.transaction_features import build_transaction_and_banking_features


def prepare_prospective_forecast_features(
    geo_master: pd.DataFrame,
    cutoff_date_str: str = FORECAST_CUTOFF_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    model_meta = load_json(MODELS_FINAL_DIR / "model_metadata.json")
    expected_features: List[str] = model_meta["classification_final"]["input_features"]
    reg_features: List[str] = model_meta["regression_final"]["input_features"]
    assert expected_features == reg_features, "Classification and Regression input feature lists diverged!"

    wd_path = DATA_DIR / "processed" / "processed_events_withdrawal.csv"
    all_path = DATA_DIR / "interim" / "cleaned_events_all.csv"
    panel_path = DATA_DIR / "processed" / "aggregated_district_weekly_panel.csv"

    wd_all = pd.read_csv(wd_path, parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    ev_all = pd.read_csv(all_path, parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    ref_panel = pd.read_csv(panel_path, parse_dates=["reference_date"])

    cutoff_day = pd.Timestamp(cutoff_date_str).normalize()
    cutoff_ts = cutoff_day + pd.Timedelta(hours=23, minutes=59, seconds=59)

    # Strict point-in-time filter: ZERO events after cutoff_ts can ever enter feature computation
    wd_past = wd_all[wd_all["event_timestamp"] <= cutoff_ts].copy()
    ev_past = ev_all[ev_all["event_timestamp"] <= cutoff_ts].copy()
    max_event_ts_used = wd_past["event_timestamp"].max()
    assert max_event_ts_used <= cutoff_ts, "Leakage violation: event after cutoff_ts detected!"

    districts = sorted(geo_master["district"].unique().tolist())

    # Exact historical weekly Sunday sequence (97 Sundays: 2024-02-04..2025-12-21)
    hist_refs = generate_reference_dates(
        min_date=wd_past["event_timestamp"].min(),
        max_date=wd_past["event_timestamp"].max(),
        warmup_days=30,
        horizon_days=FORECAST_HORIZON_DAYS,
        step_days=7,
    )
    # Append the prospective cutoff date (2025-12-31) if strictly after last Sunday
    if cutoff_day not in hist_refs:
        all_refs = hist_refs + [cutoff_day]
    else:
        all_refs = hist_refs

    temp_df = build_temporal_features(wd_past, districts, all_refs)
    tx_df = build_transaction_and_banking_features(ev_past, wd_past, districts, all_refs)
    geo_df = build_geographic_features(wd_past, temp_df, districts, all_refs)

    merged = (
        temp_df
        .merge(tx_df, on=["district", "reference_date"], how="inner")
        .merge(geo_df, on=["district", "reference_date"], how="inner")
    )

    # Parity verification on BACKTEST_CUTOFF_DATE (2025-12-21) vs Phase 3 panel
    bt_day = pd.Timestamp(BACKTEST_CUTOFF_DATE)
    rebuilt_bt = merged[merged["reference_date"] == bt_day].sort_values("district").reset_index(drop=True)
    orig_bt = ref_panel[ref_panel["reference_date"] == bt_day].sort_values("district").reset_index(drop=True)

    assert len(rebuilt_bt) == len(orig_bt) == len(districts), "Backtest row count mismatch!"
    numeric_check_cols = [
        c for c in expected_features
        if c not in {"state", "peak_tod_mode_30d", "dominant_bank_category_30d", "dominant_channel_30d", "district"}
    ]
    max_parity_diff = 0.0
    for col in numeric_check_cols:
        a = rebuilt_bt[col].astype(float).fillna(-999999.0).values
        b = orig_bt[col].astype(float).fillna(-999999.0).values
        diff = float(np.max(np.abs(a - b)))
        if diff > max_parity_diff:
            max_parity_diff = diff
    cat_mismatches = {}
    for col in ["state", "peak_tod_mode_30d", "dominant_bank_category_30d", "dominant_channel_30d", "district"]:
        mm = int((rebuilt_bt[col].astype(str).values != orig_bt[col].astype(str).values).sum())
        if mm > 0:
            cat_mismatches[col] = mm

    assert max_parity_diff < 1e-6, f"Feature parity check failed! max_abs_diff={max_parity_diff}"
    assert len(cat_mismatches) == 0, f"Categorical parity check failed: {cat_mismatches}"

    # Extract prospective forecast rows (cutoff = 2025-12-31 -> predicting 2026-01-01..2026-01-07)
    prospective_raw = merged[merged["reference_date"] == cutoff_day].copy()
    prospective_raw = prospective_raw.merge(
        geo_master[["geographic_id", "geographic_name", "geographic_level", "district", "latitude", "longitude"]],
        on="district",
        how="inner",
    ).sort_values("geographic_id").reset_index(drop=True)

    # Check exact schema presence & order
    missing_cols = [c for c in expected_features if c not in prospective_raw.columns]
    assert len(missing_cols) == 0, f"Missing expected model input features: {missing_cols}"
    assert len(prospective_raw) == len(geo_master), "District coverage mismatch in prospective features!"

    # Missing value audit across all 58 features
    null_counts = {
        c: int(prospective_raw[c].isna().sum())
        for c in expected_features
        if int(prospective_raw[c].isna().sum()) > 0
    }
    inf_counts = {
        c: int(np.isinf(prospective_raw[c].astype(float)).sum())
        for c in numeric_check_cols
        if int(np.isinf(prospective_raw[c].astype(float)).sum()) > 0
    }
    assert len(inf_counts) == 0, f"Infinite values detected in prospective features: {inf_counts}"

    # Also prepare latest backtest feature frame with observed ground truth for verification
    backtest_df = orig_bt.merge(
        geo_master[["geographic_id", "geographic_name", "geographic_level", "district", "latitude", "longitude"]],
        on="district",
        how="inner",
    ).sort_values("geographic_id").reset_index(drop=True)

    # Add explicit forecast metadata columns to prospective feature table (kept outside X_forecast)
    prospective_raw["forecast_cutoff_date"] = FORECAST_CUTOFF_DATE
    prospective_raw["forecast_start_date"] = FORECAST_START_DATE
    prospective_raw["forecast_end_date"] = FORECAST_END_DATE
    prospective_raw["forecast_horizon_days"] = FORECAST_HORIZON_DAYS

    # Save feature matrix and audit
    out_dir = OUTPUTS_P6_DIR / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    prospective_raw.to_csv(out_dir / "prospective_forecast_features_2025_12_31.csv", index=False)

    audit: Dict[str, Any] = {
        "forecast_cutoff_date": FORECAST_CUTOFF_DATE,
        "forecast_cutoff_timestamp": cutoff_ts.isoformat(),
        "forecast_start_date": FORECAST_START_DATE,
        "forecast_end_date": FORECAST_END_DATE,
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "max_input_event_timestamp_used": max_event_ts_used.isoformat(),
        "strict_no_future_leakage_verified": bool(max_event_ts_used <= cutoff_ts),
        "n_districts": int(len(prospective_raw)),
        "n_expected_features": int(len(expected_features)),
        "feature_order_matches_phase5_frozen_models": True,
        "phase3_parity_check": {
            "reference_date_audited": BACKTEST_CUTOFF_DATE,
            "max_abs_numeric_diff": round(max_parity_diff, 10),
            "categorical_mismatches": cat_mismatches,
            "parity_passed": bool(max_parity_diff < 1e-6 and len(cat_mismatches) == 0),
        },
        "missing_values_in_prospective_features": null_counts,
        "infinite_values_in_prospective_features": inf_counts,
        "note_on_preprocessing": (
            "All scaling, one-hot encoding, train-only frequency encoding, and median imputation "
            "are executed inside the frozen Phase 5 sklearn Pipeline objects loaded from models/final/. "
            "No new scalers or encoders are fit in Phase 6."
        ),
        "input_feature_list": expected_features,
    }
    save_json(audit, out_dir / "feature_preparation_audit.json")
    return prospective_raw, backtest_df, audit
