"""
combine_forecast_outputs.py — Phase-7-Ready Combined Geographic Forecast Package
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Joins verified geographic master data, strictly labeled OBSERVED historical baselines,
frozen Classification forecasts, frozen Regression count forecasts, validated uncertainty
intervals, and separate rankings into reusable CSV and JSON files for Phase 7 Dashboard
and Phase 8 Intelligence Report integration.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

from src.forecasting.forecast_metadata import (
    OUTPUTS_P6_DIR,
    audit_columns_for_pii,
    save_json,
)


def build_combined_forecast_outputs(
    geo_master: pd.DataFrame,
    hist_district: pd.DataFrame,
    cls_forecasts: pd.DataFrame,
    reg_forecasts: pd.DataFrame,
    unc_df: pd.DataFrame,
    ranking_comp: pd.DataFrame,
    run_metadata: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    # Verify strict geographic_unit & forecast window compatibility before joining
    assert set(cls_forecasts["geographic_id"]) == set(reg_forecasts["geographic_id"]) == set(geo_master["geographic_id"]), (
        "Geographic ID mismatch across forecast tables!"
    )
    assert (cls_forecasts["geographic_level"] == "district").all() and (reg_forecasts["geographic_level"] == "district").all()
    assert (cls_forecasts["forecast_start_date"].values == reg_forecasts["forecast_start_date"].values).all()
    assert (cls_forecasts["forecast_end_date"].values == reg_forecasts["forecast_end_date"].values).all()

    combined = (
        geo_master[
            [
                "geographic_id",
                "geographic_name",
                "geographic_level",
                "country",
                "state",
                "city",
                "latitude",
                "longitude",
                "coordinate_precision_level",
                "boundary_geometry_available",
            ]
        ]
        .merge(
            hist_district[
                [
                    "geographic_id",
                    "observed_historical_rank",
                    "observed_total_withdrawal_events",
                    "observed_weekly_avg_events",
                    "observed_recent_4w_weekly_avg",
                    "observed_last_7d_events",
                    "observed_last_7d_display",
                    "observed_last_30d_events",
                    "observed_recent_4w_vs_hist_pct_diff",
                    "observed_recent_trend_category",
                    "observed_high_activity_rate",
                    "observed_median_amount_inr",
                    "observed_mean_amount_inr",
                    "top_bank_name",
                    "observed_top_bank_share",
                    "observed_bank_hhi",
                    "observed_dominant_channel",
                    "small_count_flag_last_7d",
                ]
            ],
            on="geographic_id",
            how="inner",
        )
        .merge(
            cls_forecasts[
                [
                    "forecast_run_id",
                    "geographic_id",
                    "forecast_cutoff_date",
                    "forecast_start_date",
                    "forecast_end_date",
                    "predicted_class",
                    "predicted_activity_label",
                    "predicted_probability",
                    "decision_threshold",
                    "high_activity_count_threshold_tau",
                    "model_name",
                    "model_version",
                ]
            ].rename(
                columns={
                    "model_name": "classification_model_name",
                    "model_version": "classification_model_version",
                }
            ),
            on="geographic_id",
            how="inner",
        )
        .merge(
            reg_forecasts[
                [
                    "geographic_id",
                    "predicted_event_count",
                    "predicted_event_count_rounded_display",
                    "was_clipped_non_negative",
                    "model_name",
                    "model_version",
                ]
            ].rename(
                columns={
                    "model_name": "regression_model_name",
                    "model_version": "regression_model_version",
                }
            ),
            on="geographic_id",
            how="inner",
        )
        .merge(
            unc_df.drop(columns=["geographic_name"]),
            on="geographic_id",
            how="inner",
        )
        .merge(
            ranking_comp[
                [
                    "geographic_id",
                    "classification_rank",
                    "regression_rank",
                    "rank_difference_cls_minus_reg",
                    "abs_rank_difference",
                    "agreement_category",
                    "disagreement_flag",
                    "interpretation_note",
                ]
            ],
            on="geographic_id",
            how="inner",
        )
    )

    # Normalized 7-day forecast vs historical deltas (explicitly same 7-day unit!)
    combined["forecast_minus_hist_weekly_avg"] = (
        combined["predicted_event_count"] - combined["observed_weekly_avg_events"]
    ).round(4)
    combined["forecast_minus_recent_4w_avg"] = (
        combined["predicted_event_count"] - combined["observed_recent_4w_weekly_avg"]
    ).round(4)
    combined["forecast_pct_vs_hist_weekly_avg"] = (
        (combined["predicted_event_count"] / combined["observed_weekly_avg_events"].replace(0, pd.NA) - 1.0) * 100.0
    ).round(2)
    combined["forecast_pct_vs_recent_4w_avg"] = (
        (combined["predicted_event_count"] / combined["observed_recent_4w_weekly_avg"].replace(0, pd.NA) - 1.0) * 100.0
    ).round(2)

    # Privacy check: guarantee ZERO PII columns
    pii_hits = audit_columns_for_pii(combined.columns)
    assert len(pii_hits) == 0, f"PII-like columns detected in combined forecast output: {pii_hits}"
    assert len(combined) == len(geo_master), "Row count mismatch in combined output!"

    # Sort deterministically by regression_rank (keeping both ranks explicit)
    combined = combined.sort_values(["regression_rank", "geographic_id"]).reset_index(drop=True)

    out_dir = OUTPUTS_P6_DIR / "geographic_rankings"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_dir / "combined_geographic_forecasts.csv", index=False)

    payload: Dict[str, Any] = {
        "metadata": run_metadata,
        "schema_notes": {
            "observed_columns_prefix": "observed_* columns strictly represent historical observed counts (2024-01-01 to 2025-12-31).",
            "predicted_columns_prefix": "predicted_* and reg_*/cls_* columns strictly represent prospective 7-day model forecasts (2026-01-01 to 2026-01-07).",
            "separate_rankings_policy": "classification_rank and regression_rank are kept strictly separate; no arbitrary combined risk score is computed.",
        },
        "areas": combined.to_dict(orient="records"),
    }
    save_json(payload, out_dir / "combined_geographic_forecasts.json")
    return combined, payload
