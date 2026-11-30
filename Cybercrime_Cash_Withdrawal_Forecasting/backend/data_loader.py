"""
data_loader.py — Reusable, Fault-Tolerant Phase 2–6 Artifact Loader & Sanitizer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 7)

STRICT GUARANTEES:
- Loads ONLY genuine saved Phase 5 & Phase 6 artifacts (zero fabricated numbers).
- Never retrains models or alters frozen classification threshold (0.42).
- Never exposes internal filesystem paths, secrets, or PII fields in API outputs.
- Gracefully reports missing optional or required artifacts so the UI can show clean empty states.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_P5 = PROJECT_ROOT / "outputs" / "phase_5"
OUTPUTS_P6 = PROJECT_ROOT / "outputs" / "phase_6"
MODELS_FINAL = PROJECT_ROOT / "models" / "final"
MODELS_EVAL = PROJECT_ROOT / "models" / "evaluation"
DATA_GEO = PROJECT_ROOT / "data" / "geographic"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase_7" / "reports"

RESPONSIBLE_USE_DISCLAIMER = (
    "These results are analytical estimates derived from historical reported data. "
    "Predictions do not establish that a crime has occurred or will occur. "
    "They should not be used as the sole basis for enforcement action, investigation, "
    "or decisions affecting individuals. Human verification and additional evidence are required."
)

DATASET_DISCLOSURE = (
    "Documented Synthetic Indian Prototype Dataset (district-level granularity only; "
    "40 districts across 10 states, 2024-01-01 to 2025-12-31). "
    "All counts reflect reported cybercrime withdrawal events, not field-verified physical withdrawals."
)

# Plain-language explanations for top engineered features (for Feature Importance page & PDF)
FEATURE_EXPLANATIONS: Dict[str, str] = {
    "expanding_area_mean_7d": "Strictly past expanding historical average of weekly reported withdrawal counts in the district (baseline structural volume).",
    "count_prev_7d": "Reported withdrawal events observed in the district during the immediately preceding 7 days.",
    "count_prev_14d": "Reported withdrawal events observed in the district during the preceding 14 days.",
    "count_prev_30d": "Reported withdrawal events observed in the district during the preceding 30 days.",
    "rolling_mean_7d_4w": "Four-week trailing rolling mean of 7-day reported withdrawal counts.",
    "rolling_std_7d_4w": "Four-week trailing volatility (standard deviation) of weekly withdrawal counts.",
    "non_withdrawal_complaint_count_30d": "Contextual non-withdrawal cybercrime complaints reported in the same district over the prior 30 days.",
    "log1p_total_amount_30d": "Log-transformed cumulative reported transaction value in the district over the prior 30 days.",
    "log1p_median_amount_30d": "Log-transformed median reported transaction value over the prior 30 days.",
    "log1p_mean_amount_30d": "Log-transformed mean reported transaction value over the prior 30 days.",
    "log1p_max_amount_30d": "Log-transformed maximum single reported transaction value over the prior 30 days.",
    "lag_2w_count": "Reported withdrawal count observed two weeks prior to the forecast cutoff.",
    "lag_3w_count": "Reported withdrawal count observed three weeks prior to the forecast cutoff.",
    "lag_4w_count": "Reported withdrawal count observed four weeks prior to the forecast cutoff.",
    "district_rank_in_state_30d": "District volume rank within its parent state over the trailing 30 days.",
    "area_share_of_state_30d": "District share of its parent state's trailing 30-day reported withdrawal activity.",
    "state_total_prev_7d": "Parent state total reported withdrawal counts in the preceding 7 days.",
    "state_total_prev_30d": "Parent state total reported withdrawal counts in the preceding 30 days.",
    "wow_count_change": "Week-over-week change between the most recent 7-day count and the prior week.",
    "trend_ratio_7d_vs_30d": "Short-term momentum ratio comparing recent 7-day activity against the 30-day weekly pace.",
    "area_ratio_vs_expanding_mean": "Ratio of recent 7-day count relative to the district's expanding historical mean.",
    "days_since_last_event": "Recency indicator measuring calendar days elapsed since the last reported event before cutoff.",
    "top_bank_count_30d": "Number of trailing 30-day reported events linked to the most frequently reported bank in the district.",
    "unique_banks_30d": "Count of distinct reported banking institutions observed in the district over the prior 30 days.",
    "bank_concentration_hhi_30d": "Herfindahl-Hirschman Index measuring reported bank concentration (higher indicates fewer dominant banks).",
    "share_evening_30d": "Fraction of trailing 30-day reported withdrawal events occurring during evening hours (18:00–23:59).",
    "share_morning_30d": "Fraction of trailing 30-day reported withdrawal events occurring during morning hours (06:00–11:59).",
    "share_afternoon_30d": "Fraction of trailing 30-day reported withdrawal events occurring during afternoon hours (12:00–17:59).",
    "share_night_30d": "Fraction of trailing 30-day reported withdrawal events occurring during night hours (00:00–05:59).",
    "share_atm_channel_30d": "Proportion of trailing 30-day withdrawal events reported through the ATM channel.",
    "share_aeps_channel_30d": "Proportion of trailing 30-day withdrawal events reported through AePS / Business Correspondent agents.",
    "share_mule_channel_30d": "Proportion of trailing 30-day withdrawal events categorized as Mule Cash-Out.",
    "area_nonzero_rate_12w": "Fraction of the preceding 12 weeks with at least one reported withdrawal event.",
    "district_centroid_lat": "Latitude of the verified administrative district centroid (captures regional spatial gradients).",
    "district_centroid_lon": "Longitude of the verified administrative district centroid (captures regional spatial gradients).",
    "ref_year": "Calendar year at the forecast reference cutoff.",
    "ref_month": "Calendar month at the forecast reference cutoff.",
    "ref_week_of_year": "ISO week number capturing seasonal calendar patterns.",
    "sin_month": "Cyclical sine encoding of calendar month for smooth seasonality.",
    "cos_month": "Cyclical cosine encoding of calendar month for smooth seasonality.",
    "median_reporting_lag_hrs_30d": "Median elapsed hours between reported event timestamp and complaint filing timestamp.",
    "weekend_event_share_30d": "Fraction of trailing 30-day reported events occurring on Saturdays or Sundays.",
    "district": "Train-only frequency-encoded district historical prevalence indicator.",
}

FORBIDDEN_RESPONSE_KEYS = {
    "artifact_path",
    "frozen_artifact_path",
    "native_file",
    "perm_file",
    "file_path",
    "source_path",
}


def clean_scalar(value: Any) -> Any:
    """Convert numpy/pandas NaN/Inf scalars safely to JSON-compatible primitives."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            v = value.item()
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            return v
        except Exception:
            return str(value)
    return value


def sanitize_dict(obj: Any) -> Any:
    """Recursively strip any internal filesystem path keys and clean NaN/Inf values."""
    if isinstance(obj, dict):
        return {
            k: sanitize_dict(v)
            for k, v in obj.items()
            if k not in FORBIDDEN_RESPONSE_KEYS
        }
    if isinstance(obj, list):
        return [sanitize_dict(item) for item in obj]
    return clean_scalar(obj)


def df_to_clean_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({k: clean_scalar(v) for k, v in row.items()})
    return records


class ArtifactStore:
    """Centralized, validated read-only loader for Phase 5 and Phase 6 artifacts."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.root = project_root or PROJECT_ROOT
        self.p5 = self.root / "outputs" / "phase_5"
        self.p6 = self.root / "outputs" / "phase_6"
        self.models_final = self.root / "models" / "final"
        self.models_eval = self.root / "models" / "evaluation"
        self.geo_dir = self.root / "data" / "geographic"
        self.reports_dir = self.root / "outputs" / "phase_7" / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _read_csv(self, path: Path, required_cols: Optional[List[str]] = None) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        if not path.exists():
            return None, f"Required artifact missing: {path.name}"
        try:
            df = pd.read_csv(path)
        except Exception:
            return None, f"Unable to parse CSV artifact: {path.name}"
        if df.empty:
            return df, f"Artifact is empty: {path.name}"
        if required_cols:
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                return None, f"Artifact {path.name} missing required columns: {', '.join(missing)}"
        return df, None

    def _read_json(self, path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not path.exists():
            return None, f"Required artifact missing: {path.name}"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f), None
        except Exception:
            return None, f"Unable to parse JSON artifact: {path.name}"

    def health_summary(self) -> Dict[str, Any]:
        checks = {
            "combined_forecasts": (self.p6 / "geographic_rankings" / "combined_geographic_forecasts.csv").exists(),
            "classification_forecasts": (self.p6 / "classification_forecasts" / "classification_forecasts.csv").exists(),
            "regression_forecasts": (self.p6 / "regression_forecasts" / "regression_forecasts.csv").exists(),
            "historical_district_summary": (self.p6 / "historical_analysis" / "historical_district_summary.csv").exists(),
            "historical_monthly_series": (self.p6 / "historical_analysis" / "historical_monthly_series.csv").exists(),
            "geographic_master": (self.geo_dir / "reference" / "geographic_master_districts.csv").exists(),
            "phase5_model_metadata": (self.models_final / "model_metadata.json").exists(),
            "phase5_classification_metrics": (self.models_eval / "classification_metrics.json").exists(),
            "phase5_regression_metrics": (self.models_eval / "regression_metrics.json").exists(),
            "phase5_feature_importance": (self.p5 / "explainability" / "feature_importance_report.json").exists(),
        }
        all_ready = all(checks.values())
        return {
            "status": "healthy" if all_ready else "degraded",
            "artifacts_ready": all_ready,
            "artifact_checks": checks,
            "missing_count": sum(1 for v in checks.values() if not v),
        }

    def load_combined_forecasts(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "geographic_rankings" / "combined_geographic_forecasts.csv",
            required_cols=[
                "geographic_id",
                "geographic_name",
                "geographic_level",
                "state",
                "latitude",
                "longitude",
                "predicted_class",
                "predicted_probability",
                "predicted_event_count",
                "classification_rank",
                "regression_rank",
            ],
        )

    def load_classification_forecasts(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "classification_forecasts" / "classification_forecasts.csv",
            required_cols=[
                "geographic_id",
                "geographic_name",
                "forecast_start_date",
                "forecast_end_date",
                "predicted_class",
                "predicted_probability",
                "decision_threshold",
                "model_name",
            ],
        )

    def load_regression_forecasts(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "regression_forecasts" / "regression_forecasts.csv",
            required_cols=[
                "geographic_id",
                "geographic_name",
                "forecast_start_date",
                "forecast_end_date",
                "predicted_event_count",
                "model_name",
            ],
        )

    def load_historical_district(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "historical_analysis" / "historical_district_summary.csv",
            required_cols=[
                "geographic_id",
                "geographic_name",
                "state",
                "observed_total_withdrawal_events",
                "observed_weekly_avg_events",
            ],
        )

    def load_historical_state(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "historical_analysis" / "historical_state_summary.csv",
            required_cols=["state", "observed_total_withdrawal_events"],
        )

    def load_monthly_series(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "historical_analysis" / "historical_monthly_series.csv",
            required_cols=["event_month", "observed_withdrawal_events"],
        )

    def load_weekly_district_series(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.p6 / "historical_analysis" / "historical_weekly_district_series.csv",
            required_cols=["event_week_start", "district", "observed_withdrawal_events"],
        )

    def load_geo_master(self) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        return self._read_csv(
            self.geo_dir / "reference" / "geographic_master_districts.csv",
            required_cols=["geographic_id", "geographic_name", "geographic_level", "state", "latitude", "longitude"],
        )

    def get_overview_payload(self) -> Dict[str, Any]:
        combined, err_c = self.load_combined_forecasts()
        hist_summary, _ = self._read_json(self.p6 / "historical_analysis" / "historical_geographic_summary.json")
        monthly, _ = self.load_monthly_series()
        state_df, _ = self.load_historical_state()
        manifest, _ = self._read_json(self.p6 / "phase6_execution_manifest.json")
        val_report, _ = self._read_json(self.p6 / "validation" / "forecast_validation_report.json")
        unc_report, _ = self._read_json(self.p6 / "validation" / "uncertainty_report.json")

        if combined is None:
            return {
                "available": False,
                "error_message": err_c or "Forecast data unavailable.",
                "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
            }

        total_hist_events = (
            int(hist_summary["coverage"]["total_observed_withdrawal_events"])
            if hist_summary and "coverage" in hist_summary
            else int(combined["observed_total_withdrawal_events"].sum())
        )
        n_areas = int(len(combined))
        n_states = int(combined["state"].nunique())
        high_activity_count = int((combined["predicted_class"] == 1).sum())
        low_activity_count = int((combined["predicted_class"] == 0).sum())
        total_pred_events = round(float(combined["predicted_event_count"].sum()), 2)
        forecast_start = str(combined["forecast_start_date"].iloc[0])
        forecast_end = str(combined["forecast_end_date"].iloc[0])
        cutoff_date = str(combined["forecast_cutoff_date"].iloc[0])
        latest_dataset_date = (
            str(hist_summary["coverage"]["end_date"])
            if hist_summary and "coverage" in hist_summary
            else cutoff_date
        )

        # Classification probability histogram bins for Overview chart
        prob_bins = [
            {"band": "0.00–0.15", "count": int((combined["predicted_probability"] < 0.15).sum()), "class_zone": "Low"},
            {"band": "0.15–0.30", "count": int(((combined["predicted_probability"] >= 0.15) & (combined["predicted_probability"] < 0.30)).sum()), "class_zone": "Low"},
            {"band": "0.30–0.42", "count": int(((combined["predicted_probability"] >= 0.30) & (combined["predicted_probability"] < 0.42)).sum()), "class_zone": "Borderline Low"},
            {"band": "0.42–0.60", "count": int(((combined["predicted_probability"] >= 0.42) & (combined["predicted_probability"] < 0.60)).sum()), "class_zone": "High (>=0.42)"},
            {"band": "0.60–1.00", "count": int((combined["predicted_probability"] >= 0.60).sum()), "class_zone": "High (>=0.42)"},
        ]

        # Top 12 regression forecast distribution for Overview chart
        reg_top = combined.sort_values("predicted_event_count", ascending=False).head(12)
        reg_dist = [
            {
                "geographic_id": str(r["geographic_id"]),
                "geographic_name": str(r["geographic_name"]),
                "state": str(r["state"]),
                "predicted_event_count": round(float(r["predicted_event_count"]), 2),
                "observed_weekly_avg": round(float(r["observed_weekly_avg_events"]), 2),
                "conformal_80_lower": round(float(r["reg_conformal_80_lower"]), 2),
                "conformal_80_upper": round(float(r["reg_conformal_80_upper"]), 2),
            }
            for _, r in reg_top.iterrows()
        ]

        return sanitize_dict({
            "available": True,
            "summary": {
                "total_historical_reported_events": total_hist_events,
                "geographic_areas_count": n_areas,
                "states_count": n_states,
                "geographic_unit": "district",
                "predicted_high_activity_areas": high_activity_count,
                "predicted_low_activity_areas": low_activity_count,
                "total_predicted_future_events": total_pred_events,
                "forecast_horizon_days": 7,
                "forecast_cutoff_date": cutoff_date,
                "forecast_start_date": forecast_start,
                "forecast_end_date": forecast_end,
                "latest_dataset_date": latest_dataset_date,
                "historical_start_date": str(hist_summary["coverage"]["start_date"]) if hist_summary else "2024-01-01",
                "decision_threshold": float(combined["decision_threshold"].iloc[0]),
                "high_activity_count_tau": int(combined["high_activity_count_threshold_tau"].iloc[0]),
                "classification_model": str(combined["classification_model_name"].iloc[0]),
                "regression_model": str(combined["regression_model_name"].iloc[0]),
                "validation_checks_passed": int(val_report["checks_passed"]) if val_report else None,
                "validation_checks_total": int(val_report["checks_total"]) if val_report else None,
                "conformal_80_halfwidth": float(unc_report["regression_uncertainty"]["conformal_80_halfwidth_q"]) if unc_report else None,
                "forecast_run_id": str(manifest["forecast_run_id"]) if manifest else None,
            },
            "charts": {
                "historical_monthly": df_to_clean_records(monthly) if monthly is not None else [],
                "state_distribution": df_to_clean_records(state_df) if state_df is not None else [],
                "classification_split": [
                    {"label": "Predicted High Activity (>=13/7d)", "count": high_activity_count, "key": "high"},
                    {"label": "Predicted Low/Normal Activity (<13/7d)", "count": low_activity_count, "key": "low"},
                ],
                "classification_probability_bands": prob_bins,
                "regression_top_districts": reg_dist,
            },
            "disclosures": {
                "dataset_disclosure": DATASET_DISCLOSURE,
                "reported_vs_verified_note": (
                    "All historical and forecasted counts measure reported cybercrime cash-withdrawal activity "
                    "at administrative district level. They do NOT represent field-verified physical ATM or branch withdrawals."
                ),
                "responsible_use_disclaimer": RESPONSIBLE_USE_DISCLAIMER,
            },
        })

    def get_historical_activity(
        self,
        state: Optional[str] = None,
        geographic_id: Optional[str] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        dist_df, err = self.load_historical_district()
        weekly_df, _ = self.load_weekly_district_series()
        monthly_df, _ = self.load_monthly_series()
        state_df, _ = self.load_historical_state()

        if dist_df is None:
            return {"available": False, "error_message": err or "Historical district summary unavailable."}

        filtered_dist = dist_df.copy()
        if state and state.upper() != "ALL":
            filtered_dist = filtered_dist[filtered_dist["state"].str.lower() == state.strip().lower()]
        if geographic_id and geographic_id.upper() != "ALL":
            filtered_dist = filtered_dist[filtered_dist["geographic_id"].str.upper() == geographic_id.strip().upper()]

        selected_district_names = set(filtered_dist["geographic_name"].tolist())

        # Weekly time series filtered by geographic selection and date window
        ts_records: List[Dict[str, Any]] = []
        if weekly_df is not None and len(selected_district_names) > 0:
            w = weekly_df[weekly_df["district"].isin(selected_district_names)].copy()
            w["dt"] = pd.to_datetime(w["event_week_start"]).dt.date
            if start_date:
                w = w[w["dt"] >= start_date]
            if end_date:
                w = w[w["dt"] <= end_date]
            if not w.empty:
                agg_w = (
                    w.groupby("event_week_start", as_index=False)
                    .agg(
                        observed_withdrawal_events=("observed_withdrawal_events", "sum"),
                        active_districts=("district", "nunique"),
                    )
                    .sort_values("event_week_start")
                )
                ts_records = df_to_clean_records(agg_w)

        monthly_records: List[Dict[str, Any]] = []
        if monthly_df is not None:
            m = monthly_df.copy()
            if start_date:
                m = m[m["event_month"] >= start_date.strftime("%Y-%m")]
            if end_date:
                m = m[m["event_month"] <= end_date.strftime("%Y-%m")]
            monthly_records = df_to_clean_records(m)

        return sanitize_dict({
            "available": True,
            "data_type": "OBSERVED_HISTORICAL",
            "filters_applied": {
                "state": state or "ALL",
                "geographic_id": geographic_id or "ALL",
                "start_date": start_date.isoformat() if start_date else "2024-01-01",
                "end_date": end_date.isoformat() if end_date else "2025-12-31",
            },
            "available_states": sorted(dist_df["state"].unique().tolist()),
            "total_filtered_districts": int(len(filtered_dist)),
            "total_observed_events_in_scope": int(
                sum(r["observed_withdrawal_events"] for r in ts_records)
            ) if ts_records else int(filtered_dist["observed_total_withdrawal_events"].sum()),
            "weekly_series": ts_records,
            "monthly_series": monthly_records,
            "districts": df_to_clean_records(filtered_dist),
            "states": df_to_clean_records(state_df) if state_df is not None else [],
            "dataset_disclosure": DATASET_DISCLOSURE,
        })

    def get_geographic_analysis(
        self,
        state: Optional[str] = None,
        geographic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        combined, err = self.load_combined_forecasts()
        geo_master, _ = self.load_geo_master()
        unit_spec, _ = self._read_json(self.geo_dir / "metadata" / "geographic_unit_spec.json")
        boundary_status, _ = self._read_json(self.geo_dir / "boundaries" / "boundary_status.json")
        state_df, _ = self.load_historical_state()

        if combined is None:
            return {
                "available": False,
                "coordinates_available": False,
                "error_message": err or "Geographic analysis data unavailable.",
            }

        # Join location-type shares from geo_master for transparent complaint vs reported withdrawal breakdown
        df = combined.copy()
        if geo_master is not None:
            extra_cols = [
                c for c in [
                    "geographic_id",
                    "historical_non_withdrawal_events",
                    "historical_all_cybercrime_events",
                    "reported_withdrawal_loc_count",
                    "reported_transaction_loc_count",
                    "reported_withdrawal_loc_share",
                    "reported_transaction_loc_share",
                    "first_observed_date",
                    "last_observed_date",
                ]
                if c in geo_master.columns
            ]
            df = df.merge(geo_master[extra_cols], on="geographic_id", how="left")

        all_states = sorted(df["state"].unique().tolist())

        if state and state.upper() != "ALL":
            df = df[df["state"].str.lower() == state.strip().lower()]
        if geographic_id and geographic_id.upper() != "ALL":
            df = df[df["geographic_id"].str.upper() == geographic_id.strip().upper()]

        coords_ok = bool(
            not df.empty
            and df["latitude"].notna().all()
            and df["longitude"].notna().all()
        )

        return sanitize_dict({
            "available": True,
            "coordinates_available": coords_ok,
            "geographic_unit": "district",
            "coordinate_precision": "district_administrative_centroid",
            "boundary_polygons_available": bool(boundary_status.get("boundary_polygons_available", False)) if boundary_status else False,
            "boundary_note": (
                boundary_status.get("rationale")
                if boundary_status
                else "Verified district administrative centroids are plotted; no synthetic polygons are generated."
            ),
            "geography_semantics": unit_spec.get("geography_semantics") if unit_spec else {},
            "unsupported_granularities": unit_spec.get("unsupported_granularities", []) if unit_spec else [],
            "available_states": all_states,
            "count": int(len(df)),
            "areas": df_to_clean_records(df.sort_values("observed_historical_rank")),
            "state_summary": df_to_clean_records(state_df) if state_df is not None else [],
            "dataset_disclosure": DATASET_DISCLOSURE,
        })

    def get_classification_forecasts(
        self,
        state: Optional[str] = None,
        predicted_class: Optional[int] = None,
        search: Optional[str] = None,
        sort_by: str = "predicted_probability",
        sort_order: str = "desc",
    ) -> Dict[str, Any]:
        combined, err = self.load_combined_forecasts()
        unc_report, _ = self._read_json(self.p6 / "validation" / "uncertainty_report.json")
        rank_json, _ = self._read_json(self.p6 / "geographic_rankings" / "ranking_comparison_and_disagreements.json")

        if combined is None:
            return {"available": False, "error_message": err or "Classification forecasts unavailable."}

        allowed_sorts = {
            "classification_rank",
            "predicted_probability",
            "geographic_name",
            "state",
            "predicted_class",
            "observed_weekly_avg_events",
        }
        if sort_by not in allowed_sorts:
            sort_by = "predicted_probability"
        ascending = sort_order.lower() == "asc"

        all_states = sorted(combined["state"].unique().tolist())
        df = combined.copy()
        if state and state.upper() != "ALL":
            df = df[df["state"].str.lower() == state.strip().lower()]
        if predicted_class in (0, 1):
            df = df[df["predicted_class"] == predicted_class]
        if search and search.strip():
            q = search.strip().lower()
            df = df[
                df["geographic_name"].str.lower().str.contains(q, regex=False)
                | df["geographic_id"].str.lower().str.contains(q, regex=False)
                | df["state"].str.lower().str.contains(q, regex=False)
            ]

        df = df.sort_values([sort_by, "geographic_id"], ascending=[ascending, True])

        cols = [
            "forecast_run_id",
            "classification_rank",
            "geographic_id",
            "geographic_name",
            "geographic_level",
            "state",
            "forecast_cutoff_date",
            "forecast_start_date",
            "forecast_end_date",
            "predicted_class",
            "predicted_activity_label",
            "predicted_probability",
            "decision_threshold",
            "high_activity_count_threshold_tau",
            "classification_model_name",
            "classification_model_version",
            "cls_prob_calibration_band",
            "cls_band_val_empirical_rate",
            "cls_band_wilson_95_lower",
            "cls_band_wilson_95_upper",
            "cls_near_threshold_flag",
            "cls_uncertainty_note",
            "observed_weekly_avg_events",
            "observed_high_activity_rate",
            "disagreement_flag",
            "agreement_category",
            "interpretation_note",
        ]
        keep = [c for c in cols if c in df.columns]

        return sanitize_dict({
            "available": True,
            "data_type": "PREDICTED_FORECAST",
            "task": "supervised_classification",
            "model_name": str(combined["classification_model_name"].iloc[0]),
            "decision_threshold": float(combined["decision_threshold"].iloc[0]),
            "high_activity_count_tau": int(combined["high_activity_count_threshold_tau"].iloc[0]),
            "forecast_cutoff_date": str(combined["forecast_cutoff_date"].iloc[0]),
            "forecast_start_date": str(combined["forecast_start_date"].iloc[0]),
            "forecast_end_date": str(combined["forecast_end_date"].iloc[0]),
            "available_states": all_states,
            "total_areas": int(len(combined)),
            "filtered_count": int(len(df)),
            "high_activity_total": int((combined["predicted_class"] == 1).sum()),
            "low_activity_total": int((combined["predicted_class"] == 0).sum()),
            "borderline_count": int(combined["cls_near_threshold_flag"].sum()) if "cls_near_threshold_flag" in combined.columns else 0,
            "calibration_summary": {
                "validation_brier_score": unc_report["classification_uncertainty"]["validation_brier_score"],
                "validation_ece_10bin": unc_report["classification_uncertainty"]["validation_ece_10bin"],
                "locked_test_brier_score": unc_report["classification_uncertainty"]["locked_test_brier_score"],
                "locked_test_ece_10bin": unc_report["classification_uncertainty"]["locked_test_ece_10bin"],
                "interpretation_note": unc_report["classification_uncertainty"]["interpretation_note"],
            } if unc_report else None,
            "ranking_agreement": {
                "spearman_rank_correlation": rank_json.get("spearman_rank_correlation"),
                "top_10_overlap_count": rank_json.get("top_10_overlap_count"),
                "disagreement_areas_count": rank_json.get("disagreement_areas_count"),
            } if rank_json else None,
            "records": df_to_clean_records(df[keep]),
            "non_accusatory_notice": (
                "A high-activity classification indicates predicted reporting volume (>= 13 reported withdrawal events "
                "over 7 days) based on historical patterns. It is NOT proof of criminal activity, and predicted "
                "probabilities are model scores rather than guaranteed calibrated confidence levels."
            ),
            "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        })

    def get_regression_forecasts(
        self,
        state: Optional[str] = None,
        search: Optional[str] = None,
        sort_by: str = "predicted_event_count",
        sort_order: str = "desc",
    ) -> Dict[str, Any]:
        combined, err = self.load_combined_forecasts()
        unc_report, _ = self._read_json(self.p6 / "validation" / "uncertainty_report.json")
        hvp_summary, _ = self._read_json(self.p6 / "historical_analysis" / "historical_vs_predicted_summary.json")

        if combined is None:
            return {"available": False, "error_message": err or "Regression forecasts unavailable."}

        allowed_sorts = {
            "regression_rank",
            "predicted_event_count",
            "geographic_name",
            "state",
            "observed_weekly_avg_events",
            "forecast_minus_recent_4w_avg",
        }
        if sort_by not in allowed_sorts:
            sort_by = "predicted_event_count"
        ascending = sort_order.lower() == "asc"

        all_states = sorted(combined["state"].unique().tolist())
        df = combined.copy()
        if state and state.upper() != "ALL":
            df = df[df["state"].str.lower() == state.strip().lower()]
        if search and search.strip():
            q = search.strip().lower()
            df = df[
                df["geographic_name"].str.lower().str.contains(q, regex=False)
                | df["geographic_id"].str.lower().str.contains(q, regex=False)
                | df["state"].str.lower().str.contains(q, regex=False)
            ]

        df = df.sort_values([sort_by, "geographic_id"], ascending=[ascending, True])

        cols = [
            "forecast_run_id",
            "regression_rank",
            "geographic_id",
            "geographic_name",
            "geographic_level",
            "state",
            "forecast_cutoff_date",
            "forecast_start_date",
            "forecast_end_date",
            "predicted_event_count",
            "predicted_event_count_rounded_display",
            "was_clipped_non_negative",
            "regression_model_name",
            "regression_model_version",
            "reg_conformal_80_lower",
            "reg_conformal_80_upper",
            "reg_conformal_90_lower",
            "reg_conformal_90_upper",
            "reg_stratified_80_lower",
            "reg_stratified_80_upper",
            "observed_weekly_avg_events",
            "observed_recent_4w_weekly_avg",
            "observed_last_7d_display",
            "forecast_minus_hist_weekly_avg",
            "forecast_minus_recent_4w_avg",
            "disagreement_flag",
            "agreement_category",
            "interpretation_note",
        ]
        keep = [c for c in cols if c in df.columns]

        return sanitize_dict({
            "available": True,
            "data_type": "PREDICTED_FORECAST",
            "task": "supervised_regression",
            "model_name": str(combined["regression_model_name"].iloc[0]),
            "forecast_cutoff_date": str(combined["forecast_cutoff_date"].iloc[0]),
            "forecast_start_date": str(combined["forecast_start_date"].iloc[0]),
            "forecast_end_date": str(combined["forecast_end_date"].iloc[0]),
            "available_states": all_states,
            "total_areas": int(len(combined)),
            "filtered_count": int(len(df)),
            "total_predicted_7d_events": round(float(combined["predicted_event_count"].sum()), 4),
            "min_predicted_count": round(float(combined["predicted_event_count"].min()), 4),
            "max_predicted_count": round(float(combined["predicted_event_count"].max()), 4),
            "negative_predictions_count": int(combined["was_clipped_non_negative"].sum()) if "was_clipped_non_negative" in combined.columns else 0,
            "uncertainty_summary": {
                "method_primary": unc_report["regression_uncertainty"]["method_primary"],
                "conformal_80_halfwidth": unc_report["regression_uncertainty"]["conformal_80_halfwidth_q"],
                "conformal_90_halfwidth": unc_report["regression_uncertainty"]["conformal_90_halfwidth_q"],
                "locked_test_coverage_80": unc_report["regression_uncertainty"]["locked_test_empirical_coverage_80"],
                "locked_test_coverage_90": unc_report["regression_uncertainty"]["locked_test_empirical_coverage_90"],
                "locked_test_stratified_80_coverage": unc_report["regression_uncertainty"]["locked_test_stratified_80_coverage"],
                "interpretation_note": unc_report["regression_uncertainty"]["interpretation_note"],
            } if unc_report else None,
            "latest_week_backtest": hvp_summary.get("latest_completed_test_week_backtest") if hvp_summary else None,
            "records": df_to_clean_records(df[keep]),
            "count_interpretation_note": (
                "Predicted values are continuous expected 7-day reported withdrawal counts from the frozen "
                "XGBoost regression model (raw floating-point values are preserved without silent rounding). "
                "Regression counts are maintained strictly separate from classification probabilities."
            ),
            "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        })

    def get_model_performance(self) -> Dict[str, Any]:
        model_meta, err_m = self._read_json(self.models_final / "model_metadata.json")
        cls_metrics, err_c = self._read_json(self.models_eval / "classification_metrics.json")
        reg_metrics, err_r = self._read_json(self.models_eval / "regression_metrics.json")
        test_preds_df, _ = self._read_csv(self.p5 / "regression" / "final_test_regression_predictions.csv")

        if model_meta is None or cls_metrics is None or reg_metrics is None:
            return {
                "available": False,
                "error_message": err_m or err_c or err_r or "Phase 5 evaluation artifacts unavailable.",
            }

        # Extract classification comparison table (Validation ranking + Locked Test final model)
        cls_ranking = model_meta.get("classification_ranking_table", [])
        reg_ranking = model_meta.get("regression_ranking_table", [])

        # Build baseline comparison rows from Locked Test metrics
        reg_baselines = []
        for bname, bm in reg_metrics.get("baseline_test_metrics", {}).items():
            reg_baselines.append({
                "model_name": bname,
                "model_type": "Naive Historical Baseline (Locked Test)",
                "mae": bm.get("mae"),
                "mse": bm.get("mse"),
                "rmse": bm.get("rmse"),
                "r2": bm.get("r2"),
                "mean_poisson_deviance": bm.get("mean_poisson_deviance"),
                "top_10_capture": bm.get("top_10_activity_capture_rate"),
            })

        cls_baselines = []
        for bname, bm in cls_metrics.get("baseline_test_metrics", {}).items():
            cls_baselines.append({
                "model_name": bname,
                "model_type": "Baseline (Locked Test)",
                "accuracy": bm.get("accuracy"),
                "precision": bm.get("precision"),
                "recall": bm.get("recall"),
                "f1_score": bm.get("f1_score"),
                "roc_auc": bm.get("roc_auc"),
                "pr_auc": bm.get("pr_auc"),
            })

        # Actual vs Predicted test scatter sample (real 600 locked test rows)
        actual_vs_pred: List[Dict[str, Any]] = []
        if test_preds_df is not None and not test_preds_df.empty:
            cols_avp = [
                c for c in [
                    "district",
                    "state",
                    "forecast_period_start",
                    "actual_7d_withdrawal_count",
                    "predicted_7d_withdrawal_count",
                    "residual_actual_minus_pred",
                ]
                if c in test_preds_df.columns
            ]
            actual_vs_pred = df_to_clean_records(test_preds_df[cols_avp])

        return sanitize_dict({
            "available": True,
            "dataset_disclosure": model_meta.get("dataset_disclosure", DATASET_DISCLOSURE),
            "evaluation_warning": (
                "Metrics below were evaluated on the Documented Synthetic Indian Prototype Dataset "
                "(chronological Train -> Embargo -> Validation -> Embargo -> Locked Test splits). "
                "They validate supervised model generalization within this benchmark and do NOT guarantee "
                "identical real-world future performance on live operational complaint feeds."
            ),
            "splits": {
                "train": model_meta["classification_final"]["training_period"],
                "validation": model_meta["classification_final"]["validation_period"],
                "test": model_meta["test_period"],
            },
            "selected_models": {
                "classification": {
                    "model_name": cls_metrics["selected_model_name"],
                    "algorithm": cls_metrics["algorithm"],
                    "decision_threshold": cls_metrics["frozen_threshold"],
                    "high_activity_tau": model_meta["classification_final"]["threshold_tau_train"],
                    "test_metrics": cls_metrics["final_model_test_metrics_selected_threshold"],
                    "test_metrics_default_050": cls_metrics["final_model_test_metrics_default_050_reference"],
                    "validation_metrics": model_meta["classification_final"]["validation_metrics_selected_th"],
                    "validation_pr_auc": model_meta["classification_final"]["validation_pr_auc"],
                    "validation_roc_auc": model_meta["classification_final"]["validation_roc_auc"],
                    "confusion_matrix_analysis": cls_metrics["confusion_matrix_analysis"],
                },
                "regression": {
                    "model_name": reg_metrics["selected_model_name"],
                    "algorithm": reg_metrics["algorithm"],
                    "target_variable": model_meta["regression_final"]["target_variable"],
                    "test_metrics": reg_metrics["final_model_test_metrics"],
                    "validation_metrics": model_meta["regression_final"]["validation_metrics"],
                    "baseline_honesty_verdict": model_meta["regression_final"].get("baseline_honesty_verdict"),
                    "top_error_districts": reg_metrics.get("top_10_highest_error_districts", [])[:5],
                    "lowest_error_districts": reg_metrics.get("top_10_lowest_error_districts", [])[:5],
                },
            },
            "classification_comparison_validation": cls_ranking,
            "classification_baselines_test": cls_baselines,
            "regression_comparison_validation": reg_ranking,
            "regression_baselines_test": reg_baselines,
            "actual_vs_predicted_test": actual_vs_pred,
        })

    def get_feature_importance(self) -> Dict[str, Any]:
        fi_json, _ = self._read_json(self.p5 / "explainability" / "feature_importance_report.json")
        shap_cls, _ = self._read_csv(self.p5 / "explainability" / "shap_global_classification_logistic_regression_tuned.csv")
        shap_reg, _ = self._read_csv(self.p5 / "explainability" / "shap_global_regression_xgboost_regressor_tuned.csv")
        perm_cls, _ = self._read_csv(self.p5 / "explainability" / "classification_feature_consensus.csv")
        perm_reg, _ = self._read_csv(self.p5 / "explainability" / "regression_feature_consensus.csv")

        if shap_cls is None and shap_reg is None and perm_cls is None and perm_reg is None:
            return {
                "available": False,
                "error_message": "Phase 5 feature importance and SHAP explainability outputs are unavailable.",
            }

        def _enrich_shap(df: Optional[pd.DataFrame], top_n: int = 15) -> List[Dict[str, Any]]:
            if df is None or df.empty:
                return []
            sub = df.sort_values("mean_abs_shap", ascending=False).head(top_n)
            rows = []
            for idx, (_, r) in enumerate(sub.iterrows(), start=1):
                fname = str(r["feature"])
                rows.append({
                    "rank": idx,
                    "feature": fname,
                    "mean_abs_shap": round(float(r["mean_abs_shap"]), 5),
                    "mean_signed_shap": round(float(r["mean_signed_shap"]), 5),
                    "value_shap_corr": clean_scalar(round(float(r["value_shap_corr"]), 4)) if pd.notna(r.get("value_shap_corr")) else None,
                    "direction": str(r.get("direction_interpretation", "")),
                    "explanation": FEATURE_EXPLANATIONS.get(
                        fname,
                        "Engineered spatiotemporal or categorical indicator computed strictly from pre-cutoff historical records.",
                    ),
                })
            return rows

        def _enrich_perm(df: Optional[pd.DataFrame], model_col: str, top_n: int = 15) -> List[Dict[str, Any]]:
            if df is None or df.empty:
                return []
            sort_col = model_col if model_col in df.columns else "mean_perm_importance"
            sub = df.sort_values(sort_col, ascending=False).head(top_n)
            rows = []
            for idx, (_, r) in enumerate(sub.iterrows(), start=1):
                fname = str(r["feature"])
                rows.append({
                    "rank": idx,
                    "feature": fname,
                    "model_perm_importance": round(float(r[sort_col]), 5) if pd.notna(r.get(sort_col)) else 0.0,
                    "consensus_mean_perm_importance": round(float(r["mean_perm_importance"]), 5) if pd.notna(r.get("mean_perm_importance")) else 0.0,
                    "positive_model_count": int(r["positive_model_count"]) if pd.notna(r.get("positive_model_count")) else None,
                    "explanation": FEATURE_EXPLANATIONS.get(
                        fname,
                        "Engineered spatiotemporal, transaction, or geographic context predictor computed strictly from historical data.",
                    ),
                })
            return rows

        return sanitize_dict({
            "available": True,
            "evaluation_partition": "Validation Set Only (Locked Test never touched for explainability)",
            "causality_disclaimer": (
                fi_json.get("causality_and_collinearity_disclaimer")
                if fi_json
                else "Feature importance measures statistical predictive contribution under correlated historical features. It does NOT demonstrate causation."
            ),
            "classification": {
                "model_name": "logistic_regression_tuned",
                "shap_global_top15": _enrich_shap(shap_cls, 15),
                "permutation_consensus_top15": _enrich_perm(perm_cls, "logistic_regression_tuned", 15),
            },
            "regression": {
                "model_name": "xgboost_regressor_tuned",
                "shap_global_top15": _enrich_shap(shap_reg, 15),
                "permutation_consensus_top15": _enrich_perm(perm_reg, "xgboost_regressor_tuned", 15),
            },
        })

    def get_about_payload(self) -> Dict[str, Any]:
        val_report, _ = self._read_json(self.p6 / "validation" / "forecast_validation_report.json")
        unit_spec, _ = self._read_json(self.geo_dir / "metadata" / "geographic_unit_spec.json")
        model_meta, _ = self._read_json(self.models_final / "model_metadata.json")

        return sanitize_dict({
            "project_name": "Cybercrime Cash-Withdrawal Location Forecasting",
            "problem_id": "SIH26184",
            "event": "Smart India Hackathon 2026",
            "problem_statement": (
                "Estimate likely geographic withdrawal clusters from cybercrime complaint metadata "
                "such as time, amount, bank, and geography."
            ),
            "methodology": {
                "core_approach": "Dual Supervised Machine Learning Forecasting (Classification + Count Regression)",
                "classification_model": model_meta["classification_final"]["selected_model_name"] if model_meta else "logistic_regression_tuned",
                "regression_model": model_meta["regression_final"]["selected_model_name"] if model_meta else "xgboost_regressor_tuned",
                "clustering_boundary": (
                    "Unsupervised clustering algorithms (K-Means, DBSCAN) are NOT used as primary forecasting models. "
                    "Supervised classification and regression trained on chronological embargoed splits drive all forecasts."
                ),
                "feature_count": 58,
                "forecast_horizon_days": 7,
            },
            "geographic_scope": {
                "unit": unit_spec.get("geographic_unit", "district") if unit_spec else "district",
                "districts": unit_spec.get("districts_count", 40) if unit_spec else 40,
                "states": unit_spec.get("states_count", 10) if unit_spec else 10,
                "coordinate_precision": unit_spec.get("coordinate_precision", "district_administrative_centroid") if unit_spec else "district_administrative_centroid",
                "unsupported_granularities": unit_spec.get("unsupported_granularities", []) if unit_spec else [],
            },
            "phase6_validation": {
                "status": val_report.get("overall_status") if val_report else "UNKNOWN",
                "checks_passed": val_report.get("checks_passed") if val_report else 0,
                "checks_total": val_report.get("checks_total") if val_report else 0,
            },
            "phases": [
                {"phase": "Phase 1", "title": "Problem Understanding & Research", "status": "Completed"},
                {"phase": "Phase 2", "title": "Dataset Collection & Understanding", "status": "Completed"},
                {"phase": "Phase 3", "title": "Data Preprocessing & Exploratory Data Analysis", "status": "Completed"},
                {"phase": "Phase 4", "title": "Supervised ML Model Development", "status": "Completed"},
                {"phase": "Phase 5", "title": "Model Evaluation, Tuning & SHAP Explainability", "status": "Completed"},
                {"phase": "Phase 6", "title": "Geographic Analysis & Forecasting", "status": "Completed"},
                {"phase": "Phase 7", "title": "Web Dashboard & Intelligence Reports", "status": "Active"},
            ],
            "dataset_disclosure": DATASET_DISCLOSURE,
            "responsible_use_disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        })
