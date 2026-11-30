# 12 — Phase 6 Completion Report: Geographic Analysis & Forecasting
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)

---

## 1. Executive Summary

Phase 6 (**Geographic Analysis & Forecasting**) is **100% complete and validated (`14/14` automated checks passed)**. Using **exclusively the frozen Phase 5 supervised models** (zero retraining, verified via SHA-256) and exact Phase 3 feature builders (verified `0.0` parity difference), the pipeline generated prospective 7-day district-level geographic activity forecasts for **`2026-01-01` to `2026-01-07`** (cutoff `2025-12-31`), validated uncertainty intervals, separate classification & regression rankings with disagreement analysis, interactive Folium and Plotly HTML maps, 10 static analytical charts, and reusable CSV/JSON outputs ready for Phase 7 Dashboard integration.

---

## 2. Core Specifications & Frozen Model Provenance

| Parameter | Verified Value |
| :--- | :--- |
| **Forecast Run ID** | `FCST-SIH26184-20251231-20261129T065134Z` |
| **Supported Geographic Level** | Administrative District (`40` districts across `10` Indian states; `district_administrative_centroid`) |
| **Dataset Scope & Disclosure** | Documented Synthetic Indian Prototype Dataset (`35,900` withdrawal events / `44,868` total events, `2024-01-01`..`2025-12-31`) |
| **Forecast Cutoff & Window** | Cutoff `2025-12-31` → Prospective Window **`2026-01-01` to `2026-01-07`** (`7` unobserved days) |
| **Frozen Classification Model** | `logistic_regression_tuned` (`models/final/classification_model.joblib`, SHA-256 `11c68189...`, frozen `th = 0.42`, `tau = 13`) |
| **Frozen Regression Model** | `xgboost_regressor_tuned` (`models/final/regression_model.joblib`, SHA-256 `5169b372...`, target `future_7d_withdrawal_count`) |
| **Feature Parity & Anti-Leakage** | `58/58` features exact match; Phase 3 parity `max_abs_diff = 0.0`; max event timestamp `2025-12-31T21:57:41 <= cutoff` |
| **Unsupervised Clustering Used as Forecaster?** | **None** — supervised classification and regression are the sole prediction engines |

---

## 3. Headline Forecast & Analytical Results (`2026-01-01` to `2026-01-07`)

1. **Classification Forecast Summary (`logistic_regression_tuned`, `th = 0.42`):**
   - **7 / 40 districts (17.5%)** flagged as High Reported Withdrawal Activity (`>= 13` events/7d): **Bengaluru Urban** (`0.7781`), **Hyderabad** (`0.7580`), **Gurugram** (`0.6817`), **Gautam Buddha Nagar** (`0.5617`), **Mumbai Suburban** (`0.5534`), **Chennai** (`0.4731`), **Jaipur** (`0.4398`).
   - **6 borderline districts** sit within `±0.10` of `0.42` (including **South Delhi** `0.4144` and **Pune** `0.4081` just below threshold).
2. **Regression Forecast Summary (`xgboost_regressor_tuned`):**
   - Predicted national 7-day sum: **`339.16` events** (vs. `343.78` historical weekly avg sum and `322.25` recent 4w avg sum).
   - Range: **`3.84` to `17.00`** events/7d (**0 negative predictions**).
   - Top 5 by expected count: **Hyderabad** (`17.00`), **Bengaluru Urban** (`16.50`), **Gurugram** (`15.12`), **Gautam Buddha Nagar** (`15.10`), **Jaipur** (`13.52`).
3. **Separate Rankings & Disagreements (Zero Arbitrary Blended Score):**
   - Spearman rank correlation `ρ = 0.9694` (`p = 8.67e-25`); **9/10 Top-10 overlap**; **4/5 Top-5 overlap**.
   - **7 flagged disagreements** transparently explained: `2` threshold divergences (`Mumbai Suburban` Cls #5 High vs. Reg #6 `12.57`; `Chennai` Cls #6 High vs. Reg #8 `11.55` — both with 80% intervals spanning `13`) and `5` same-side ordinal gaps (`Nagpur`, `Jodhpur`, `Bharatpur`, `East Delhi`, `Ranchi`).
4. **Uncertainty & Calibration Audit (Validation-Calibrated, Test-Audited):**
   - Regression split-conformal intervals: **80% = `±4.62`**, **90% = `±6.62`** events/7d; Locked Test empirical coverage **73.3%** (80% global), **75.7%** (80% regime-stratified), **87.0%** (90% global).
   - Classification calibration: Validation Brier `0.1073` (`ECE = 0.0603`), Locked Test Brier `0.1275` (`ECE = 0.0478`).
5. **Latest Completed Test Week Backtest (`2025-12-22`..`2025-12-28`):**
   - `MAE = 2.7586`, `RMSE = 3.3997`, Classification Accuracy `85.0%`, Top-10 overlap `6/10`.

---

## 4. Complete Phase 6 Artifact Index

### Code Modules (`src/forecasting/`)
- `__init__.py`, `forecast_metadata.py`, `geographic_master_data.py`, `historical_geographic_analysis.py`, `prepare_forecast_features.py`, `generate_classification_forecasts.py`, `generate_regression_forecasts.py`, `forecast_uncertainty.py`, `rank_geographic_areas.py`, `combine_forecast_outputs.py`, `historical_vs_predicted.py`, `validate_forecasts.py`, `create_folium_map.py`, `create_plotly_map.py`, `geographic_visualizations.py`, `run_phase6_pipeline.py`

### Geographic Reference Data (`data/geographic/`)
- `reference/geographic_master_districts.{csv,json}`
- `metadata/geographic_unit_spec.json`
- `boundaries/boundary_status.json`, `boundaries/README.md`

### Forecast Outputs, Maps & Visualizations (`outputs/phase_6/`)
- `phase6_execution_manifest.json`
- `historical_analysis/`: `historical_district_summary.csv`, `historical_state_summary.csv`, `historical_monthly_series.csv`, `historical_weekly_district_series.csv`, `historical_geographic_summary.json`, `historical_vs_predicted_7d_comparison.csv`, `latest_completed_week_backtest_comparison.csv`, `historical_vs_predicted_summary.json`
- `classification_forecasts/`: `classification_forecasts.{csv,json}`
- `regression_forecasts/`: `regression_forecasts.{csv,json}`
- `geographic_rankings/`: `classification_ranking.{csv,json}`, `regression_ranking.{csv,json}`, `ranking_comparison_and_disagreements.{csv,json}`, **`combined_geographic_forecasts.{csv,json}`** (primary Phase 7 ingestion contract)
- `validation/`: `forecast_validation_report.json`, `uncertainty_report.json`, `district_uncertainty_estimates.csv`, `feature_preparation_audit.json`, `prospective_forecast_features_2025_12_31.csv`
- `maps/`: `india_cybercrime_forecast_folium_map.html`, `india_cybercrime_forecast_plotly_map.html`
- `visualizations/`: `01` through `10` static PNG charts

---

## 5. Known Limitations

1. **Synthetic Prototype Data:** Forecasts are generated on a documented synthetic Indian dataset; operational deployment requires retraining/re-validating on authorized real NCRP/I4C complaint feeds.
2. **District Centroid Granularity Only:** No official district polygon shapefiles are bundled and no ATM/branch/street precision is supported.
3. **Seasonal Variance Under-Coverage:** Conformal intervals calibrated on summer Validation slightly under-cover on autumn/winter Locked Test (`73.3%` vs. `80%` nominal; `87.0%` vs. `90%` nominal).
4. **Tree Shrinkage on Extreme Spikes:** Regularized XGBoost conservatively pulls extreme recent surges (e.g., Bengaluru Urban December 4w avg `23.5` → forecast `16.5`) toward district structural baselines.

---

## 6. Phase 7 Web Dashboard Integration Readiness Checklist

- [x] Single-file master JSON/CSV contract ready (`outputs/phase_6/geographic_rankings/combined_geographic_forecasts.{json,csv}`) with `40` districts × `70` clean, zero-PII fields.
- [x] Separate `classification_rank` and `regression_rank` fields preserved (zero fabricated composite scores).
- [x] Observed (`observed_*`) vs. Predicted (`predicted_*`, `reg_*`, `cls_*`) fields explicitly namespaced for unambiguous dashboard visual separation.
- [x] Interactive HTML maps (`india_cybercrime_forecast_folium_map.html` and `india_cybercrime_forecast_plotly_map.html`) verified and self-contained for iframe embedding or direct API serving.
- [x] Machine-readable run manifest (`outputs/phase_6/phase6_execution_manifest.json`), validation report (`14/14 PASS`), and uncertainty calibration report ready for dashboard governance panels.
- [x] All Phase 1–5 files verified preserved untouched.

**Phase 6 Gate:** Ready for user review before proceeding to **Phase 7: Interactive Web Dashboard & System Prototype**.
