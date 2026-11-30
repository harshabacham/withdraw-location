# Geographic Analysis & Forecasting Documentation — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)  
**Forecast Run ID:** `FCST-SIH26184-20251231-20261129T065134Z`  
**Feature Cutoff Date:** `2025-12-31` (`23:59:59`)  
**Prospective Forecast Horizon:** `2026-01-01` to `2026-01-07` (7 unseen future days)

---

## 1. Geographic Unit & Coordinate Integrity

- **Unit of Analysis:** Indian Administrative District (`40` districts across `10` states).
- **Master Reference:** `data/geographic/reference/geographic_master_districts.csv` (`IND_DIST_001` through `IND_DIST_040`).
- **Coordinate Precision:** Every record explicitly carries `coordinate_precision_level = "district_administrative_centroid"`. Automated checks confirm all 40 centroids lie within verified India bounds (`lat 6.0–37.5`, `lon 68.0–97.5`) with zero duplicates and 100% ID/name/state parity against the master file.

---

## 2. Historical Geographic Concentration (2024–2025)

Across `35,900` observed withdrawal events over `104` weeks:
- **Top 10 Districts Share:** `41.6%` of all observed withdrawal reporting activity.
- **National 7-Day Baselines:** Historical weekly avg sum `343.3` events/7d; recent 4-week avg sum `376.0` events/7d; prospective 7-day forecast sum `344.2` events/7d (capturing post-holiday mean reversion).

---

## 3. Prospective District Forecasts (`2026-01-01` to `2026-01-07`)

Classification and regression rankings are maintained **strictly separately**. Below are the Top 12 districts sorted by Classification Rank:

| Cls Rank | Reg Rank | District | State | P(High) | Cls Flag (`th=0.42`) | Pred 7d Count | 80% Conformal CI | Obs 4w Avg | Agreement Category |
| ---: | ---: | :--- | :--- | ---: | :--- | ---: | :--- | ---: | :--- |
| #1 | #2 | Bengaluru Urban | Karnataka | 0.7781 | High | 16.50 | [11.9, 21.1] | 23.50 | Strong High-Activity Agreement |
| #2 | #1 | Hyderabad | Telangana | 0.7580 | High | 17.00 | [12.4, 21.6] | 15.75 | Strong High-Activity Agreement |
| #3 | #3 | Gurugram | Haryana | 0.6817 | High | 15.12 | [10.5, 19.7] | 14.00 | Strong High-Activity Agreement |
| #4 | #4 | Gautam Buddha Nagar | Uttar Pradesh | 0.5617 | High | 15.10 | [10.5, 19.7] | 13.75 | Strong High-Activity Agreement |
| #5 | #6 | Mumbai Suburban | Maharashtra | 0.5534 | High | 12.57 | [7.9, 17.2] | 11.50 | Threshold Divergence (High Prob, Sub-13 Count) |
| #6 | #8 | Chennai | Tamil Nadu | 0.4731 | High | 11.55 | [6.9, 16.2] | 9.50 | Threshold Divergence (High Prob, Sub-13 Count) |
| #7 | #5 | Jaipur | Rajasthan | 0.4398 | High | 13.52 | [8.9, 18.1] | 10.00 | Strong High-Activity Agreement |
| #8 | #7 | South Delhi | Delhi | 0.4144 | Baseline | 12.05 | [7.4, 16.7] | 10.00 | Consistent Low/Moderate Agreement |
| #9 | #9 | Pune | Maharashtra | 0.4081 | Baseline | 11.53 | [6.9, 16.2] | 10.25 | Consistent Low/Moderate Agreement |
| #10 | #11 | Rangareddy | Telangana | 0.3513 | Baseline | 10.87 | [6.2, 15.5] | 14.25 | Consistent Low/Moderate Agreement |
| #11 | #13 | West Delhi | Delhi | 0.3344 | Baseline | 10.26 | [5.6, 14.9] | 10.50 | Consistent Low/Moderate Agreement |
| #12 | #10 | Kolkata | West Bengal | 0.3043 | Baseline | 10.96 | [6.3, 15.6] | 10.25 | Consistent Low/Moderate Agreement |

---

## 4. Model Agreement, Disagreements & Uncertainty

- **Rank Correlation:** Spearman `ρ = 0.9694` (`p = 8.67e-25`), `9/10` Top-10 overlap, `4/5` Top-5 overlap, mean absolute rank difference `2.05` (max `9`).
- **Flagged Disagreements (7 districts):**
  - `2` **Threshold Divergences** (`Mumbai Suburban`, `Chennai`): Logistic Regression flags `P >= 0.42` due to recent 7-day momentum and non-withdrawal complaint buildup, whereas regularized XGBoost predicts point counts slightly below `13` (`12.57`, `11.55`) with 80% upper bounds (`17.2`, `16.2`) comfortably crossing `13`.
  - `5` **Ordinal Rank Divergences** (same side of threshold).
- **Borderline Watchlist:** `6` districts fall within `±0.10` of the `0.42` threshold (e.g., `South Delhi 0.4144`, `Pune 0.4081`).
- **Interactive Maps & Static Figures:** Both Folium (`india_cybercrime_forecast_folium_map.html`) and Plotly (`india_cybercrime_forecast_plotly_map.html`) maps plus all `10` publication-grade PNG figures (`outputs/phase_6/visualizations/01..10.png`) are verified present and served safely via `/api/assets/*`.
- **Phase 6 Validation Gate:** **14/14 checks PASSED** (`forecast_validation_report.json`).
