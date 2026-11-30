# 06 — Regression Count Forecasting Results
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Frozen Model & Forecast Metadata

- **Forecast Run ID:** `FCST-SIH26184-20251231-20261129T065134Z`
- **Model Used:** `xgboost_regressor_tuned` (`XGBRegressor`, `objective="reg:squarederror"`, `lr=0.02`, `n_estimators=220`, `max_depth=3`, `subsample=0.7`, `colsample_bytree=0.75`, `reg_alpha=0.5`, `reg_lambda=25.0`, `min_child_weight=15`)
- **Frozen Artifact Path:** `models/final/regression_model.joblib`
- **Verified SHA-256:** `5169b3720600e7bbd782cffe711bafc039c66a92bbf54c900a79d8bf900ce2ad` (exact match with Phase 5 metadata; zero retraining)
- **Target Variable:** `future_7d_withdrawal_count` (reported withdrawal events in district during `2026-01-01`..`2026-01-07`)
- **Outputs:**
  - `outputs/phase_6/regression_forecasts/regression_forecasts.csv`
  - `outputs/phase_6/regression_forecasts/regression_forecasts.json`

---

## 2. Prospective Forecast Distribution & Sanity Diagnostics (`n = 40` Districts)

- **National 7-Day Predicted Total Sum:** **`339.16` events** (aligned closely with full historical weekly avg sum `343.78` and recent 4-week observed sum `322.25`).
- **Count Distribution:** Min **`3.8428`** | P25 `5.3339` | Median `7.5539` | Mean `8.4791` | P75 `10.8933` | Max **`17.0031`**
- **Negative Raw Predictions:** **`0`** (zero clipping required; `was_clipped_non_negative = false` for all 40 districts).
- **Districts Predicted `>= 13.0` Events:** **5 districts** (`Hyderabad`, `Bengaluru Urban`, `Gurugram`, `Gautam Buddha Nagar`, `Jaipur`).
- **Raw vs. Rounded Policy:** Exact floating-point `predicted_event_count` values are preserved for all ranking, comparisons, and interval construction; `predicted_event_count_rounded_display` is provided separately as an integer display helper only.

---

## 3. Top 12 Districts by Predicted 7-Day Withdrawal Count

| Reg Rank | Geographic ID | District | State | Predicted 7d Count (Raw) | Display Int | 80% Conformal CI | 90% Conformal CI | Observed Hist Weekly Avg | Recent 4w Avg | Delta vs Recent 4w |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `IND_DIST_029` | Hyderabad | Telangana | **17.0031** | 17 | [12.38, 21.63] | [10.38, 23.62] | 16.00 | 15.75 | +1.25 |
| 2 | `IND_DIST_013` | Bengaluru Urban | Karnataka | **16.4970** | 16 | [11.87, 21.12] | [9.88, 23.12] | 19.82 | 23.50 | -7.00 |
| 3 | `IND_DIST_006` | Gurugram | Haryana | **15.1233** | 15 | [10.50, 19.75] | [8.50, 21.74] | 12.44 | 14.00 | +1.12 |
| 4 | `IND_DIST_033` | Gautam Buddha Nagar | Uttar Pradesh | **15.0999** | 15 | [10.48, 19.72] | [8.48, 21.72] | 14.68 | 13.75 | +1.35 |
| 5 | `IND_DIST_023` | Jaipur | Rajasthan | **13.5227** | 14 | [8.90, 18.15] | [6.90, 20.14] | 10.67 | 10.00 | +3.52 |
| 6 | `IND_DIST_017` | Mumbai Suburban | Maharashtra | **12.5676** | 13 | [7.94, 17.19] | [5.95, 19.19] | 17.79 | 11.50 | +1.07 |
| 7 | `IND_DIST_003` | South Delhi | Delhi | **12.0498** | 12 | [7.43, 16.67] | [5.43, 18.67] | 13.05 | 10.00 | +2.05 |
| 8 | `IND_DIST_025` | Chennai | Tamil Nadu | **11.5513** | 12 | [6.93, 16.18] | [4.93, 18.17] | 12.46 | 9.50 | +2.05 |
| 9 | `IND_DIST_019` | Pune | Maharashtra | **11.5302** | 12 | [6.91, 16.15] | [4.91, 18.15] | 13.75 | 10.25 | +1.28 |
| 10 | `IND_DIST_038` | Kolkata | West Bengal | **10.9627** | 11 | [6.34, 15.59] | [4.34, 17.58] | 11.91 | 10.25 | +0.71 |
| 11 | `IND_DIST_031` | Rangareddy | Telangana | **10.8702** | 11 | [6.25, 15.49] | [4.25, 17.49] | 10.37 | 14.25 | -3.38 |
| 12 | `IND_DIST_020` | Thane | Maharashtra | **10.2845** | 10 | [5.66, 14.91] | [3.66, 16.91] | 10.72 | 7.75 | +2.53 |

---

## 4. Historical vs. Predicted Comparison & Backtest Verification

1. **Same-Unit Comparison (`outputs/phase_6/historical_analysis/historical_vs_predicted_7d_comparison.csv`):**
   - `29/40` districts are forecasted within `±2.0` events/7d of their recent 4-week average (`8` forecasted `>= +2.0` higher — led by Jaipur `+3.52`, Ranchi `+3.41`, Deoghar `+2.81` due to mean reversion after quiet December weeks; `3` forecasted `<= -2.0` lower — Bengaluru Urban `-7.00`, Rangareddy `-3.38`, Nagpur `-2.91` reflecting conservative tree shrinkage following December spikes).
   - **Important Disclaimer:** Negative or positive deltas reflect statistical mean-reversion/momentum properties of regularized tree regression, **not** confirmed real-world decreases or increases in crime.
2. **Latest Completed Test Week Backtest (`2025-12-22`..`2025-12-28`, cutoff `2025-12-21`):**
   - Actual national sum `309` vs. Predicted `344.09`; **`MAE = 2.7586`**, **`RMSE = 3.3997`**, Classification Accuracy `85.0%`, Top-10 regression overlap `6/10`.
   - Phase 5 full Locked Test (15 weeks, `n=600`): `MAE = 3.5417`, `RMSE = 4.9534`, `R² = 0.4630`, `Top-10 Activity Capture = 41.27%`.
3. **Visualizations:**
   - `outputs/phase_6/visualizations/05_historical_vs_predicted_counts.png`
   - `outputs/phase_6/visualizations/06_top_areas_predicted_count_and_uncertainty.png`
   - `outputs/phase_6/visualizations/09_area_wise_change_historical_vs_predicted.png`
