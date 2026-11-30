# 10 — Automated Forecast Validation & Quality Audit
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Validation Execution Summary

- **Validation Script:** `src/forecasting/validate_forecasts.py`
- **Machine-Readable Report:** `outputs/phase_6/validation/forecast_validation_report.json`
- **Overall Result:** **`ALL_CHECKS_PASSED` (`14 / 14` checks passed)**

---

## 2. Full 14-Point Automated Validation Results

| Check ID | Validation Rule | Status | Verified Result |
| :---: | :--- | :---: | :--- |
| `VAL-01` | Valid Geographic Identifiers & Complete 40-District Coverage | **PASS** | Master=40, Cls=40, Reg=40, Combined=40; exact key parity. |
| `VAL-02` | Input Feature Schema & Bit-for-Bit Phase 3 Parity | **PASS** | `58/58` expected features; Phase 3 parity `max_abs_diff = 0.0`. |
| `VAL-03` | Frozen Phase 5 Model Artifact SHA-256 Integrity | **PASS** | Classification SHA match=`True`, Regression SHA match=`True`; zero retraining. |
| `VAL-04` | Forecast Horizon & Date Window Consistency | **PASS** | Cutoff=`2025-12-31`, Forecast=`2026-01-01`..`2026-01-07` (`7` days). |
| `VAL-05` | Strict Anti-Leakage Point-in-Time Verification | **PASS** | Max input event timestamp `2025-12-31T21:57:41 <= 2025-12-31T23:59:59`. |
| `VAL-06` | No Duplicate Forecast Records | **PASS** | `0` duplicate `(geographic_id, forecast_start_date, forecast_end_date)` rows. |
| `VAL-07` | All Predictions & Uncertainty Bounds Finite | **PASS** | Zero `NaN` or `Inf` values in probabilities, counts, or intervals. |
| `VAL-08` | Non-Negative Regression Counts & Nested Interval Ordering | **PASS** | Preds in `[3.8428, 17.0031]`; `90%_lo <= 80%_lo <= pred <= 80%_hi <= 90%_hi`. |
| `VAL-09` | Classification Probability Range `[0, 1]` & Threshold Consistency | **PASS** | Probs in `[0.0144, 0.7781]`; `100%` of `predicted_class` match `th=0.42`. |
| `VAL-10` | Separate Ranking Monotonicity & No Arbitrary Blended Score | **PASS** | Both rankings strictly monotonic; zero unvalidated composite risk score columns. |
| `VAL-11` | Zero PII or Record-Level Identifiers in Forecast Outputs | **PASS** | Automated column scan across all master, forecast, and combined outputs found `0` PII columns. |
| `VAL-12` | Verified District Centroid Coordinates & Granularity Disclosure | **PASS** | All 40 centroids inside India bounds; explicit `district_administrative_centroid` precision. |
| `VAL-13` | Transparent Missing-Feature Audit | **PASS** | `0` missing cells across prospective `40 × 58` feature matrix. |
| `VAL-14` | Small-Count Privacy Suppression Policy Applied (`<5` events) | **PASS** | Display suppression active; `10` districts with observed last-7d count `<5` masked in display field. |

---

## 3. Most Recent Completed Week Backtest Verification

To validate end-to-end serving behavior on real unseen ground truth prior to the prospective `2026-01-01` window, `src/forecasting/historical_vs_predicted.py` audited the final completed Locked Test week (`cutoff = 2025-12-21`, window `2025-12-22` to `2025-12-28`, `n = 40` districts):
- **Actual National 7-Day Total:** `309` events | **Predicted National 7-Day Total:** `344.09` events
- **Regression Error:** `MAE = 2.7586` events, `RMSE = 3.3997` events
- **Classification Accuracy (`th = 0.42`):** `85.0%`
- **Top-10 District Overlap (Predicted vs. Actual):** `6 / 10`
- **File:** `outputs/phase_6/historical_analysis/latest_completed_week_backtest_comparison.csv`
