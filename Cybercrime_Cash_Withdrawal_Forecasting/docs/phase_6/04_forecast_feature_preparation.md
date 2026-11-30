# 04 — Prospective Forecast Feature Preparation
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Forecast Horizon & Cutoff Specification

- **Prospective Cutoff Date (`t`):** `2025-12-31` (`2025-12-31 23:59:59`)
- **Prospective Forecast Window:** **`2026-01-01` to `2026-01-07`** (`7` strictly unobserved future days)
- **Latest Observed Input Timestamp Used:** `2025-12-31T21:57:41` (`<= 2025-12-31T23:59:59`, zero future leakage)
- **Backtest Reference Cutoff (for observed-vs-predicted verification only):** `2025-12-21` predicting `2025-12-22` to `2025-12-28`
- **Implementation Script:** `src/forecasting/prepare_forecast_features.py`
- **Audit Artifacts:**
  - `outputs/phase_6/validation/prospective_forecast_features_2025_12_31.csv` (`40` districts)
  - `outputs/phase_6/validation/feature_preparation_audit.json`

---

## 2. Exact Reuse of Phase 3 Feature-Engineering Modules

Rather than rewriting feature logic and risking training-serving skew, Phase 6 directly imports and executes the exact Phase 3 point-in-time feature builders:
1. `src.preprocessing.temporal_features.build_temporal_features` — calendar/cyclical terms (`ref_year`, `ref_month`, `ref_week_of_year`, `sin_month`, `cos_month`, `is_month_boundary`), trailing counts (`count_prev_7d`, `count_prev_14d`, `count_prev_30d`), weekly lags (`lag_2w_count`..`lag_4w_count`), 4-week rolling mean/std, momentum ratios, recency, diurnal shares, and reporting lag.
2. `src.preprocessing.transaction_features.build_transaction_and_banking_features` — trailing 30-day log-transformed reported amounts, amount bracket shares, unique banks, top-bank count, bank concentration HHI, bank-category shares, withdrawal channel shares, and contextual non-withdrawal complaint count.
3. `src.preprocessing.geographic_features.build_geographic_features` — verified district centroids, strictly past expanding-window mean 7d count (`expanding_area_mean_7d`), 12-week active-week fraction (`area_nonzero_rate_12w`), momentum vs. expanding mean, state trailing totals, district share of state activity, and within-state rank.

To ensure `expanding_area_mean_7d` and `area_nonzero_rate_12w` match Phase 3's non-overlapping weekly grid without double-counting days, the feature builder passes all `97` historical weekly Sundays (`2024-02-04`..`2025-12-21`) plus the prospective end-of-data cutoff `2025-12-31` (`Dec 25..Dec 31` has zero overlap with `Dec 15..Dec 21`).

---

## 3. Bit-for-Bit Phase 3 Parity & Schema Verification

Before generating any prospective predictions, `prepare_forecast_features.py` automatically verifies exact numerical and categorical parity on the latest labeled Phase 3 panel date (`2025-12-21`):

| Verification Check | Observed Result | Status |
| :--- | :--- | :---: |
| Input Features Present & Exact Order Match | `58 / 58` features matching `models/final/model_metadata.json` | PASS |
| Max Absolute Numeric Parity Diff (`2025-12-21` vs. Phase 3 Panel) | **`0.0`** | PASS |
| Categorical Parity Mismatches (`state`, `district`, `peak_tod_mode_30d`, etc.) | **`0`** | PASS |
| Missing Values in Prospective 40 × 58 Matrix | **`0` missing cells** | PASS |
| Infinite Values in Prospective 40 × 58 Matrix | **`0` infinite values** | PASS |
| Preprocessing Refitting in Phase 6 | **None** — all scaling, OHE, train-only frequency encoding, and median imputation execute strictly inside the frozen Phase 5 `sklearn.pipeline.Pipeline` artifacts | PASS |
