# Data Preprocessing & Feature Engineering Documentation — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)  
**Primary Modules:** `src/preprocessing/*.py`, `src/models/preprocessing_pipeline.py`, `src/forecasting/prepare_forecast_features.py`

---

## 1. End-to-End Preprocessing Stages

1. **Cleaning (`clean_data.py`):**
   - Standardizes district and bank strings (stripping leading/trailing whitespace, normalizing casing variants injected at `1.5%–2.0%` in raw data).
   - Repairs `14` negative-amount anomalies and `12` inverted `reported_timestamp < event_timestamp` anomalies without leaking future statistics.
   - Retains explicit missingness indicators (`bank_missing_rate_30d`) rather than dropping informative sparse records.
2. **Duplicate Removal (`handle_duplicates.py`):**
   - Identifies and removes `179` exact duplicate rows (`45,047 -> 44,868`), achieving `0` exact duplicates in all downstream tables.
3. **Event Separation & Panel Construction (`temporal_features.py`, `transaction_features.py`, `geographic_features.py`):**
   - Filters `is_withdrawal_related == True` (`35,900` withdrawal events) for withdrawal activity series while computing `non_withdrawal_complaint_count_30d` from non-withdrawal complaints strictly within `(t - 30d, t]`.
   - Constructs a balanced weekly Sunday-cutoff panel across all 40 districts (`40 districts × 99 weeks = 3,960` pre-embargo rows -> `3,880` post-embargo rows after removing `80` embargo rows).
4. **Target Construction & Chronological Embargo Splitting (`build_targets.py`):**
   - Computes `future_7d_withdrawal_count` strictly over `(reference_date 23:59:59, reference_date + 7d 23:59:59]`.
   - Applies strict chronological splits with **7-day embargoes**:
     - `Train`: `2024-02-04` to `2025-04-27` (`2,600` rows, `65` weeks)
     - **Embargo 1:** `2025-05-04` (`40` rows excluded so Train targets ending `2025-05-04` never overlap Validation inputs)
     - `Validation`: `2025-05-11` to `2025-08-31` (`680` rows, `17` weeks)
     - **Embargo 2:** `2025-09-07` (`40` rows excluded)
     - `Locked Test`: `2025-09-14` to `2025-12-21` (`600` rows, `15` weeks; target windows ending by `2025-12-28`)
   - Computes `high_activity` threshold `tau = 13` exclusively on the `Train` split (80th percentile).

---

## 2. Leakage-Free Train-Only Transformation Pipelines

Built in `src/preprocessing/scale_features.py` and `src/preprocessing/encode_features.py`, serialized to `data/processed/preprocessing_pipelines.joblib` (verified on disk) and mirrored inside every saved model pipeline:

| Pipeline Key | Target Model Families | Numeric Handling | Categorical Handling |
| :--- | :--- | :--- | :--- |
| `linear_standard` | Logistic Regression, Linear Regression, Poisson GLM | `SimpleImputer(strategy="median")` + `StandardScaler()` on 49 compact non-collinear numeric features | `OneHotEncoder(handle_unknown="ignore")` on 4 low-cardinality nominal cols + `TrainOnlyFrequencyEncoder` on `district` |
| `linear_minmax` | Bounded linear sensitivity baseline | `SimpleImputer(strategy="median")` + `MinMaxScaler()` | Same as above |
| `tree_unscaled` | Decision Tree, Random Forest, XGBoost | `SimpleImputer(strategy="median")` (no scaling needed) on all 53 numeric features | Same as above |

**Key Leakage Safeguards Verified in Phase 8:**
- `TrainOnlyFrequencyEncoder` learns relative district frequencies exclusively on training rows; unseen categories transform safely to `0.0`.
- `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, and `OneHotEncoder` are fitted **only inside training splits** (and inside each temporal CV fold during Phase 5 tuning).
- `expanding_area_mean_7d` uses strictly past district weeks up to `cutoff_ts`.
- `prepare_forecast_features.py` asserts `max_event_ts_used <= cutoff_ts` (`2025-12-31T21:57:41 <= 2025-12-31T23:59:59`) and verified **bit-for-bit parity (`max_abs_diff == 0.0`)** across all 58 features on the latest historical backtest week.

---

## 3. Feature Schema Summary (58 Input Features)

- **Temporal & Lag (23 numeric):** `ref_year`, `ref_month`, `ref_week_of_year`, `sin_month`, `cos_month`, `is_month_boundary`, `count_prev_7d`, `count_prev_14d`, `count_prev_30d`, `lag_2w_count`, `lag_3w_count`, `lag_4w_count`, `rolling_mean_7d_4w`, `rolling_std_7d_4w`, `wow_count_change`, `trend_ratio_7d_vs_30d`, `days_since_last_event`, `weekend_event_share_30d`, `sin_mean_hour_30d`, `cos_mean_hour_30d`, `share_morning_30d`, `share_afternoon_30d`, `share_evening_30d`, `share_night_30d`, `median_reporting_lag_hrs_30d`.
- **Transaction & Banking (20 numeric):** `log1p_median_amount_30d`, `log1p_mean_amount_30d`, `log1p_max_amount_30d`, `log1p_total_amount_30d`, `share_amt_lt_10k_30d`, `share_amt_10k_50k_30d`, `share_amt_50k_2l_30d`, `share_amt_gt_2l_30d`, `unique_banks_30d`, `top_bank_count_30d`, `bank_concentration_hhi_30d`, `share_public_bank_30d`, `share_private_bank_30d`, `share_payment_bank_30d`, `bank_missing_rate_30d`, `share_atm_channel_30d`, `share_aeps_channel_30d`, `share_mule_channel_30d`, `non_withdrawal_complaint_count_30d`.
- **Geographic & Relative Hierarchy (9 numeric):** `district_centroid_lat`, `district_centroid_lon`, `expanding_area_mean_7d`, `area_nonzero_rate_12w`, `area_ratio_vs_expanding_mean`, `state_total_prev_7d`, `state_total_prev_30d`, `area_share_of_state_30d`, `district_rank_in_state_30d`.
- **Categorical (5):** One-hot (`state`, `peak_tod_mode_30d`, `dominant_bank_category_30d`, `dominant_channel_30d`) and frequency-encoded (`district`).

Automated verification (`tests/test_preprocessing_and_models.py`) confirmed **58/58 feature schema parity** across `classification_train.csv`, `classification_val.csv`, `classification_test.csv`, `regression_*.csv`, and `prospective_forecast_features_2025_12_31.csv`, with **0 missing feature cells**.
