# 13. Phase 3 Completion Report: Data Preprocessing & Exploratory Data Analysis
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

**Status:** **COMPLETED & VALIDATED (`12/12` Automated Checks PASSED)**  
**Dataset Used:** Documented Synthetic Indian Prototype Dataset (`data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv`, read-only; untouched).  
**Scope Discipline Confirmed:** Zero predictive ML models trained and zero web dashboard components built in Phase 3.

---

## 1. Summary of Phase 3 Work Completed

Phase 3 transformed the raw `45,047 × 17` synthetic cybercrime complaint-and-withdrawal prototype dataset into clean, auditable, leakage-free event logs and supervised district-week modeling datasets for both **Classification (`high_activity`)** and **Regression (`future_7d_withdrawal_count`)**, supported by 14 modular Python preprocessing scripts, a reproducible Jupyter notebook, 13 publication-labeled EDA visualizations, 8 JSON audit reports, and 13 Phase 3 technical documentation reports.

## 2. Exact Dataset Dimensions (Before vs After Preprocessing)

| Dataset Stage | Rows | Columns | Notes |
| :--- | :---: | :---: | :--- |
| **Raw Input (`data/raw/synthetic/...csv`)** | `45,047` | `17` | Read-only; preserved untouched. |
| **Cleaned All Events (`data/interim/cleaned_events_all.csv`)** | `44,868` | `24` | `-179` exact duplicates; `+7` cleaning/missingness audit flags; `80→40` canonical districts; `22→11` canonical banks; `3,142` literal `"None"` recoded to `"No_Withdrawal"`. |
| **Withdrawal-Only Events (`data/processed/processed_events_withdrawal.csv`)** | `35,900` | `24` | Strictly `is_withdrawal_related == True` (`80.012%` of cleaned events). `8,968` non-withdrawal complaints retained only as past 30-day contextual feature. |
| **Master District-Week Panel (`aggregated_district_weekly_panel.csv`)** | `3,880` | `66` | `40` districts × `97` non-embargo weekly Sunday cutoffs (`2024-02-04` to `2025-12-21`); `80` embargo rows excluded. |
| **Classification Splits (`classification_{train,val,test}.csv`)** | `2,600` / `680` / `600` | `60` | Isolated target `high_activity` (`0/1`), `58` input features (`53` numeric + `5` categorical). |
| **Regression Splits (`regression_{train,val,test}.csv`)** | `2,600` / `680` / `600` | `60` | Isolated target `future_7d_withdrawal_count` (`[0, 47]`), `58` input features. |
| **Transformed Dense Feature Matrix (`preprocessing_pipelines.joblib`)** | `2,600` / `680` / `600` | `75` | `53` numeric + `21` one-hot + `1` frequency-encoded `district`; **`0` NaNs** across all 3 splits. |

## 3. Data Cleaning, Missingness, Duplicates & Outlier Findings

- **Data Cleaning (`01_data_cleaning_report.md`):** Fixed `3,142` literal `"None"` channel strings (`→ No_Withdrawal`), normalized `675` dirty district strings (`80 → 40`), normalized `867` bank casing variants (`22 → 11`), flagged & nulled `12` inverted reported timestamps (`flag_reported_before_event`) and `14` negative transaction amounts (`flag_negative_amount_raw`), and verified `0` out-of-bounds coordinates.
- **Missing Values (`02_missing_value_analysis.md`):** `0` missing essential keys (`event_timestamp`, `state`, `district`). Imputed `'Unknown_Bank'` (`1,570` rows + flag), deterministic district→city (`807`) and district→centroid (`538`) lookups, and preserved `transaction_amount` `NaN` (`911`) & `complaint_reported_timestamp` `NaT` (`1,133`) at event level (never zero-imputing missing amounts). Train-only median imputer embedded in `preprocessing_pipelines.joblib`.
- **Duplicates (`03_duplicate_analysis.md`):** Removed exactly `179` verified exact full-row duplicates (`0.3974%`); verified `0` conflicting `record_ref_id` rows; explicitly retained `235` distinct same-day/district/amount coincidences.
- **Outliers (`04_outlier_analysis.md`):** Retained 100% of genuine high-value transactions (up to `₹19.90L`; `log1p` reduced skewness `6.46 → 0.44`) and 100% of high-activity metropolitan surge weeks (up to `47` withdrawals/week).

## 4. Feature Engineering, Encoding, Scaling & Train-Only Selection

- **Engineered Features (`07_feature_engineering.md`):** `58` final features across Temporal (`26`), Transaction/Banking/Channel (`21`), and Geographic Context (`11`), all strictly point-in-time (`<= cutoff_ts`).
- **Categorical Encoding (`05_categorical_encoding.md`):** Train-fitted `OneHotEncoder(handle_unknown="ignore")` (`4` nominal cols → `21` columns) + `TrainOnlyFrequencyEncoder` (`district` → `1` column); `0` unseen categories in Val/Test.
- **Feature Scaling (`06_feature_scaling.md`):** Three reusable train-fitted `ColumnTransformer` pipelines (`linear_standard`, `linear_minmax`, `tree_unscaled`) saved to `data/processed/preprocessing_pipelines.joblib`.
- **Feature Selection (`09_feature_selection.md`):** Strictly on `train` (`2,600` rows), pruned exact mathematical duplicate `lag_1w_count` (`|r|=1.0` with `count_prev_7d`), confirmed `0` near-zero-variance features, ranked top MI & F-score predictors (`district_centroid_lat/lon`, `expanding_area_mean_7d`, `count_prev_30d`, `rolling_mean_7d_4w`, `count_prev_7d`, `area_share_of_state_30d`, `log1p_total_amount_30d`, `non_withdrawal_complaint_count_30d`), and defined both full (`53` num) and low-collinearity compact (`49` num) feature sets.

## 5. Key EDA Findings (`08_eda_report.md`)

1. **Channel-Driven Ticket Stratification:** Branch Counter (`₹60,102` median) and Mule Cash-Out (`₹56,099`) are `~6.6×–7.1×` larger than AePS/BC (`₹8,510`) and `~3.3×–3.6×` larger than ATM (`₹16,909`).
2. **Spatial Pareto Concentration:** Top 10 of 40 districts capture `41.60%` of all withdrawals; top 20 capture `69.10%`.
3. **Diurnal & Weekend Rhythm:** Weekends run `~13.5%` higher than weekdays; afternoon (`38.5%`) and morning (`31.2%`) dominate, peaking at `11:00`.
4. **Overdispersion & Seasonal Drift:** `future_7d_withdrawal_count` exhibits strong overdispersion (`Var/Mean = 4.21`), and `high_activity` prevalence shifts realistically across splits (`21.50%` Train → `16.62%` summer Val → `25.17%` Q4 festive Test).

## 6. Target Construction & Anti-Leakage Verification (`10_target_construction.md`, `11_leakage_prevention.md`)

- **Frozen Train Threshold:** `τ_train = 13` (80th percentile of Train counts only).
- **Embargoed Chronological Splits:** `Train` (`2024-02-04..2025-04-27`) | `7d Embargo` (`2025-05-04`) | `Val` (`2025-05-11..2025-08-31`) | `7d Embargo` (`2025-09-07`) | `Locked Test` (`2025-09-14..2025-12-21`).
- **Validation Gate (`outputs/phase_3/validation/validation_report.json`):** **`12/12` checks PASSED** (`overall_passed = True`).

## 7. Remaining Limitations & Known Risks Carrying into Phase 4

1. **Synthetic Prototype Constraint:** Patterns reflect the documented synthetic Indian prototype generator—all Phase 4 metrics must be labeled as prototype benchmarks until authorized real I4C/NCRP 1930 data is onboarded via the same modular pipeline.
2. **District-Level Spatial Ceiling:** Predictions remain strictly at the **district** administrative level (no ATM/street-level prediction claims).
3. **Collinearity Among Rolling Counts:** Linear/Logistic/Poisson baselines in Phase 4 should evaluate the `compact_linear_numeric_features` (`49` numeric) set alongside L2 regularization.

## 8. Readiness for Phase 4 (Model Development & Evaluation)

**READY FOR PHASE 4.** All processed datasets, metadata contracts, train-only preprocessing pipelines, validation audits, EDA charts, and documentation are verified and frozen. **Execution pauses here awaiting user review and approval before beginning Phase 4.**
