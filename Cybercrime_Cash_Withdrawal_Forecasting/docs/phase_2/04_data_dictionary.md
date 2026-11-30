# 04. Data Dictionary — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  

> **Scope Note:** No derived features or target labels are created in Phase 2. Section A documents exact raw inspected columns; Sections B, C, and D catalog planned Phase 3 derived feature candidates, target variables, and excluded columns.

---

## Section A: Raw Dataset Columns

### A1. Primary Prototype Schema (`synthetic_india_cybercrime_withdrawals_2024_2025.csv`, 45,047 rows × 17 cols)

| Column Name | Description | Raw Dtype | Example Valid Value | Missing Count (%) | Unique Values | Semantic Type | Usable as ML Feature? | Contributes to Target? | Sensitive / PII? | Required Phase 3 Validation Rules |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :-: | :-: | :-: | :--- |
| `record_ref_id` | Synthetic unique record reference ID | `str` | `SYN-100001` | 0 (0.00%) | 44,868 | Identifier | **No (Exclude)** | Deduplication key only | No (Non-PII ID) | Check uniqueness; strip before modeling |
| `event_timestamp` | Timestamp of reported financial/withdrawal event | `str` (ISO datetime) | `2024-01-01 00:13:12` | 0 (0.00%) | 44,844 | Date & Time | Indirect (via lags/calendar) | **Yes** (window cutoff & future window) | No | Parse UTC/IST; reject null or future dates |
| `complaint_reported_timestamp` | Timestamp when complaint was reported | `str` (ISO datetime) | `2024-01-01 09:49:13` | 1,131 (2.51%) | 43,733 | Date & Time | Indirect (reporting lag) | Optional (availability filter) | No | Verify `>= event_timestamp`; flag 12 inverted rows |
| `state` | Standardized Indian State / UT name | `str` | `Maharashtra` | 0 (0.00%) | 10 | Geographic (Categorical) | **Yes** | Hierarchy grouping | No | Trim/title-case; validate against LGD State list |
| `district` | Indian District name (primary geo unit) | `str` | `Bengaluru Urban` | 0 (0.00%) | 80 raw (40 clean) | Geographic (Categorical) | **Yes** | **Yes** (primary geo aggregation key) | No | Strip whitespace, normalize case, map to LGD codes |
| `city` | Urban city/town name associated with district | `str` | `Bengaluru` | 809 (1.80%) | 37 | Geographic (Categorical) | Conditional | Secondary geo key | No | Normalize casing; impute `"Unknown"` or map from district |
| `geo_latitude` | Coarse administrative district centroid latitude | `float64` | `12.9716` | 543 (1.21%) | 40 | Geographic (Numeric) | Conditional (centroid only) | No | No (District centroid only) | Validate India bounds `[6.0, 38.0]`; never treat as ATM coord |
| `geo_longitude` | Coarse administrative district centroid longitude | `float64` | `77.5946` | 543 (1.21%) | 40 | Geographic (Numeric) | Conditional (centroid only) | No | No (District centroid only) | Validate India bounds `[68.0, 98.0]`; never treat as ATM coord |
| `location_type` | Explicit provenance tag of geographic field | `str` | `synthetic_reported_withdrawal_location` | 0 (0.00%) | 3 | Categorical / Metadata | Filter / Stratification | **Yes** (semantic eligibility check) | No | Must be in approved enum; flag complaint-only rows |
| `event_category` | High-level cybercrime / withdrawal event class | `str` | `ATM Cash Withdrawal` | 0 (0.00%) | 6 | Categorical | **Yes** (past channel mix) | **Yes** (inclusion filter) | No | Validate against allowed taxonomy |
| `is_withdrawal_related` | Boolean flag indicating cash-withdrawal relevance | `bool` | `True` | 0 (0.00%) | 2 | Categorical (Binary) | Filter | **Yes** (target inclusion criterion) | No | Must be boolean; filter `True` for withdrawal targets |
| `withdrawal_channel` | Cash-out or digital rail channel (`ATM`, `AePS/BC`, etc.) | `str` | `ATM` | 3,142 (6.97%)* | 5 non-null | Categorical | **Yes** (past channel shares) | Contextual | No | Read with `keep_default_na=False` or map `"None"` string explicitly |
| `fraud_typology` | Reported scam modus operandi | `str` | `UPI / QR Fraud` | 0 (0.00%) | 6 | Categorical | **Yes** (past typology shares) | No | No | Validate enum; track shift over time |
| `bank_name` | Standardized Indian financial institution name | `str` | `State Bank of India` | 1,581 (3.51%) | 22 raw (11 clean) | Categorical | **Yes** (diversity & HHI) | No | No (Institutional name, NOT account #) | Normalize case/whitespace; map to RBI bank list; impute `"Unknown"` |
| `bank_category` | Institutional category (`Public Sector`, `Private Sector`, etc.) | `str` | `Public Sector` | 1,581 (3.51%) | 4 | Categorical | **Yes** (past category shares) | No | No | Cross-validate against `bank_name` mapping |
| `transaction_amount` | Reported financial amount in INR | `float64` | `18084.84` | 900 (2.00%) | Numeric | Numerical | **Yes** (rolling median/max/brackets) | No | No (Aggregated only) | Quarantine/audit 14 negative rows; winsorize on train quantiles only |
| `is_synthetic_record` | Provenance safeguard flag (`True` for synthetic rows) | `bool` | `True` | 0 (0.00%) | 1 | Metadata Flag | **No (Exclude)** | No | No | Enforces prototype disclosure banners in UI/reports |

*\*Note: All `3,142` missing values in `withdrawal_channel` correspond strictly to `Phishing Attempt (No Withdrawal)` where literal `"None"` in CSV was parsed as `NaN` by Pandas default NA parsing.*

### A2. Real Public Reference Schema (`chicago_deceptive_practice_2023_2024.csv`, 34,182 rows × 22 cols)

| Column Name | Description | Raw Dtype | Example Valid Value | Missing Count (%) | Unique Values | Semantic Type | Role in Phase 2 Reference |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `id`, `case_number` | Chicago PD incident ID & RD case number | `int64`, `str` | `13353107` | 0 (0.00%) | 34,182 | Identifier | Excluded from modeling; dedup check only |
| `date` | Reported incident date & time | `str` (ISO) | `2023-01-01T00:00:00.000` | 0 (0.00%) | 22,033 | Date & Time | Primary temporal coverage validation |
| `block` | Block-level anonymized street address (last 2 digits masked as `XX`) | `str` | `001XX N STATE ST` | 0 (0.00%) | 14,658 | Geographic (Text) | Excluded from features (privacy-generalized address) |
| `primary_type`, `description`, `iucr`, `fbi_code` | Offense classification (`DECEPTIVE PRACTICE` + 37 subtypes) | `str`/`int64` | `CREDIT CARD FRAUD` | 0 (0.00%) | 1 / 37 | Categorical | Used to inspect financial fraud mix |
| `location_description` | Premise type (`APARTMENT`, `RESIDENCE`, `BANK`, `ATM`, etc.) | `str` | `BANK` | 2,729 (7.98%) | 96 | Categorical / Location Context | Proves only 4.60% occur at ATM/Bank/Currency Exchange |
| `district`, `community_area`, `ward`, `beat` | Chicago administrative/police zones | `int64`/`float64` | `1` (District), `32` (Comm Area) | 0 / 6 (0.02%) | 24 / 78 | Geographic (Categorical) | District-level temporal stress-test key |
| `latitude`, `longitude`, `x_coordinate`, `y_coordinate`, `location` | Block-snapped spatial coordinates | `float64`/`str` | `41.8845`, `-87.6632` | 1,416 (4.14%) | Numeric | Geographic (Numeric) | Validated coordinate range (block-level, not ATM) |
| `arrest`, `domestic`, `year`, `updated_on` | Post-hoc enforcement flags & record update timestamp | `bool`/`int64`/`str` | `False`, `2023` | 0 (0.00%) | 2 / 2 / 1,407 | Post-Event / Metadata | **`arrest` & `updated_on` prohibited as features (post-event leakage!)** |

---

## Section B: Derived Feature Candidates (Planned for Phase 3 — NOT Created in Phase 2)

All candidates will be computed **strictly point-in-time ($\le t$)** per `(district, reference_date t)` panel row in Phase 3:
- **Temporal Candidates:** `day_of_week`, `month`, `is_weekend`, `sin_cos_peak_hour_30d`, `time_of_day_bucket_shares_30d`, `count_prev_7d`, `count_prev_14d`, `count_prev_30d`, `lag_1w_count`, `lag_2w_count`, `lag_4w_count`, `rolling_mean_7d_4w`, `rolling_std_7d_4w`, `trend_ratio_7d_vs_30d`, `median_reporting_lag_hrs_30d`.
- **Transaction Candidates:** `median_txn_amount_30d`, `mean_txn_amount_30d`, `max_txn_amount_30d`, `total_reported_amount_30d`, `amount_bracket_shares_30d`.
- **Banking Candidates:** `unique_banks_30d`, `bank_category_shares_30d`, `top_bank_report_count_30d`, `bank_concentration_hhi_30d`, `hist_bank_regional_rate_30d`.
- **Geographic Candidates:** `state_code`, `district_code` (expanding past mean $\le t$), `area_nonzero_rate_90d`, `state_total_prev_7d`, `area_share_of_state_30d`, `days_since_last_event`, and `district_centroid_lat/lon`.

---

## Section C: Future Target Variables (Planned for Phase 3 — NOT Created in Phase 2)

| Target Variable | Task Type | Definition (Strictly Over Future Window `(t, t + 7 days]`) | Source Columns Required | Anti-Leakage Mandate |
| :--- | :--- | :--- | :--- | :--- |
| `future_7d_withdrawal_count` | Supervised Regression | Count of validated deduplicated records where `is_withdrawal_related == True` in `district` during `(t, t + 7 days]` ($\in \mathbb{Z}_{\ge 0}$). | `event_timestamp`, `district`, `is_withdrawal_related` | Zero overlap with feature window $\le t$; zero-event district-weeks explicitly populated as `0`. |
| `high_activity` | Supervised Classification | Binary label: `1` if `future_7d_withdrawal_count >= τ_train` else `0`. | Derived deterministically from `future_7d_withdrawal_count` | Scalar threshold $\tau_{\text{train}}$ calculated **exclusively from training-period counts**; never recalculated on validation or test. |

---

## Section D: Strictly Excluded Columns

| Column(s) | Dataset | Reason for Exclusion From ML Features |
| :--- | :--- | :--- |
| `record_ref_id`, `id`, `case_number` | Both | Arbitrary unique identifiers; cause memorization/leakage. |
| `is_synthetic_record` | Synthetic | Constant metadata/provenance flag, not a domain signal. |
| `arrest`, `updated_on` | Real Chicago | Recorded *after* the incident date—classic post-event target leakage. |
| `block`, `location` | Real Chicago | Redundant formatted text strings of coordinates / anonymized street blocks. |
| Any future/PII columns (names, phones, emails, Aadhaar, PAN, account/card numbers, UPI IDs) | Any Institutional Dataset | Prohibited by DPDP Act 2023 and pre-ingestion PII rejection gate. |
