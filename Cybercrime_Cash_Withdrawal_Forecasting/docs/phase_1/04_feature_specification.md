# 04. Input Feature Specification — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Feature Engineering Philosophy & Availability Caveat

Because this system forecasts future activity at an aggregated `(geo_unit, reference_date)` level, raw event-level complaint metadata must be transformed into **point-in-time historical aggregates** computed strictly over timestamps $\le t$ (the feature generation date).

**Important Dataset-Dependency Notice:**  
The exact subset of features implemented in Phase 3 depends on the columns actually present and populated in the acquired dataset inspected in Phase 2. Features requiring unavailable columns (for example, `complaint_hour` if only dates exist, or `latitude`/`longitude` if only district names exist) will be **gracefully disabled** by the feature configuration pipeline rather than fabricated.

---

## 2. Strictly Excluded Fields (Prohibited as Model Inputs)

The following fields **must never** be passed as model features:
1. **Direct Identifiers & PII:** Complaint/FIR IDs, victim names, phone numbers, email addresses, Aadhaar/PAN numbers, bank account numbers, card numbers, UPI IDs, IP addresses, or residential street addresses. (Violates privacy, ethics, and causes memorization/overfitting.)
2. **Future Information (Target Leakage):** Any field recorded or updated *after* reference date $t$, including future event counts, post-hoc investigation outcomes, freeze/recovery amounts finalized after $t$, or whole-dataset summary statistics computed across train + test.
3. **Unverified Proxy IDs:** Sequential database primary keys that implicitly encode chronological time or post-hoc case assignment.

---

## 3. Comprehensive Feature Specification Table

### Group A: Temporal Features

| # | Feature Name | Description | Data Type | Source Column Required | Preprocessing Method | Suitable for Classification | Suitable for Regression | Potential Data Leakage Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `ref_date` (index/metadata, derived calendar features) | Reference forecast date $t$ used to anchor observation window (not fed raw as string; decomposed into calendar features). | Date / Metadata | `complaint_date` or `event_timestamp` | Parse ISO datetime; enforce UTC/IST consistency; derive calendar features. | Indirect (via derived features) | Indirect (via derived features) | **High** if target window overlaps `ref_date`; safe when strictly $\le t$. |
| 2 | `dominant_complaint_hour_30d` / `sin_cos_peak_hour` | Modal or cyclical-encoded (`sin`/`cos`) hour of day of reported events in area $g$ over past 30d. | Float | `event_timestamp` (with time) | Extract hour (0–23); compute area-window mode/mean angle via cyclical $\sin(2\pi h/24), \cos(2\pi h/24)$; median-impute if missing. | Yes | Yes | Low if computed strictly from $\le t$. |
| 3 | `day_of_week` | Day of week of forecast reference date $t$ (0=Mon … 6=Sun), or share of weekday vs. weekend reports in past 30d. | Integer / Categorical | `event_timestamp` | Cyclical encoding (`sin`/`cos`) or one-hot encoding fit on train set. | Yes | Yes | None (calendar-known at time $t$). |
| 4 | `month` | Calendar month of reference date $t$ (1–12) capturing seasonal cycles. | Integer / Categorical | `event_timestamp` | Cyclical encoding (`sin`/`cos`) or one-hot encoding fit on train set. | Yes | Yes | None (calendar-known at time $t$). |
| 5 | `is_weekend` / `weekend_event_share_30d` | Binary indicator for weekend reference date or proportion of past 30d area events occurring on Sat–Sun. | Binary / Float [0,1] | `event_timestamp` | Binary flag (0/1); ratio computed over past 30d with zero-division guard. | Yes | Yes | Low if restricted to $\le t$. |
| 6 | `time_of_day_bucket_shares` | Proportion of past 30d area events in Morning (06–12), Afternoon (12–18), Evening (18–24), Night (00–06). | Float [0,1] (4 cols) | `event_timestamp` (with time) | Bin hour into 4 buckets; compute shares over past 30d; default 0 when count=0. | Yes | Yes | Low if restricted to $\le t$. |
| 7 | `hist_weekly_activity` (`count_prev_7d`) | Total withdrawal-relevant reported events in area $g$ during $[t-6, t]$. | Integer ($\ge 0$) | `event_timestamp`, `geo_unit` | Group & count strictly inside $[t-6, t]$; fill missing area-windows with 0; scale for linear models. | Yes | Yes | **Critical** if off-by-one bug includes $t+1$; strictly enforce $\le t$. |
| 8 | `hist_monthly_activity` (`count_prev_30d`) | Total reported events in area $g$ during $[t-29, t]$. | Integer ($\ge 0$) | `event_timestamp`, `geo_unit` | Group & count strictly inside $[t-29, t]$; fill absent with 0; log1p/standardize for linear models. | Yes | Yes | **Critical** if future records leak into window. |
| 9 | `lag_1w_count`, `lag_2w_count`, `lag_4w_count` | Lagged 7-day event counts for area $g$ from 1, 2, and 4 weeks prior to $t$. | Integer ($\ge 0$) | `event_timestamp`, `geo_unit` | Shift weekly aggregated series strictly backward; drop or flag initial warm-up rows without full lag history. | Yes | Yes | **High** if shift direction is reversed (`shift(-1)` instead of `shift(+1)`). |
| 10 | `rolling_mean_7d_4w`, `rolling_std_7d_4w`, `trend_ratio_7d_vs_30d` | Rolling 4-week average and volatility of weekly counts, plus short-term momentum ratio (`count_prev_7d / (count_prev_30d/4.28 + ε)`). | Float | `event_timestamp`, `geo_unit` | Trailing rolling window strictly closed on right at $t$; clip extreme ratios; standardize for linear/logistic models. | Yes | Yes | **High** if centered rolling window (`center=True`) is accidentally used; MUST use trailing window only. |

---

### Group B: Transaction Features

| # | Feature Name | Description | Data Type | Source Column Required | Preprocessing Method | Suitable for Classification | Suitable for Regression | Potential Data Leakage Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 11 | `median_txn_amount_30d` | Median reported transaction amount in area $g$ over past 30 days (robust to outliers). | Float ($\ge 0$) | `transaction_amount`, `event_timestamp`, `geo_unit` | Validate numeric $\ge 0$; winsorize extreme outliers using train-only quantiles; `log1p` transform; impute 0 + missingness flag if no events. | Yes | Yes | Moderate if outlier clipping bounds are fit on full dataset instead of train only. |
| 12 | `amount_category_shares_30d` | Share of past 30d events in binned amount brackets (e.g., Micro `<₹10k`, Medium `₹10k–₹50k`, High `₹50k–₹2L`, Very High `>₹2L`). | Float [0,1] (4 cols) | `transaction_amount` | Fixed domain thresholds or train-fitted quantile bins; compute area-window proportions. | Yes | Yes | Low if bin edges are domain-fixed or train-fitted only. |
| 13 | `reported_txn_count_30d` | Total number of reported financial transactions (if a complaint links multiple transactions) in area $g$ over past 30d. | Integer ($\ge 0$) | `transaction_id` or row count, `geo_unit` | Count distinct validated transactions strictly $\le t$; fill 0 when absent. | Yes | Yes | High if future transactions are included. |
| 14 | `mean_txn_amount_30d` | Average transaction amount in area $g$ over past 30 days. | Float ($\ge 0$) | `transaction_amount` | Winsorize on train quantiles; `log1p` transform; impute 0 with `has_hist_txns` flag. | Yes | Yes | Moderate if imputation/clipping uses test stats. |
| 15 | `max_txn_amount_30d` | Maximum single reported transaction amount in area $g$ over past 30 days. | Float ($\ge 0$) | `transaction_amount` | Cap extreme noise values using train-only upper threshold; `log1p` transform. | Yes | Yes | Low–Moderate (train-only cap required). |
| 16 | `total_reported_amount_30d` | Sum of reported transaction amounts in area $g$ over past 30 days (used only if duplicate complaints for the same transaction are deduplicated). | Float ($\ge 0$) | `transaction_amount` | Deduplicate events first; sum strictly $\le t$; `log1p` + scaling for linear models. | Yes | Yes | Moderate (semantic inflation if duplicates exist; leakage if future events included). |

---

### Group C: Banking Features

| # | Feature Name | Description | Data Type | Source Column Required | Preprocessing Method | Suitable for Classification | Suitable for Regression | Potential Data Leakage Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 17 | `unique_banks_30d` | Count of distinct standardized banks appearing in reported events for area $g$ over past 30d. | Integer ($\ge 0$) | `bank_name` or `bank_id` | Normalize bank names/IFSC prefixes to canonical IDs; count distinct strictly $\le t$. | Yes | Yes | Low if restricted to $\le t$. |
| 18 | `bank_category_shares_30d` | Proportion of past 30d reports per bank category (e.g., Public Sector, Private Sector, Payment Bank/Wallet, Cooperative/RRB, Unknown). | Float [0,1] (per category) | `bank_category` or mapped `bank_name` | Map canonical bank ID to RBI bank category lookup; compute proportions over past 30d. | Yes | Yes | Low if mapping table is static/external. |
| 19 | `top_bank_report_count_30d` & `bank_concentration_hhi_30d` | Highest report count linked to a single bank in area $g$ and Herfindahl-Hirschman Index ($\sum s_b^2$) measuring bank concentration. | Integer / Float [0,1] | `bank_id`, `geo_unit` | Compute per-bank counts and squared shares strictly over $[t-29, t]$; fill 0 if empty. | Yes | Yes | Low if computed strictly on past window. |
| 20 | `hist_bank_area_activity_rate` | Rolling historical intensity of reports associated with area $g$'s active banks across the broader state/region up to $t$ (captures bank-specific targeting waves). | Float ($\ge 0$) | `bank_id`, `geo_unit`, `event_timestamp` | Join bank-level trailing 30d count (computed strictly $\le t$) to area $g$'s active banks; average weighted by bank share. | Yes | Yes | **High** if global bank rates are calculated across full dataset instead of strictly $\le t$. |

---

### Group D: Geographic Features

| # | Feature Name | Description | Data Type | Source Column Required | Preprocessing Method | Suitable for Classification | Suitable for Regression | Potential Data Leakage Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 21 | `state_code` | Standardized Indian State/UT identifier (e.g., LGD State Code). | Categorical | `state` | Normalize spelling via official LGD mapping; One-Hot Encoding (linear/tree) or frequency encoding fit strictly on train set. | Yes | Yes | Moderate if target-encoded without out-of-fold / train-only temporal discipline. |
| 22 | `district_code` | Standardized District identifier (e.g., LGD District Code). | Categorical (High Cardinality) | `district` | Normalize spelling via LGD mapping; avoid naive high-cardinality OHE for small datasets; prefer historical expanding-window area stats or regularized encoding fit strictly on train. | Yes | Yes | **High** if target encoding uses future targets; strictly use past expanding mean $\le t$. |
| 23 | `city_code` / `urban_tier` | Standardized City identifier or coarse urban tier (Metro / Tier-1 / Tier-2 / Rural) if available. | Categorical | `city` (optional) | Clean & map to census/LGD lookup; group rare cities into `"OTHER"` using train-only frequency threshold. | Yes | Yes | Low if rare-category grouping is fit on train only. |
| 24 | `area_centroid_lat`, `area_centroid_lon` (Conditional) | Authorized administrative centroid coordinates (or grid center coordinates), used **only** when reliable and authorized. | Float | `latitude`, `longitude` (or official district shapefile centroids) | Validate bounding box (e.g., India lat 6°–38°N, lon 68°–98°E); standardize for linear models. Never use raw victim home coordinates. | Yes | Yes | Low (static geographic metadata). |
| 25 | `expanding_area_mean_7d` & `area_nonzero_rate_90d` | Expanding historical mean 7-day count and fraction of past 90d weeks with $\ge 1$ report for area $g$ up to $t$. | Float ($\ge 0$) | `geo_unit`, `event_timestamp` | Compute strictly over past completed windows ending $\le t$ (never include window $(t, t+7]$). | Yes | Yes | **Critical** if computed across full timeline instead of strictly past expanding window. |
| 26 | `state_total_prev_7d` & `area_share_of_state_30d` | Broader state-level recent activity and area $g$'s historical share of state activity (captures regional surges). | Integer / Float [0,1] | `state`, `geo_unit`, `event_timestamp` | Aggregate at state level strictly $\le t$; compute ratio with epsilon smoothing. | Yes | Yes | High if future state counts leak into the feature. |
| 27 | `geo_id_hash` / Canonical Geo Join Key | Unique standardized key (`state_code + district_code` or `grid_id`) used strictly for joining, grouping, and mapping. | String (ID) | `state`, `district` / `city` | Canonical string formatting; **excluded as a raw numeric/ID predictor** to prevent ID memorization. | No (Index only) | No (Index only) | N/A (metadata key only). |

---

## 4. Summary of Preprocessing & Anti-Leakage Rules for Features

1. **Point-in-Time Discipline:** Every aggregation is parameterized by reference date $t$ and filters source records with `event_timestamp <= t` prior to computing counts, means, shares, or lags.
2. **Fit-on-Train Pipeline:** All Scikit-learn transformers (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `RobustScaler`, quantile clippers) are bundled inside a `ColumnTransformer` + `Pipeline` and fitted **exclusively** on `X_train`, then applied via `.transform()` to `X_val` and `X_test`.
3. **Graceful Feature Degradation:** Features are organized into tiers:
   - *Core Required Tier:* Date/time + Geo unit (`count_prev_7d`, lags, rolling means, calendar features, expanding area stats).
   - *Financial Enrichment Tier:* Transaction amount statistics (enabled when `transaction_amount` is valid).
   - *Banking Enrichment Tier:* Bank diversity/category/concentration (enabled when `bank_id`/`bank_name` is valid).
   - *Spatial Coordinate Tier:* Centroids/neighbor lags (enabled only when authorized coordinates or official administrative adjacency polygons are verified).
