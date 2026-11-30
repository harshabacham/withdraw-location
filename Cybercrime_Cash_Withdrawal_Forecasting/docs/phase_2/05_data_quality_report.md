# 05. Data Quality Assessment Report — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  
**Audit Scripts Used:** `src/data/data_quality.py`  
**Raw Data Integrity:** **100% preserved untouched** (zero rows deleted or modified in Phase 2).

---

## 1. Missing Value Assessment

### 1.1 Synthetic Indian Prototype (`45,047` rows × `17` cols — Overall missingness: `1.3359%`)

| Column | Missing Count | Missing % | Severity | Root Cause / Observation | Recommended Phase 3 Handling |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `withdrawal_channel` | 3,142 | 6.975% | Low–Medium | Exact match with `3,142` `Phishing Attempt (No Withdrawal)` rows where literal `"None"` in CSV was parsed as `NaN` by Pandas. | Read CSV with `keep_default_na=False` for this column or explicitly map missing values for non-withdrawal events to `"No_Withdrawal"`. |
| `bank_name` | 1,581 | 3.510% | Low | Realistic unreported bank metadata in raw complaint logs. | Impute `"Unknown_Bank"` + create `bank_missing_rate_30d` indicator; never drop rows. |
| `bank_category` | 1,581 | 3.510% | Low | Co-occurs with missing `bank_name`. | Impute `"Unknown"` (and cross-verify against RBI bank lookup when `bank_name` is present). |
| `complaint_reported_timestamp` | 1,131 | 2.511% | Low | Missing portal filing timestamp on ~2.5% of rows. | Retain rows using `event_timestamp`; compute median reporting lag only on valid pairs. |
| `transaction_amount` | 900 | 1.998% | Low | Missing reported amount on ~2.0% of rows. | Train-fitted median imputation (or exclude from amount mean while keeping row in event counts + missingness flag). |
| `city` | 809 | 1.796% | Low | Missing city string while `district` is 100% populated. | Use `district` as primary key; map city from canonical district lookup if needed. |
| `geo_latitude`, `geo_longitude` | 543 | 1.205% | Low | Missing centroid coordinates on ~1.2% of rows. | Fill deterministically from canonical standardized `district` centroid lookup table. |
| *All other 9 columns* | 0 | 0.000% | None | Core temporal (`event_timestamp`) and primary geo (`state`, `district`) are 100% populated. | Standard validation assertions only. |

**Excessive Missingness Check (>20% / >40%):** **None (`0` columns)**.

### 1.2 Real Chicago Deceptive Practice Reference (`34,182` rows × `22` cols — Overall missingness: `1.3052%`)

| Column | Missing Count | Missing % | Recommended Handling (If Used for Stress Testing) |
| :--- | ---: | ---: | :--- |
| `location_description` | 2,729 | 7.984% | Impute `"UNKNOWN_LOCATION"`; do **not** assume missing premises are ATMs/banks. |
| `latitude`, `longitude`, `x_coordinate`, `y_coordinate`, `location` | 1,416 | 4.143% | Keep rows for district-level aggregation (`district` has 0% missing); exclude only from coordinate-based maps. |
| `community_area` | 6 | 0.018% | Impute `"UNKNOWN"` or drop from community-area-only charts. |

---

## 2. Duplicate Record Assessment

| Dataset | Exact Duplicate Extra Rows | Involved Rows | Exact Dup % | Near-Duplicate Check | Phase 3 Recommendation |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Synthetic Indian Prototype** | **`179`** | `358` | `0.3974%` | `179` extra rows on `(event_timestamp, district, bank_name, transaction_amount)` — exact match with full-row duplicates. | Document and deduplicate exact duplicate exports (`keep='first'`) in Phase 3 preprocessing so weekly counts and total amounts are not artificially inflated. |
| **Real Chicago Reference** | **`0`** | `0` | `0.0000%` | Unique `id` and `case_number` across all `34,182` rows. | No deduplication required; retain assertion check. |

*Note: Zero duplicate rows were removed in Phase 2; raw files remain strictly untouched.*

---

## 3. Invalid Value Audit

### 3.1 Synthetic Indian Prototype
1. **Negative Transaction Amounts:** **`14` rows** contain negative `transaction_amount` values (e.g., data-entry sign error / refund reversal).
   - *Phase 3 Action:* Quarantine/flag these 14 rows in a documented quality log; do not include negative amounts in rolling amount statistics (either coerce to `NaN` with audit flag or review domain rule before aggregation).
2. **Zero Transaction Amounts:** **`3,079` rows** have `transaction_amount == 0.0` — verified to align with `Phishing Attempt (No Withdrawal)` where no financial debit occurred.
   - *Phase 3 Action:* Valid domain zeros for non-withdrawal attempts; naturally excluded when filtering `is_withdrawal_related == True`.
3. **Temporal Order Violation (`complaint_reported_timestamp < event_timestamp`):** **`12` rows** show a complaint reported timestamp 6 hours *before* `event_timestamp` (simulating clock-skew / AM-PM entry errors).
   - *Phase 3 Action:* Flag and exclude invalid negative lags from reporting-lag statistics; verify `event_timestamp` integrity before panel construction.
4. **Dates & Coordinates:** `0` unparseable dates, `0` future dates, `0` global or India out-of-bounds coordinates, `0` Null-Island `(0, 0)` rows.

### 3.2 Real Chicago Reference
- `0` unparseable dates, `0` future dates, `0` out-of-bounds coordinates, `0` Null-Island `(0, 0)` coordinates.
- No amount or bank columns exist to validate.

---

## 4. Inconsistent Formatting Audit

| Dataset | Column | Whitespace Rows | Raw Unique | Lower+Trim Unique | Variant Collisions | Phase 3 Standardization Plan |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Synthetic India** | `district` | `675` | **`80`** | **`40`** | **`40`** | Strip whitespace, standardize case, and join to canonical LGD district code table before ANY grouping (failure to normalize would double district count from 40 to 80!). |
| **Synthetic India** | `bank_name` | `0` | **`22`** | **`11`** | **`11`** | Strip whitespace and map case-insensitively to canonical RBI bank names (eliminating uppercase duplicate variants like `"STATE BANK OF INDIA"` vs `"State Bank of India"`). |
| **Real Chicago** | `block` | `0` | `14,658` | `14,108` | `550` | Excluded from modeling (address text). |
| **Real Chicago** | `location` | `32,766` | `22,833` | `22,833` | `0` | Leading newline/whitespace in Socrata point string; excluded (use numeric `latitude`/`longitude`). |

---

## 5. Outlier Analysis (Non-Destructive)

### 5.1 Synthetic Indian Prototype (`transaction_amount`)
- **Distribution Summary (All non-null amounts):** Q1 = `₹8,608.86`, Median = `₹18,084.84`, Q3 = `₹42,095.77`, IQR = `₹33,486.91`, Upper IQR Fence = `₹92,326.12`.
- **High-Value Tail:** `4,431` rows exceed the 1.5×IQR fence; P99 = `₹3,01,975.48`, P99.9 = `₹7,00,191.23`, Max = `₹25,72,386.55`.
- **Domain Assessment:** High-value financial cybercrimes (e.g., investment scams and multi-lakh mule cash-outs) are naturally right-skewed log-normal distributions. **These upper-tail records MUST NOT be deleted as errors.**
- **Recommended Phase 3 Treatment:** Use `log1p` transformation, median-based rolling aggregates, and **training-only** P99.5/P99.9 winsorization for linear/Poisson models while retaining full event counts.
- **Coordinate IQR Note:** `geo_longitude` shows values outside the 1.5×IQR fence simply because India spans wide longitudes (`72.87°E` Mumbai to `88.48°E` Kolkata) with dense clusters around `77°E` (Delhi/NCR/Bengaluru)—**all 40 centroids are 100% geographically valid**.

### 5.2 Real Chicago Reference
- `district` IQR flags `64` rows with `district == 31` or `61` (special Chicago PD administrative codes such as O'Hare Airport / suburban border calls—genuine administrative codes, NOT errors).
- All non-null coordinates lie strictly within valid Chicago metro bounds (`lat` `41.58°–42.02°`, `lon` `-87.84°–-87.52°`).
