# 01. Data Cleaning Report
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Dataset Provenance & Disclosure:** All Phase 3 processing operates on the clearly disclosed **Synthetic Indian Cybercrime Cash-Withdrawal Prototype Dataset** (`data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv`) established in Phase 2 (public event-level Indian I4C/NCRP 1930 records are legally restricted). Original raw files under `data/raw/` remain **100% untouched (read-only)**.

---

## 1. Raw Dataset Input Summary

| Metric | Raw Input Value | Post-Cleaning Value (Before Deduplication) | Post-Deduplication & Event-Level Handling |
| :--- | :---: | :---: | :---: |
| **Row Count** | `45,047` | `45,047` | `44,868` (`35,900` withdrawal-related) |
| **Column Count** | `17` | `19` (`+2` cleaning audit flags) | `24` (`+5` missingness audit flags) |
| **Time Coverage** | `2024-01-01 00:13:12` to `2025-12-31 21:57:41` | `2024-01-01` to `2025-12-31` | `2024-01-01` to `2025-12-31` |
| **Unique `district` Values** | `80` (dirty casing/whitespace) | `40` (canonical) | `40` (canonical) |
| **Unique `bank_name` Values** | `22` (mixed case) | `11` (canonical + NaN) | `11` canonical + `Unknown_Bank` |
| **Unique `state` Values** | `10` | `10` | `10` |

---

## 2. Transparent Cleaning Operations Audit Log

Implemented in `src/preprocessing/clean_data.py` and logged verbatim in `outputs/phase_3/reports/cleaning_audit.json`.

| Step | Original Issue Identified | Cleaning Method Applied | Affected Records | Rationale & Anti-Bias Safeguard |
| :--- | :--- | :--- | :---: | :--- |
| **1. Column Header Standardization** | Verify snake_case / no stray whitespace in headers. | Strip whitespace and enforce lowercase `snake_case`. | `0` | Ensures deterministic column addressing across all Phase 3–5 modules. |
| **2. Literal `"None"` Resolution in `withdrawal_channel`** | Default `pd.read_csv()` in Phase 2 parsed literal `"None"` strings (for `Phishing Attempt (No Withdrawal)` rows) as `NaN`. | Loaded CSV with `keep_default_na=False` + explicit NA token list preserving `"None"`, then recoded `"None"` → `"No_Withdrawal"`. | `3,142` | Distinguishes genuine non-withdrawal complaints from missing channel metadata without losing rows. |
| **3. District Name Normalization** | `80` raw district variants caused by leading/trailing whitespace and lowercase spelling (e.g., `" bengaluru urban "`). | Whitespace collapse + canonical Indian district map (handling hyphens/multi-word forms like `Medchal-Malkajgiri`, `North 24 Parganas`, `Gautam Buddha Nagar`). | `675` | Reduced `80 → 40` canonical districts so no district's withdrawal counts are split across typos. |
| **4. Bank Name Normalization** | `22` raw `bank_name` variants due to ALL-CAPS duplicates (e.g., `"STATE BANK OF INDIA"` vs `"State Bank of India"`). | Case-insensitive mapping to 11 canonical RBI bank names. | `867` | Reduced `22 → 11` canonical banks, preventing inflated `unique_banks_30d` or distorted HHI concentration. |
| **5. Event Timestamp Parsing** | Timestamps loaded as raw ISO strings. | `pd.to_datetime(..., errors='coerce')` → `datetime64[ns]`. | `45,047` (`0` unparseable) | Enables exact point-in-time cutoff filtering (`<= cutoff_ts`) and chronological splits. |
| **6. Inverted Reporting Timestamps** | `12` records had `complaint_reported_timestamp < event_timestamp` (impossible negative lag). | Added boolean audit flag `flag_reported_before_event = True` and nulled invalid `complaint_reported_timestamp` to `NaT` while **retaining the row** and valid `event_timestamp`. | `12` | Prevents impossible negative reporting lags while keeping valid geographic-temporal incident counts intact. |
| **7. Invalid Negative Transaction Amounts** | `14` records contained negative `transaction_amount` values. | Added boolean audit flag `flag_negative_amount_raw = True` and coerced negative values to `NaN` rather than deleting rows or blindly flipping signs. | `14` | Prevents negative entries from distorting monetary means/totals without assuming sign-flip errors or undercounting events. |
| **8. Geographic Coordinate Bounds Check** | Verify all populated district centroids lie inside India bounds `[6°–38°N, 68°–98°E]`. | Coerced `geo_latitude`/`geo_longitude` to `float64`; checked bounding box without fabricating street/ATM points. | `0` out-of-bounds | Confirms 100% spatial validity of verified district administrative centroids. |

---

## 3. Data Type Verification (Before vs After Cleaning)

| Column | Raw Dtype | Cleaned Dtype | Semantics & Validation |
| :--- | :--- | :--- | :--- |
| `event_timestamp` | `object` (ISO string) | `datetime64[ns]` | Verified `0` unparseable values. |
| `complaint_reported_timestamp` | `object` (ISO string) | `datetime64[ns]` | `12` inverted rows set to `NaT` + `flag_reported_before_event`. |
| `transaction_amount` | `float64` (with negatives) | `float64` (strictly `> 0` or `NaN`) | `14` negatives nulled + `flag_negative_amount_raw`. |
| `is_withdrawal_related` | `bool` | `bool` | Strict boolean flag separating withdrawal events (`35,900`) from non-withdrawal complaints (`8,968`). |
| `geo_latitude`, `geo_longitude` | `float64` | `float64` | Verified 100% within India bounds; represent district administrative centroids only. |
| `state`, `district`, `city`, `bank_name`, `bank_category`, `withdrawal_channel` | `object` | `object` (cleaned canonical strings) | Whitespace stripped; casing standardized. |

---

## 4. Non-Destructive Governance Principles Verified

1. **Raw data untouched:** SHA-256 and file state of `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` and `data/raw/real/chicago_deceptive_practice_2023_2024.csv` were never altered.
2. **No silent deletions:** Zero rows were deleted during cleaning (only `179` verified exact full-row duplicates were removed in Step 3, documented separately in `03_duplicate_analysis.md`).
3. **Audit flags preserved:** Every anomaly coercion (`flag_reported_before_event`, `flag_negative_amount_raw`) is explicitly preserved in `data/interim/cleaned_events_all.csv`.
