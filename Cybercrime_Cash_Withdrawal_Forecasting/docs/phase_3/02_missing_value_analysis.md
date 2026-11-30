# 02. Missing Value Analysis & Handling Strategy
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/handle_missing_values.py` | **Audit Artifact:** `outputs/phase_3/reports/missing_audit.json` | **Chart:** `outputs/phase_3/visualizations/02_missing_values_before_after.png`

---

## 1. Missing Value Profile (Post-Deduplication `N = 44,868` Events)

Before missingness handling, **4,761 rows (10.61%)** contained at least one missing field and **40,107 rows (89.39%)** were fully complete. Essential modeling keys (`event_timestamp`, `state`, `district`, `event_category`, `is_withdrawal_related`, `withdrawal_channel`) had **0 missing values (0.00%)**.

| Column | Missing Count (Before) | Missing % (Before) | Missing Count (After Event Handling) | Missing % (After Event Handling) | Missingness Handling Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bank_name` | `1,570` | `3.50%` | `0` | `0.00%` | Imputed `'Unknown_Bank'` + boolean flag `flag_bank_missing`. |
| `bank_category` | `1,570` | `3.50%` | `0` | `0.00%` | Mapped from `bank_name` if known, else `'Unknown'`. |
| `complaint_reported_timestamp` | `1,133` | `2.53%` | `1,133` | `2.53%` | **Preserved as `NaT`** + `flag_reported_ts_missing` (includes 12 nulled inverted timestamps). |
| `transaction_amount` | `911` | `2.03%` | `911` | `2.03%` | **Preserved as `NaN`** + `flag_amount_missing` (includes 14 nulled negative amounts; never zero-imputed!). |
| `city` | `807` | `1.80%` | `0` | `0.00%` | Deterministic canonical 1-to-1 `district → city` lookup + `flag_city_missing`. |
| `geo_latitude` | `538` | `1.20%` | `0` | `0.00%` | Deterministic canonical `district → administrative centroid` lookup + `flag_centroid_missing_raw`. |
| `geo_longitude` | `538` | `1.20%` | `0` | `0.00%` | Deterministic canonical `district → administrative centroid` lookup + `flag_centroid_missing_raw`. |

---

## 2. Missingness Co-Occurrence Patterns

Inspecting co-occurring missingness across all `44,868` deduplicated rows confirmed that missing fields occur largely independently except for structurally linked pairs:

| Co-Occurrence Pattern | Row Count | Structural Explanation |
| :--- | :---: | :--- |
| `COMPLETE_ROW` | `40,107` | All 17 original fields populated. |
| `bank_name + bank_category` | `1,454` | Structurally coupled (bank category is undefined when bank name is unreported). |
| `complaint_reported_timestamp` | `1,046` | Independent missing reporting timestamp (plus 12 inverted timestamps coerced to `NaT`). |
| `transaction_amount` | `841` | Independent unreported amount (plus 14 negative amounts coerced to `NaN`). |
| `city` | `747` | Missing city string while canonical `district` and `state` remain 100% present. |
| `geo_latitude + geo_longitude` | `478` | Structurally coupled administrative centroid pair while canonical `district` is 100% present. |
| Multi-field overlaps (e.g., `reported_ts + bank`) | `195` | Low-frequency random overlaps consistent with independent missingness. |

---

## 3. Anti-Distortion & Anti-Leakage Imputation Rules

1. **Zero Essential Key Guessing:** `event_timestamp`, `state`, and `district` had `0` missing rows. Our pipeline enforces strict row exclusion if any essential timestamp or primary geographic unit is missing in future real-world data—never fabricating dates or locations.
2. **Never Replace Missing Amounts with Zero:** Replacing `911` missing `transaction_amount` entries with `0` would artificially depress district-level average and median withdrawal values and corrupt the `< ₹10k` amount bracket share. Instead:
   - Event-level missing amounts remain `NaN` so trailing 30-day monetary aggregates (`median`, `mean`, `max`, bracket shares) are computed strictly over valid positive transactions.
   - Panel-level missingness (if any district had 0 valid amount reports in a 30-day window) is handled inside the Scikit-learn `ColumnTransformer` via **`SimpleImputer(strategy="median")` fitted strictly on `X_train` (`2,600` rows)**.
3. **Never Fabricate Bank Names or Reporting Timestamps:** Unreported banks receive `'Unknown_Bank'` / `'Unknown'` plus `flag_bank_missing` (which feeds the engineered feature `bank_missing_rate_30d`), and missing reporting timestamps remain `NaT` rather than guessing reporting delays.
4. **Deterministic Static Geographic Lookup Only:** Missing `city` (`807` rows) and static district administrative centroid coordinates (`538` rows) were restored strictly from the verified 1-to-1 district directory already present in the dataset (`district` is 100% non-null). No street-level or ATM coordinates were fabricated.

---

## 4. Panel-Level Verification (Train-Only Imputer)

After aggregating the cleaned events into the `3,880`-row district-week panel, **`0` numeric cells were missing** across all `53` selected numeric features in `train` (`2,600` rows), `val` (`680` rows), and `test` (`600` rows) because every district had valid 30-day activity windows. Nevertheless, a train-only `SimpleImputer(strategy="median")` is permanently embedded inside `data/processed/preprocessing_pipelines.joblib` (with learned training medians stored in `data/processed/feature_metadata.json`) so Phase 4 and future unseen production inference batches are guaranteed zero-NaN safety without leakage.
