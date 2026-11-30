# 05. Categorical Encoding Specification & Audit
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/encode_features.py` | **Audit Artifact:** `outputs/phase_3/reports/encoding_audit.json` | **Serialized Artifact:** `data/processed/preprocessing_pipelines.joblib`

---

## 1. Categorical Feature Inventory & Encoding Strategy

All categorical encoders are wrapped inside Scikit-learn `ColumnTransformer` pipelines and **fitted strictly on `X_train` (`2,600` rows)**. No label-encoding integer IDs were applied to nominal categories (avoiding artificial numerical ordering/distance between districts or states).

| Categorical Feature | Cardinality (Train) | Semantic Type | Selected Encoding Method | Output Columns | Rationale & Unseen-Category Policy |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`state`** | `10` | Nominal (Low Cardinality) | `OneHotEncoder(handle_unknown="ignore")` | `10` binary indicators | Nominal Indian states have no numerical order; `handle_unknown="ignore"` prevents inference crashes if a new state appears. |
| **`peak_tod_mode_30d`** | `4` (`Morning`, `Afternoon`, `Evening`, `Night`) | Nominal (Low Cardinality) | `OneHotEncoder(handle_unknown="ignore")` | `4` binary indicators | Cyclical diurnal mode without linear ordering; safe unseen handling. |
| **`dominant_bank_category_30d`** | `3` observed modes (`Public Sector`, `Private Sector`, `Payment Bank`) | Nominal (Low Cardinality) | `OneHotEncoder(handle_unknown="ignore")` | `3` binary indicators | Captures dominant institutional channel without artificial rank order. |
| **`dominant_channel_30d`** | `4` (`ATM`, `AePS/BC`, `Branch Counter`, `Mule Cash-Out`) | Nominal (Low Cardinality) | `OneHotEncoder(handle_unknown="ignore")` | `4` binary indicators | Captures dominant withdrawal modality per district-window. |
| **`district`** | `40` | Nominal (Higher Cardinality) | `TrainOnlyFrequencyEncoder` | `1` numeric column (`district_freq_enc`) | Encodes historical representation rate strictly from `X_train`; avoids 40-column sparse explosion while preventing false ordinality. Unseen districts map safely to `0.0`. |

*(Note: No strictly ordinal categorical columns required `OrdinalEncoder` because all ordered numeric quantities—such as `district_rank_in_state_30d`, calendar counts, and bracket shares—are already represented cleanly as numerical features.)*

---

## 2. Leakage-Free Train-Only Fitting & Unseen Category Verification

| Encoder Block | Fit Partition | Train Output Shape | Val Output Shape | Test Output Shape | Unseen Categories in Val | Unseen Categories in Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **One-Hot Encoder (`4` cols)** | `train` only (`2,600` rows) | `(2600, 21)` | `(680, 21)` | `(600, 21)` | `0` (`[]`) | `0` (`[]`) |
| **Train-Only Frequency Encoder (`district`)** | `train` only (`2,600` rows) | `(2600, 1)` | `(680, 1)` | `(600, 1)` | `0` (`[]`) | `0` (`[]`) |

**Key Audit Note on `district_freq_enc`:** Because the weekly panel contains a balanced grid of all `40` canonical districts per week (`1/40 = 0.025` each), `district_freq_enc` acts as a clean presence baseline while district-specific historical intensity is captured dynamically—and strictly without leakage—by `expanding_area_mean_7d`, `area_share_of_state_30d`, `district_centroid_lat`, and `district_centroid_lon`. In real-world imbalanced deployments where new districts enter the portal mid-year, `TrainOnlyFrequencyEncoder` automatically maps unseen districts to `0.0` without throwing exceptions.
