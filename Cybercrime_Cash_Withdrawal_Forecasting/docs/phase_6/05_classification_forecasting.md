# 05 — Classification Forecasting Results
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Frozen Model & Forecast Metadata

- **Forecast Run ID:** `FCST-SIH26184-20251231-20261129T065134Z`
- **Model Used:** `logistic_regression_tuned` (`LogisticRegression`, ElasticNet `saga`, `C=0.02`, `l1_ratio=0.5`, `class_weight=None`, embedded train-fitted `ColumnTransformer` pipeline)
- **Frozen Artifact Path:** `models/final/classification_model.joblib`
- **Verified SHA-256:** `11c68189141d0b870936483dfb1cd269d1d3b1b88d17e19c254350d8aa869eb2` (exact match with Phase 5 metadata; zero retraining)
- **Frozen Validation-Selected Decision Threshold:** **`0.42`** (from `models/final/classification_threshold.json`)
- **High-Activity Target Definition:** `future_7d_withdrawal_count >= 13` (`tau = 13` frozen on Phase 3 Train split)
- **Forecast Window:** **`2026-01-01` to `2026-01-07`** (cutoff `2025-12-31`)
- **Outputs:**
  - `outputs/phase_6/classification_forecasts/classification_forecasts.csv`
  - `outputs/phase_6/classification_forecasts/classification_forecasts.json`

---

## 2. Prospective Forecast Distribution (`n = 40` Districts)

- **Predicted High Activity (`predicted_class = 1`, `P >= 0.42`):** **7 districts (17.50%)**
- **Predicted Low/Normal Activity (`predicted_class = 0`, `P < 0.42`):** **33 districts (82.50%)**
- **Probability Distribution:** Min `0.0144` | P25 `0.0633` | Median `0.1354` | Mean `0.2248` | P75 `0.3387` | Max `0.7781`
- **Borderline Watch Zone (`0.32 <= P <= 0.52`, within `±0.10` of `0.42`):** **6 districts** (`Chennai`, `Jaipur`, `South Delhi`, `Pune`, `Rangareddy`, `West Delhi`).

---

## 3. Top 12 Districts by Predicted High-Activity Probability

| Cls Rank | Geographic ID | District | State | Predicted Probability | Predicted Class (`th=0.42`) | Validation Band Empirical Rate (95% Wilson CI) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `IND_DIST_013` | Bengaluru Urban | Karnataka | **0.7781** | **1 (High)** | 71.4% (57.6%–82.2%) |
| 2 | `IND_DIST_029` | Hyderabad | Telangana | **0.7580** | **1 (High)** | 71.4% (57.6%–82.2%) |
| 3 | `IND_DIST_006` | Gurugram | Haryana | **0.6817** | **1 (High)** | 71.4% (57.6%–82.2%) |
| 4 | `IND_DIST_033` | Gautam Buddha Nagar | Uttar Pradesh | **0.5617** | **1 (High)** | 37.3% (25.3%–51.0%) |
| 5 | `IND_DIST_017` | Mumbai Suburban | Maharashtra | **0.5534** | **1 (High)** | 37.3% (25.3%–51.0%) |
| 6 | `IND_DIST_025` | Chennai | Tamil Nadu | **0.4731** | **1 (High)** | 37.3% (25.3%–51.0%) |
| 7 | `IND_DIST_023` | Jaipur | Rajasthan | **0.4398** | **1 (High)** | 23.0% (15.4%–32.9%) |
| 8 | `IND_DIST_003` | South Delhi | Delhi | 0.4144 | 0 (Low/Normal) | 23.0% (15.4%–32.9%) |
| 9 | `IND_DIST_019` | Pune | Maharashtra | 0.4081 | 0 (Low/Normal) | 23.0% (15.4%–32.9%) |
| 10 | `IND_DIST_031` | Rangareddy | Telangana | 0.3513 | 0 (Low/Normal) | 23.0% (15.4%–32.9%) |
| 11 | `IND_DIST_004` | West Delhi | Delhi | 0.3344 | 0 (Low/Normal) | 23.0% (15.4%–32.9%) |
| 12 | `IND_DIST_038` | Kolkata | West Bengal | 0.3043 | 0 (Low/Normal) | 23.0% (15.4%–32.9%) |

---

## 4. Analytical Interpretation & Caveats

1. **Threshold Sensitivity:** South Delhi (`0.4144`) and Pune (`0.4081`) sit within `0.012` of the frozen `0.42` threshold and should be monitored alongside the 7 flagged districts as borderline priority leads rather than dismissed as "zero risk."
2. **Historical Generalization Benchmark (Phase 5 Locked Test):** At `th = 0.42`, this frozen classifier achieved `PR-AUC = 0.6785`, `ROC-AUC = 0.8578`, `F1 = 0.6048`, `Precision = 0.6286`, `Recall = 0.5828`, `Precision@10 = 0.6133`, `Recall@10 = 0.6308`, and `Brier = 0.1275`.
3. **Non-Accusatory Meaning:** `predicted_probability` reflects model-estimated likelihood of `>= 13` reported withdrawal events in the district during `2026-01-01`..`2026-01-07`; it is **not** proof of criminal activity or guaranteed calibrated certainty.
4. **Visualization:** `outputs/phase_6/visualizations/07_classification_probability_by_area.png`.
