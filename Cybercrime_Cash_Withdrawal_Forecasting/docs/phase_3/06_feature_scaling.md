# 06. Feature Scaling & Reusable Pipeline Preparation
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/scale_features.py` | **Audit Artifact:** `outputs/phase_3/reports/scaling_audit.json` | **Serialized Pipelines:** `data/processed/preprocessing_pipelines.joblib`

---

## 1. Model-Family Scaling Matrix

Different Phase 4 supervised model families respond differently to feature magnitude differences (for example, `ref_year` ranges `2024–2025` and `state_total_prev_30d` spans `~100–350`, whereas `bank_concentration_hhi_30d` spans `0.08–0.35`):

| Pipeline Key in `preprocessing_pipelines.joblib` | Numerical Transformation | Categorical Transformation | Target Model Families in Phase 4 | Scaling Required? |
| :--- | :--- | :--- | :--- | :---: |
| **`linear_standard`** | `SimpleImputer(median)` → `StandardScaler` (`μ=0, σ=1` on Train) | `SimpleImputer("Unknown")` + `OneHotEncoder` + `TrainOnlyFrequencyEncoder` | Logistic Regression (L2/L1), Ridge/Linear Regression, Poisson / Negative Binomial GLM, MLP / Distance-sensitive models | **Yes (Recommended)** |
| **`linear_minmax`** | `SimpleImputer(median)` → `MinMaxScaler([0, 1]` on Train) | Same as above | Alternative bounded scaling for regularized GLMs / sensitivity comparisons | **Optional** |
| **`tree_unscaled`** | `SimpleImputer(median)` (raw interpretable units preserved) | Same as above | Decision Tree, Random Forest, HistGradientBoosting, XGBoost, LightGBM | **No (Scale-invariant)** |

---

## 2. Anti-Leakage Verification & Transformed Output Audit

All three `ColumnTransformer` pipelines were fitted **exclusively on `X_train` (`2,600` rows, `53` numeric + `5` categorical input features → `75` dense output features)** and then applied via `.transform()` only to `X_val` (`680` rows) and `X_test` (`600` rows):

| Pipeline Name | Output Dimensions (Train / Val / Test) | NaNs (Train / Val / Test) | Train Numeric Mean Range | Train Numeric Std Range | Val Numeric `[Min, Max]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`linear_standard`** | `(2600, 75)` / `(680, 75)` / `(600, 75)` | `0` / `0` / `0` | `[-0.0000, 0.0000]` | `[1.0000, 1.0000]` | `[-7.8205, 21.7087]` |
| **`linear_minmax`** | `(2600, 75)` / `(680, 75)` / `(600, 75)` | `0` / `0` / `0` | `[0.0434, 0.9724]` | `[0.0817, 0.4732]` | `[-0.3505, 1.9795]` |
| **`tree_unscaled`** | `(2600, 75)` / `(680, 75)` / `(600, 75)` | `0` / `0` / `0` | `[-0.3419, 2024.2615]` | `[0.0309, 34.7986]` | `[-27.0000, 2025.0000]` |

**Important Verification Signal:** Notice that in `linear_minmax`, the Validation numeric range is `[-0.3505, 1.9795]` (slightly outside `[0, 1]`), and in `linear_standard`, Validation reaches `21.71` SD on surge spikes—this mathematically proves that the scalers were **NOT leaked or refitted on Validation/Test data**! In Phase 4, any hyperparameter tuning with expanding-window time-series cross-validation will clone unfitted pipelines from `build_preprocessing_pipelines(...)` inside every CV fold.
