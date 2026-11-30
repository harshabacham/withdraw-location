# 12. Processed Dataset Description & Phase 4 Handoff Specification
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Important Disclosure:** All processed datasets below are derived from the documented **Synthetic Indian Prototype Dataset** (Phase 2). Original raw files in `data/raw/` remain untouched.

---

## 1. Final Processed & Interim File Catalog

| Artifact Path | Rows | Columns / Shape | Purpose & Target Isolation |
| :--- | :---: | :---: | :--- |
| `data/interim/cleaned_events_all.csv` | `44,868` | `24` | Full cleaned & deduplicated event log (withdrawal + non-withdrawal complaints + 7 audit flags). |
| `data/processed/processed_events_withdrawal.csv` | `35,900` | `24` | Cleaned, deduplicated withdrawal-related events only (`is_withdrawal_related == True`), sorted chronologically. |
| `data/processed/aggregated_district_weekly_panel.csv` | `3,880` | `66` | Master post-embargo district-week panel containing all candidate features, audit timestamps (`feature_cutoff_ts`, `target_window_start`, `target_window_end`), `split`, and both targets (for EDA & audit). |
| `data/processed/classification_train.csv` | `2,600` | `60` (`district`, `reference_date`, `58` features*, `high_activity`) | **Classification Training Split** (`2024-02-04` to `2025-04-27`). No regression target column. |
| `data/processed/classification_val.csv` | `680` | `60` | **Classification Validation Split** (`2025-05-11` to `2025-08-31`). |
| `data/processed/classification_test.csv` | `600` | `60` | **Classification Locked Test Split** (`2025-09-14` to `2025-12-21`). Do NOT tune on this file! |
| `data/processed/regression_train.csv` | `2,600` | `60` (`district`, `reference_date`, `58` features*, `future_7d_withdrawal_count`) | **Regression Training Split** (`2024-02-04` to `2025-04-27`). No classification target column. |
| `data/processed/regression_val.csv` | `680` | `60` | **Regression Validation Split** (`2025-05-11` to `2025-08-31`). |
| `data/processed/regression_test.csv` | `600` | `60` | **Regression Locked Test Split** (`2025-09-14` to `2025-12-21`). Do NOT tune on this file! |
| `data/processed/feature_metadata.json` | — | JSON | Authoritative feature registry: `53` full-tree numeric, `49` compact-linear numeric, `4` OHE categorical, `1` frequency-encoded categorical (`district`), and train-only median fill statistics. |
| `data/processed/target_metadata.json` | — | JSON | Authoritative target definitions, frozen `τ_train = 13`, embargo dates (`2025-05-04`, `2025-09-07`), and split-level distributions. |
| `data/processed/preprocessing_pipelines.joblib` | — | 3 `ColumnTransformer` objects | Train-fitted `linear_standard`, `linear_minmax`, and `tree_unscaled` pipelines mapping `(N, 58) → (N, 75)` with `0` NaNs. |

*(\*`district` serves both as spatial identifier key and frequency-encoded categorical input, so `2 keys + 58 features + 1 target` deduplicates to `60` columns total.)*

---

## 2. How Phase 4 Scripts Should Load Processed Data

```python
import json, joblib, pandas as pd

feat_meta = json.loads(open("Cybercrime_Cash_Withdrawal_Forecasting/data/processed/feature_metadata.json").read())
cls_cols = feat_meta["classification_features"]["all_features"]

train_cls = pd.read_csv("Cybercrime_Cash_Withdrawal_Forecasting/data/processed/classification_train.csv")
val_cls   = pd.read_csv("Cybercrime_Cash_Withdrawal_Forecasting/data/processed/classification_val.csv")
pipes     = joblib.load("Cybercrime_Cash_Withdrawal_Forecasting/data/processed/preprocessing_pipelines.joblib")

X_train_scaled = pipes["linear_standard"].transform(train_cls[cls_cols])
y_train_cls    = train_cls["high_activity"].to_numpy()
```

**Phase 4 Cross-Validation Reminder:** When performing expanding-window time-series CV inside `train_cls` / `train_reg`, always call `build_preprocessing_pipelines(...)` from `src/preprocessing/scale_features.py` inside each fold so transformers are refitted strictly on each inner training fold.
