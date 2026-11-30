# 09. Feature Selection & Multicollinearity Analysis
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/select_features.py` | **Audit Artifact:** `outputs/phase_3/reports/feature_selection_report.json` | **Chart:** `outputs/phase_3/visualizations/12_feature_selection_mi_and_fscores_train.png`  
> **Strict Anti-Leakage Partition:** Computed **100% on `split == 'train'` (`2,600` rows)**. Validation (`680`) and Locked Test (`600`) were never read during feature selection.

---

## 1. Selection Criteria Applied (Train-Only)

All **`54`** candidate numerical features and **`5`** categorical features were evaluated using five complementary train-only diagnostics:
1. **VarianceThreshold (`threshold = 1e-4`):** Caught **`0`** constant or near-zero-variance features (`low_variance_dropped = []`).
2. **Exact Mathematical Redundancy Check:** Identified **`lag_1w_count`** as mathematically identical to **`count_prev_7d`** (`|r| = 1.0000`, identical variance `34.6236`). **`lag_1w_count` was pruned** (`54 → 53` numeric features).
3. **Pearson & Spearman Target Correlations:** Quantified linear and monotonic associations with `high_activity` and `future_7d_withdrawal_count`.
4. **Mutual Information (`mutual_info_classif` / `mutual_info_regression`, `random_state = 42`):** Captured non-linear spatial and multi-scale dependencies (notably `district_centroid_lat`/`lon`, which have low linear Pearson `r` but top Mutual Information because high-activity hubs sit at multiple non-linear latitude/longitude clusters!).
5. **SelectKBest ANOVA F-test (`f_classif` / `f_regression`, `k = 20`):** Ranked univariate linear discriminative power.

---

## 2. Top-15 Feature Rankings (Train-Only, Post-Redundancy Inspection)

### A. Classification Target (`high_activity`) — Top Features by Mutual Information & F-Score

| Rank (MI) | Feature | Train Variance | Pearson `r` (`high_activity`) | Mutual Info (nats) | ANOVA `F`-Score | In Top-20 `SelectKBest` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `district_centroid_lat` | `36.84` | `-0.0035` | **`0.1594`** | `0.03` | No (non-linear spatial) |
| 2 | `district_centroid_lon` | `19.87` | `-0.1403` | **`0.1583`** | `52.18` | No (non-linear spatial) |
| 3 | `count_prev_30d` | `410.61` | `+0.5105` | **`0.1395`** | `915.91` | **Yes** |
| 4 | `expanding_area_mean_7d` | `15.18` | `+0.5259` | **`0.1376`** | **`993.41`** | **Yes** |
| 5 | `rolling_mean_7d_4w` | `22.56` | `+0.5096` | **`0.1340`** | `911.34` | **Yes** |
| 6 | `count_prev_14d` | `110.18` | `+0.4863` | **`0.1240`** | `804.73` | **Yes** |
| 7 | `log1p_max_amount_30d` | `0.35` | `+0.1874` | **`0.1221`** | `94.61` | **Yes** |
| 8 | `area_share_of_state_30d` | `0.015` | `+0.4564` | **`0.1103`** | `683.55` | **Yes** |
| 9 | `log1p_total_amount_30d` | `0.41` | `+0.4220` | **`0.1083`** | `562.97` | **Yes** |
| 10 | `count_prev_7d` | `34.62` | `+0.4819` | **`0.1030`** | `785.87` | **Yes** |
| 11 | `non_withdrawal_complaint_count_30d` | `34.47` | `+0.4672` | **`0.1017`** | `725.46` | **Yes** |
| 12 | `top_bank_count_30d` | `28.31` | `+0.4815` | **`0.0987`** | `784.14` | **Yes** |
| 13 | `lag_3w_count` | `34.98` | `+0.4087` | **`0.0892`** | `521.03` | **Yes** |
| 14 | `district_rank_in_state_30d` | `1.21` | `-0.3859` | **`0.0781`** | `454.57` | **Yes** |

### B. Regression Target (`future_7d_withdrawal_count`) — Top Features by Mutual Information & F-Score

| Rank (MI) | Feature | Pearson `r` (Count) | Spearman `ρ` (Count) | Mutual Info (nats) | `F`-Regression | In Top-20 `SelectKBest` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `district_centroid_lat` | `+0.0610` | `+0.1289` | **`0.3012`** | `9.70` | No (non-linear spatial) |
| 2 | `expanding_area_mean_7d` | **`+0.6529`** | **`+0.6618`** | **`0.2943`** | **`1930.57`** | **Yes** |
| 3 | `district_centroid_lon` | `-0.1477` | `-0.0881` | **`0.2905`** | `57.95` | No (non-linear spatial) |
| 4 | `count_prev_7d` | `+0.5858` | `+0.5658` | **`0.2361`** | `1357.52` | **Yes** |
| 5 | `rolling_mean_7d_4w` | `+0.6197` | `+0.6136` | **`0.2343`** | `1619.62` | **Yes** |
| 6 | `area_share_of_state_30d` | `+0.5673` | `+0.5670` | **`0.2186`** | `1232.95` | **Yes** |
| 7 | `count_prev_30d` | `+0.6210` | `+0.6163` | **`0.2182`** | `1630.57` | **Yes** |
| 8 | `log1p_total_amount_30d` | `+0.5290` | `+0.5475` | **`0.2070`** | `1009.49` | **Yes** |
| 9 | `count_prev_14d` | `+0.5999` | `+0.5923` | **`0.2063`** | `1460.26` | **Yes** |
| 10 | `top_bank_count_30d` | `+0.5730` | `+0.5571` | **`0.1905`** | `1269.67` | **Yes** |
| 11 | `non_withdrawal_complaint_count_30d` | `+0.5659` | `+0.5485` | **`0.1741`** | `1224.09` | **Yes** |
| 12 | `district_rank_in_state_30d` | `-0.4718` | `-0.4788` | **`0.1351`** | `743.74` | **Yes** |
| 13 | `lag_2w_count` | `+0.4822` | `+0.4799` | **`0.1295`** | `787.16` | **Yes** |
| 14 | `unique_banks_30d` | `+0.4322` | `+0.4793` | **`0.1293`** | `596.62` | **Yes** |

---

## 3. Multicollinearity Audit (`|Pearson r| >= 0.85` on Train) & Dual Feature-Set Design

Fourteen collinear pairs exceeded `|r| = 0.85` on the training split (excluding the pruned `lag_1w_count` exact duplicate):
- `ref_month` ↔ `ref_week_of_year` (`0.9965`)
- `count_prev_30d` ↔ `rolling_mean_7d_4w` (`0.9949`)
- `count_prev_30d` ↔ `top_bank_count_30d` (`0.9067`)
- `count_prev_14d` ↔ `rolling_mean_7d_4w` (`0.9058`)
- `rolling_mean_7d_4w` ↔ `top_bank_count_30d` (`0.9023`)
- `count_prev_14d` ↔ `count_prev_30d` (`0.8947`), `lag_2w_count` (`0.8906`), `count_prev_7d` (`0.8896`)
- `count_prev_30d` ↔ `area_share_of_state_30d` (`0.8824`), `expanding_area_mean_7d` (`0.8777`)
- `trend_ratio_7d_vs_30d` ↔ `area_ratio_vs_expanding_mean` (`0.8764`)

### Resulting Recommended Feature Sets Saved in `data/processed/feature_metadata.json`

| Model Family | Numeric Features | Categorical Features | Total Input Features | Rationale |
| :--- | :---: | :---: | :---: | :--- |
| **Tree / Ensemble Models (Full Set)** — RF, XGBoost, LightGBM, HistGBM | **`53`** (pruned exact duplicate `lag_1w_count`) | **`5`** (`state`, `peak_tod_mode_30d`, `dominant_bank_category_30d`, `dominant_channel_30d`, `district`) | **`58`** (`75` after OHE/Freq) | Tree splits handle collinearity gracefully and exploit subtle multi-horizon differences (`14d` vs `30d` vs `4w`). |
| **Linear / Logistic / Poisson GLMs (Compact Set)** | **`49`** (additionally drops `count_prev_14d`, `count_prev_30d`, `log1p_mean_amount_30d`, `state_total_prev_30d`) | **`5`** | **`54`** | Reduces variance inflation (VIF) and stabilizes linear coefficients alongside L2 regularization. |
