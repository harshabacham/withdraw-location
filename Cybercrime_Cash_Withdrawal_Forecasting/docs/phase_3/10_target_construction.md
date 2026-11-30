# 10. Supervised Target Construction & Chronological Split Report
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/build_targets.py` | **Metadata Artifact:** `data/processed/target_metadata.json` | **Visuals:** `07_temporal_weekly_trend_with_splits.png`, `13_target_distributions_across_splits.png`

---

## 1. Feasibility & Domain Semantics

Both primary supervised targets proposed in Phase 1 and validated in Phase 2 are **fully valid and deterministically constructible** at the **district × 7-day forecast horizon** level using deduplicated events with `is_withdrawal_related == True` (`35,900` events across `40` canonical districts over `2024-01-01` to `2025-12-31`):

1. **Regression Target (`future_7d_withdrawal_count`):**
   - **Definition:** Exact non-negative integer count of withdrawal-related reported events occurring in `district` strictly inside the future 7-day window `(reference_date 23:59:59, reference_date + 7d 23:59:59]`.
   - **Valid Zeros Retained:** District-weeks with `0` future withdrawal events (`53` rows / `1.37%` overall) are explicitly preserved as `0`, preventing survivorship bias.
   - **Range Observed:** `[0, 47]`.
2. **Classification Target (`high_activity`):**
   - **Definition:** Binary indicator `1 if future_7d_withdrawal_count >= τ_train else 0`.
   - **Leakage-Free Threshold Calculation:** `τ_train` was computed **exclusively on the Training split (`2,600` rows)** as the **80th percentile** (`Q80`) with a domain floor of `≥ 3`, yielding **`τ_train = 13`** (`future_7d_withdrawal_count >= 13` withdrawals per district per week).
   - **Frozen Propagation:** The exact integer threshold `τ_train = 13` was then applied deterministically to Validation and Locked Test splits without inspecting their distributions. *(For sensitivity reference in Phase 4, the train-only Q85 threshold is `15`.)*
3. **Target Independence & Cross-Target Isolation:**
   - `classification_{train,val,test}.csv` **contain ONLY `high_activity`** (zero `future_7d_withdrawal_count` column).
   - `regression_{train,val,test}.csv` **contain ONLY `future_7d_withdrawal_count`** (zero `high_activity` column).
   - Neither target ever appears as an input feature in either dataset.

---

## 2. Strict Chronological Splits & Mandatory 7-Day Embargo Gaps

No random train/test shuffling was used. Weekly Sunday reference dates (`99` total snapshots after 30-day warm-up, stopping 7 days before `2025-12-31`) were partitioned chronologically with **two mandatory 7-day embargo weeks dropped (`80` rows excluded)** so no Training target window overlaps a Validation feature window and no Validation target window overlaps a Locked Test feature window:

| Partition | Reference Date Range (`t`) | Max Target Window End (`t + 7d`) | Unique Weeks | Rows (`40` dist/wk) | Embargo Gap to Next Split |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `2024-02-04` to `2025-04-27` | `2025-05-04` | `65` | **`2,600`** (`67.0%`) | `7` days (`2025-05-04` snapshot dropped, `40` rows) |
| **Validation** | `2025-05-11` to `2025-08-31` | `2025-09-07` | `17` | **`680`** (`17.5%`) | `7` days (`2025-09-07` snapshot dropped, `40` rows) |
| **Locked Test** | `2025-09-14` to `2025-12-21` | `2025-12-28` | `15` | **`600`** (`15.5%`) | *(End of dataset)* |
| **Total Modeling Panel** | `2024-02-04` to `2025-12-21` | `2025-12-28` | **`97`** | **`3,880`** | **`80` embargo rows excluded** |

---

## 3. Target Distributions Across Splits (Verified)

| Split | `high_activity = 0` | `high_activity = 1` | Positive Class Rate (%) | Count Min | Count Median | Count Mean | Count Variance | Overdispersion (`Var/Mean`) | Count Max | Zero-Count Rows (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (`2,600`)** | `2,041` | `559` | **`21.50%`** | `0` | `7.0` | `8.5423` | `35.2279` | `4.1239` | `47` | `36` (`1.385%`) |
| **Validation (`680`)** | `567` | `113` | **`16.62%`** | `0` | `7.0` | `8.2750` | `31.8521` | `3.8492` | `42` | `11` (`1.618%`) |
| **Locked Test (`600`)** | `449` | `151` | **`25.17%`** | `0` | `8.0` | `9.4900` | `45.7695` | `4.8229` | `45` | `6` (`1.000%`) |
| **Overall (`3,880`)** | `3,057` | `823` | **`21.21%`** | `0` | `7.0` | `8.6420` | `36.3882` | `4.2106` | `47` | `53` (`1.366%`) |

**Phase 4 Modeling Implications:**
- **Classification:** Moderate class imbalance (`~21.5%` positive in Train, shifting naturally between `16.6%` in summer Val and `25.2%` in Q4 festive Test). Phase 4 models should use probability calibration, `class_weight="balanced"` comparisons, and evaluate primarily on **PR-AUC, F1, Precision/Recall@Top-K, and Brier Score**.
- **Regression:** Strong overdispersion (`Var/Mean = 4.12–4.82`) confirms the counts violate equi-dispersed Poisson assumptions; Phase 4 should benchmark Poisson/Tweedie/Negative-Binomial-oriented loss and tree ensembles using **MAE, RMSE, Poisson Deviance, and Top-K District Capture Rate**.
