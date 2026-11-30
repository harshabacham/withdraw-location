# Supervised Machine Learning Methodology — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Why Supervised Learning (and Not Unsupervised Clustering)

Estimating likely future geographic withdrawal clusters from historical complaint metadata is inherently a **temporal forecasting problem with observable historical ground truth**. Unsupervised clustering (e.g., K-Means or DBSCAN on static coordinates) groups past points without predicting future volume or providing calibrated probabilities against future outcomes. Therefore, this system is built strictly on **dual supervised machine learning**:

1. **Supervised Binary Classification (`high_activity`):** Predicts `P(future_7d_withdrawal_count >= 13 | X_t)` for each administrative district `d` at cutoff `t`.
2. **Supervised Count Regression (`future_7d_withdrawal_count`):** Predicts expected non-negative reported withdrawal event count `E[Y_{d, t+1..t+7} | X_t]` paired with split-conformal prediction intervals.

Both models are trained, tuned, evaluated, ranked, and displayed **separately**. No arbitrary weighted "risk index" blends classification probabilities with regression counts.

---

## 2. Temporal Validation & Anti-Leakage Protocol

Random `train_test_split` or standard K-Fold CV would cause severe temporal look-ahead leakage because lag features (`count_prev_30d`, `rolling_mean_7d_4w`, `expanding_area_mean_7d`) span adjacent weeks. Instead, the project enforces:

- **Strict Chronological Outer Splits (with 7-Day Embargoes):**
  - `Train`: `2024-02-04` to `2025-04-27` (`2,600` rows, `65` weeks)
  - `Embargo 1`: `2025-05-04` (`40` rows dropped)
  - `Validation`: `2025-05-11` to `2025-08-31` (`680` rows, `17` weeks)
  - `Embargo 2`: `2025-09-07` (`40` rows dropped)
  - `Locked Test`: `2025-09-14` to `2025-12-21` (`600` rows, `15` weeks)
- **Inner Cross-Validation (`src/evaluation/cross_validation.py`):** 5-fold embargoed expanding-window temporal CV inside the training partition (`min_train_weeks=20`, `val_weeks=8`, `embargo_weeks=1`).
- **Validation-Only Selection & Calibration:** Hyperparameter tuning, classification threshold selection (`0.42`), conformal residual quantiles (`80%` and `90%`), and final model selection used **only Train and Validation**.
- **Single-Pass Locked Test:** The Locked Test set was evaluated once after freezing final models (`src/evaluation/final_test_evaluation.py`).

---

## 3. Baseline Benchmarking Policy

Every supervised ML algorithm must be judged against realistic, domain-relevant non-ML baselines:
- **Classification Baselines:** `baseline_majority_dummy`, `baseline_prev_7d_threshold`, and `baseline_ma4w_ranker`.
- **Regression Baselines:** `baseline_prev_7d` (persistence), `baseline_ma4w` (4-week moving average), and `baseline_expanding_mean` (strictly past district expanding mean).

When a baseline matches or beats ML on a given split (as `baseline_expanding_mean` did on summer 2025 Validation MAE: `3.0735` vs `3.1689`), the finding is reported honestly rather than obscured.
