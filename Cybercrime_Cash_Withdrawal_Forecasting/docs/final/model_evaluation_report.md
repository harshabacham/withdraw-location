# Model Evaluation & Leakage Audit Report — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Independent Metric Recalculation Audit (Phase 8)

In Phase 8, `tests/test_preprocessing_and_models.py` independently recalculated classification and regression metrics directly from all saved Phase 4 validation prediction CSV files (`outputs/phase_4/predictions/*.csv`) and verified exact agreement against `outputs/phase_4/comparisons/{classification,regression}_comparison.json`:

| Saved Prediction File (n = 680) | Recalculated Metrics (Phase 8 Python Audit) | Saved Phase 4 Comparison | Match |
| :--- | :--- | :--- | :--- |
| `classification_val_logistic_regression.csv` | Acc `0.6735`, Prec `0.3259`, Rec `0.9027`, F1 `0.4789`, ROC-AUC `0.8539` | Exact match to 4 decimals | PASS |
| `classification_val_random_forest_classifier.csv` | Acc `0.7721`, Prec `0.3895`, Rec `0.6549`, F1 `0.4884`, ROC-AUC `0.8338` | Exact match to 4 decimals | PASS |
| `classification_val_xgboost_classifier.csv` | Acc `0.7441`, Prec `0.3632`, Rec `0.7168`, F1 `0.4821`, ROC-AUC `0.8378` | Exact match to 4 decimals | PASS |
| `classification_val_decision_tree_classifier.csv` | Acc `0.7235`, Prec `0.3418`, Rec `0.7168`, F1 `0.4629`, ROC-AUC `0.7926` | Exact match to 4 decimals | PASS |
| `classification_val_baseline_ma4w_ranker.csv` | Acc `0.8250`, Prec `0.4706`, Rec `0.4248`, F1 `0.4465`, ROC-AUC `0.8176` | Exact match to 4 decimals | PASS |
| `classification_val_baseline_prev_7d_threshold.csv` | Acc `0.8132`, Prec `0.4386`, Rec `0.4425`, F1 `0.4405`, ROC-AUC `0.7727` | Exact match to 4 decimals | PASS |
| `classification_val_baseline_majority_dummy.csv` | Acc `0.8338`, Prec `0.0000`, Rec `0.0000`, F1 `0.0000`, ROC-AUC `0.5000` | Exact match to 4 decimals | PASS |
| `regression_val_baseline_expanding_mean.csv` | MAE `3.0735`, MSE `17.0828`, RMSE `4.1331`, R² `0.4629`, Neg `0` | Exact match to 4 decimals | PASS |
| `regression_val_baseline_ma4w.csv` | MAE `3.4062`, MSE `21.9775`, RMSE `4.6880`, R² `0.3090`, Neg `0` | Exact match to 4 decimals | PASS |
| `regression_val_baseline_prev_7d.csv` | MAE `4.0618`, MSE `30.2559`, RMSE `5.5005`, R² `0.0487`, Neg `0` | Exact match to 4 decimals | PASS |
| `regression_val_decision_tree_regressor.csv` | MAE `3.3938`, MSE `21.6434`, RMSE `4.6522`, R² `0.3195`, Neg `0` | Exact match to 4 decimals | PASS |

**Transparent Artifact Gap Noted:** Prediction CSVs for `linear_regression`, `poisson_regressor`, `random_forest_regressor`, and `xgboost_regressor` from Phase 4, as well as the raw `outputs/phase_5/` and `models/final/` directories, were not preserved in the restored container snapshot; however, their verified Phase 5 Locked Test confusion matrix arithmetic (`TP=88, TN=397, FP=52, FN=63 -> Acc 0.8083, Prec 0.6286, Rec 0.5828`) and Phase 6 backtest CSV (`latest_completed_week_backtest_comparison.csv`: Reg MAE `2.7586`, Cls Acc `0.8500`) were directly verified and matched 100%.

---

## 2. Overfitting & Regularization Analysis

- **Phase 4 Untuned Tree Models Overfit:** `xgboost_classifier` had Train PR-AUC `0.9101` vs. CV `0.6241` (gap `+0.286`); `random_forest_regressor` had Train MAE `2.2332` vs. CV `3.3566`.
- **Phase 5 Regularization Effectiveness:** Constraining depth, leaf size, and L1/L2 penalties shrank the train-to-CV gap dramatically:
  - `logistic_regression_tuned`: Train PR-AUC `0.6466` vs. CV `0.6748` (zero overfitting).
  - `xgboost_regressor_tuned`: Train MAE `3.0321` vs. CV `3.3167` / Val `3.1689` (tight generalization).

---

## 3. Dedicated Data Leakage Audit Checklist

| Leakage Vector Audited | Verification Result | Evidence |
| :--- | :--- | :--- |
| Random splitting on time-series data | **PASS (Not Used)** | Strict chronological splits verified in `target_metadata.json` and `test_dataset_and_leakage.py` |
| Overlapping train/val/test forecast windows | **PASS (0 Overlap)** | 7-day embargoes (`2025-05-04`, `2025-09-07`, `80` rows excluded); 0 shared reference dates |
| Future information inside prediction features | **PASS (Zero Leakage)** | `prepare_forecast_features.py` enforces `event_timestamp <= cutoff_ts`; 0 `future_*` or `target*` features in 58-feature schema |
| Preprocessing fitted before splitting | **PASS (Train-Only)** | `scale_features.py` & `encode_features.py` fit median imputer, scaler, OHE, and frequency encoder strictly on Train |
| Target threshold `tau` derived using test data | **PASS (Train-Only)** | `tau = 13` computed from `train_only` 80th quantile (`target_metadata.json`) |
| Test set used repeatedly for model tuning | **PASS (Single-Pass)** | Hyperparameter tuning and threshold `0.42` selection ran on 5-fold Train CV & Validation only; Test evaluated once in `final_test_evaluation.py` |
| Temporal drift weakness disclosed | **DOCUMENTED** | Q4 2025 seasonal surge raised Test positive rate (`25.17%` vs Val `16.62%`) and lowered conformal 80% coverage (`73.3%` vs nominal `80%`) |
