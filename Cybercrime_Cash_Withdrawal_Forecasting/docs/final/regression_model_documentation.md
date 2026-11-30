# Regression Model Documentation — SIH26184

**Selected Final Supervised ML Model:** `xgboost_regressor_tuned` (`XGBRegressor` inside `tree_unscaled` pipeline)  
**Target Variable:** `future_7d_withdrawal_count` (exact non-negative count of reported withdrawal events in `(cutoff, cutoff + 7d]`)  
**Non-Negative Handling:** Raw model outputs are inspected transparently without silent clipping (`src/models/predict_regression.py`); `xgboost_regressor_tuned` natively produced **0 negative predictions** across Validation (`n=680`), Locked Test (`n=600`, `min=3.6361`), and Prospective Forecasts (`n=40`, `min=3.8428`).

---

## 1. Candidate Comparison (Validation Split, n = 680)

| Model | Type | Train MAE | 5-Fold CV MAE | Val MAE | Val MSE | Val RMSE | Val R² | Val Poisson Dev | Top-10 Capture | Neg Preds |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_expanding_mean` | Strongest Baseline | 3.3134 | 3.3620 ± 0.2207 | **3.0735** | **17.0828** | **4.1331** | **0.4629** | **1.8219** | **0.4117** | 0 |
| **`xgboost_regressor_tuned`** | **Phase 5 Tuned (Selected ML)** | **3.0321** | **3.3167 ± 0.1481** | **3.1689** | **17.8071** | **4.2198** | **0.4401** | **1.8933** | **0.3944** | **0** |
| `random_forest_regressor_tuned` | Phase 5 Tuned | 2.8898 | 3.3296 ± 0.1433 | 3.1840 | 17.8009 | 4.2191 | 0.4403 | 1.8896 | 0.3993 | 0 |
| `xgboost_regressor` | Phase 4 | 2.6655 | 3.3320 ± 0.1850 | 3.2304 | 18.1672 | 4.2623 | 0.4288 | 1.9263 | 0.4023 | 0 |
| `decision_tree_regressor_tuned` | Phase 5 Tuned | 3.2589 | 3.4955 ± 0.1524 | 3.2340 | 18.8829 | 4.3454 | 0.4063 | 1.9780 | 0.3864 | 0 |
| `random_forest_regressor` | Phase 4 | 2.2332 | 3.3566 ± 0.1750 | 3.2375 | 18.1474 | 4.2600 | 0.4294 | 1.9280 | 0.3976 | 0 |
| `poisson_regressor_tuned` | Phase 5 Tuned | 3.2900 | 3.3805 ± 0.2515 | 3.2579 | 18.2736 | 4.2748 | 0.4255 | 1.9524 | 0.3995 | 0 |
| `poisson_regressor` | Phase 4 | 3.2566 | 3.3983 ± 0.2558 | 3.2783 | 18.1386 | 4.2589 | 0.4297 | 1.9328 | 0.4053 | 0 |
| `linear_regression` | Phase 4 | 3.2249 | — | 3.2831 | 18.0308 | 4.2463 | 0.4331 | 1.9337 | 0.4053 | 0 |
| `decision_tree_regressor` | Phase 4 | 3.0612 | 3.7381 ± 0.2012 | 3.3938 | 21.6434 | 4.6522 | 0.3195 | 2.1772 | 0.3854 | 0 |
| `baseline_ma4w` | Baseline | 3.5476 | — | 3.4062 | 21.9775 | 4.6880 | 0.3090 | 2.2875 | 0.3818 | 0 |
| `baseline_prev_7d` | Baseline | 3.9896 | — | 4.0618 | 30.2559 | 5.5005 | 0.0487 | null | 0.3647 | 0 |

## 2. Honest Baseline Verdict & Selection Rationale

- On the stationary summer 2025 Validation split, `baseline_expanding_mean` achieved slightly lower MAE (`3.0735`) than every supervised ML model, confirming that long-run district volume is the dominant structural signal in the synthetic dataset.
- On 5-fold expanding-window temporal CV, `xgboost_regressor_tuned` achieved the **lowest overall CV MAE (`3.3167 ± 0.1481`)**, outperforming `baseline_expanding_mean` (`3.3620 ± 0.2207`) with lower fold-to-fold variance, and decisively outperformed short-term baselines (`baseline_ma4w` and `baseline_prev_7d`).
- `xgboost_regressor_tuned` is therefore selected as the final supervised ML count regressor while retaining `baseline_expanding_mean` as a permanent transparency benchmark in the dashboard and reports.

## 3. Locked Test & Uncertainty Calibration Results

- **Locked Test (`n = 600`, `2025-09-14` to `2025-12-21`):**
  - `MAE = 3.5417`, `RMSE = 4.9534`, `R² = 0.4630`, `Mean Poisson Deviance = 2.2388`, `Top-10 Activity Capture = 41.27%`.
  - Count diagnostics: `0` negative predictions, `min = 3.6361`, `max = 20.2038`, `mean bias (pred - actual) = -0.3823` (slight conservative under-prediction during Q4 seasonal surge).
- **Latest Completed Week Backtest (`2025-12-22` to `2025-12-28`, `n = 40`):**
  - `MAE = 2.7586`, `MSE = 11.5580`, `RMSE = 3.3997`, `R² = 0.4828`, `0` negative predictions, `6/10` Top-10 district overlap.
- **Split-Conformal Prediction Intervals (Calibrated on Validation Only):**
  - `80%` half-width `q = ±4.6246` events/7d -> Validation empirical coverage `80.29%`, Locked Test coverage `73.33%` (stratified tertile 80% coverage `75.67%`).
  - `90%` half-width `q = ±6.6210` events/7d -> Validation empirical coverage `90.29%`, Locked Test coverage `87.00%`.

## 4. Top Global SHAP Drivers (`TreeExplainer`, n = 680 Val)

1. `expanding_area_mean_7d` (`mean |SHAP| = 2.9412`, positive)
2. `rolling_mean_7d_4w` (`0.3125`, positive)
3. `count_prev_30d` (`0.2841`, positive)
4. `district_centroid_lat` (`0.1684`)
5. `count_prev_7d` (`0.1452`, positive)
6. `non_withdrawal_complaint_count_30d` (`0.1183`, positive)
