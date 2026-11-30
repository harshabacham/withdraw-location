# Classification Model Documentation — SIH26184

**Selected Final Model:** `logistic_regression_tuned` (`LogisticRegression` inside `linear_standard` pipeline)  
**Target Variable:** `high_activity` (`1` if `future_7d_withdrawal_count >= 13`, else `0`; `tau = 13` fit strictly on `train` 80th percentile)  
**Frozen Decision Threshold:** `0.42` (optimized on Validation only; never tuned on Locked Test)

---

## 1. Candidate Comparison (Validation Split, n = 680)

| Model | Type | Train PR-AUC | 5-Fold CV PR-AUC | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC | Val Brier | Val Prec@10 | Opt Th | F1 @ Opt Th |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`logistic_regression_tuned`** | **Phase 5 Tuned** | **0.6466** | **0.6748 ± 0.0737** | **0.8588** | **0.6104** | **0.4159** | **0.4947** | **0.8470** | **0.5526** | **0.1073** | **0.4235** | **0.42** | **0.5374** |
| `logistic_regression` | Phase 4 | 0.6668 | 0.6484 ± 0.0759 | 0.6735 | 0.3259 | 0.9027 | 0.4789 | 0.8539 | 0.5622 | 0.2151 | 0.4353 | 0.79 | 0.5280 |
| `xgboost_classifier_tuned` | Phase 5 Tuned | 0.6698 | 0.6689 ± 0.0806 | 0.8456 | 0.5465 | 0.4159 | 0.4724 | 0.8431 | 0.5443 | 0.1084 | 0.4118 | 0.35 | 0.5217 |
| `random_forest_classifier_tuned` | Phase 5 Tuned | 0.7571 | 0.6732 ± 0.0684 | 0.8515 | 0.5750 | 0.4071 | 0.4767 | 0.8433 | 0.5424 | 0.1081 | 0.4235 | 0.26 | 0.5000 |
| `xgboost_classifier` | Phase 4 | 0.9101 | 0.6241 ± 0.0861 | 0.7441 | 0.3632 | 0.7168 | 0.4821 | 0.8378 | 0.5491 | 0.1544 | 0.4118 | 0.68 | 0.5259 |
| `random_forest_classifier` | Phase 4 | 0.8484 | 0.6498 ± 0.0669 | 0.7721 | 0.3895 | 0.6549 | 0.4884 | 0.8338 | 0.5254 | 0.1439 | 0.4059 | 0.56 | 0.5200 |
| `decision_tree_classifier_tuned` | Phase 5 Tuned | 0.6402 | 0.5830 ± 0.0861 | 0.8397 | 0.5213 | 0.4336 | 0.4734 | 0.8462 | 0.4773 | 0.1131 | 0.4353 | 0.17 | 0.5345 |
| `baseline_ma4w_ranker` | Strongest Baseline | 0.5837 | — | 0.8250 | 0.4706 | 0.4248 | 0.4465 | 0.8176 | 0.4645 | 0.1258 | 0.3941 | — | — |
| `baseline_prev_7d_threshold` | Baseline | 0.5554 | — | 0.8132 | 0.4386 | 0.4425 | 0.4405 | 0.7727 | 0.4192 | 0.1373 | 0.3529 | — | — |
| `baseline_majority_dummy` | Baseline | 0.2150 | — | 0.8338 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1662 | 0.1409 | 0.1412 | — | — |

## 2. Selection Rationale

`logistic_regression_tuned` was selected because it achieved:
- Highest 5-fold temporal CV PR-AUC (`0.6748`), beating untuned Phase 4 tree models that overfit (`xgboost_classifier` Train PR-AUC `0.9101` vs CV `0.6241`).
- Best probability calibration (`Val Brier 0.1073`, `Test Brier 0.1275`, `Test 10-bin ECE 0.0478`), crucial for trustworthy operational alerts.
- Strong margin over the best non-ML baseline `baseline_ma4w_ranker` (`+0.0881` Val PR-AUC, `+0.0909` F1 at threshold `0.42`).
- Transparent linear SHAP attributions (`LinearExplainer`).

## 3. Locked Test Performance (n = 600, Threshold = 0.42)

- **Accuracy:** `0.8083` | **Precision:** `0.6286` | **Recall:** `0.5828` | **F1-Score:** `0.6048` | **Specificity:** `0.8842`
- **ROC-AUC:** `0.8578` | **PR-AUC:** `0.6785` | **Brier Score:** `0.1275` | **10-Bin ECE:** `0.0478`
- **Top-K Ranking:** `Precision@5 = 0.7067`, `Precision@10 = 0.6133`, `Recall@10 = 0.6308`
- **Confusion Matrix:** `TP = 88`, `TN = 397`, `FP = 52` (FPR `11.58%`), `FN = 63` (FNR `41.72%`), Alert Volume `23.33%` (`140/600` district-weeks).
- **Error Pattern Audit:** Top FP districts were Chennai (`6`), Pune (`6`), Gautam Buddha Nagar (`5`), Mumbai Suburban (`5`), and Hyderabad (`5`); top FN districts were Jamtara (`8`), West Delhi (`5`), Bharatpur (`4`), Lucknow (`4`), and Jaipur (`4`).

## 4. Top Global SHAP Drivers (`LinearExplainer`, n = 680 Val)

1. `expanding_area_mean_7d` (`mean |SHAP| = 0.5340`, positive)
2. `count_prev_7d` (`0.2526`, positive)
3. `non_withdrawal_complaint_count_30d` (`0.1324`, positive)
4. `log1p_total_amount_30d` (`0.1096`, positive)
5. `lag_3w_count` (`0.0877`, positive)
6. `district_rank_in_state_30d` (`0.0801`, negative — rank 1 increases probability)

## 5. Inference Contract & Operational Caveat

`src/models/predict_classification.py` validates model path confinement inside the trusted models directory, preserves exact feature names, and applies threshold `0.42` without modifying probabilities. A `predicted_class == 1` output indicates **elevated estimated reporting probability relative to training quantile `tau = 13`**, NEVER a confirmed future crime location or individual suspicion.
