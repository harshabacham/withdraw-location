# 09. Model Evaluation Strategy — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Evaluation Philosophy

A forecasting model is operationally valuable **only if it outperforms simple, zero-complexity historical baselines on untouched future time periods** while maintaining interpretable, well-calibrated outputs.

**Zero Fabrication Rule:** No synthetic accuracy numbers, dummy ROC-AUC scores, or hypothetical MAE values are invented in Phase 1. Exact numerical benchmarks will be produced empirically in Phase 5 after real/prototype dataset validation and chronological training.

---

## 2. Classification Evaluation Plan (`high_activity` $\in \{0, 1\}$)

### 2.1 Why Accuracy Alone Is Misleading
Across dozens or hundreds of districts/cities in any given 7-day period, **high-activity events (`high_activity = 1`) are typically a minority class** (e.g., 10%–20% of area-weeks).
- Suppose 85% of district-weeks have `high_activity = 0`. A trivial dummy classifier that predicts `0` everywhere achieves **85% Accuracy** while having **0% Recall** and completely missing every single cash-withdrawal surge.
- Therefore, Accuracy is reported strictly for descriptive completeness and is **never** used as a model selection criterion.

### 2.2 Classification Metrics Suite

| Metric | Formula / Definition | Operational Meaning in SIH26184 | Priority Tier |
| :--- | :--- | :--- | :--- |
| **PR-AUC (Average Precision)** | Area under the Precision–Recall curve across all thresholds. | Most informative threshold-free metric under class imbalance (Davis & Goadrich, 2006); rewards models that concentrate true high-activity areas at the top of predicted probabilities. | **Primary** |
| **ROC-AUC** | Area under TPR vs. FPR curve. | Measures overall ranking discrimination between high- and low-activity area-weeks across thresholds. | **Primary** |
| **Precision** | $TP / (TP + FP)$ | Reliability of flagged elevated-activity alerts; controls investigator alert fatigue. | **Primary** |
| **Recall (Sensitivity)** | $TP / (TP + FN)$ | Proportion of actual elevated-activity areas captured; controls missed surges. | **Primary** |
| **F1-Score** | $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Balanced single-threshold measure combining alert quality and surge coverage. | **Primary** |
| **Precision@K** | Fraction of the top-$K$ highest-probability areas in a forecast week that truly experienced `high_activity = 1` (e.g., $K = 5, 10, 20$). | Directly matches real investigative workflow where analysts can only inspect the top-$K$ ranked districts each week. | **Primary (Operational)** |
| **Recall@K** | Fraction of all actual `high_activity = 1` areas in a week captured within the model's top-$K$ ranked areas. | Measures how much of the week's emerging risk is caught within fixed review capacity $K$. | **Primary (Operational)** |
| **Confusion Matrix** | $2 \times 2$ table of $TP, FP, TN, FN$. | Provides complete audit visibility into false leads vs. missed areas at the chosen operating threshold. | **Mandatory Diagnostic** |
| **Brier Score / Calibration Curve** | $\frac{1}{n}\sum (\hat{p}_i - y_i)^2$ | Verifies whether a predicted probability of `0.70` actually corresponds to ~70% empirical high-activity frequency. | **Diagnostic** |
| **Accuracy** | $(TP + TN) / N$ | Overall correctness rate; contextual reference only due to imbalance. | **Secondary** |

---

## 3. Regression Evaluation Plan (`future_7d_withdrawal_count` $\in \mathbb{Z}_{\ge 0}$)

### 3.1 Regression Metrics Suite

| Metric | Formula / Definition | Operational Meaning in SIH26184 | Priority Tier |
| :--- | :--- | :--- | :--- |
| **MAE (Mean Absolute Error)** | $\frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$ | Average absolute forecasting error in exact reported event counts per area-week. Directly intuitive for analysts and resistant to extreme single-week spikes. | **Primary** |
| **RMSE (Root Mean Squared Error)** | $\sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$ | Penalizes large forecast misses disproportionately; detects whether a model severely underestimates major surges. | **Primary** |
| **MSE (Mean Squared Error)** | $\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$ | Squared-error loss used in optimization and variance decomposition; reported alongside RMSE. | **Diagnostic** |
| **Mean Poisson Deviance** | $2 \cdot \frac{1}{n}\sum \left(y_i \log\frac{y_i}{\hat{y}_i} - (y_i - \hat{y}_i)\right)$ | Proper count-distribution error metric comparing Poisson GLM, Poisson RF, and Poisson XGBoost fairly on non-negative skewed counts. | **Co-Primary (Count Models)** |
| **$R^2$ (Coefficient of Determination)** | $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | Scale-free variance explained relative to constant mean. Interpreted cautiously on zero-inflated count series where MAE/RMSE remain decisive. | **Secondary (Where Meaningful)** |
| **Top-K Activity Capture Rate** | Share of total future weekly reported events occurring inside the top-$K$ areas ranked by $\hat{y}_{g,t}$ (analogous to Hit Rate / PAI in Chainey et al., 2008). | Measures practical spatial concentration utility of predicted count rankings. | **Primary (Operational)** |

---

## 4. Mandatory Simple Baselines for Comparison

Every supervised classification and regression model MUST be benchmarked on identical chronological validation and test splits against transparent, non-ML baselines:

### 4.1 Regression Baselines
1. **Historical Area Average Baseline (`Baseline-HistMean`):** Predicts area $g$'s expanding historical 7-day average computed strictly up to reference date $t$.
2. **Previous-Period Persistence Baseline (`Baseline-Prev7d`):** Naive persistence forecast: $\hat{y}_{g,t} = \text{count\_prev\_7d}_{g,t}$ ("next week equals last week").
3. **Rolling Moving Average Baseline (`Baseline-MA4W`):** Trailing 4-week moving average of 7-day counts for area $g$ up to date $t$: $\hat{y}_{g,t} = \frac{1}{4}\sum_{k=1}^{4} \text{count}_{g, t-7k}$.

### 4.2 Classification Baselines
1. **Majority-Class Dummy (`Baseline-Dummy`):** Always predicts `0` (provides reference accuracy floor and PR-AUC = class prevalence).
2. **Previous-Period Persistence Classifier (`Baseline-Prev7d-Threshold`):** Predicts `high_activity = 1` if `count_prev_7d >= τ_train` (and ranks areas by `count_prev_7d`).
3. **4-Week Moving Average Ranker (`Baseline-MA4W-Ranker`):** Ranks areas by their trailing 4-week average count to establish the PR-AUC and Precision@K bar that ML classifiers must beat.

---

## 5. Model Selection & Decision Protocol (Phase 5)

To decide objectively which classification model and which regression model advance to Phase 6 (Geographic Forecasting Engine), we apply a structured **Five-Step Selection Gate** evaluated on chronological Validation folds (before touching Test):

1. **Gate 1 — Must Beat Naive Baselines:** A candidate ML model is eligible for selection only if it achieves statistically meaningful improvement over the strongest naive baseline (`Prev7d`, `MA4W`, `HistMean`) on primary metrics (higher **PR-AUC** & **Precision@K** for classification; lower **MAE** & **RMSE** for regression). If no complex model beats a simpler baseline or linear/Poisson model, the simpler, more interpretable model wins.
2. **Gate 2 — Stability Across Rolling Chronological Folds:** Prefer models with lower variance across expanding-window CV folds over a model that spikes in one fold and degrades in others.
3. **Gate 3 — Overfitting Margin Check:** Inspect Train vs. Validation gap; reject heavily overfit models even if raw validation score is marginally higher by noise.
4. **Gate 4 — Interpretability & Calibration Tie-Breaker:** When two models perform within a negligible margin (e.g., $\le 1\%$ relative difference in PR-AUC or MAE), select the more interpretable, better-calibrated, and computationally lighter model (e.g., Logistic Regression / Poisson GLM / shallower Random Forest over a complex black-box configuration).
5. **Gate 5 — Final Locked Test Verification & Error Audit:** Evaluate the chosen classification model, chosen regression model, and top baselines **once** on the locked Test period. Perform sliced error analysis (high-volume vs. low-volume districts, urban vs. rural tiers, bank concentration regimes) and document all failure modes transparently in the intelligence report.
