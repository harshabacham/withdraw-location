# 06. Supervised Machine Learning Concepts Checklist — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Project Eight-Phase Roadmap Reference

To map every ML concept cleanly to implementation milestones, the SIH26184 engineering lifecycle is structured into eight sequential phases:

- **Phase 1:** Problem Understanding, Research & Architecture Design *(Current Phase)*
- **Phase 2:** Dataset Acquisition, Schema Validation & Exploratory Data Analysis (EDA)
- **Phase 3:** Data Preprocessing, Feature Engineering & Leakage-Free Target Construction
- **Phase 4:** Baseline & Supervised Model Training (Classification & Regression)
- **Phase 5:** Model Evaluation, Hyperparameter Tuning, Explainability & Selection
- **Phase 6:** Geographic Forecasting Engine & Inference Pipeline
- **Phase 7:** Interactive Dashboard, RBAC & Actionable-Intelligence Report Generator
- **Phase 8:** End-to-End Testing, Security/Ethical Audit & SIH Deployment Readiness

---

## 2. Comprehensive Checklist of 35 Supervised ML Concepts

### 1. Supervised Learning
- **Simple Definition:** Learning a mathematical mapping from labeled input examples ($X$) to known historical outputs ($Y$) in order to predict outputs on unseen future data.
- **Why It Matters:** Enables quantitative, testable forecasting of future events rather than descriptive pattern grouping alone.
- **Application in SIH26184:** Maps historical area-level complaint metadata up to date $t$ to future 7-day withdrawal activity (`high_activity` and `future_7d_withdrawal_count`).
- **Implementation Phase:** Phases 1, 3, 4.

### 2. Classification
- **Simple Definition:** Supervised prediction of a discrete categorical label (here, binary `0` or `1`) along with class probabilities.
- **Why It Matters:** Supports operational triage by flagging geographic units likely to exceed an elevated activity threshold.
- **Application in SIH26184:** Predicts `high_activity` (`1` = High reported activity, `0` = Low reported activity) per district/city over the next 7 days.
- **Implementation Phase:** Phases 4, 5, 6.

### 3. Regression
- **Simple Definition:** Supervised prediction of a continuous or count numerical quantity.
- **Why It Matters:** Estimates the *magnitude* of expected future workload, differentiating a minor increase from a severe surge.
- **Application in SIH26184:** Predicts `future_7d_withdrawal_count` (non-negative expected event count) per geographic area.
- **Implementation Phase:** Phases 4, 5, 6.

### 4. Labeled Datasets
- **Simple Definition:** Structured datasets where every historical observation row pairs input features with a verified ground-truth outcome label.
- **Why It Matters:** Supervised algorithms cannot learn or be evaluated objectively without historical input–output pairs.
- **Application in SIH26184:** Constructed in Phase 3 by pairing historical point-in-time snapshots `(geo_unit, t)` with observed future 7-day counts in `(t, t+7]`.
- **Implementation Phase:** Phases 2, 3.

### 5. Independent and Dependent Variables
- **Simple Definition:** Independent variables ($X$, features/predictors) are known inputs used for forecasting; dependent variables ($Y$, targets) are the future outcomes being predicted.
- **Why It Matters:** Mixing dependent outcomes or post-event columns into independent variables causes fatal target leakage.
- **Application in SIH26184:** $X$ = temporal lags, transaction stats, banking concentration, and past area history $\le t$; $Y$ = `high_activity` and `future_7d_withdrawal_count` in $(t, t+7]$.
- **Implementation Phase:** Phases 1, 3.

### 6. Feature Engineering
- **Simple Definition:** Transforming raw event logs into informative numerical and categorical predictors that reflect domain structure.
- **Why It Matters:** Raw timestamps and complaint rows carry limited signal until aggregated into rolling counts, momentum ratios, amount distributions, and bank concentrations.
- **Application in SIH26184:** Creates point-in-time rolling 7d/14d/30d counts, lags, trend ratios, amount quantiles, bank HHI concentration, and expanding geographic baselines.
- **Implementation Phase:** Phase 3.

### 7. Feature Selection
- **Simple Definition:** Retaining predictors that genuinely improve out-of-time validation performance while removing redundant, noisy, or collinear features.
- **Why It Matters:** Reduces overfitting, simplifies intelligence explanations, and improves model stability on limited datasets.
- **Application in SIH26184:** Uses correlation/collinearity screening, domain relevance audits, and chronological validation ablation/permutation importance to prune weak features.
- **Implementation Phase:** Phases 3, 5.

### 8. Missing Value Imputation
- **Simple Definition:** Principled handling of absent entries (e.g., median/zero imputation with explicit missingness indicator flags) without leaking test statistics.
- **Why It Matters:** Real complaint logs frequently lack bank names, hours, or amounts; naive row deletion discards valuable geographic coverage.
- **Application in SIH26184:** Fits imputers exclusively on training data (`SimpleImputer` inside Scikit-learn `Pipeline`), distinguishes true zero counts from missing metadata, and preserves `*_is_missing` flags where informative.
- **Implementation Phase:** Phase 3.

### 9. Categorical Encoding
- **Simple Definition:** Converting text/categorical variables (e.g., state, district, bank category) into numerical representations usable by ML algorithms.
- **Why It Matters:** Linear, Poisson, and many tree models require numerical arrays; improper encoding can leak target values or explode dimensionality.
- **Application in SIH26184:** Applies One-Hot Encoding (with `handle_unknown='ignore'`) for low-cardinality categories and leakage-free expanding historical area statistics for high-cardinality districts/cities, fit strictly on training data.
- **Implementation Phase:** Phase 3.

### 10. Feature Scaling
- **Simple Definition:** Standardizing or normalizing numerical feature magnitudes (e.g., `StandardScaler`, `RobustScaler`, `log1p`).
- **Why It Matters:** Essential for regularized Logistic Regression, Linear/Ridge Regression, and Poisson GLM so large currency amounts (₹100,000+) do not dominate small ratio features.
- **Application in SIH26184:** Applies `log1p` to right-skewed counts/amounts and fits `RobustScaler`/`StandardScaler` on training folds only inside linear/GLM pipelines.
- **Implementation Phase:** Phases 3, 4.

### 11. Outlier Analysis
- **Simple Definition:** Detecting and assessing extreme numerical values (e.g., ₹50 crore corporate fraud entry or corrupted timestamp/amount typos) before training.
- **Why It Matters:** A single data-entry error in transaction amount or duplicate batch upload can severely skew averages, linear coefficients, and MSE.
- **Application in SIH26184:** Performs IQR/quantile inspection in Phase 2 and applies train-only winsorization/clipping and median-based features in Phase 3.
- **Implementation Phase:** Phases 2, 3.

### 12. Train-Test Splitting
- **Simple Definition:** Dividing historical data into separate partitions used for fitting models versus estimating generalization performance on unseen data.
- **Why It Matters:** Evaluating a model on the same data it trained on hides memorization and produces wildly optimistic metrics.
- **Application in SIH26184:** Strictly forbids random row splitting; uses chronological train / validation / test partitions with an embargo gap.
- **Implementation Phase:** Phases 3, 4.

### 13. Chronological Data Splitting
- **Simple Definition:** Partitioning time-indexed data strictly by calendar order so training precedes validation, which precedes testing ($T_{\text{train}} < T_{\text{val}} < T_{\text{test}}$).
- **Why It Matters:** Simulates real-world deployment where models must predict the unknown future strictly from past records (Roberts et al., 2017).
- **Application in SIH26184:** Splits all `(geo_unit, reference_date)` samples strictly by `reference_date` with a 7-day embargo buffer so target windows never cross split boundaries.
- **Implementation Phase:** Phases 3, 4, 5.

### 14. Cross-Validation (Time-Series / Rolling-Origin CV)
- **Simple Definition:** Repeatedly training and evaluating models across multiple chronological expanding or rolling-origin folds within the training+validation window.
- **Why It Matters:** A single validation slice may coincide with an atypical festival or reporting outage; rolling-origin CV measures temporal stability across multiple periods.
- **Application in SIH26184:** Uses expanding-window (`TimeSeriesSplit`-style with embargo) chronological CV during hyperparameter tuning while keeping the final test block untouched.
- **Implementation Phase:** Phases 4, 5.

### 15. Model Training
- **Simple Definition:** Optimizing model parameters (weights, split thresholds, tree structures) on training data to minimize an appropriate loss function.
- **Why It Matters:** Converts engineered tabular features into working predictive estimators.
- **Application in SIH26184:** Trains Logistic Regression, Decision Tree, Random Forest, Poisson Regression, Linear Baseline, and XGBoost pipelines on the chronological training partition.
- **Implementation Phase:** Phase 4.

### 16. Model Prediction (Inference)
- **Simple Definition:** Applying a trained, serialized preprocessing + model pipeline to newly assembled point-in-time features to generate probability or count forecasts.
- **Why It Matters:** Delivers the actual operational outputs shown on the dashboard and written into intelligence reports.
- **Application in SIH26184:** Loads persisted Joblib pipelines in Phase 6 to score every active geographic unit as of reference date $t$ for the upcoming 7-day horizon.
- **Implementation Phase:** Phases 4, 6, 7.

### 17. Hyperparameter Tuning
- **Simple Definition:** Systematically searching model configuration parameters not learned directly from gradient descent (e.g., `max_depth`, `C`, `alpha`, `learning_rate`) using validation data only.
- **Why It Matters:** Controls model capacity, regularization, and class-imbalance behavior without touching the final test set.
- **Application in SIH26184:** Conducts structured grid/randomized search over chronological validation folds optimizing PR-AUC (classification) and MAE/Poisson deviance (regression).
- **Implementation Phase:** Phase 5.

### 18. Overfitting
- **Simple Definition:** When a model memorizes historical noise or quirks specific to the training period and performs poorly on unseen future periods.
- **Why It Matters:** An overfitted crime model generates erratic, unreliable hotspot alerts once real-world reporting shifts.
- **Application in SIH26184:** Monitored by comparing training vs. chronological validation metrics; mitigated via tree depth limits, L1/L2 regularization, early stopping, and feature pruning.
- **Implementation Phase:** Phases 4, 5.

### 19. Underfitting
- **Simple Definition:** When a model is overly simplistic or lacks informative features, failing to capture genuine historical patterns even on training data.
- **Why It Matters:** Produces flat, unhelpful forecasts that fail to outperform naive historical averages.
- **Application in SIH26184:** Diagnosed when both train and validation scores lag behind naive baselines; mitigated via richer lag/bank/amount features and non-linear models.
- **Implementation Phase:** Phases 4, 5.

### 20. Bias-Variance Trade-off
- **Simple Definition:** Balancing error from overly rigid model assumptions (high bias) against error from excessive sensitivity to small data fluctuations (high variance).
- **Why It Matters:** Guides principled progression from simple linear/Poisson models (higher bias, lower variance) to regularized ensembles (lower bias, controlled variance).
- **Application in SIH26184:** Explicitly evaluated across model families during Phase 5 learning-curve and validation-stability comparisons.
- **Implementation Phase:** Phases 4, 5.

### 21. Class Imbalance
- **Simple Definition:** Unequal class frequencies where `high_activity = 1` occurs far less frequently than `high_activity = 0` across hundreds of districts/cities.
- **Why It Matters:** Standard accuracy becomes misleading (e.g., predicting all zeros yields 90% accuracy while missing every hotspot).
- **Application in SIH26184:** Handled via `class_weight='balanced'` / `scale_pos_weight`, threshold tuning on validation PR curves, and prioritizing PR-AUC, F1, Recall, and Precision@K.
- **Implementation Phase:** Phases 3, 4, 5.

### 22. Confusion Matrix
- **Simple Definition:** A $2 \times 2$ breakdown of True Positives (TP), False Positives (FP), True Negatives (TN), and False Negatives (FN) for binary predictions.
- **Why It Matters:** Makes operational trade-offs transparent—separating missed emerging surges (FN) from unnecessary analyst alerts (FP).
- **Application in SIH26184:** Computed on validation and test splits for every classifier and displayed on the Model Performance dashboard tab.
- **Implementation Phase:** Phases 5, 7.

### 23. Accuracy
- **Simple Definition:** Fraction of all predictions that are correct: $(TP + TN) / (TP + TN + FP + FN)$.
- **Why It Matters:** Easy to understand as a sanity check, yet dangerously misleading under class imbalance.
- **Application in SIH26184:** Reported only as a secondary reference metric alongside Precision, Recall, F1, ROC-AUC, and PR-AUC—never used alone to select a model.
- **Implementation Phase:** Phase 5.

### 24. Precision
- **Simple Definition:** Fraction of predicted high-activity alerts that actually experienced high activity: $TP / (TP + FP)$.
- **Why It Matters:** Low precision floods investigators with false leads ("alert fatigue") and wastes limited analytical bandwidth.
- **Application in SIH26184:** Tracked globally and at Top-$K$ ranked districts (`Precision@K`) to ensure high signal quality in operational watchlists.
- **Implementation Phase:** Phase 5.

### 25. Recall (Sensitivity)
- **Simple Definition:** Fraction of actual high-activity geographic areas successfully flagged by the model: $TP / (TP + FN)$.
- **Why It Matters:** Low recall means genuine emerging cash-out clusters go undetected until after major financial losses accumulate.
- **Application in SIH26184:** Balanced against Precision via F1-score and `Recall@K` based on investigator review capacity.
- **Implementation Phase:** Phase 5.

### 26. F1-Score
- **Simple Definition:** Harmonic mean of Precision and Recall: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$.
- **Why It Matters:** Summarizes balanced classification performance on the minority positive class when both false alerts and missed surges carry operational cost.
- **Application in SIH26184:** Primary threshold-dependent metric for comparing tuned classifiers on chronological validation/test splits.
- **Implementation Phase:** Phase 5.

### 27. ROC-AUC and PR-AUC
- **Simple Definition:** Threshold-independent area under the Receiver Operating Characteristic curve (TPR vs. FPR) and Precision-Recall curve (Precision vs. Recall).
- **Why It Matters:** PR-AUC is substantially more informative than ROC-AUC on imbalanced datasets because it focuses directly on minority-class ranking quality (Davis & Goadrich, 2006).
- **Application in SIH26184:** **PR-AUC** serves as the primary threshold-free classification ranking metric, complemented by ROC-AUC and `Precision@K` / `Recall@K`.
- **Implementation Phase:** Phase 5.

### 28. Mean Absolute Error (MAE)
- **Simple Definition:** Average absolute difference between predicted and actual counts: $\frac{1}{n}\sum |y_i - \hat{y}_i|$.
- **Why It Matters:** Directly interpretable in real-world units ("average error in number of reported withdrawal events per district per week") and robust to isolated extreme spikes.
- **Application in SIH26184:** Primary human-readable count forecasting error metric for comparing regressors against naive baselines.
- **Implementation Phase:** Phase 5.

### 29. Mean Squared Error (MSE)
- **Simple Definition:** Average squared difference between predicted and actual counts: $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$.
- **Why It Matters:** Penalizes large forecasting misses heavily, highlighting models that severely miss major surges.
- **Application in SIH26184:** Tracked during model training and diagnostic evaluation alongside MAE and RMSE.
- **Implementation Phase:** Phases 4, 5.

### 30. Root Mean Squared Error (RMSE)
- **Simple Definition:** Square root of MSE ($\sqrt{\text{MSE}}$), restoring error to the original event-count scale while preserving heavy penalty for large misses.
- **Why It Matters:** Comparing RMSE vs. MAE immediately reveals whether errors are uniform or driven by occasional severe under-predictions of surges.
- **Application in SIH26184:** Primary co-metric with MAE for final regression model comparison and uncertainty range reporting.
- **Implementation Phase:** Phase 5.

### 31. R-Squared ($R^2$)
- **Simple Definition:** Proportion of variance in the target variable explained by the model compared to predicting the constant sample mean.
- **Why It Matters:** Offers a scale-free summary of explanatory power, though it can be distorted by zero-inflated skewed counts (where MAE, RMSE, and Poisson deviance remain more reliable).
- **Application in SIH26184:** Reported where meaningful as a supplementary diagnostic metric alongside MAE, RMSE, and baseline skill scores.
- **Implementation Phase:** Phase 5.

### 32. Feature Importance
- **Simple Definition:** Quantifying how strongly each input feature contributes to model predictions globally (via coefficients, permutation importance, or mean absolute SHAP values).
- **Why It Matters:** Verifies that models rely on sensible spatiotemporal/financial signals rather than spurious artifacts or accidental leakage.
- **Application in SIH26184:** Computed using model-agnostic permutation importance (on validation data) and global SHAP summaries; displayed in the Model Performance view.
- **Implementation Phase:** Phases 5, 7.

### 33. Model Explainability (XAI)
- **Simple Definition:** Generating transparent, human-understandable global and local explanations for why a specific prediction was made (e.g., SHAP feature attributions, linear odds ratios).
- **Why It Matters:** Intelligence analysts and law-enforcement reviewers must audit the reasoning behind every flagged geographic area before allocating resources (Lundberg & Lee, 2017; Wheeler & Steenbeek, 2021).
- **Application in SIH26184:** Embeds top-5 local feature drivers for each high-ranked district/city directly in the dashboard and intelligence reports.
- **Implementation Phase:** Phases 5, 6, 7.

### 34. Data Leakage
- **Simple Definition:** Unintended inclusion of future information or test-set statistics into training features, thresholds, encoders, or validation folds.
- **Why It Matters:** Produces artificially high benchmark scores that collapse completely in real-world forecasting.
- **Application in SIH26184:** Prevented via strict point-in-time feature windows ($\le t$), chronological splits with 7-day embargo, training-only thresholds ($\tau_{\text{train}}$), and fit-on-train Scikit-learn pipelines.
- **Implementation Phase:** Phases 1, 3, 4, 5, 8.

### 35. Model Generalization
- **Simple Definition:** The ability of a trained model to maintain reliable predictive accuracy on unseen future time periods and shifting operational patterns.
- **Why It Matters:** Real-world cybercrime adapts over time; only models that generalize out-of-time provide genuine investigative value.
- **Application in SIH26184:** Assessed strictly on the untouched chronological test set and documented with explicit drift/uncertainty disclaimers.
- **Implementation Phase:** Phases 5, 8.

---

## 3. Master Mapping Table: All 35 ML Concepts Across the Eight Project Phases

| # | ML Concept | Ph 1 (Research) | Ph 2 (Data/EDA) | Ph 3 (Features) | Ph 4 (Training) | Ph 5 (Eval/Tune) | Ph 6 (Geo Forecast) | Ph 7 (Dashboard/Rpt) | Ph 8 (Audit/Deploy) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | Supervised Learning | Design | — | Panel Build | Core | Core | Inference | Display | Verify |
| 2 | Classification | Define | — | Label Prep | Train | Evaluate | Risk Prob | Alerts | Audit |
| 3 | Regression | Define | — | Count Prep | Train | Evaluate | Exp Count | Forecasts | Audit |
| 4 | Labeled Datasets | Spec | Inspect | Construct | Consume | Consume | — | Metadata | Audit |
| 5 | Independent & Dependent Vars | Define | Audit | Separate | Consume | Verify | Inference | Explain | Verify |
| 6 | Feature Engineering | Spec | EDA Input | **Primary** | Consume | Refine | Inference | — | Test |
| 7 | Feature Selection | Plan | EDA Input | Initial | — | **Primary** | Final Set | Summary | Audit |
| 8 | Missing Value Imputation | Plan | Diagnose | **Primary** | Pipeline | Verify | Inference | Data Health | Test |
| 9 | Categorical Encoding | Plan | Profile | **Primary** | Pipeline | Verify | Inference | — | Test |
| 10 | Feature Scaling | Plan | Profile | **Primary** | Pipeline | Verify | Inference | — | Test |
| 11 | Outlier Analysis | Plan | **Primary** | Winsorize | Check | Residual Audit | — | Warnings | Audit |
| 12 | Train-Test Splitting | Strategy | — | **Primary** | Enforce | Enforce | — | Split Docs | Audit |
| 13 | Chronological Data Splitting | Strategy | Date Check | **Primary** | Enforce | Enforce | — | Split Docs | Audit |
| 14 | Cross-Validation (Time-Series) | Strategy | — | Fold Index | Train | **Primary** | — | CV Summary | Audit |
| 15 | Model Training | Plan | — | — | **Primary** | Retrain Best | Artifacts | Status | Test |
| 16 | Model Prediction (Inference) | Plan | — | — | Sanity | Test Preds | **Primary** | UI & Export | E2E Test |
| 17 | Hyperparameter Tuning | Plan | — | — | Defaults | **Primary** | Best Config | Config Log | Audit |
| 18 | Overfitting | Plan | — | — | Monitor | **Primary** | — | Train vs Val | Audit |
| 19 | Underfitting | Plan | — | — | Monitor | **Primary** | — | Train vs Val | Audit |
| 20 | Bias-Variance Trade-off | Plan | — | — | Compare | **Primary** | — | Summary | Audit |
| 21 | Class Imbalance | Plan | Measure | Label Check | Handle | **Primary** | Calibration | Context Note | Audit |
| 22 | Confusion Matrix | Plan | — | — | — | **Primary** | — | Visual Chart | Verify |
| 23 | Accuracy | Plan | — | — | — | Secondary | — | Context Note | Verify |
| 24 | Precision | Plan | — | — | — | **Primary** | Alert Tier | Metric Card | Verify |
| 25 | Recall | Plan | — | — | — | **Primary** | Alert Tier | Metric Card | Verify |
| 26 | F1-Score | Plan | — | — | — | **Primary** | — | Metric Card | Verify |
| 27 | ROC-AUC & PR-AUC | Plan | — | — | — | **Primary** | — | Curves | Verify |
| 28 | Mean Absolute Error (MAE) | Plan | — | — | — | **Primary** | Error Band | Metric Card | Verify |
| 29 | Mean Squared Error (MSE) | Plan | — | — | Loss | **Primary** | — | Table | Verify |
| 30 | Root Mean Squared Error (RMSE) | Plan | — | — | — | **Primary** | Error Band | Metric Card | Verify |
| 31 | R-Squared ($R^2$) | Plan | — | — | — | Secondary | — | Table | Verify |
| 32 | Feature Importance | Plan | — | — | — | **Primary** | Global Rank | Charts | Audit |
| 33 | Model Explainability (SHAP) | Plan | — | — | — | **Primary** | Local Drivers | Report & UI | Audit |
| 34 | Data Leakage | **Design** | Audit | **Guard** | **Guard** | **Audit** | Guard | Disclosure | **Final Audit** |
| 35 | Model Generalization | Plan | — | — | — | **Primary** | Uncertainty | Caveats | **Final Audit** |
