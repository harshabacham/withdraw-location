# 05. Supervised Machine Learning Algorithm Research — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Guiding Principle: Empirical Selection Over Premature Claims

No single machine learning algorithm is universally optimal for spatiotemporal financial crime forecasting. Model performance depends heavily on dataset size, geographic sparsity, class imbalance, noise level, and non-linear feature interactions. Accordingly, **we do not declare any algorithm "the best" in Phase 1**. Instead, we establish a disciplined experimental progression—from transparent statistical baselines to non-linear ensemble learners—to be benchmarked rigorously in Phases 4–5 on untouched chronological validation and test splits.

---

## 2. Why Supervised Models Are Primary (and Why K-Means / DBSCAN Are NOT)

| Dimension | Supervised ML (Classification & Regression) | Unsupervised Clustering (K-Means / DBSCAN) |
| :--- | :--- | :--- |
| **Target Variable** | Learns from explicit historical future outcomes (`high_activity`, `future_7d_withdrawal_count`). | No target variable; groups existing points by feature/spatial proximity alone. |
| **Forecasting Capability** | Directly predicts future window $(t, t+7]$ probabilities and counts. | Cannot directly forecast future activity or quantify out-of-time forecast error (MAE, PR-AUC, Recall@K). |
| **Multi-Factor Integration** | Naturally integrates temporal lags, amount patterns, bank concentration, and geography to optimize predictive loss. | Sensitive to distance metrics and scaling across mixed categorical/temporal/financial metadata. |
| **Role in SIH26184** | **Core predictive engine (Mandatory).** | **Not used as primary forecasting models.** May optionally serve as secondary exploratory EDA aids on *historical* coordinates if verified coordinates exist, never as replacements for supervised forecasting. |

---

## 3. Classification Algorithms (`high_activity` $\in \{0, 1\}$)

### 3.1 Logistic Regression
- **Basic Working Principle:** Models the log-odds of the positive class (`high_activity = 1`) as a linear combination of input features, passing the linear score through a sigmoid function to produce calibrated probabilities: $P(y=1 \mid \mathbf{x}) = \frac{1}{1 + e^{-(\beta_0 + \mathbf{x}^\top \boldsymbol{\beta})}}$.
- **Why Useful in This Project:** Provides a fast, transparent, well-calibrated probabilistic baseline with directly interpretable feature weights (odds ratios), ideal for intelligence briefings where explainability is critical.
- **Advantages:** Fast training; low risk of overfitting with L1/L2 regularization; inherently calibrated probabilities; coefficients directly explain direction and magnitude of risk factors.
- **Limitations:** Cannot automatically capture complex non-linear interactions (e.g., specific bank category interacting with weekend spikes in specific regions) without manual interaction engineering; sensitive to unscaled features and multicollinearity.
- **Suitable Input Data:** Scaled numerical features (`StandardScaler`/`RobustScaler`), log-transformed skewed amounts/counts, and one-hot encoded low-cardinality categoricals.
- **Important Hyperparameters:** `C` (inverse regularization strength), `penalty` (`l2`, `l1`, `elasticnet`), `class_weight` (`None` vs. `'balanced'`), `solver` (`lbfgs`, `saga`).
- **Expected Role in Experiments:** **Primary interpretable linear classification baseline** against which all tree-based models must demonstrate measurable validation improvement.

### 3.2 Decision Tree Classifier
- **Basic Working Principle:** Recursively partitions the feature space using axis-aligned threshold splits that maximize class purity (Gini impurity or entropy/information gain) until stopping criteria are reached.
- **Why Useful in This Project:** Generates human-readable "if–then" decision rules (e.g., *IF `count_prev_7d >= 4` AND `trend_ratio > 1.2` THEN High Activity*) that investigators can easily inspect and audit.
- **Advantages:** Handles non-linear relationships and feature interactions naturally; requires no feature scaling; easy to visualize and explain.
- **Limitations:** High variance and strong tendency to overfit noisy complaint counts unless tightly pruned; produces coarse, poorly calibrated probability estimates at leaves.
- **Suitable Input Data:** Numeric and encoded categorical tabular features; invariant to monotonic feature scaling.
- **Important Hyperparameters:** `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha` (cost-complexity pruning), `class_weight`.
- **Expected Role in Experiments:** **Interpretable non-linear baseline** and diagnostic tool to inspect simple threshold interactions before moving to ensembles.

### 3.3 Random Forest Classifier
- **Basic Working Principle:** Constructs an ensemble of decorrelated decision trees via bootstrap aggregating (bagging) and random feature subsampling at each split, aggregating predicted class probabilities across all trees (Breiman, 2001).
- **Why Useful in This Project:** Reduces the high variance of single decision trees while robustly modeling non-linear interactions among temporal lags, transaction amounts, bank concentration, and geographic indicators.
- **Advantages:** Strong resistance to overfitting compared to single trees; handles noisy tabular data and outliers well; provides built-in permutation/impurity feature importance and supports fast TreeSHAP explanations.
- **Limitations:** Slower inference and larger serialized artifacts than linear models; can underperform gradient boosting on subtle sequential/imbalanced signals; probability calibration may require Platt scaling or isotonic regression on validation data.
- **Suitable Input Data:** Tabular numeric/encoded categorical features; no scaling required.
- **Important Hyperparameters:** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` (`'balanced'` or `'balanced_subsample'`).
- **Expected Role in Experiments:** **Primary bagging-based ensemble benchmark** for classification stability and explainability.

### 3.4 XGBoost Classifier (If Appropriate)
- **Basic Working Principle:** Sequential gradient-boosted decision trees where each new tree fits the negative gradient (pseudo-residuals) of the regularized log-loss objective, using second-order Taylor approximations and built-in L1/L2 leaf regularization (Chen & Guestrin, 2016).
- **Why Useful in This Project:** Often excels on structured tabular datasets with skewed counts, missing values, class imbalance, and intricate spatiotemporal/banking interactions.
- **Advantages:** Native missing-value split handling; explicit L1 (`reg_alpha`) and L2 (`reg_lambda`) regularization; `scale_pos_weight` for imbalanced high-activity classes; fast exact TreeSHAP explainability.
- **Limitations:** Prone to overfitting small datasets if learning rate and tree depth are not tightly regularized; requires careful hyperparameter tuning on chronological validation folds; less immediately readable than logistic regression without SHAP.
- **Suitable Input Data:** Tabular numeric features, encoded categoricals (or native categorical support), tolerant of missing values and skewed scales.
- **Important Hyperparameters:** `n_estimators` (with early stopping on validation), `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `scale_pos_weight`.
- **Expected Role in Experiments:** **High-capacity gradient boosting candidate**, adopted only if dataset size supports it and it demonstrably outperforms simpler baselines on chronological validation metrics (PR-AUC, F1, Precision@K).

---

## 4. Regression Algorithms (`future_7d_withdrawal_count` $\in \mathbb{Z}_{\ge 0}$)

### 4.1 Linear Regression (Ordinary Least Squares / Ridge Baseline)
- **Basic Working Principle:** Models the expected future event count as a linear function $\hat{y} = \beta_0 + \mathbf{x}^\top \boldsymbol{\beta}$ minimizing squared error (with optional L2 penalty in Ridge Regression to stabilize correlated lag features).
- **Why Useful in This Project:** Serves as the simplest parametric regression baseline to verify whether multivariate features beat naive historical averages.
- **Advantages:** Fast, analytically transparent, easy to diagnose via residual plots and coefficients.
- **Limitations:** Can predict **negative counts** (requiring post-hoc clipping at 0); assumes homoscedastic Gaussian residuals—violated by zero-inflated, right-skewed crime count data; highly sensitive to extreme surge outliers.
- **Suitable Input Data:** Scaled numerical features, log-transformed skewed predictors, one-hot encoded categoricals (collinear lags benefit from Ridge L2 regularization).
- **Important Hyperparameters:** Regularization strength `alpha` (for Ridge/Lasso variants); `fit_intercept`.
- **Expected Role in Experiments:** **Simple parametric baseline** (alongside naive historical/moving-average baselines).

### 4.2 Decision Tree Regressor
- **Basic Working Principle:** Recursively splits the feature space to minimize within-leaf variance (squared error or Poisson deviance), predicting the mean count of training samples in each leaf.
- **Why Useful in This Project:** Captures threshold-based jumps in activity counts without requiring linear additivity and guarantees non-negative predictions (since all training counts $\ge 0$).
- **Advantages:** Naturally non-negative predictions; interpretable split rules; captures non-linearities without scaling.
- **Limitations:** Piecewise constant outputs cannot extrapolate beyond training maxima; unstable across small data shifts; high variance if unpruned.
- **Suitable Input Data:** Tabular numeric and encoded categorical features.
- **Important Hyperparameters:** `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion` (`'squared_error'`, `'absolute_error'`, `'poisson'`), `ccp_alpha`.
- **Expected Role in Experiments:** **Simple non-linear regression baseline** to gauge whether non-linear splits improve count accuracy over linear models.

### 4.3 Random Forest Regressor
- **Basic Working Principle:** Averages count predictions across an ensemble of bootstrapped, feature-subsampled decision trees, smoothing piecewise predictions and substantially lowering variance.
- **Why Useful in This Project:** Robustly models non-linear spatiotemporal count dynamics while resisting outlier distortion and automatically keeping predicted counts $\ge 0$.
- **Advantages:** High stability; low tuning sensitivity; captures complex interactions among lag counts, amounts, and banking metrics; compatible with TreeSHAP.
- **Limitations:** Cannot extrapolate upward trends beyond historical maximum counts observed in training; can underpredict rare extreme surges due to tree averaging.
- **Suitable Input Data:** Tabular numeric and encoded categorical features.
- **Important Hyperparameters:** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `criterion` (`'squared_error'` or `'poisson'`).
- **Expected Role in Experiments:** **Primary robust non-linear ensemble regressor** for count forecasting.

### 4.4 Poisson Regression (`PoissonRegressor` GLM)
- **Basic Working Principle:** Generalized Linear Model tailored specifically for non-negative count data. Assumes $Y \mid \mathbf{x} \sim \text{Poisson}(\mu(\mathbf{x}))$ with a log link $\log(\mu(\mathbf{x})) = \beta_0 + \mathbf{x}^\top \boldsymbol{\beta}$, minimizing Poisson deviance with optional L2 regularization.
- **Why Useful in This Project:** Directly matches the statistical nature of `future_7d_withdrawal_count` (non-negative discrete event counts across geographic areas; Osgood, 2000).
- **Advantages:** Mathematically guarantees strictly positive expected counts ($\hat{\mu} > 0$); multiplicative effects ($\exp(\beta_j)$ = incident rate ratios) are highly interpretable; handles skewed count variance far better than OLS.
- **Limitations:** Assumes equidispersion ($\text{Var}(Y) = \mathbb{E}[Y]$)—real crime counts are frequently *overdispersed* or zero-inflated; linear on the log-rate scale so complex feature interactions require manual specification or tree-based Poisson models.
- **Suitable Input Data:** Scaled numerical features, log-transformed historical counts (`log1p(count_prev_7d)`), encoded categoricals.
- **Important Hyperparameters:** `alpha` (L2 regularization strength), `max_iter`, `tol`.
- **Expected Role in Experiments:** **Statistically principled count-regression benchmark** specifically suited for aggregate event count forecasting.

### 4.5 XGBoost Regressor (If Appropriate)
- **Basic Working Principle:** Gradient-boosted decision trees supporting custom count-appropriate loss objectives—including `reg:squarederror`, `reg:absoluteerror` (MAE), `count:poisson` (Poisson log-likelihood), and `reg:tweedie` (useful for zero-inflated skewed counts).
- **Why Useful in This Project:** Combines the non-linear interaction power of gradient boosting with count-native Poisson/Tweedie loss functions, making it well-suited for skewed geographic event counts when sufficient training samples exist.
- **Advantages:** Supports Poisson/Tweedie count objectives natively; handles missing values; regularized against overfitting; provides exact TreeSHAP attributions for intelligence reports.
- **Limitations:** Requires careful chronological early stopping and regularization to avoid overfitting smaller datasets; higher tuning complexity than GLM or Random Forest.
- **Suitable Input Data:** Tabular numeric/encoded features, skewed counts, optional missing values.
- **Important Hyperparameters:** `objective` (`'count:poisson'`, `'reg:squarederror'`, `'reg:tweedie'`), `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.
- **Expected Role in Experiments:** **Advanced count-forecasting candidate**, evaluated head-to-head against Poisson GLM, Random Forest, and simple baselines on chronological MAE/RMSE.

---

## 5. Comparative Summary Matrix

| Algorithm | Task | Interpretability | Handles Non-Linearity | Count-Native / Calibrated | Overfitting Risk | Planned Experimental Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Classification | High | Low | Well-calibrated probabilities | Low (with L2) | Linear classification baseline |
| **Decision Tree Classifier** | Classification | High | Moderate | Poorly calibrated | High (needs pruning) | Non-linear rule baseline |
| **Random Forest Classifier** | Classification | Medium (+SHAP) | High | Moderate (can calibrate) | Low–Moderate | Primary bagging ensemble |
| **XGBoost Classifier** | Classification | Medium (+SHAP) | High | Moderate (can calibrate) | Moderate (needs tuning) | High-capacity boosting candidate |
| **Linear / Ridge Regression** | Regression | High | Low | No (can predict $<0$) | Low | Simple linear count baseline |
| **Decision Tree Regressor** | Regression | High | Moderate | Non-negative | High (needs pruning) | Simple non-linear baseline |
| **Poisson Regression (GLM)** | Regression | High | Low (log-linear) | Yes (Poisson deviance) | Low (with L2) | Count-specialized linear model |
| **Random Forest Regressor** | Regression | Medium (+SHAP) | High | Non-negative | Low–Moderate | Robust ensemble regressor |
| **XGBoost Regressor** | Regression | Medium (+SHAP) | High | Yes (`count:poisson`) | Moderate (needs tuning) | Advanced boosting candidate |
