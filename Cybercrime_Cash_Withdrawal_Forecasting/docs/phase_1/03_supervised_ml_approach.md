# 03. Supervised Machine Learning Approach — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Why Supervised Learning Is the Core Predictive Paradigm

The goal of SIH26184 is to **forecast future geographic cash-withdrawal activity** from historical cybercrime complaint metadata. Forecasting is inherently a **supervised learning** task:
- We observe historical states of each geographic area at reference time $t$ (input feature vector $\mathbf{x}_{g,t}$).
- We observe actual subsequent outcomes during the future horizon $(t, t+H]$ (target labels $y^{\text{cls}}_{g,t}$ and $y^{\text{reg}}_{g,t}$).
- Models learn explicit predictive mappings from past metadata to future outcomes and are evaluated objectively on unseen future time periods.

By contrast, unsupervised methods (such as K-Means or DBSCAN) only partition historical points without a future target variable and cannot directly forecast future time-window activity or produce calibrated out-of-time predictions. Therefore, **supervised classification and supervised regression form the twin predictive cores of this system**.

---

## 2. Approach A: Supervised Classification

### 2.1 Objective
Predict whether a given geographic unit $g$ is likely to experience **high** or **low** reported cash-withdrawal activity during a future horizon $(t, t+H]$ (initially $H = 7$ days).

### 2.2 Target Variable Definition
- **Target Name:** `high_activity`
- **Binary Labels:**
  - `1` = High reported cash-withdrawal activity during $(t, t+H]$.
  - `0` = Low (or zero/normal) reported cash-withdrawal activity during $(t, t+H]$.

### 2.3 Principled, Leakage-Free Label Derivation
Labels **must never be assigned randomly or subjectively**. They are derived deterministically from the actual observed count $Y_{g,t} = \text{future\_7d\_withdrawal\_count}_{g,t}$ in the future window $(t, t+H]$:

$$
\text{high\_activity}_{g,t} =
\begin{cases}
1 & \text{if } Y_{g,t} \ge \tau_{\text{train}} \\
0 & \text{if } Y_{g,t} < \tau_{\text{train}}
\end{cases}
$$

**Threshold Determination ($\tau_{\text{train}}$) — Strictly Training-Period Only:**
- $\tau_{\text{train}}$ MUST be computed exclusively on the **training period** distribution of $Y_{g,t}$ (never using validation or test counts).
- Candidate threshold definitions to evaluate during Phase 3–4 once real/prototype data distributions are inspected:
  1. **Training Percentile Threshold (Primary Candidate):** e.g., the 75th, 80th, or 90th percentile of strictly positive (or overall) 7-day area counts in the training period (e.g., $\tau_{\text{train}} = Q_{0.85}(Y_{\text{train}})$), ensuring `high_activity = 1` represents meaningfully elevated activity rather than noise.
  2. **Operational Minimum Count Floor:** Enforcing $\tau_{\text{train}} \ge c_{\min}$ (e.g., at least 2 or 3 reported events) when sparse districts have median = 0 so that a single isolated report is not automatically mislabeled as a major cluster.
  3. **Sensitivity Analysis:** In Phase 4–5, threshold sensitivity (e.g., 75th vs. 80th vs. 90th percentile) will be tested on validation folds while keeping the final test period untouched.
- Once fixed from training data, the exact scalar threshold $\tau_{\text{train}}$ is applied unchanged to compute evaluation labels on the validation and test periods.

### 2.4 Classification Workflow & Operational Use
1. **Input:** Point-in-time feature vector $\mathbf{x}_{g,t}$ computed strictly from records with timestamp $\le t$.
2. **Model Output:** Estimated probability $\hat{p}_{g,t} = P(\text{high\_activity}_{g,t} = 1 \mid \mathbf{x}_{g,t}) \in [0, 1]$ and binary decision $\hat{y}_{g,t} \in \{0, 1\}$ based on an operating probability threshold tuned on the validation set.
3. **Operational Use:**
   - **Probability Ranking:** Rank all geographic areas by $\hat{p}_{g,t}$ to surface top-$K$ priority areas for analyst review.
   - **Alert Tiering:** Group probabilities into interpretable tiers (e.g., *Elevated Watch*, *Moderate Watch*, *Baseline*) alongside uncertainty notes.
   - **Explainability:** Present top positive/negative feature drivers (e.g., SHAP values or logistic coefficients) explaining why an area received an elevated probability.

---

## 3. Approach B: Supervised Regression

### 3.1 Objective
Predict the **expected numerical count** of relevant reported cash-withdrawal events in a geographic area $g$ during a future forecast period $(t, t+H]$.

### 3.2 Target Variable Definition
- **Target Name:** `future_7d_withdrawal_count`
- **Domain:** Non-negative integer count $Y_{g,t} \in \{0, 1, 2, \dots\}$ representing the total count of withdrawal-relevant reported events attributed to geographic unit $g$ with event timestamps strictly within $(t, t + 7\text{ days}]$.

### 3.3 Why Regression Is Appropriate
- **Preserves Magnitude Information:** Classification collapses "5 events" and "50 events" into the same `1` label; regression distinguishes moderate spikes from major surges.
- **Supports Proportional Resource Planning:** Analysts can estimate expected investigative workload across districts.
- **Directly Comparable to Simple Baselines:** Regression errors (MAE, RMSE) can be transparently compared against naive historical averages and previous-week counts.

### 3.4 Why the 7-Day Window Is a Useful Initial Prototype
- **Balances Signal vs. Noise:** Daily counts at the district/city level are often extremely sparse (mostly zeros), whereas monthly windows react too slowly to fast-moving mule-account rings. A 7-day window aggregates across a full weekly cycle (capturing weekday + weekend behavior) while remaining timely enough for weekly tactical intelligence briefings.
- **Flexible Architecture:** Horizon $H$ will be parameterized (`horizon_days = 7` default) so future iterations can support 3-day, 14-day, or 30-day horizons without redesigning the pipeline.

### 3.5 Count Modeling & Poisson Regression Consideration
Because `future_7d_withdrawal_count` is a **non-negative count variable** often exhibiting right-skewness and many zeros:
- Standard Ordinary Least Squares (Linear Regression) can produce nonsensical negative count predictions and assumes constant Gaussian variance—hence it is used strictly as a simple baseline.
- **Poisson Regression** (Generalized Linear Model with log link: $\log(\mathbb{E}[Y \mid \mathbf{x}]) = \beta_0 + \mathbf{x}^\top \boldsymbol{\beta}$) naturally guarantees non-negative predictions ($\hat{\mu} > 0$) and models count-rate behavior.
- **Assumption Check (Phase 4):** Poisson regression assumes equidispersion ($\text{Var}(Y \mid \mathbf{x}) = \mathbb{E}[Y \mid \mathbf{x}]$). During Phase 4, we will test for **overdispersion** ($\text{Var} > \text{Mean}$) and excess zeros; if severe overdispersion occurs, tree-based regressors (Random Forest, XGBoost with `count:poisson` or Tweedie objective) or Negative Binomial extensions can be compared against Poisson GLM.

### 3.6 Proper Interpretation of Predicted Counts
- A predicted value such as `future_7d_withdrawal_count = 4.3` represents the **expected (mean) number of reported events** given historical patterns—**not** a guarantee that 4 or 5 crimes will occur.
- Predictions are always accompanied by historical error ranges (e.g., validation MAE/RMSE) and uncertainty indicators, especially for low-volume areas.

---

## 4. Defining the Geographic Prediction Unit

The choice of geographic unit trades off **spatial actionability** against **data availability, privacy, and statistical reliability**.

| Candidate Unit | Spatial Precision | Data Sparsity Risk | Privacy Risk | Suitability Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **State** | Very coarse (28 states + 8 UTs in India) | Very low | Very low | Too broad for actionable investigative prioritization; useful only for macro overview charts or fallback if district data is missing. |
| **District** | Moderate (approx. 750+ districts in India) | Moderate | Low–Moderate (aggregated administrative unit) | **Strongest default candidate** for Indian complaint metadata (aligns with police jurisdictions, district cyber cells, LGD codes, and standard reporting forms). |
| **City / Urban Agglomeration** | Moderately fine | Moderate–High (inconsistent spellings, rural gaps) | Low–Moderate | Viable if the dataset consistently records standardized urban city/town names with sufficient record density. |
| **Geographic Grid / Cell (e.g., H3 hexagons or 5–10 km squares)** | Fine & uniform geometry | High (many empty cells) | Moderate (requires minimum-count suppression) | Only justified **if and only if** the inspected dataset provides reliable, authorized latitude/longitude coordinates for withdrawal locations. |

### Preliminary Recommendation (Pending Phase 2 Dataset Inspection)
- **Do NOT finalize an overly precise unit before inspecting the real dataset.**
- **Primary Working Hypothesis:** **District-level** aggregation (or **City-level** if the dataset is urban-focused and cleanly populated) offers the best balance of administrative alignment, sample density, and privacy preservation.
- Grid-based modeling will be activated **only** if Phase 2 confirms accurate, authorized coordinate fields; ATM/street-level prediction is explicitly out of scope unless verified terminal-level data is legally provided.

---

## 5. Prediction Horizon & Temporal Framing

### 5.1 Relationship Between Temporal Windows
For any given **Feature Generation Date (Reference Date)** $t$:
- **Historical Observation Window:** $[t - W + 1, t]$ (e.g., lookback windows of $W \in \{7, 14, 30, 90\}$ days up to and including day $t$). All input features $\mathbf{x}_{g,t}$ are computed **strictly** from records in this window.
- **Feature Generation Date ($t$):** The "as-of" cutoff date when the forecast is generated. Zero information from timestamps $> t$ is visible.
- **Future Target Window:** $(t, t + H]$ (initially $H = 7$ days: day $t+1$ through day $t+7$). Target variables `future_7d_withdrawal_count` and `high_activity` are computed solely from records falling inside $(t, t+H]$.

### 5.2 Chronological Partitioning (Train / Validation / Test)
All `(geo_unit, reference_date)` samples are ordered chronologically by $t$ and split into three non-overlapping temporal blocks (with a mandatory **embargo/gap** of $H = 7$ days between adjacent splits so no target window of a training sample overlaps the feature window of a validation sample):
1. **Training Data:** Earliest chronological block (e.g., first ~60–70% of timeline). Used to compute $\tau_{\text{train}}$, fit encoders/scalers, and train models.
2. **Validation Data:** Middle chronological block (e.g., next ~15–20% of timeline). Used for hyperparameter tuning, probability threshold selection, and comparing candidate algorithms.
3. **Test Data:** Final chronological block (e.g., last ~15–20% of timeline). Kept strictly untouched until final model selection to provide an unbiased estimate of forward-looking performance.

*(Exact calendar dates will be locked only after inspecting the dataset's time span in Phase 2.)*

---

## 6. Concrete Worked Example of One Supervised Training Sample

Suppose our prediction unit is **District** and our forecast horizon is **$H = 7$ days**.

- **Geographic Unit ($g$):** `District_X` (standardized LGD code, State `State_A`)
- **Feature Generation Date ($t$):** `2025-06-15` (Sunday)
- **Historical Observation Window:** All validated withdrawal-related records for `District_X` with `event_timestamp <= 2025-06-15 23:59:59`.
- **Future Target Window:** `2025-06-16 00:00:00` through `2025-06-22 23:59:59` (7 days).

**Constructed Feature Vector ($\mathbf{x}_{g,t}$ — strictly from $\le$ `2025-06-15`):**
- Calendar features of reference date $t$: `day_of_week = 6 (Sunday)`, `month = 6`, `is_weekend = 1`.
- Temporal lags & rolling activity: `count_prev_7d = 6`, `count_prev_14d = 10`, `count_prev_30d = 19`, `rolling_mean_7d_over_4w = 4.75`, `lag_1w_count = 6`, `lag_2w_count = 4`.
- Transaction features (from previous 30d window): `mean_txn_amount_30d = 24500`, `max_txn_amount_30d = 85000`, `total_txn_amount_30d = 465500`, `share_high_value_txns_30d = 0.21`.
- Banking features (from previous 30d window): `unique_banks_30d = 5`, `top_bank_share_30d = 0.42`, `public_bank_share_30d = 0.58`.
- Geographic features: `state_code = State_A`, `district_code = District_X`, `historical_area_mean_7d = 4.10` (computed strictly on past history up to $t$).

**Constructed Ground-Truth Targets (from `2025-06-16` to `2025-06-22`):**
- Count of reported withdrawal events in `District_X` during `[2025-06-16, 2025-06-22]` = **7 events**.
- **Regression Target:** `future_7d_withdrawal_count = 7`.
- **Classification Target:** Assuming the training-period-only threshold $\tau_{\text{train}} = 5$, since $7 \ge 5$, `high_activity = 1`.

Repeating this rolling snapshot procedure across every valid `(geo_unit, reference_date)` pair (e.g., weekly or sliding daily reference dates, while respecting independence/autocorrelation during validation) generates the supervised panel dataset for both classification and regression models.
