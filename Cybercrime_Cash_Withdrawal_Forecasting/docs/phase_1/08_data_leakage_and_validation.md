# 08. Data Leakage Prevention & Chronological Validation Strategy — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Why Data Leakage Prevention Is Mission-Critical

Data leakage occurs when information from outside the permissible training window—especially future events or test-period statistics—leaks into feature engineering, label derivation, preprocessing, or model selection. In spatiotemporal crime forecasting, data leakage creates an illusion of near-perfect accuracy during development while causing complete failure when deployed on genuinely unknown future weeks.

---

## 2. Why Random Train-Test Splitting Is Inappropriate for Forecasting

Standard `train_test_split(..., shuffle=True)` or random K-Fold cross-validation **must NOT be used** in SIH26184 for four rigorous reasons (Roberts et al., 2017):

1. **Temporal Overlap (Look-Ahead Leakage):** With rolling 7-day targets and 30-day lag features, neighboring dates share nearly identical input records. If `2025-06-15` is in the test set while `2025-06-14` and `2025-06-16` are in the training set, the model effectively "sees" the future week inside neighboring training rows.
2. **Autocorrelation Exploitation:** Crime and fraud counts are strongly autocorrelated over adjacent days/weeks. Random splitting measures *interpolation* between known past and future days instead of *extrapolation* into the unknown future.
3. **Hidden Distribution Drift:** Cybercrime tactics, bank targets, and mule corridors evolve over months. Random splitting mixes early and late regimes together, masking concept drift that real investigators actually face.
4. **Global Statistic Contamination:** Computing percentiles, scalers, or high-activity thresholds before random splitting leaks future surges into training normalization.

---

## 3. Core Anti-Leakage Controls (Seven Mandatory Rules)

### Rule 1: Strict Point-in-Time Feature Construction ($\le t$)
For every supervised row indexed by `(geo_unit = g, reference_date = t)`:
- **Input Feature Filter:** Every historical aggregation (7d/14d/30d counts, lags, rolling means, amount medians, bank shares, expanding geographic mean) MUST query **only** source records satisfying:
  $$\text{event\_timestamp} \le t$$
  (or `complaint_reported_timestamp <= t` when modeling operational availability at reporting time—never using events that were not yet reported by $t$!).
- **Target Filter:** Future counts MUST query **only** records satisfying:
  $$t < \text{event\_timestamp} \le t + H \quad (H = 7\text{ days})$$
- **Zero-Overlap Assertion:** Automated unit tests in Phase 3 will verify that `max(feature_record_timestamp) <= t < min(target_record_timestamp)` for every constructed sample.

### Rule 2: Chronological Embargo Gap Between Splits
When splitting reference dates chronologically into Train, Validation, and Test:
- A training sample at the end of the training period ($t_{\text{train\_end}}$) has its target window extending up to $t_{\text{train\_end}} + H$.
- Therefore, the first validation reference date MUST satisfy:
  $$t_{\text{val\_start}} > t_{\text{train\_end}} + H$$
- Similarly, between Validation and Test:
  $$t_{\text{test\_start}} > t_{\text{val\_end}} + H$$
- This **$H$-day embargo buffer (minimum 7 days)** guarantees zero overlap between the target labels of an earlier split and the input features of the next split.

### Rule 3: Fit All Encoders, Imputers, Clipping Bounds, and Scalers on Training Data Only
- Every stateful transformation (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `RobustScaler`, quantile winsorizers, rare-category groupers) is encapsulated inside a Scikit-learn `Pipeline` / `ColumnTransformer`.
- `.fit()` is called **exclusively on `X_train`** (or the inner training fold during rolling-origin CV).
- Validation and test sets are transformed strictly via `.transform()` using frozen training parameters.

### Rule 4: Compute Classification Thresholds Strictly on Training Data Only
- The count threshold $\tau_{\text{train}}$ that defines `high_activity` (`1` if `future_7d_withdrawal_count >= τ_train` else `0`) is calculated **solely** from target counts inside the training partition.
- The exact frozen number $\tau_{\text{train}}$ is then applied unchanged to derive ground-truth `high_activity` labels for Validation and Test.
- Similarly, the classifier's **decision probability threshold** $\theta_{\text{val}}$ (e.g., maximizing F1 or satisfying a minimum precision constraint) is tuned strictly on the **Validation set**—never on the Test set.

### Rule 5: Prohibit Future Event Counts or Whole-Series Aggregations in Historical Features
- Never use `df.groupby('district')['count'].mean()` across the entire dataset—that leaks test-period averages into training rows!
- Instead, compute **strictly trailing expanding averages** (`expanding().mean().shift(1)`) or trailing fixed windows (30d/90d) strictly ending at $t$.
- Never use centered rolling windows (`rolling(..., center=True)`).
- Always verify lag sign convention (`shift(+k)` looks backward in ascending time order).

### Rule 6: Separate Historical Area Encoding From Future Targets
- If historical target statistics are used to encode high-cardinality `district_code` or `city_code`, they must be computed **strictly from past completed windows whose target window ended $\le t$** (i.e., $t' + H \le t$), preventing target bleed from recent overlapping windows.

### Rule 7: Lockbox Protocol for the Final Test Period
- The chronological Test partition is sealed during EDA, feature selection, algorithm experimentation, hyperparameter tuning, and threshold selection.
- Test metrics are computed **once** at the conclusion of Phase 5 on the finalized candidate models and baselines to provide an honest, unbiased estimate of forward-looking generalization.

---

## 4. Proposed Chronological Train–Validation–Test Strategy

*(Exact calendar dates depend on the dataset acquired in Phase 2; proportions below define the standard protocol.)*

```text
Timeline (Ascending Event Dates) --->

| Warm-up |          TRAINING PERIOD          | Gap | VALIDATION PERIOD | Gap |   TEST PERIOD (LOCKED)  |
|  30–90d |             ~60% – 70%            | 7d  |     ~15% – 20%    | 7d  |       ~15% – 20%        |
|<------->|<--------------------------------->|<--->|<----------------->|<--->|<----------------------->|
  No rows    Fit imputer/scaler/encoders       No    Tune hyperparams    No    Final unbiased evaluation
  emitted    Compute τ_train                   rows  Select threshold θ  rows  Report final benchmark
  (history   Fit candidate ML models                 Compare models            vs. naive baselines
   buffer)   Run expanding-window CV
```

### 4.1 Handling Weekly Sampling Cadence
- **Primary Panel Sampling:** Use **non-overlapping weekly reference dates** (e.g., every Sunday $t_0, t_0+7, t_0+14, \dots$) for clean validation and test evaluation so that evaluation windows do not artificially inflate sample count by double-counting overlapping days.
- **Optional Training Augmentation:** If training data is small, sliding daily reference dates inside the training split may be tested cautiously during Phase 4, while keeping Validation and Test strictly on non-overlapping 7-day horizons for clean error reporting.

### 4.2 Expanding-Window Cross-Validation (Inside Train + Validation)
For robust hyperparameter tuning without relying on a single validation slice, we apply **Chronological Expanding-Window CV** (with a 7-day embargo between each inner train fold and inner validation fold):

| CV Fold | Inner Training Window | Embargo Gap | Inner Validation Window |
| :--- | :--- | :---: | :--- |
| **Fold 1** | Months 1–5 | 7 days | Month 6 |
| **Fold 2** | Months 1–6 | 7 days | Month 7 |
| **Fold 3** | Months 1–7 | 7 days | Month 8 |
| **Fold 4** | Months 1–8 | 7 days | Month 9 |
| **Final Holdout** | *(Models refit on Train+Val if verified, or selected via Val)* | 7 days | **Locked Test Period (Months 10–12)** |

*(Month indices above illustrate a 12-month dataset; exact boundaries will be dynamically parameterized by dataset start/end dates in Phase 2–3.)*

---

## 5. Automated Anti-Leakage Verification Checklist (To Be Implemented as Tests in Phases 3–5)

1. `assert max(train_ref_dates) + timedelta(days=H) < min(val_ref_dates)`
2. `assert max(val_ref_dates) + timedelta(days=H) < min(test_ref_dates)`
3. `assert feature_max_event_ts <= reference_date` for every panel row.
4. `assert target_min_event_ts > reference_date` for every panel row.
5. `assert high_activity_threshold_tau` was derived solely from `train_df['future_7d_withdrawal_count']`.
6. `assert all(col not in X.columns for col in PROHIBITED_PII_AND_FUTURE_COLUMNS)`.
7. **Target-Shuffle Sanity Test:** Randomly shuffle $Y_{\text{train}}$ and verify that model validation performance collapses to random baseline (~0.50 ROC-AUC / prevalence PR-AUC). Any non-trivial score under shuffled targets exposes hidden leakage.
