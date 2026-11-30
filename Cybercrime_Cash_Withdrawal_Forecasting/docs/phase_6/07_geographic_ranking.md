# 07 — Geographic Ranking & Model Agreement Analysis
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Anti-Arbitrary-Score Ranking Policy

In strict adherence to responsible ML governance, Phase 6 **NEVER invents an unvalidated blended/composite risk score** (such as `0.5*prob + 0.5*norm_count`). Instead, it produces:
1. **Separate Classification Ranking** (`outputs/phase_6/geographic_rankings/classification_ranking.{csv,json}`) — sorted strictly by `predicted_probability` descending.
2. **Separate Regression Ranking** (`outputs/phase_6/geographic_rankings/regression_ranking.{csv,json}`) — sorted strictly by `predicted_event_count` descending.
3. **Side-by-Side Comparison & Disagreement Audit** (`outputs/phase_6/geographic_rankings/ranking_comparison_and_disagreements.{csv,json}`) — joined on `(geographic_id, forecast_start_date, forecast_end_date)` with explicit disagreement flags and explanations.

---

## 2. Agreement Summary Across All 40 Districts

- **Spearman Rank Correlation (`ρ`):** **`0.9694`** (`p = 8.67 × 10⁻²⁵`) — very strong overall ordinal alignment between the ElasticNet Logistic Regression classifier and the XGBoost count regressor.
- **Top-5 Overlap:** **4 / 5** (`Bengaluru Urban`, `Hyderabad`, `Gurugram`, `Gautam Buddha Nagar`; #5 is `Mumbai Suburban` in Classification vs. `Jaipur` in Regression).
- **Top-10 Overlap:** **9 / 10** (`Rangareddy` is #10 in Classification / #11 in Regression; `Kolkata` is #10 in Regression / #12 in Classification).
- **Mean Absolute Rank Difference:** `2.05` positions (Max: `9` positions).
- **Agreement Categories:**
  - Consistent Low/Moderate Agreement: `28` districts
  - Strong High-Activity Agreement (`P >= 0.42` AND `count >= 13`): `5` districts (`Bengaluru Urban`, `Hyderabad`, `Gurugram`, `Gautam Buddha Nagar`, `Jaipur`)
  - Threshold Divergence (High Prob `>= 0.42`, Sub-13 Point Count): `2` districts (`Mumbai Suburban`, `Chennai`)
  - Ordinal Rank Divergence (Same Side of Threshold, `|rank diff| >= 5`): `5` districts

---

## 3. Side-by-Side Top-10 Priority Table

| District | State | Cls Rank | Cls Prob | Cls Class | Reg Rank | Reg 7d Count | 80% Conformal CI | Agreement Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Hyderabad | Telangana | #2 | 0.7580 | 1 (High) | **#1** | **17.00** | [12.38, 21.63] | Strong High-Activity Agreement |
| Bengaluru Urban | Karnataka | **#1** | **0.7781** | 1 (High) | #2 | 16.50 | [11.87, 21.12] | Strong High-Activity Agreement |
| Gurugram | Haryana | #3 | 0.6817 | 1 (High) | #3 | 15.12 | [10.50, 19.75] | Strong High-Activity Agreement |
| Gautam Buddha Nagar | Uttar Pradesh | #4 | 0.5617 | 1 (High) | #4 | 15.10 | [10.48, 19.72] | Strong High-Activity Agreement |
| Jaipur | Rajasthan | #7 | 0.4398 | 1 (High) | #5 | 13.52 | [8.90, 18.15] | Strong High-Activity Agreement |
| Mumbai Suburban | Maharashtra | #5 | 0.5534 | 1 (High) | #6 | 12.57 | [7.94, 17.19] | **Threshold Divergence** (CI spans 13) |
| South Delhi | Delhi | #8 | 0.4144 | 0 (Borderline) | #7 | 12.05 | [7.43, 16.67] | Consistent Low/Mod (Borderline) |
| Chennai | Tamil Nadu | #6 | 0.4731 | 1 (High) | #8 | 11.55 | [6.93, 16.18] | **Threshold Divergence** (CI spans 13) |
| Pune | Maharashtra | #9 | 0.4081 | 0 (Borderline) | #9 | 11.53 | [6.91, 16.15] | Consistent Low/Mod (Borderline) |
| Kolkata | West Bengal | #12 | 0.3043 | 0 (Low/Mod) | #10 | 10.96 | [6.34, 15.59] | Consistent Low/Mod Agreement |

---

## 4. Detailed Explanation of All 7 Flagged Model Disagreements

| District (State) | Cls Rank / Prob | Reg Rank / Count | Gap | Root Cause & Operational Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Mumbai Suburban** (Maharashtra) | #5 / `0.5534` (High) | #6 / `12.57` (<13) | 1 | Classification threshold `0.42` flags High Activity due to strong long-term expanding mean (`17.79/wk`), whereas regularized XGBoost shrinks the point forecast toward its quieter December 4w average (`11.50/wk`). Notably, the 80% interval `[7.94, 17.19]` comfortably spans `13`. |
| **Chennai** (Tamil Nadu) | #6 / `0.4731` (High) | #8 / `11.55` (<13) | 2 | Same threshold-boundary mechanism: late-week surge (`14` in last 7d) pushes logistic probability above `0.42`, while tree regularization anchors point count at `11.55` (80% CI `[6.93, 16.18]` spans `13`). |
| **Nagpur** (Maharashtra) | #19 / `0.1418` | #25 / `6.84` | 6 | Both models agree on Low/Moderate class; linear ElasticNet weights recent 4w uptick (`9.75/wk`) slightly higher than XGBoost split rules. |
| **Jodhpur** (Rajasthan) | #25 / `0.0909` | #31 / `5.26` | 6 | Same-side ordinal gap in low-volume tier; linear vs. tree split differences carry minimal operational impact since both place Jodhpur outside Top 20. |
| **Bharatpur** (Rajasthan) | #27 / `0.0881` | #22 / `7.10` | 5 | Non-linear tree leaf estimates slightly higher expected baseline count (`7.10`) despite low probability of exceeding `13`. |
| **East Delhi** (Delhi) | #29 / `0.0711` | #23 / `7.03` | 6 | Consistent low-volume tier; tree retains steady ~7/wk expectation while logistic regression assigns low tail probability for `>=13`. |
| **Ranchi** (Jharkhand) | #37 / `0.0299` | #28 / `6.41` | 9 | Largest ordinal gap (`9`): December lull (`3.0/wk`) suppresses linear probability to `0.030`, while XGBoost mean-reverts expected count toward `6.41` using expanding historical rate. |

- **Visualization:** `outputs/phase_6/visualizations/08_classification_vs_regression_agreement.png`.
