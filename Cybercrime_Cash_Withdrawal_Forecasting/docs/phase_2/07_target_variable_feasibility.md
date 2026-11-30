# 07. Supervised Learning Target Variable Feasibility — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  

---

## 1. Objective

Verify empirically—without training models or fabricating labels—whether the available datasets genuinely support constructing the two Phase 1 supervised targets:
1. **Classification Target:** `high_activity` $\in \{0, 1\}$ (elevated reported cash-withdrawal activity in a geographic unit during `(t, t + 7 days]`).
2. **Regression Target:** `future_7d_withdrawal_count` $\in \mathbb{Z}_{\ge 0}$ (count of relevant reported cash-withdrawal events in a geographic unit during `(t, t + 7 days]`).

---

## 2. Feasibility Evaluation by Data Track

### Track 1: Public Real Indian Cybercrime Datasets (NCRB, OGD `data.gov.in`, RBI, I4C Public)
- **Reliable Event Date?** **No** (annual totals only; no event timestamps).
- **Suitable Geographic Identifier?** Only annual State/UT or coarse annual metro totals.
- **Relevant Event Definition?** Broad annual IT Act/fraud totals; no withdrawal-event isolation.
- **Classification (`high_activity` 7d) Feasibility:** **NOT FEASIBLE WITH CURRENT PUBLIC DATA.**
- **Regression (`future_7d_withdrawal_count`) Feasibility:** **NOT FEASIBLE WITH CURRENT PUBLIC DATA.**
- **Reason:** Granular event-level Indian NCRP/1930 and bank withdrawal records are legally restricted.

---

### Track 2: Real Public Open-Government Reference (`chicago_deceptive_practice_2023_2024.csv`)
- **Reliable Event Date?** **Yes** (`date`: `2023-01-01` to `2024-12-31`, 0% missing, 730 continuous days).
- **Suitable Geographic Identifier?** **Yes** (`district`: 24 Chicago Police Districts, 0% missing).
- **Relevant Event Definition?** **Limited:** Filtering `location_description` for `ATM|BANK|CURRENCY EXCHANGE` yields `1,571` rows (`4.60%`) across `24` districts × `106` weeks, with **`59.0%` zero-event district-weeks** and **zero transaction amount / bank columns**.
- **Classification (`high_activity`) Feasibility:** **FEASIBLE WITH LIMITATIONS** (structurally constructible for U.S. police-district ATM/bank deceptive-practice stress-testing ONLY; lacks bank and amount features and is non-Indian).
- **Regression (`future_7d_withdrawal_count`) Feasibility:** **FEASIBLE WITH LIMITATIONS** (high sparsity `59.0%` zeros on the ATM/bank subset; lacks financial/banking predictors; non-Indian jurisdiction).

---

### Track 3: Clearly Separated Synthetic Indian Prototype (`synthetic_india_cybercrime_withdrawals_2024_2025.csv`)
*(Explicitly for software pipeline validation, prototyping, and architecture demonstration ONLY—NOT real-world crime performance.)*

#### A. Classification Target (`high_activity`) Audit
- **Reliable Event Date:** **Yes** (`event_timestamp`: `2024-01-01 00:13:12` to `2025-12-31 21:57:41`, `0.00%` missing, 730 days, 105 weeks).
- **Suitable Geographic Identifier:** **Yes** (`district`: 40 canonical Indian districts after Phase 3 trim/case normalization, `0.00%` missing).
- **Relevant Event Inclusion Criterion:** Filter deduplicated rows where `is_withdrawal_related == True` (`36,044` rows = `80.01%` of dataset; excludes `9,003` non-withdrawal UPI/phishing rows). Further option in Phase 3: sensitivity check restricting strictly to `location_type == "synthetic_reported_withdrawal_location"` (`30,266` rows).
- **Deterministic, Leakage-Free Label Construction (Read-Only Diagnostic Preview):**
  - Splitting chronologically across 105 weeks with 7-day embargoes (`Train`: first 70 weeks `< 2025-05-01`; `Validation`: 16 weeks `2025-05-08` to `2025-08-31`; `Test`: 17 weeks `>= 2025-09-08`):
  - **Training-Only 80th Percentile Threshold ($\tau_{\text{train}} = 13.0$ events/week):** Positive class (`high_activity = 1`) rate = **`21.50%`** (Train), **`16.56%`** (Validation), **`23.97%`** (Test).
  - **Training-Only 85th Percentile Threshold ($\tau_{\text{train}} = 14.0$ events/week):** Positive class (`high_activity = 1`) rate = **`17.89%`** (Train), **`14.06%`** (Validation), **`19.26%`** (Test).
  - *Crucial Anti-Leakage Rule Confirmed:* Threshold $\tau_{\text{train}}$ is computed strictly from training-period counts only—never from validation or test periods—and no labels are ever randomly assigned.
- **Classification Conclusion (Prototype Track):** **FEASIBLE (WITH PROTOTYPE-SYNTHETIC DISCLOSURE).**

#### B. Regression Target (`future_7d_withdrawal_count`) Audit
- **Required Date Column:** `event_timestamp` (validated 100% parseable, 0 future dates).
- **Required Geographic Identifier:** Normalized `district` (40 active districts).
- **Event Inclusion Criteria:** Exact duplicates removed (179 rows) + `is_withdrawal_related == True` (`~35,900` unique withdrawal-related events).
- **Aggregation Method:** Cross-join `(40 canonical districts × reference_date t)` so every district-window with zero events is explicitly recorded as **`0`** (preventing survivorship bias from dropping quiet districts!).
- **Observed Count Distribution (Read-Only Diagnostic across 40 districts × 105 weeks = 4,200 district-weeks):**
  - Zero-event district-week rate: **`1.52%`**
  - Mean weekly withdrawal count per district: **`8.582`**
  - Variance of weekly withdrawal count per district: **`36.592`**
  - **Overdispersion Ratio ($\text{Var}/\text{Mean} = 4.26 > 1$):** Confirms realistic overdispersed count behavior—directly justifying Phase 4 comparison of **Poisson GLM** against **Random Forest**, **XGBoost (`count:poisson` / `reg:tweedie`)**, and simple historical baselines.
- **Incomplete Reporting Limitation:** Even in operational deployments matching this schema, observed counts reflect *reported* events subject to reporting delay (`complaint_reported_timestamp - event_timestamp`, missing in 2.51% of prototype rows) and regional under-reporting bias.
- **Regression Conclusion (Prototype Track):** **FEASIBLE (WITH PROTOTYPE-SYNTHETIC DISCLOSURE).**

---

## 3. Master Target Feasibility Conclusion Table

| Data Track | `high_activity` (Classification) | `future_7d_withdrawal_count` (Regression) | Overall Decision & Guidance for Phase 3 |
| :--- | :--- | :--- | :--- |
| **Public Real Indian Sources (NCRB / OGD / RBI / I4C Public)** | **Not Feasible** | **Not Feasible** | Cannot train 7-day models on annual aggregate tables; retain only for macro context & bank/LGD reference lookups. |
| **Real Chicago Open Data (`DECEPTIVE PRACTICE`, 2023–2024)** | **Feasible with Limitations** | **Feasible with Limitations** | Optional real-world spatiotemporal stress-test only (U.S. districts; no bank/amount features; 59% zero weeks on 4.6% ATM/Bank subset). |
| **Synthetic Indian Prototype (`2024–2025`, 40 Districts)** | **Feasible (Prototype Mode)** | **Feasible (Prototype Mode)** | **Primary Phase 3–7 software development & demonstration dataset**, strictly labeled as synthetic until an authorized institutional/SIH real dataset is supplied. |
| **Authorized Institutional / SIH Dataset (Future Drop-In)** | **Feasible (Target Production Mode)** | **Feasible (Target Production Mode)** | Identical canonical schema; immediately replaces synthetic file when institutional access is granted. |
