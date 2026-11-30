# 08 — Forecast Uncertainty & Calibration Analysis
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Methodology Overview (Strictly Validation-Calibrated, Test-Audited)

Every uncertainty interval and calibration metric in Phase 6 is computed via `src/forecasting/forecast_uncertainty.py`, strictly calibrated on the **Phase 3 Validation Split (`2025-05-11` to `2025-08-31`, `n = 680`)**, and audited read-only on the **Locked Test Split (`2025-09-14` to `2025-12-21`, `n = 600`)**. Uncertainty bounds are kept cleanly separate from raw point predictions.

- **Artifacts:**
  - `outputs/phase_6/validation/uncertainty_report.json`
  - `outputs/phase_6/validation/district_uncertainty_estimates.csv`
  - `outputs/phase_6/visualizations/10_calibration_and_interval_coverage.png`

---

## 2. Regression Prediction Intervals

### 2.1 Global Split-Conformal Prediction Intervals (Primary Method)
Using finite-sample split-conformal calibration on absolute Validation residuals `|y_val - y_hat_val|`:
- **80% Conformal Half-Width (`q_0.80`):** **`±4.6246` events/7d** (lower bound clipped at `0.0`; raw point forecast unchanged)
- **90% Conformal Half-Width (`q_0.90`):** **`±6.6210` events/7d** (lower bound clipped at `0.0`)

### 2.2 Regime-Stratified Asymmetric Residual Intervals (Secondary Heteroscedasticity-Aware Check)
Because count variance increases with expected volume, Validation signed residuals `(y_val - y_hat_val)` were stratified across predicted-count tertiles (`<= 6.34`, `(6.34, 9.86]`, `> 9.86`):

| Predicted-Count Regime Band | Validation `n` | Signed Residual `q10` | Signed Residual `q50` | Signed Residual `q90` | Abs Residual `q80` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Low (`<= 6.34`) | 227 | -3.50 | -0.74 | +3.25 | 3.51 |
| Medium (`6.34 .. 9.86`) | 226 | -4.15 | -0.76 | +4.40 | 4.32 |
| High (`> 9.86`) | 227 | -6.86 | -1.28 | +6.75 | 7.07 |

### 2.3 Empirical Coverage Audit (Validation vs. Locked Test)

| Interval Method | Nominal Target | Validation Coverage (`n=680`) | Locked Test Coverage (`n=600`) | Mean Test Width |
| :--- | :---: | :---: | :---: | :---: |
| Global Split-Conformal 80% | 80.0% | 80.29% | **73.33%** | 9.17 events |
| Global Split-Conformal 90% | 90.0% | 90.29% | **87.00%** | 12.66 events |
| Regime-Stratified Asymmetric 80% | 80.0% | ~80.0% | **75.67%** | Adaptive |

**Honest Coverage Finding:** Because the autumn/winter Locked Test period includes seasonal/festive variance spikes compared to the summer Validation period, split-conformal intervals experience modest under-coverage (`73.3%` vs. `80%` nominal; `87.0%` vs. `90%` nominal). The regime-stratified interval partially recovers coverage (`75.7%`). Analysts should therefore treat the **90% conformal interval (`±6.62` events)** as a conservative planning range during peak periods.

---

## 3. Classification Probability Calibration & Uncertainty

- **Validation (`n=680`):** Brier Score = **`0.1073`**, 10-bin Expected Calibration Error (ECE) = **`0.0603`**.
- **Locked Test (`n=600`):** Brier Score = **`0.1275`**, 10-bin Expected Calibration Error (ECE) = **`0.0478`**.
- **Validation Coarse Probability Band Reliability Lookup:**

| Predicted Probability Band | Validation `n` | Observed Empirical High-Activity Rate | Wilson 95% Binomial CI |
| :--- | :---: | :---: | :---: |
| `0.00 – 0.15` | 342 | 2.34% | [1.19%, 4.55%] |
| `0.15 – 0.30` | 151 | 20.53% | [14.86%, 27.67%] |
| `0.30 – 0.45` | 87 | 22.99% | [15.40%, 32.86%] |
| `0.45 – 0.65` | 51 | 37.25% | [25.32%, 50.98%] |
| `0.65 – 1.00` | 49 | 71.43% | [57.59%, 82.15%] |

- **Prospective Borderline Districts (`within ±0.10 of th=0.42`):** **6 districts** (`Chennai 0.4731`, `Jaipur 0.4398`, `South Delhi 0.4144`, `Pune 0.4081`, `Rangareddy 0.3513`, `West Delhi 0.3344`).
- **Mandatory Caveat:** Predicted probability is a model score estimating statistical likelihood under historical patterns—**NOT** a guaranteed calibrated certainty and **NEVER** proof of criminal activity.
