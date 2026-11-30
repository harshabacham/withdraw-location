# Limitations, Responsible-Use Governance & Future Scope — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Known Technical & Data Limitations (Disclosed Honestly)

1. **Synthetic Primary Dataset:** The 45,047-row Indian cybercrime metadata file (`synthetic_india_cybercrime_withdrawals_2024_2025.csv`) is explicitly synthetic. Metrics achieved on synthetic data validate pipeline correctness and anti-leakage methodology, NOT real-world law-enforcement operational accuracy.
2. **District-Centroid Geographic Precision:** Coordinates represent administrative district centroids (`coordinate_precision_level = "district_administrative_centroid"`), not street-level ATM kiosks, bank branches, or official polygon boundaries.
3. **Stationary Baseline Parity in Regression:** On the summer 2025 Validation split, `baseline_expanding_mean` (`Val MAE 3.0735`) slightly outperformed `xgboost_regressor_tuned` (`Val MAE 3.1689`) due to strong structural district persistence in the synthetic series, although `xgboost_regressor_tuned` won 5-fold expanding temporal CV (`3.3167` vs `3.3620`).
4. **Conformal Coverage Shift Under Seasonality:** Split-conformal 80% intervals calibrated on summer Validation (`80.3%` coverage) achieved `73.3%` empirical coverage on the Q4 Locked Test split because holiday-quarter volumes rose (`Test mean 9.49` vs `Val mean 8.28`, positive prevalence `25.17%` vs `16.62%`).
5. **Runtime Environment Separation:** The active Node.js web preview container does not ship Python ML packages (`scikit-learn`, `xgboost`, `pandas`, `joblib`), and workspace restoration omitted `models/final/`, `outputs/phase_5/`, `docs/phase_4/`, and `docs/phase_5/`. Re-running full offline model training or live `.joblib` inference requires installing `Cybercrime_Cash_Withdrawal_Forecasting/requirements.txt` in a Python 3.11+ ML environment.

---

## 2. Responsible-Use & Ethical Governance Commitments

- **Historical Reporting Patterns Only:** Predictions estimate statistical likelihoods of future reported withdrawal clusters based on historical complaint metadata; they do NOT identify confirmed future criminal acts.
- **Zero Individual Profiling:** The system operates exclusively on aggregated district-week counts and never scores, flags, or identifies any individual person.
- **Zero PII & Small-Count Protection:** Zero personal identifiers exist in any dataset or API response, and observed 7-day district counts `< 5` are masked (`null` in JSON, `<5 (suppressed)` in UI, CSV, Markdown, and PDF reports).
- **No Unvalidated Composite Risk Scores:** Classification probabilities and regression event counts remain strictly separate so analysts can inspect both signals and transparent model disagreements (`7` flagged districts).
- **Human-in-the-Loop Mandate:** All dashboard outputs and exported briefings are decision-support aids requiring verification against authorized live NCRP/I4C intake records prior to operational action.

---

## 3. Future Scope

1. **Authorized Institutional Data Onboarding:** Retrain and recalibrate pipelines on de-identified NCRP/I4C historical complaint feeds inside a secure government enclave (retaining the exact 7-day embargo, train-only preprocessing, and locked-test protocols).
2. **Official Polygon Boundaries & External Covariates:** Replace centroid markers with official Survey of India / Census district GeoJSON polygons and integrate RBI ATM/bank-branch density and digital payment volume covariates.
3. **Adaptive Conformal Inference (ACI):** Upgrade static split-conformal quantiles to online rolling adaptive conformal intervals to maintain target 80%/90% coverage across seasonal surges.
4. **Multi-Agency RBAC & Audit Trails:** Add authenticated role-based access control (state cyber cells vs. national I4C analysts), immutable audit logs, and automated scheduled weekly re-scoring jobs.
