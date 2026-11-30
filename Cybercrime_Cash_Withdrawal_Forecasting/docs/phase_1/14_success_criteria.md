# 14. Measurable Project Success Criteria — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Principle on Performance Targets

In accordance with sound ML engineering practice, **we do NOT set arbitrary numerical accuracy, F1, or $R^2$ targets before inspecting the actual dataset** in Phase 2. Real-world predictability depends on dataset signal-to-noise ratio, geographic granularity, reporting consistency, and class balance. Instead, success is defined by **rigorous engineering verifiability, leakage-free methodology, measurable improvement (or honest comparison) against simple baselines, spatial transparency, and operational readiness**.

---

## 2. Measurable Success Criteria Matrix

| Criterion ID | Success Area | Measurable Verification Standard | Target Phase | Verification Method |
| :--- | :--- | :--- | :---: | :--- |
| **SC-01** | **Dataset Validation Works Correctly** | Automated validation pipeline accurately verifies required schema, date parsing, geographic standardization rate, `location_type` tagging, `is_withdrawal_related` filtering, missingness thresholds, duplicate detection, and **blocks 100% of synthetic test files containing prohibited PII patterns** (phone, email, Aadhaar/PAN, account numbers). | Phase 2 | Automated unit tests with valid, malformed, and PII-contaminated test CSVs. |
| **SC-02** | **Leakage-Free Feature Construction** | Point-in-time feature builder passes 100% of anti-leakage assertions: `max(feature_ts) <= t < min(target_ts)`, 7-day embargo gaps preserved across Train/Val/Test, all encoders/scalers/imputers and $\tau_{\text{train}}$ fit strictly on Train, and target-shuffle sanity test collapses validation skill to random chance. | Phase 3 | Automated anti-leakage test suite + target-shuffle check. |
| **SC-03** | **Supervised Classification & Regression Pipelines Train Reproducibly** | End-to-end training scripts reproducibly train all candidate classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost if appropriate) for `high_activity` and all candidate regressors (Linear Baseline, Decision Tree, Poisson Regression, Random Forest, XGBoost if appropriate) for `future_7d_withdrawal_count`, serializing versioned bundles cleanly via Joblib with fixed random seeds. | Phase 4 | Reproducible CLI training run producing identical deterministic metrics across repeated executions. |
| **SC-04** | **Models Evaluated Rigorously Against Simple Baselines** | Every classification and regression model is benchmarked on identical untouched chronological Validation and Test splits against naive baselines (Majority Dummy, Historical Mean, Previous-7d Persistence, 4-Week Moving Average) across PR-AUC, ROC-AUC, Precision, Recall, F1, Precision@K, Recall@K, MAE, RMSE, MSE, and Poisson Deviance. Final selected models either demonstrably outperform naive baselines or transparently document why a simpler baseline/linear model is retained. | Phase 5 | Logged evaluation report & comparison tables verified on locked Test split. |
| **SC-05** | **Forecasts Aggregated by Supported Geographic Units** | Inference engine produces deterministic area-wise probability and count forecasts aggregated strictly at the geographic granularity verified in the dataset (e.g., standardized LGD Districts or Cities), with zero unsupported ATM/street-level over-claiming. | Phase 6 | Output schema inspection and geographic join integrity checks (100% valid geo keys). |
| **SC-06** | **Interactive Geographic Visualization Works** | Streamlit + Folium + Plotly dashboard renders responsive, error-free historical maps and forecast maps for supported regions, supporting region/horizon filtering, area hover/drill-down cards, and visual distinction between historical and predicted layers. | Phase 7 | Manual & scripted UI walkthrough across all 8 dashboard modules. |
| **SC-07** | **Results Surface Uncertainty, Explainability & Limitations** | Every geographic forecast entry displays validation error/uncertainty context, sparse-history warning flags (when triggered), top local feature drivers (SHAP/coefficients), `location_type` disclosure, and a prominent Synthetic Prototype notice whenever synthetic data is active. | Phases 6–7 | Checklist inspection of UI forecast views and exported reports. |
| **SC-08** | **Reports Clearly Distinguish Actual vs. Predicted Values** | Generated Actionable-Intelligence Reports (HTML/PDF/Markdown + CSV) present separate, clearly labeled sections/columns for *Observed Historical Activity*, *Model-Predicted Future Activity*, *Model Uncertainty*, and *Verification Status* ("Unverified Analytical Lead"), alongside the mandatory human-verification disclaimer. | Phase 7 | Structured audit of generated report outputs across multiple regions/horizons. |
| **SC-09** | **Application Access Is Controlled & Audited** | Authentication enforces salted password hashing and role-based access control (`Investigator`, `Intelligence Analyst`, `Administrator`); unauthorized role actions (e.g., Investigator attempting dataset upload or Admin page access) are blocked server-side, and logins, uploads, forecasts, and exports are logged in SQLite `audit_logs`. | Phases 7–8 | Role-permission security test matrix + audit log verification. |
| **SC-10** | **Architectural Modularity & SIH Demo Readiness** | Codebase passes linting/tests cleanly, separates offline training from online inference, includes complete phase documentation, and can switch cleanly between a documented synthetic prototype dataset and an authorized SIH evaluation dataset via schema configuration alone. | Phase 8 | End-to-end integration test + clean drop-in dataset swap test. |

---

## 3. Phase 1 Completion Acceptance Criteria

Phase 1 itself is considered complete when:
- All 14 technical design documents (`01` through `14`), 3 research documents (`literature_review.md`, `reference_sources.md`, `dataset_source_research.md`), 2 Mermaid architecture/workflow diagrams (`system_architecture.mmd`, `ml_workflow.mmd`), `README.md`, and the comprehensive Phase 1 Completion Report are created and internally consistent.
- Zero models have been prematurely trained, zero website code has been prematurely implemented, zero fake datasets or fake metrics have been fabricated, and every citation/data source is real and verified.
- All open assumptions, dataset availability limitations, and Phase 2 prerequisites are transparently documented for review.
