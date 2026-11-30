# 11. Proposed Application Users, Roles & Functional Workflow — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Document Scope

This document defines the **target user personas, role-based permissions, end-to-end operational workflow, and functional dashboard modules** for the SIH26184 prototype. No web UI or application code is implemented in Phase 1; this specification governs Phases 6–7 implementation.

---

## 2. Authorized User Roles & Access Matrix

The application is strictly restricted to **authorized cybercrime personnel**—it is not a public-facing consumer portal.

### 2.1 Role Definitions
1. **Investigator** *(Primary Operational Consumer)*
   - **Profile:** Police cyber-cell officers, regional investigating officers, and field liaison personnel.
   - **Primary Goals:** Inspect prioritized geographic watchlists for their jurisdiction, compare historical vs. forecasted activity, understand why an area was flagged, and export clear intelligence briefings for supervisor review and banking liaison.
   - **Restrictions:** Cannot modify ML model hyperparameters, cannot delete datasets, and cannot alter user accounts or audit logs.

2. **Intelligence Analyst** *(Primary Analytical & Modeling Operator)*
   - **Profile:** Data analysts and crime intelligence specialists attached to state/national cybercrime coordination units (e.g., I4C / state cyber analytics teams).
   - **Primary Goals:** Upload and validate approved complaint metadata datasets, explore spatiotemporal/banking/amount distributions, configure forecasting horizons, trigger model inference/retraining (when authorized), audit model performance against baselines, inspect SHAP explanations, and compile multi-region intelligence reports.
   - **Restrictions:** Cannot manage user accounts, change RBAC policies, or erase system audit logs.

3. **Administrator** *(System Governance & Security Custodian)*
   - **Profile:** Institutional IT/security administrator overseeing prototype deployment.
   - **Primary Goals:** Provision and deactivate authorized accounts, assign roles, enforce dataset retention and purge schedules, monitor immutable audit logs, manage approved dataset repositories, and verify system health.
   - **Restrictions:** Follows least-privilege accountability—all administrative actions are logged with timestamps and actor IDs.

### 2.2 Role-Based Permission Matrix

| Capability / Module | Investigator | Intelligence Analyst | Administrator |
| :--- | :---: | :---: | :---: |
| Authorized Login & Session Management | Yes | Yes | Yes |
| View Overview Dashboard | Yes | Yes | Yes |
| Upload / Register Approved Datasets | No | Yes | Yes |
| Run Dataset Validation & Schema Checks | View Only | Yes | Yes |
| Explore Historical & Geographic Analysis | Yes (Scoped) | Yes (Full) | Yes |
| Run Supervised Forecasts (Inference) | Yes (Saved Models) | Yes | Yes |
| Trigger Model Retraining / Threshold Review | No | Yes | Yes |
| Inspect Model Performance & SHAP Evidence | View Summary | Full Diagnostic | Full Diagnostic |
| Generate & Export Intelligence Reports | Yes | Yes | Yes |
| Manage Users, Roles, Retention & Audit Logs | No | No | Yes |

---

## 3. End-to-End 11-Step User Workflow

The core user journey follows an auditable 11-step operational sequence:

1. **Authorized Login:** User authenticates with credentials; session enforces role permissions and logs sign-in event in SQLite audit trail.
2. **Upload or Select an Approved Dataset:** Analyst uploads a CSV/Parquet file (size/type-checked) or selects a previously approved, versioned dataset from the local registry (with explicit Real vs. Synthetic provenance tag).
3. **Validate the Dataset:** Automated validation gate checks required columns, timestamp integrity, geographic standardization rate, `location_type` declaration, `is_withdrawal_related` filter status, missingness thresholds, and **PII rejection scan**. Datasets failing PII or critical schema checks are blocked with actionable diagnostics.
4. **Explore Historical Activity:** User inspects historical observed complaint/withdrawal trends across time (daily/weekly/monthly, weekday/weekend, hour-of-day), transaction amount brackets, and bank categories.
5. **Select a Geographic Region:** User filters to national scope, specific state(s), or specific district(s)/city(ies) supported by the validated dataset.
6. **Select the Forecasting Horizon:** User selects a forecast reference date $t$ and forecasting horizon $H$ (default: **7 days**, architected for extensibility to 14- or 30-day horizons in later iterations).
7. **Run Classification and Regression Models:** System builds point-in-time features strictly $\le t$ (zero future leakage), loads serialized classification and regression pipelines (Joblib), and computes `high_activity` probabilities and `future_7d_withdrawal_count` estimates.
8. **View Predicted Activity:** User examines ranked area-wise forecast tables displaying predicted probability, priority tier, expected count, comparison against trailing 4-week historical average, and explicit uncertainty ranges.
9. **Explore Geographic Maps:** User switches between cleanly separated interactive Folium/Plotly map layers—*Historical Observed Activity* vs. *Model-Predicted Future Activity*—clicking regions to inspect breakdowns without ever conflating observed and predicted counts.
10. **Review Supporting Model Evidence and Uncertainty:** User audits top local feature drivers (SHAP/coefficient attributions), model validation performance vs. simple baselines (PR-AUC, Precision@K, MAE, RMSE), class-imbalance context, data-sparsity flags, and location-granularity limitations.
11. **Generate an Intelligence Report:** User compiles a timestamped, exportable Actionable-Intelligence Report (PDF/HTML/Markdown/CSV) containing prioritized geographic leads, supporting evidence, model provenance, uncertainty caveats, and mandatory human-verification disclaimers. Export event is written to the audit log.

---

## 4. Functional Dashboard Modules Specification

The Streamlit prototype will be organized into **8 clean functional pages/modules**:

### Module 1: Overview
- Executive KPI summary cards strictly labeled as *Historical Observed* vs. *Latest Forecast* (total validated records, active geographic units, current forecast window, number of Tier-1 elevated-watch areas, active model version).
- Data provenance banner (clearly stating dataset source, `location_type`, and Synthetic Prototype notice if applicable).
- Quick-action links to latest forecast run and recent intelligence reports.

### Module 2: Dataset Management
- Upload approved dataset interface (with file-type/size validation and drag-and-drop schema preview).
- Automated Dataset Validation Dashboard: schema checklist, PII scan pass/fail status, geographic mapping coverage %, missing-value breakdown, and duplicate audit.
- Versioned registry of validated datasets (metadata stored in SQLite) with ability to activate a dataset for analysis or purge expired records (Admin).

### Module 3: Historical Analysis
- **Temporal Trends:** Weekly/daily volume lines, day-of-week & hour-of-day heatmaps, monthly seasonality, and reporting-lag histograms (if reported timestamp exists).
- **Transaction Analysis:** Amount distribution histograms (log-scale), amount-bracket shares, and regional median/max amount comparisons.
- **Banking Analysis:** Top bank categories, bank concentration (HHI) trends, and channel mix—all strictly labeled as *Observed Historical Metadata*.

### Module 4: Geographic Analysis
- Interactive Folium choropleth / aggregated spatial map of **Historical Observed Activity** by supported geographic unit (District / City / State).
- Spatial concentration statistics (e.g., Top-10 districts' share of historical reports) and temporal persistence plots.
- Drill-down panel comparing a selected district against its parent state average.

### Module 5: Forecasting
- Interactive controls: Reference Date ($t$), Forecast Horizon ($H$, default 7 days), Region Filter, Model Pair Selector (e.g., Random Forest / Logistic / Poisson / XGBoost), and Top-$K$ Watchlist Cutoff.
- **Ranked Forecast Table:** Displays `geo_unit`, `historical_prev_7d`, `ma4w_baseline`, `predicted_high_activity_prob`, `priority_tier`, `predicted_7d_count`, `uncertainty_band`, and `verification_status` ("Unverified Analytical Lead").
- **Forecast Map Layer:** Dedicated interactive Folium map of predicted probabilities and expected counts, visually distinct from Historical maps.
- **Area Evidence Drawer:** Clicking any forecasted area reveals local SHAP / feature-contribution bars and low-sample uncertainty alerts.

### Module 6: Model Performance
- Chronological split summary (Train / Embargo / Validation / Embargo / Test date boundaries & training threshold $\tau_{\text{train}}$).
- **Classification Benchmark Table & Plots:** Side-by-side comparison of Logistic Regression, Decision Tree, Random Forest, XGBoost vs. Naive Baselines on PR-AUC, ROC-AUC, Precision, Recall, F1, Precision@K, Recall@K, plus Confusion Matrix and Calibration curve.
- **Regression Benchmark Table & Plots:** Side-by-side comparison of Linear Baseline, Decision Tree, Poisson GLM, Random Forest, XGBoost vs. Historical Mean / Prev-7d / MA4W Baselines on MAE, RMSE, MSE, Poisson Deviance, and $R^2$, plus Predicted-vs-Actual scatter and residual diagnostics.
- Global Feature Importance & SHAP summary plots.

### Module 7: Intelligence Reports
- Report builder allowing users to select a completed forecast run, target region(s), Top-$K$ leads to include, and analyst contextual notes.
- Live preview ensuring mandatory sections are always present:
  1. Executive Summary & Forecast Window.
  2. Dataset Provenance, Location-Type Definition & Real/Synthetic Disclosure.
  3. Prioritized Geographic Watchlist (clearly separating *Historical Observed* vs. *Model-Predicted* columns).
  4. Top Supporting Model Drivers (Explainability).
  5. Model Validation Performance vs. Baselines.
  6. Uncertainty, Reporting Bias & Mandatory Human-Verification Disclaimer.
- Export buttons (HTML/PDF/Markdown + CSV watchlist) with automatic audit logging.

### Module 8: Administration
- User & Role Management (create/disable accounts, assign Investigator/Analyst/Admin roles with hashed passwords).
- Immutable Audit Log viewer (searchable/filterable log of logins, uploads, validation failures, forecast runs, retraining jobs, and report exports).
- Data Retention Policy controls (auto-expiry/purge of uploaded datasets and temporary artifacts) and system configuration panel.
