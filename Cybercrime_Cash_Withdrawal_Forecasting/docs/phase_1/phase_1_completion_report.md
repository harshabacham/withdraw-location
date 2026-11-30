# Phase 1 Completion Report — SIH 2026 (SIH26184)
## Cybercrime Cash-Withdrawal Location Forecasting

**Problem ID:** SIH26184  
**Phase Completed:** Phase 1 — Problem Understanding & Research  
**Status:** Complete — Ready for Review Prior to Phase 2  

---

## 1. Problem Understanding

Financial cybercrimes typically occur remotely via digital channels, but physical cash-out operations (ATM withdrawals, bank branch counters, AePS/Banking Correspondent outlets, and mule-account networks) leave observable **spatiotemporal, financial, and banking footprints** in historical complaint metadata.

SIH26184 tasks our team with estimating likely geographic withdrawal clusters from cybercrime complaint metadata (time, amount, bank, and geography) using a **supervised machine learning prototype**, geographic feature engineering, model evaluation, and actionable-intelligence reporting.

**Critical Location Distinction Established:**
1. **Cybercrime Complaint Location** (where the victim resides or filed the complaint) $\neq$ withdrawal location.
2. **Reported Transaction Location** (initial digital transfer/branch/POS metadata) $\neq$ physical cash-out location.
3. **Reported Cash-Withdrawal Location** (area indicated in enriched complaint/bank dispute logs) = primary target proxy when available.
4. **Verified Cash-Withdrawal Location** (forensically confirmed via bank switch logs/ATM terminal IDs/CCTV) = gold standard, rarely present in preliminary complaint metadata.

The system strictly matches its forecast precision to the geographic unit supported by the dataset (e.g., District or City) and **never** claims ATM-level prediction without verified terminal-level data, nor treats every cybercrime complaint as a cash withdrawal. *(Details: `docs/phase_1/01_problem_understanding.md`.)*

---

## 2. Final Project Objectives

Eleven structured objectives were formalized across Phases 2–8:
1. Analyze and validate historical cybercrime complaint metadata.
2. Identify temporal patterns (daily/weekly cycles, lags, bursts, reporting delays).
3. Identify geographic concentration and persistence patterns.
4. Analyze relationships among transaction amount, bank metadata, and geography.
5. Develop supervised classification models (`high_activity`).
6. Develop supervised regression models (`future_7d_withdrawal_count`).
7. Operationalize point-in-time future activity forecasting.
8. Rank and identify geographic areas with potentially elevated activity.
9. Rigorously evaluate and compare models against simple historical baselines.
10. Present separated observed vs. predicted results on an interactive geographic dashboard.
11. Generate auditable, uncertainty-aware actionable-intelligence reports.

*(Details: `docs/phase_1/02_project_objectives.md`.)*

---

## 3. Defined Supervised ML Problem

Forecasting future geographic withdrawal activity is formulated as a **dual supervised learning problem** over geographic-temporal panel snapshots `(geo_unit, reference_date t)`:
- **Prediction Unit:** **District-level** (mapped to official LGD codes) or **City-level** as the primary candidate—finalized strictly after Phase 2 dataset inspection. Coarse spatial grids (H3 / equal-area cells) are considered only if verified withdrawal coordinates exist.
- **Forecast Horizon:** **7 days** (`(t, t + 7]`) as the initial prototype, with a parameterized horizon architecture supporting future expansion (e.g., 14 or 30 days).
- **Unsupervised Scope Boundary:** K-Means and DBSCAN are **excluded** as primary forecasting models because they cannot directly predict future time-window outcomes or be benchmarked on out-of-time forecasting accuracy.

*(Details: `docs/phase_1/03_supervised_ml_approach.md`.)*

---

## 4. Classification Target

- **Target Variable:** `high_activity` $\in \{0, 1\}$ (`1` = High reported activity; `0` = Low reported activity).
- **Derivation:** Deterministically derived from actual observed future 7-day counts: `1` if `future_7d_withdrawal_count >= τ_train`, else `0`.
- **Anti-Leakage Rule:** Threshold $\tau_{\text{train}}$ (e.g., training-period upper percentile with minimum count floor) is computed **strictly from training-period counts only**, then applied unchanged to validation and test splits.

---

## 5. Regression Target

- **Target Variable:** `future_7d_withdrawal_count` $\in \mathbb{Z}_{\ge 0}$ (total validated withdrawal-relevant reported events in `geo_unit` during `(t, t + 7]`).
- **Interpretation:** Continuous expected-count estimate accompanied by validation error bands—never a guaranteed future incident count.
- **Count Modeling:** Poisson Regression (and count-native tree objectives) are explicitly planned to guarantee non-negative count predictions and handle right-skewed count distributions (with overdispersion checks in Phase 4).

---

## 6. Input Feature Plan

Twenty-seven structured specifications across four feature groups—all computed strictly point-in-time ($\text{event\_timestamp} \le t$):
- **Temporal Features:** Calendar encodings (`day_of_week`, `month`, `is_weekend`), cyclical peak hour, time-of-day bucket shares, trailing 7d/14d/30d counts, weekly lags (`lag_1w`, `lag_2w`, `lag_4w`), rolling 4-week mean/std, and momentum ratio.
- **Transaction Features:** Median/mean/max/total reported amounts (winsorized on train quantiles, `log1p`), amount-bracket shares, and deduplicated transaction counts.
- **Banking Features:** Unique active banks, RBI bank-category shares, top-bank count, bank concentration index (HHI), and trailing regional bank activity rate.
- **Geographic Features:** Standardized state/district/city codes, expanding historical area mean ($\le t$), non-zero active-week rate, parent state activity & area share, spatial neighbor lags (if polygons available), and authorized centroids (conditional).
- **Strictly Prohibited Inputs:** Complaint IDs, account/card numbers, names, phone numbers, Aadhaar/PAN, residential addresses, and any post-$t$ future information.

*(Details: `docs/phase_1/04_feature_specification.md`.)*

---

## 7. Algorithm Comparison Plan

No model is prematurely declared best before Phase 5 empirical evaluation. Candidate algorithms cover interpretable baselines through regularized ensembles:
- **Classification:** Logistic Regression (linear calibrated baseline), Decision Tree Classifier (rule baseline), Random Forest Classifier (bagging ensemble), and XGBoost Classifier (gradient boosting candidate, if dataset size supports it).
- **Regression:** Linear/Ridge Regression (simple baseline), Decision Tree Regressor (non-linear baseline), **Poisson Regression GLM** (count-specialized linear model), Random Forest Regressor (robust ensemble), and XGBoost Regressor (`count:poisson` / `reg:tweedie` candidate, if appropriate).
- **35 Supervised ML Concepts** are defined and mapped across all 8 project phases.

*(Details: `docs/phase_1/05_algorithm_research.md` and `docs/phase_1/06_ml_concepts_checklist.md`.)*

---

## 8. Dataset Requirements & Source Research Findings

- **Minimum Requirements:** Standardized timestamp, State, District/City, explicit `location_type`, withdrawal-relevance tag (`is_withdrawal_related`), plus recommended `transaction_amount`, `bank_id`/`bank_category`, and `withdrawal_channel`. At least **12 continuous months** (24+ recommended) and **~5,000–10,000+ validated withdrawal-relevant records** across active geographic units to support chronological Train/Val/Test splits with embargo gaps.
- **Public Availability Finding:** Legitimate public Indian sources (NCRB *Crime in India*, `data.gov.in`, RBI Annual Reports, I4C/NCRP public portals) provide **macro aggregate statistics only**—none publicly release granular event-level records linking timestamp, amount, bank, and physical cash-withdrawal district due to investigative confidentiality and privacy law. International public portals (Chicago Data Portal, NYC Open Data, UK Police Data) provide geocoded street crime (not Indian bank cash-outs), and academic simulators (PaySim) provide synthetic mobile-money transactions without Indian district geography.
- **Phase 2 Strategy:** Design the ingestion pipeline for **real authorized institutional/SIH datasets** while preparing a **transparently documented, domain-grounded synthetic dataset generator** strictly for software pipeline verification (with mandatory UI/report prototype disclosures).

*(Details: `docs/phase_1/07_dataset_requirements.md` and `research/phase_1/dataset_source_research.md`.)*

---

## 9. Validation & Anti-Leakage Strategy

- **Strict Chronological Splitting:** Training (~60–70%) $\rightarrow$ **7-day Embargo Gap** $\rightarrow$ Validation (~15–20%) $\rightarrow$ **7-day Embargo Gap** $\rightarrow$ **Locked Test (~15–20%)** (exact calendar dates set in Phase 2).
- **Zero Random Splitting:** Eliminates temporal look-ahead leakage and autocorrelation illusion.
- **Expanding-Window Chronological CV:** Used inside Train+Val for hyperparameter tuning.
- **Fit-on-Train Encapsulation:** All imputers, scalers, encoders, winsorizers, and $\tau_{\text{train}}$ are fit strictly on training folds inside Scikit-learn `Pipeline`s.
- **Automated Verification:** Unit assertions + target-shuffle sanity check verify zero leakage before finalizing Phase 5 results.

*(Details: `docs/phase_1/08_data_leakage_and_validation.md`.)*

---

## 10. Evaluation Strategy

- **Classification Metrics:** Primary: **PR-AUC**, **ROC-AUC**, **Precision**, **Recall**, **F1-Score**, **Precision@K**, **Recall@K**; Diagnostics: **Confusion Matrix**, **Brier Score / Calibration**; Secondary contextual reference only: **Accuracy** (explicitly noting accuracy's distortion under class imbalance).
- **Regression Metrics:** Primary: **MAE**, **RMSE**, **Mean Poisson Deviance**, **Top-K Activity Capture Rate**; Diagnostics: **MSE**, **$R^2$** (where meaningful).
- **Mandatory Simple Baselines:** Majority Dummy, Previous-7d Persistence (`Prev7d`), Historical Area Average (`HistMean`), and 4-Week Moving Average (`MA4W`).
- **Selection Rule:** Models must beat naive baselines on chronological validation folds, demonstrate fold stability, avoid overfitting, and favor interpretability/calibration on close ties. No arbitrary accuracy targets are set prior to dataset inspection.

*(Details: `docs/phase_1/09_evaluation_strategy.md`.)*

---

## 11. Geographic Forecasting Approach

- Canonical geographic normalization via India's Local Government Directory (**LGD**) codes and verified boundary GeoJSONs.
- Combines supervised classification probability $\hat{p}_{g,t}$, supervised expected count $\hat{c}_{g,t}$, baseline momentum delta, validation uncertainty bands, and local SHAP attributions into area-wise priority tiers.
- Enforces strict visual and textual separation among four epistemic states: **Historical Observed Activity**, **Model-Predicted Future Activity**, **Uncertainty & Limitations**, and **Verified Information**.

*(Details: `docs/phase_1/10_geographic_analysis_plan.md`.)*

---

## 12. Proposed Application Workflow & Dashboard

- **Three Authorized Roles:** Investigator, Intelligence Analyst, Administrator.
- **11-Step Workflow:** Authorized Login $\rightarrow$ Dataset Upload/Selection $\rightarrow$ Automated Validation & PII Gate $\rightarrow$ Historical Exploration $\rightarrow$ Region Selection $\rightarrow$ Horizon Selection $\rightarrow$ Supervised Model Inference $\rightarrow$ Ranked Activity View $\rightarrow$ Interactive Geo Maps $\rightarrow$ Model Evidence & Uncertainty Review $\rightarrow$ Actionable Intelligence Report Export.
- **8 Dashboard Modules:** Overview, Dataset Management, Historical Analysis, Geographic Analysis, Forecasting, Model Performance, Intelligence Reports, and Administration.

*(Details: `docs/phase_1/11_user_workflow.md`.)*

---

## 13. System Architecture

- **Stack:** Python, Pandas, NumPy, Scikit-learn, XGBoost (if appropriate), SHAP, Matplotlib, Seaborn, Plotly, Folium, Streamlit, Joblib (versioned model bundles), and SQLite (RBAC, dataset registry, run logs, immutable audit logs).
- **Decoupled Pipelines:** Distinct offline training/validation pipeline and online point-in-time inference pipeline documented in `docs/phase_1/12_system_architecture.md`, `diagrams/phase_1/system_architecture.mmd`, and `diagrams/phase_1/ml_workflow.mmd`.

---

## 14. Security, Privacy & Ethics

- Aligned with India's **DPDP Act 2023** and **NIST AI RMF 1.0**.
- Automated pre-ingestion PII rejection gate, CSV formula sanitization, salted password hashing, server-side RBAC, immutable SQLite audit logging, retention/purge policies, and small-cell geographic suppression.
- Explicit ethical guardrails: **zero individual suspect labeling**, transparent disclosure of **reporting bias** and **false-positive risks**, and mandatory **human-verification disclaimers** on every map and exported intelligence report.

*(Details: `docs/phase_1/13_security_and_ethics.md`.)*

---

## 15. Research References

All cited academic papers and official institutional sources were independently verified (no fabricated citations, authors, or DOIs), separating **directly relevant research** (Wheeler & Steenbeek 2021; Zhang et al. 2020; Zhang et al. 2023; Cesario et al. 2024; Osgood 2000; Chainey et al. 2008; Mohler et al. 2011; Dal Pozzolo et al. 2014; Lopez-Rojas et al. 2016; Xia et al. 2025; Roberts et al. 2017) from **foundational ML & governance background** (Breiman 2001; Chen & Guestrin 2016; Lundberg & Lee 2017; Davis & Goadrich 2006; Pedregosa et al. 2011; NIST AI RMF 1.0; DPDP Act 2023; I4C/NCRB/RBI/CERT-In). *(Details: `research/phase_1/literature_review.md` and `research/phase_1/reference_sources.md`.)*

---

## 16. Risks & Unresolved Questions

| Risk / Question ID | Description | Severity | Mitigation / Resolution Point |
| :--- | :--- | :---: | :--- |
| **RQ-01** | **Public Data Gap:** Real Indian event-level cybercrime cash-withdrawal metadata is not publicly downloadable due to confidentiality laws. | **High** | Confirm whether SIH/mentor supplies an authorized sample dataset in Phase 2; otherwise implement a clearly disclosed synthetic generator strictly for software verification while keeping ingestion schema-ready for real data. |
| **RQ-02** | **Location Field Ambiguity:** Real datasets may contain only `complaint_location` (victim city) rather than `reported_withdrawal_location`. | **High** | Enforce mandatory `location_type` validation tag in Phase 2 and surface explicit semantic caveats in every UI view and report. |
| **RQ-03** | **Severe Class Imbalance & Count Sparsity:** Small districts may have zero reported withdrawals in >85% of weeks. | **Medium** | Inspect actual sparsity in Phase 2; tune $\tau_{\text{train}}$ with a minimum count floor and evaluate Poisson/Tweedie + PR-AUC/Precision@K. |
| **RQ-04** | **Reporting Delay (Lag):** If complaints are filed days after withdrawal, forecasting based on `event_date` vs. `complaint_reported_date` differs operationally. | **Medium** | Inspect both timestamp columns in Phase 2; build point-in-time features using information *available* by reference date $t$. |
| **RQ-05** | **Concept Drift & Adversarial Shifts:** Fraud rings may abruptly shift districts or banks, degrading static historical patterns. | **Medium** | Include short-term momentum features, evaluate across multiple chronological CV folds, and document retraining cadence in Phase 6–8. |
| **RQ-06** | **Geographic Boundary Matching:** India's district boundaries periodically split/rename across states. | **Low–Medium** | Standardize against official LGD codes (`lgdirectory.gov.in`) and curated alias tables in Phase 2. |

---

## 17. Phase 2 Preparation Checklist

Before commencing **Phase 2 (Dataset Acquisition, Validation, Schema Enforcement & EDA)**, confirm the following readiness items:

- [ ] **Review & Sign-Off on Phase 1 Architecture:** Confirm approval of dual supervised targets (`high_activity` and `future_7d_withdrawal_count`), 7-day initial horizon, and District/City default unit.
- [ ] **Confirm Dataset Access Path:** Determine whether an authorized institutional/SIH dataset is available or whether Phase 2 will initialize with an ethically documented synthetic prototype dataset alongside the real-data ingestion contract.
- [ ] **Acquire Official Reference Tables:** Download/verify canonical India State & District lookup tables (LGD), district boundary GeoJSON polygons (for Folium choropleths), and official RBI bank category lookup lists.
- [ ] **Initialize Python Environment & Modular Skeleton:** Create isolated Python virtual environment (`requirements.txt` with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `seaborn`, `plotly`, `folium`, `streamlit`, `joblib`, `pytest`) and initialize the modular `src/`, `config/`, `data/`, and `tests/` directories.
- [ ] **Build Validation & PII Gate First:** Implement and unit-test the automated schema, date, geographic normalization, `location_type`, and PII-rejection validator before performing EDA or feature engineering.
- [ ] **Lock Chronological Boundaries Only After Data Inspection:** Inspect actual date span, missingness, class balance, and spatial sparsity in Phase 2 before fixing exact Train / Validation / Test dates and $\tau_{\text{train}}$ in Phase 3.
