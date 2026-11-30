# 02. Project Objectives — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Purpose of This Document

This document translates the SIH26184 problem statement into **11 concrete, measurable project objectives**. For each objective, we explicitly define:
- **What it means** in technical and domain terms.
- **Why it is required** for investigative value and scientific rigor.
- **How we will achieve it** across the eight-phase engineering lifecycle.
- **What output we expect** as a verifiable deliverable.

---

## 2. Detailed Project Objectives

### Objective 1: Analyze Historical Cybercrime Complaint Data
- **What It Means:** Perform systematic Exploratory Data Analysis (EDA), schema profiling, data quality auditing, missing-value assessment, and semantic verification (distinguishing complaint vs. transaction vs. reported withdrawal locations and filtering withdrawal-relevant events).
- **Why It Is Required:** Machine learning models built on uninspected complaint logs fail silently due to mixed event types, misspelled geographic entities, extreme outliers, and semantic confusion between victim location and withdrawal location.
- **How We Will Achieve It:** Build reusable Python/Pandas validation and profiling modules in Phases 2–3 to compute record counts, date ranges, missingness tables, duplicate checks, location-type flags, and standardized geographic vocabularies (mapped to official state/district/city codes).
- **Expected Output:** A validated, cleaned, schema-compliant historical dataset, an automated Data Quality & Schema Validation Report, and documented EDA notebooks/summaries.

### Objective 2: Identify Temporal Patterns in Reported Cash-Withdrawal Activity
- **What It Means:** Quantify time-based dynamics in reported withdrawal events, including day-of-week cycles, weekend vs. weekday shifts, hour-of-day distributions, monthly/seasonal trends, reporting lags, and short-term burst persistence (autocorrelation across consecutive 7-day windows).
- **Why It Is Required:** Future forecasting relies on whether past temporal behavior informs upcoming activity. Understanding temporal patterns also guides the design of lag windows, rolling averages, and chronological train/validation/test cut-offs.
- **How We Will Achieve It:** Aggregate validated historical records into daily and 7-day time series, run time-series decomposition and autocorrelation analyses, and visualize distributions across calendar dimensions using Matplotlib, Seaborn, and Plotly.
- **Expected Output:** Temporal trend charts, calendar heatmaps, autocorrelation diagnostics, and finalized temporal lag/window specifications for feature engineering.

### Objective 3: Identify Geographic Patterns
- **What It Means:** Examine the spatial distribution of historical reported withdrawal events across supported geographic units (states, districts, cities, or justified spatial grids), measuring concentration (e.g., top-K share), persistence over time, and geographic shift patterns.
- **Why It Is Required:** Determining whether reported activity is heavily concentrated in a small subset of regions or broadly dispersed directly informs the choice of geographic prediction unit, class-imbalance handling, and spatial feature engineering.
- **How We Will Achieve It:** Standardize geographic identifiers, aggregate historical event counts per geographic unit across rolling time windows, calculate spatial persistence metrics, and render choropleth or marker-aggregated geographic summaries using Folium/Plotly.
- **Expected Output:** Historical geographic distribution summaries, spatial concentration statistics, confirmed prediction-unit granularity, and historical baseline maps (explicitly labeled as *observed historical data*).

### Objective 4: Analyze Relationships Between Transaction Amount, Bank, and Geographic Information
- **What It Means:** Investigate multivariate patterns connecting financial attributes (transaction amount ranges, sum, max, frequency), banking metadata (bank identifier, bank category—public/private/payment/cooperative), and geographic regions.
- **Why It Is Required:** Operational intelligence often lies in interactions—for example, whether certain regions show clusters of structured ATM-sized withdrawals or disproportionate reports linked to specific bank categories. These analyses validate whether transaction and banking features add predictive signal beyond raw past counts.
- **How We Will Achieve It:** Compute cross-tabulations, stratified distributions, bank concentration indices (e.g., Herfindahl-Hirschman concentration or top-bank share per area-window), and statistical association summaries during EDA and feature selection (Phases 2–3).
- **Expected Output:** Multivariate EDA visualizations, correlation/association summaries, and evidence-backed feature selection decisions for transaction and banking variables.

### Objective 5: Develop Supervised Classification Models
- **What It Means:** Formulate, train, and tune supervised binary classification models to predict `high_activity` (`1` = High reported activity, `0` = Low reported activity) for each geographic area over a future forecast horizon (initially 7 days), using strictly leakage-free historical features and training-period-only thresholds.
- **Why It Is Required:** Investigators often need an immediate, calibrated risk signal ("Which districts are most likely to experience elevated cash-withdrawal activity next week?") to triage limited monitoring and coordination capacity.
- **How We Will Achieve It:** Construct a panel dataset `(geo_unit, reference_date)` with strict chronological splitting, fit preprocessing pipelines on training folds only, train candidate classifiers (Logistic Regression, Decision Tree, Random Forest, and XGBoost where appropriate), handle class imbalance, and tune hyperparameters on validation data (Phases 4–5).
- **Expected Output:** Reproducible, serialized classification pipelines (Joblib), predicted probabilities and class labels on held-out validation/test periods, and feature-importance/SHAP explanations.

### Objective 6: Develop Supervised Regression Models
- **What It Means:** Formulate, train, and tune supervised regression models to predict the expected numerical volume of reported cash-withdrawal events (`future_7d_withdrawal_count`) for each geographic area during the upcoming forecast horizon.
- **Why It Is Required:** Binary classification alone cannot distinguish between an area projected to see 6 events versus 60 events. Count forecasts enable proportional workload estimation, severity ranking, and quantitative trend tracking.
- **How We Will Achieve It:** Train candidate regressors (Linear Regression baseline, Decision Tree Regressor, Random Forest Regressor, Poisson Regressor for count data, and XGBoost Regressor where appropriate) using chronological splits, appropriate count/error loss functions, and non-negativity constraints (Phases 4–5).
- **Expected Output:** Reproducible, serialized regression pipelines (Joblib), continuous expected-count forecasts (with uncertainty/prediction error context), and residual diagnostics.

### Objective 7: Predict Future Reported Withdrawal Activity
- **What It Means:** Execute an end-to-end inference workflow that takes validated historical complaint records up to a chosen reference date $t$, computes point-in-time features without leakage, and produces both classification probabilities (`P(high_activity = 1)`) and expected count forecasts (`predicted_future_7d_count`) for the upcoming window $(t, t+7]$.
- **Why It Is Required:** Turning offline trained models into an operational forecasting workflow ensures the prototype actually answers forward-looking investigative queries rather than stopping at static notebook experiments.
- **How We Will Achieve It:** Separate model training from inference pipelines cleanly (documented in `12_system_architecture.md`), persist fitted preprocessors and models via Joblib, and build a deterministic inference engine supporting configurable horizons (starting with 7 days).
- **Expected Output:** Structured forecast output tables containing `geo_unit`, `reference_date`, `forecast_horizon`, `predicted_high_activity_prob`, `predicted_high_activity_label`, `predicted_count`, uncertainty indicators, and top contributing features.

### Objective 8: Identify Geographic Areas with Potentially Elevated Activity
- **What It Means:** Rank and prioritize supported geographic units by combining supervised classification probabilities, predicted withdrawal counts, and historical baseline comparisons to surface areas with potentially elevated near-term activity ("analytical leads").
- **Why It Is Required:** Directly fulfills the SIH26184 core goal of estimating likely geographic withdrawal clusters in an actionable, ranked format while avoiding false certainty or unsupervised-only clustering.
- **How We Will Achieve It:** Design a transparent, rule-documented ranking and tiering module that fuses classifier probability, predicted count, recent momentum, and model uncertainty—explicitly separating *historical observed counts* from *model-predicted future activity*.
- **Expected Output:** Prioritized geographic watchlist tables, risk-tier summaries, and region-level evidence cards explaining *why* each area was flagged.

### Objective 9: Evaluate and Compare Model Performance
- **What It Means:** Rigorously evaluate all classification and regression models on untouched chronological test periods using domain-appropriate metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, Precision@K/Recall@K for classification; MAE, MSE, RMSE, $R^2$ for regression) and compare them directly against simple historical baselines.
- **Why It Is Required:** Without out-of-time evaluation and naive baseline comparison, a complex model may appear effective only because of data leakage or class imbalance while failing to beat a trivial "same as last week" rule.
- **How We Will Achieve It:** Implement a standardized evaluation harness (Phase 5) that scores naive baselines (historical mean, previous-period count, moving average) alongside every candidate ML model on identical chronological validation and test splits, plus error analysis across geographic tiers.
- **Expected Output:** Model Comparison Tables, Confusion Matrices, ROC/PR curves, residual/calibration plots, baseline lift reports, and a justified final model selection rationale.

### Objective 10: Display Results on an Interactive Geographic Dashboard
- **What It Means:** Build a role-controlled, intuitive web dashboard (Streamlit + Folium + Plotly) enabling authorized investigators and analysts to upload/validate datasets, inspect historical trends, run forecasts, visualize geographic layers, inspect model metrics/explanations, and manage system settings.
- **Why It Is Required:** Law enforcement and intelligence personnel require an accessible visual interface—not raw Python scripts—to inspect spatial forecasts, filter regions/horizons, and verify supporting model evidence.
- **How We Will Achieve It:** Implement the modular multi-page Streamlit application (Phases 6–7) backed by SQLite metadata/audit storage and Joblib model artifacts, strictly maintaining visual separation between observed historical data and predicted future estimates.
- **Expected Output:** A working, role-gated interactive prototype dashboard covering Overview, Dataset Management, Historical Analysis, Geographic Analysis, Forecasting, Model Performance, Intelligence Reports, and Administration.

### Objective 11: Generate Actionable-Intelligence Reports
- **What It Means:** Automatically compile structured, exportable intelligence briefings (PDF/HTML/Markdown/CSV) summarizing prioritized geographic areas, forecasted activity levels, key driving features, model performance caveats, data quality status, and explicit human-verification disclaimers.
- **Why It Is Required:** Operational decisions, inter-agency notifications, and SIH26184 deliverables require portable, auditable documents that communicate *what* is forecasted, *why* the model predicts it, *how uncertain* it is, and *what limitations* apply.
- **How We Will Achieve It:** Build a template-driven report generator (Phase 7) that pulls verified forecast tables, explainability summaries, dataset provenance (including real vs. synthetic disclosure), and uncertainty banners into a consistent briefing format.
- **Expected Output:** Downloadable, timestamped Actionable-Intelligence Reports clearly separating verified/observed historical facts from statistical forecasts and stating mandatory human-verification requirements.

---

## 3. Summary Matrix of Objectives Across Phases

| Objective ID | Objective Title | Primary Phases | Key Deliverable |
| :--- | :--- | :--- | :--- |
| **OBJ-01** | Analyze historical complaint data | Phases 2–3 | Validated dataset & EDA report |
| **OBJ-02** | Identify temporal patterns | Phases 2–3 | Temporal trend & lag diagnostics |
| **OBJ-03** | Identify geographic patterns | Phases 2–3 | Spatial distribution & unit decision |
| **OBJ-04** | Analyze amount, bank & geo links | Phases 2–3 | Multivariate analysis & feature set |
| **OBJ-05** | Develop supervised classification models | Phases 4–5 | Trained `high_activity` classifiers |
| **OBJ-06** | Develop supervised regression models | Phases 4–5 | Trained count regressors |
| **OBJ-07** | Predict future reported activity | Phases 5–6 | Point-in-time inference pipeline |
| **OBJ-08** | Identify elevated-activity areas | Phases 5–6 | Ranked geographic watchlist & evidence |
| **OBJ-09** | Evaluate & compare models | Phase 5 | Benchmark report vs. naive baselines |
| **OBJ-10** | Build interactive geo dashboard | Phases 6–7 | Role-gated Streamlit + Folium dashboard |
| **OBJ-11** | Generate intelligence reports | Phases 7–8 | Exportable, uncertainty-aware reports |
