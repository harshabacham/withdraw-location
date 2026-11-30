# 12. Proposed System Architecture — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Architectural Design Principles

The system architecture is designed to satisfy B.Tech SIH26184 prototype practicality while maintaining production-grade software engineering discipline:
1. **Modular Separation of Concerns:** Data validation, feature engineering, model training, model inference, geographic aggregation, reporting, and UI live in decoupled Python packages so any layer can evolve independently across Phases 2–8.
2. **Strict Training vs. Inference Separation:** Offline training fits transformers, computes $\tau_{\text{train}}$, tunes hyperparameters, and freezes versioned model bundles via `Joblib`. Online inference loads frozen artifacts and strictly computes point-in-time features $\le t$—eliminating train-serve skew and data leakage.
3. **Reproducibility & Auditability:** Every dataset version, model artifact, validation metric, forecast run, and user action is logged in a structured local **SQLite** database.
4. **Zero Cloud Lock-In for Prototype:** Runs cleanly offline/locally in a self-contained Python environment, while remaining structured for future migration to PostgreSQL/PostGIS and containerized institutional deployment.

---

## 2. Technology Stack & Component Roles

| Technology | Layer | Specific Role in SIH26184 |
| :--- | :--- | :--- |
| **Python (3.10+)** | Core Runtime | Primary programming language unifying data validation, ML pipelines, geospatial logic, and dashboard orchestration. |
| **Pandas** | Data Processing | Tabular ingestion, schema validation, canonical geographic normalization, point-in-time rolling aggregations, and panel construction. |
| **NumPy** | Numerical Compute | Fast vectorized lag calculations, log transforms, HHI concentration math, metric computations, and array operations. |
| **Scikit-learn** | Core Supervised ML | Leak-free `Pipeline` & `ColumnTransformer` preprocessing, Logistic Regression, Decision Trees, Random Forest, Linear/Ridge Regression, `PoissonRegressor`, `TimeSeriesSplit`, calibration, and evaluation metrics. |
| **XGBoost** *(if appropriate)* | Gradient Boosting ML | Optional high-capacity `XGBClassifier` and `XGBRegressor` (including `count:poisson` / `reg:tweedie` objectives) evaluated strictly when dataset size justifies boosting. |
| **SHAP** *(companion XAI)* | Model Explainability | Exact TreeSHAP / LinearSHAP global and per-area local feature attributions embedded into the dashboard and intelligence reports. |
| **Matplotlib** | Static Visualization | Diagnostic EDA charts, confusion matrices, ROC/PR curves, residual plots, and publication-grade static figures for reports. |
| **Seaborn** | Statistical Plotting | Multi-dimensional EDA heatmaps (day-of-week × hour, correlation matrices, amount distributions by bank category). |
| **Plotly** | Interactive Analytics | Interactive time-series trends, hoverable comparison bar charts, model benchmark charts, and regional drill-down visuals inside Streamlit. |
| **Folium** | Geographic Mapping | Interactive Leaflet-based choropleth and cluster/polygon maps displaying separated Historical Observed vs. Model-Predicted geographic layers. |
| **Streamlit** | Web Dashboard UI | Rapid, clean, multi-page Python web interface hosting the 8 role-gated operational modules for investigators, analysts, and administrators. |
| **Joblib** | Model Serialization | Deterministic persistence and fast loading of fitted Scikit-learn/XGBoost pipelines, preprocessors, and metadata bundles (`.joblib`). |
| **SQLite** | Local Prototype Database | Lightweight relational persistence for user accounts (salted password hashes), RBAC roles, dataset metadata registry, model experiment logs, forecast history, and immutable audit logs. |

---

## 3. End-to-End High-Level System Architecture (Mermaid)

*(Standalone source also stored at `diagrams/phase_1/system_architecture.mmd`.)*

```mermaid
flowchart LR
    A[Data Sources<br/>Authorized CSV/Parquet /<br/>Approved Metadata] --> B[Data Validation<br/>Schema, Dates, Geo Lookup,<br/>PII Rejection Gate]
    B --> C[Preprocessing<br/>Cleaning, Deduplication,<br/>Location-Type Tagging]
    C --> D[Feature Engineering<br/>Point-in-Time <= t<br/>Temporal, Amount, Bank, Geo]
    D --> E[Training Dataset<br/>Chronological Panel<br/>Train / Embargo / Val / Test]
    E --> F1[Classification Model<br/>Target: high_activity<br/>LR, DT, RF, XGBoost]
    E --> F2[Regression Model<br/>Target: future_7d_count<br/>Linear, DT, Poisson, RF, XGBoost]
    F1 --> G[Evaluation & Selection<br/>PR-AUC, F1, P@K, MAE, RMSE<br/>vs. Naive Baselines + SHAP]
    F2 --> G
    G --> H[Geographic Forecasting<br/>Area Ranking, Uncertainty,<br/>Observed vs. Predicted Fusion]
    H --> I[Interactive Dashboard<br/>Streamlit + Folium + Plotly<br/>Role-Based Access Control]
    I --> J[Intelligence Report<br/>Exportable Briefing +<br/>Limitations & Verification Notice]

    DB[(SQLite Metadata,<br/>RBAC & Audit Store)] -.-> B
    DB -.-> G
    DB -.-> I
    DB -.-> J
    ART[(Joblib Model &<br/>Preprocessor Registry)] -.-> G
    ART -.-> H
```

---

## 4. Separate Model Training vs. Inference Workflow (Mermaid)

Separating offline training from operational inference ensures that live forecasts never accidentally refit scalers, recalculate $\tau_{\text{train}}$, or contaminate evaluation metrics.

*(Standalone source also stored at `diagrams/phase_1/ml_workflow.mmd`.)*

```mermaid
flowchart TB
    subgraph OFFLINE["OFFLINE TRAINING & VALIDATION PIPELINE (Phases 3-5)"]
        direction TB
        T1[Validated Historical Records] --> T2[Build Supervised Panel<br/>geo_unit x reference_date t]
        T2 --> T3[Chronological Split + 7d Embargo<br/>Train / Validation / Locked Test]
        T3 --> T4[Fit Preprocessors on TRAIN ONLY<br/>Imputer, Scaler, OHE + Compute tau_train]
        T4 --> T5[Train Candidate Models<br/>Classifiers & Regressors + Naive Baselines]
        T5 --> T6[Tune Hyperparams & Prob Threshold<br/>on VALIDATION ONLY]
        T6 --> T7[Final Locked TEST Evaluation<br/>+ Permutation/SHAP Explainability]
        T7 --> T8[Serialize Approved Bundle via Joblib<br/>+ Log Metrics & Metadata to SQLite]
    end

    subgraph ONLINE["ONLINE FORECAST INFERENCE PIPELINE (Phases 6-7)"]
        direction TB
        I1[Analyst Selects Dataset,<br/>Region, Ref Date t & Horizon H] --> I2[Validate & Filter Records<br/>Strictly Timestamp <= t]
        I2 --> I3[Point-in-Time Feature Builder<br/>Same Modular Feature Code]
        I3 --> I4[Load Frozen Joblib Bundle<br/>Preprocessors + Classifier + Regressor]
        I4 --> I5[Generate Forecasts per geo_unit<br/>Prob high_activity + Expected Count]
        I5 --> I6[Attach Uncertainty Bands,<br/>Local SHAP Drivers & Baseline Delta]
        I6 --> I7[Render Forecast Map Layer<br/>& Export Intelligence Report + Audit Log]
    end

    T8 ==>|Frozen Versioned Artifact| I4
```

---

## 5. Planned Modular Directory Layout (For Phases 2–8 Implementation)

*(Not created in Phase 1; documented here so Phase 2 initializes cleanly without refactoring.)*

```text
Cybercrime_Cash_Withdrawal_Forecasting/
├── docs/                # Phase-wise engineering documentation
├── research/            # Literature review, dataset & reference research
├── diagrams/            # Mermaid architecture & workflow diagrams
├── config/              # YAML/JSON configs (horizons, schemas, geo lookups)
├── data/
│   ├── raw/             # Ignored by git; approved ingested inputs
│   ├── processed/       # Validated & panel datasets
│   └── reference/       # Official LGD state/district codes & GeoJSON polygons
├── src/
│   ├── validation/      # Schema, date, geo, and PII rejection gates
│   ├── features/        # Point-in-time temporal, amount, bank, geo builders
│   ├── models/          # Classification, regression, baselines, tuning
│   ├── evaluation/      # Metrics, chronological splits, SHAP explainability
│   ├── forecasting/     # Inference engine, geographic ranking, uncertainty
│   ├── reporting/       # Actionable intelligence report generator
│   └── storage/         # SQLite ORM/DAO for RBAC, datasets, runs, audit logs
├── app/                 # Streamlit multi-page dashboard (8 modules)
├── artifacts/           # Saved Joblib pipelines & evaluation JSONs
└── tests/               # Unit, anti-leakage, schema, and E2E test suites
```
