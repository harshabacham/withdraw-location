# System Architecture Documentation — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Architectural Overview

The system separates **offline reproducible ML training/forecasting (Python)** from **online low-latency intelligence serving and visualization (Node.js Express + React TypeScript SPA)**. This guarantees that web users interact with audited, SHA-256-verified frozen forecasts while preventing unvalidated on-the-fly retraining.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                 OFFLINE ML & GEOSPATIAL PIPELINE (Python)                    │
├──────────────────────────────────────────────────────────────────────────────┤
│  Phase 2: src/data/                 Raw CSV + Provenance JSON                │
│     ├─ synthetic_india_cybercrime_withdrawals_2024_2025.csv (45,047 rows)    │
│     └─ chicago_deceptive_practice_2023_2024.csv (34,182 reference rows)      │
│                         ▼                                                    │
│  Phase 3: src/preprocessing/        Cleaned -> Withdrawal Filter -> Panel    │
│     ├─ 58 leakage-free spatiotemporal/banking features (3,880 district-wks)  │
│     ├─ Strict chronological splits + 7-day embargoes (Train/Val/Test)        │
│     └─ Train-only fitted preprocessing_pipelines.joblib                      │
│                         ▼                                                    │
│  Phase 4 & 5: src/models/ + src/evaluation/                                  │
│     ├─ 4 Classifiers + 3 Baselines | 5 Regressors + 3 Baselines              │
│     ├─ 5-Fold Embargoed Expanding CV + Validation-Only Threshold Tuning      │
│     ├─ SHAP (LinearExplainer / TreeExplainer) + One-Time Locked Test Audit   │
│     └─ Selected Models: logistic_regression_tuned + xgboost_regressor_tuned  │
│                         ▼                                                    │
│  Phase 6: src/forecasting/          Prospective Cutoff 2025-12-31            │
│     ├─ Forecast Window: 2026-01-01 to 2026-01-07 (40 Indian districts)       │
│     ├─ Split-Conformal 80% / 90% Intervals + Calibration Bands               │
│     ├─ Separate Classification & Regression Rankings + Disagreement Audit    │
│     ├─ Folium & Plotly Interactive HTML Maps + 10 Static Figures             │
│     └─ 14/14 Automated Forecast Validation Gate                              │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ Read-Only Verified Artifacts
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│           ONLINE INTELLIGENCE SERVER & DASHBOARD (Port 3000)                 │
├──────────────────────────────────────────────────────────────────────────────┤
│  Backend: /server.ts (Express + /src/server/pdfGenerator.ts)                 │
│     ├─ In-memory artifact cache + verified Phase 5 summary fallback          │
│     ├─ Strict regex/allowlist input validation + path.resolve confinement    │
│     ├─ Privacy masking (observed_last_7d_events -> null when count < 5)      │
│     ├─ Zero-dependency PDF 1.4, CSV (formula-escaped), MD & JSON exports     │
│     └─ 15 REST endpoints (/api/health, /api/overview, /api/forecasts/*, ...) │
│                         ▼                                                    │
│  Frontend: /src/App.tsx + /src/components/phase7/* (React 19 + Tailwind v4)  │
│     ├─ 1. Executive Overview          ├─ 5. Explainability (SHAP)            │
│     ├─ 2. Geographic Map (Leaflet)    ├─ 6. Intelligence Report Studio       │
│     ├─ 3. District Rankings Table     └─ 7. About Project & Audit Status     │
│     └─ 4. Model Performance & Calibration                                    │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 2. Core Design Principles

1. **Zero Data Leakage Boundary:** Feature extraction strictly filters `event_timestamp <= cutoff_ts`; split boundaries enforce a 7-day embargo (`80` rows excluded); imputers, scalers, frequency encoders, and classification count threshold `tau=13` are fitted strictly on `train`.
2. **Strict Task Separation:** Classification probabilities (`logistic_regression_tuned`) and regression event counts (`xgboost_regressor_tuned`) remain independent end-to-end—in storage, APIs, tables, maps, and PDF reports. No unvalidated composite risk score exists.
3. **Defense-in-Depth Security:** Read-only artifact access, `path.resolve` trailing-separator boundary checks for map/chart serving, strict regex/allowlist query validation, CSV formula-injection neutralization (`'`), sanitized error responses without server paths, and small-count `<5` masking in public JSON responses.
4. **Dual Backend Compatibility:** The primary production/dev server is Node.js Express (`/server.ts` serving both API and Vite/built SPA on port `3000`). A companion Python FastAPI reference implementation (`Cybercrime_Cash_Withdrawal_Forecasting/backend/`) mirrors the same API contract for Python-only deployments.

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & Data Engineering** | Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SHAP, joblib, Folium, Plotly, Matplotlib/Seaborn |
| **Web Server & Reporting** | Node.js 22, Express 4, TypeScript, custom zero-dependency PDF 1.4 generator (`src/server/pdfGenerator.ts`) |
| **Frontend Dashboard** | React 19, Vite 8, Tailwind CSS 4, Recharts 3, Leaflet 1.9, Lucide React |
| **Automated Testing** | Python `unittest` (`tests/test_*.py`), Node.js `node:test` (`tests/test_api_and_e2e.mjs`), TypeScript `tsc --noEmit` |
