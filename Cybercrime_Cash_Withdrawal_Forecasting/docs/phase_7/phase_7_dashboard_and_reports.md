# Phase 7 — Web Dashboard & Actionable-Intelligence Reports
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)

---

## 1. Architecture Overview

Phase 7 delivers a full-stack, responsive analytical web application built directly on the verified, frozen outputs of Phases 1–6 (zero retraining, zero duplicated datasets, zero fabricated metrics):

- **Backend API (`server.ts` — Express + Vite Middleware):**
  - `GET /api/health` — Returns forecast run ID (`FCST-SIH26184-20251231-20261129T065134Z`) and 14/14 validation status.
  - `GET /api/dashboard/bundle` — Aggregates verified Phase 5 model comparison, locked test metrics, SHAP explanations, Phase 6 combined 40-district forecasts, uncertainty calibration, historical summaries, monthly trends, latest-week backtest (`2025-12-22..28`), and 14/14 validation checks.
  - `GET /api/districts/:id/series` — Serves 104-week historical weekly withdrawal trajectories paired with prospective Jan 1–7, 2026 forecasts and conformal intervals for any validated district ID (`IND_DIST_001`–`IND_DIST_040`).
  - `GET /api/reports/intelligence` — Dynamically compiles scoped Actionable-Intelligence Reports in **JSON**, **Markdown (`.md`)**, and **CSV (`.csv`)** formats with state filtering, priority-watchlist filtering, and optional model-disagreement audit.
  - `GET /api/assets/map/:type` — Securely serves Phase 6 self-contained **Folium** and **Plotly** interactive HTML maps via strict allowlist.
  - `GET /api/assets/chart/:phase/:filename` — Securely serves Phase 6 and Phase 3 static PNG charts with filename validation and base-directory path confinement.

- **Frontend Analytical Workspaces (`src/components/phase7/`):**
  1. **Executive Overview (`ExecutiveOverview.tsx`)** — Headline KPIs, same-unit 7-day Observed vs. Prospective bar chart, 24-month historical national trend with split markers, priority watchlist, and 10-state baseline table.
  2. **Geographic Forecast Map (`GeographicForecastMap.tsx`)** — Interactive Leaflet OpenStreetMap district-centroid map (4 analytical layers: Classification Probability, Regression Count, Observed Baseline, Model Disagreements), right-hand District Intelligence Inspector with live 26-week trend + forecast chart, plus embedded Phase 6 Folium & Plotly map switchers.
  3. **District Rankings & Backtest (`DistrictForecastTable.tsx`)** — Searchable, filterable, sortable 40-district table preserving strictly separate `Classification Rank` and `Regression Rank`, `<5` small-count privacy suppression, transparent 7-district model disagreement audit, and latest-week backtest verification (`2025-12-22..28`).
  4. **Model Performance & Calibration (`ModelPerformancePanel.tsx`)** — Phase 5 classification (8 models + baseline) and regression (9 models + honest `baseline_expanding_mean` disclosure) comparisons, locked test confusion matrix, ROC/PR curves, reliability diagram, and split-conformal coverage audit.
  5. **Feature Explainability (`ExplainabilityPanel.tsx`)** — Global `mean(|SHAP|)` charts for frozen Logistic Regression (`LinearExplainer`) and XGBoost (`TreeExplainer`), cross-model permutation importance consensus, and local case explanation walkthroughs.
  6. **Actionable-Intelligence Report Studio (`IntelligenceReportStudio.tsx`)** — Interactive report builder with live print/PDF executive briefing (`@media print`), Markdown/CSV/JSON downloads, 10-figure Phase 6 visual gallery with lightbox, and complete 14/14 automated validation checklist.

---

## 2. Privacy, Ethics & Governance Safeguards Enforced in UI & API

- **Zero PII Exposure:** All tables, charts, tooltips, and downloads expose exclusively district-level aggregate metadata.
- **Small-Count Suppression (`<5`):** Observed last-7-day counts below 5 render as `<5` in UI tables, map tooltips, and exported reports.
- **No Arbitrary Composite Risk Scores:** Classification probability ranks and regression expected-count ranks remain strictly separate throughout every view and export.
- **Mandatory Disclosures:** Every overview screen and generated intelligence report prominently discloses the synthetic Indian prototype dataset, district-centroid precision boundary, and non-accusatory decision-support mandate.
