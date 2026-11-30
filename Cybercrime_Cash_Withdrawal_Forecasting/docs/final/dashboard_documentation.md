# Web Dashboard Documentation — SIH26184

**Application Entry:** `/src/App.tsx` (React 19 + TypeScript + Tailwind CSS 4 + Recharts + Leaflet)  
**Server Runtime:** `/server.ts` (Express 4 + Vite middleware dev / static production on port `3000`)

---

## 1. Navigation & Seven Verified Workspaces

| # | Workspace | Component File | Core Capabilities |
| :-: | :--- | :--- | :--- |
| 1 | **Executive Overview** | `src/components/phase7/ExecutiveOverview.tsx` | Mandatory synthetic-data disclosure banner, 5 KPI cards, 24-month historical volume trend chart, separate Top-5 Classification & Top-5 Regression district panels, and quick drill-down to map/reports. |
| 2 | **Geographic Map** | `src/components/phase7/GeographicForecastMap.tsx` | Interactive Leaflet OpenStreetMap district centroid map (classification vs. regression metric toggle, safe DOM-node popups/tooltips), 26-week district historical series + prospective conformal bands (`/api/districts/:id/series`), and embedded Phase 6 Folium & Plotly HTML maps. |
| 3 | **District Rankings** | `src/components/phase7/DistrictForecastTable.tsx` | Searchable, state-filterable, multi-sort table of all 40 districts showing separate Classification Rank, `P(High)`, Regression Rank, 7-day Count + 80% CI, `<5 (suppressed)` recent counts, disagreement flags, and latest completed-week backtest audit. |
| 4 | **Model Performance** | `src/components/phase7/ModelPerformancePanel.tsx` | Full Validation & Locked Test benchmark tables for all classifiers, regressors, and baselines; Locked Test ROC & Precision-Recall curves; 2×2 operational confusion matrix; probability reliability calibration curve; honest regression baseline disclosure. |
| 5 | **Explainability (SHAP)** | `src/components/phase7/ExplainabilityPanel.tsx` | Cross-model permutation importance consensus (Classification & Regression), LinearExplainer & TreeExplainer global mean `|SHAP|` bar charts, interactive local district waterfall explanations, and statistical/ethical caveats. |
| 6 | **Intelligence Reports** | `src/components/phase7/IntelligenceReportStudio.tsx` | Scope/watchlist/disagreement configurator, live formatted briefing preview with empty-state handling, one-click **Download PDF** (real binary PDF 1.4), **Export CSV**, **Export Markdown**, **Export JSON**, Print View, 10 Phase 6 static charts gallery lightbox, and 14/14 validation gate audit. |
| 7 | **About Project** | `src/components/phase7/AboutProjectPanel.tsx` | SIH26184 problem statement, synthetic vs. real Chicago provenance, dual supervised ML summary, privacy & responsible-use safeguards, and transparent Phase 1–8 audit status. |

---

## 2. UI, Accessibility & UX Safeguards

- **Responsive Layout:** Fixed desktop sidebar (`w-64`) collapsing into an accessible slide-over drawer on mobile viewports (`< lg`).
- **Clear Loading, Empty & Error States:** Skeleton loaders during initial `/api/dashboard/bundle` and report fetches, clear human-readable retry cards on API failure, and explicit empty-state messaging when restrictive report filters match 0 districts.
- **Zero Hardcoded Fake Values:** All KPIs, charts, maps, tables, and reports bind strictly to live Express API responses backed by verified Phase 5–6 artifacts.
- **Responsible Framing:** Synthetic dataset banners, district-centroid granularity notes, `<5 (suppressed)` small-count display badges, and non-accusatory disclaimers remain visible throughout the UI and print/PDF outputs.
