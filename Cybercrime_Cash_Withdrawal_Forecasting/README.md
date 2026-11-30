# Cybercrime Cash-Withdrawal Location Forecasting — SIH 2026 (`SIH26184`)

An end-to-end **supervised machine learning** (binary classification + count regression), geospatial forecasting, and actionable-intelligence web platform estimating likely geographic withdrawal reporting clusters from aggregated cybercrime complaint metadata.

> **Mandatory Synthetic-Data & Responsible-Use Disclosure:** Primary models are trained on an **explicitly synthetic** 45,047-row Indian cybercrime metadata prototype (`2024–2025`) supplemented by 34,182 real public City of Chicago `DECEPTIVE PRACTICE` reference records (`2023–2024`). Predictions estimate aggregated district-level historical reporting patterns only—never confirmed future crimes or individual suspects. Zero PII is stored or exposed.

---

## Key Features

- **Dual Supervised ML Engine (Strictly Separate Outputs):**
  - **Classification (`logistic_regression_tuned`, `th = 0.42`, `tau = 13`):** Locked Test ROC-AUC `0.8578`, PR-AUC `0.6785`, F1 `0.6048`, Precision@5 `0.7067`, Precision@10 `0.6133`.
  - **Regression (`xgboost_regressor_tuned`):** Locked Test MAE `3.5417`, RMSE `4.9534`, R² `0.4630`, Top-10 Capture `41.27%`, zero negative counts, plus split-conformal 80% (`±4.62`) and 90% (`±6.62`) prediction intervals.
- **Strict Anti-Leakage Architecture:** Point-in-time feature windows (`<= cutoff 23:59:59`), 7-day chronological embargoes (`80` rows excluded), train-only `tau=13`, and train-only fitted imputers/scalers/encoders across 58 engineered features.
- **Prospective Geographic Forecasting (`2026-01-01` to `2026-01-07`):** 40 Indian districts (`10` states) verified against `geographic_master_districts.csv`, separate rankings (`Spearman ρ = 0.9694`), transparent disagreement flags, Folium & Plotly HTML maps, 10 static figures, and **14/14 Phase 6 Validation Gate**.
- **7-Workspace Web Dashboard & 15 Hardened REST Endpoints:** Executive Overview, Interactive Leaflet/Folium/Plotly Map, District Rankings & Backtest, Model Performance & Calibration, SHAP Explainability, Intelligence Reports (real downloadable **PDF 1.4**, **CSV**, **Markdown**, **JSON**), and About Project.
- **Privacy & Security Hardening:** Zero PII, `<5` small-count masking (`null` in JSON APIs, `<5 (suppressed)` in UI/PDF/CSV), CSV formula-injection neutralization, strict input validation, and `path.resolve` file confinement.

---

## Architecture & Project Structure

```text
/                                              # Web App Root (Express + Vite React SPA)
├─ server.ts                                   # Express API (15 routes) + Vite middleware (Port 3000)
├─ src/
│  ├─ App.tsx                                  # 7-workspace responsive dashboard shell
│  ├─ server/pdfGenerator.ts                   # Zero-dependency binary PDF 1.4 report builder
│  ├─ data/phase5VerifiedSummary.json          # Verified Phase 5 CV/Test/SHAP metrics
│  └─ components/phase7/                       # 7 dashboard workspaces (Overview..About)
└─ Cybercrime_Cash_Withdrawal_Forecasting/     # Core ML, Data, Tests & Docs
   ├─ data/                                    # Raw (synthetic + Chicago), interim, processed, geo master
   ├─ src/                                     # Python pipelines: data/, preprocessing/, models/, evaluation/, forecasting/
   ├─ models/                                  # Serialized .joblib classification (4) & regression (6) models
   ├─ outputs/                                 # Phase 2, 3, 4 & 6 verified CSV/JSON/HTML/PNG artifacts
   ├─ backend/                                 # Companion Python FastAPI reference backend
   ├─ tests/                                   # Automated Python unittest (3 files) & Node API/E2E tests (1 file)
   └─ docs/
      ├─ phase_1/ .. phase_3/, phase_6/, phase_7/
      └─ final/                                # 14 Phase 8 final technical docs + SIH 2026 presentation pack
```

---

## Technology Stack

- **Machine Learning & Geospatial:** Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SHAP, joblib, Folium, Plotly, Matplotlib
- **Web Backend & Reporting:** Node.js 22, Express 4, TypeScript, custom zero-dependency PDF 1.4 generator
- **Web Frontend:** React 19, Vite 8, Tailwind CSS 4, Recharts 3, Leaflet 1.9, Lucide React
- **Testing:** Python `unittest` (stdlib), Node.js `node:test`, TypeScript `tsc --noEmit`

---

## Installation & Execution

From the workspace root:

```bash
# Install Node.js dependencies
npm install

# Start full-stack Express + React dashboard on http://127.0.0.1:3000
npm run dev

# Build production bundle & run TypeScript check
npm run lint
npm run build
```

### Running Automated Verification Tests

```bash
# Dataset, leakage, preprocessing schema, metric recalculation & Phase 6 forecast checks
npm run test:python

# Live API, security, PDF/CSV report & End-to-End cross-consistency tests (server running on :3000)
npm run test:api
```

### Optional Offline Python ML Reproduction

Install `Cybercrime_Cash_Withdrawal_Forecasting/requirements.txt` in a Python 3.11+ virtualenv and run `src.preprocessing.run_phase3_pipeline`, `src.models.train_classification`, `src.models.train_regression`, `src.evaluation.run_phase5_pipeline`, and `src.forecasting.run_phase6_pipeline`. See `docs/final/installation_and_execution_guide.md`.

---

## Final Documentation & SIH 2026 Submission Materials

All 14 final technical documents plus the 10-slide SIH presentation deck, talking scripts, live demo walkthrough, and judge Q&A are located in `Cybercrime_Cash_Withdrawal_Forecasting/docs/final/`:
- `final_project_report.md` · `system_architecture.md` · `dataset_documentation.md` · `preprocessing_documentation.md`
- `supervised_ml_methodology.md` · `classification_model_documentation.md` · `regression_model_documentation.md`
- `model_evaluation_report.md` · `geographic_forecasting_documentation.md` · `dashboard_documentation.md` · `api_documentation.md`
- `testing_and_validation_report.md` · `limitations_and_future_scope.md` · `installation_and_execution_guide.md`
- `sih_2026_presentation_pack.md`

---

## Known Limitations

1. Primary dataset is explicitly synthetic; real-world effectiveness requires retraining on authorized de-identified NCRP/I4C data.
2. Geographic precision is administrative district centroids rather than ATM coordinates or Census GeoJSON polygons.
3. On summer Validation, `baseline_expanding_mean` (`MAE 3.0735`) slightly outperformed `xgboost_regressor_tuned` (`3.1689`), while XGBoost won 5-fold expanding CV (`3.3167` vs `3.3620`).
4. Split-conformal 80% coverage shifted from `80.3%` (Validation) to `73.3%` (Locked Test) during Q4 seasonal volume surges.
5. Restored container snapshot omitted `models/final/`, `outputs/phase_5/`, `docs/phase_4/`, and `docs/phase_5/` (mitigated cleanly via verified `src/data/phase5VerifiedSummary.json`).
