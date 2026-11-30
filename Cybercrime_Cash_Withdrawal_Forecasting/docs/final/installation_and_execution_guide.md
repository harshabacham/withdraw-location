# Installation, Execution & Testing Guide — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Prerequisites

- **Web Dashboard & API Runtime:** Node.js `v20+` (verified on `v22.23.5`) and `npm` (or `bun`).
- **Automated Dataset/Forecast Validation Tests:** Python `3.11+` (uses Python standard library `unittest` — zero external packages required for the core verification suite).
- **Offline ML Re-Training / Phase 2–6 Python Pipelines (Optional):** Python `3.11+` virtual environment with `Cybercrime_Cash_Withdrawal_Forecasting/requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `joblib`, `folium`, `plotly`, `matplotlib`, `seaborn`).

---

## 2. Running the Web Dashboard & REST API (Port 3000)

From the repository root (`/app/applet`):

```bash
# 1. Install Node.js dependencies
npm install

# 2. Start the full-stack Express + Vite intelligence server on http://127.0.0.1:3000
npm run dev

# 3. Build for production & verify TypeScript types
npm run lint
npm run build
```

Open `http://127.0.0.1:3000` in your browser to access all 7 dashboard workspaces:
- Executive Overview
- Geographic Map (Leaflet + Folium + Plotly)
- District Rankings & Backtest
- Model Performance & Calibration
- Explainability (SHAP)
- Intelligence Reports (PDF / CSV / Markdown / JSON)
- About Project & Audit Status

---

## 3. Running Automated Verification Tests

```bash
# 1. Dataset, Leakage, Preprocessing, Metric Recalculation & Phase 6 Forecast Tests (Python stdlib unittest)
npm run test:python

# 2. Live Express REST API, Security, PDF/CSV Report & End-to-End Parity Tests (requires dev server running on port 3000)
npm run test:api

# 3. TypeScript static type validation
npm run lint
```

---

## 4. Re-Running Offline Python ML Pipelines (Optional, Requires Python ML Virtualenv)

If you wish to regenerate Phase 2–6 datasets, models, evaluations, or forecasts from scratch in a Python environment with ML libraries installed:

```bash
cd Cybercrime_Cash_Withdrawal_Forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 3: Preprocessing, feature engineering & chronological splits
python -m src.preprocessing.run_phase3_pipeline

# Phase 4: Train classification & regression models + baselines
python -m src.models.train_classification
python -m src.models.train_regression

# Phase 5: CV, hyperparameter tuning, threshold optimization, SHAP & locked test freeze
python -m src.evaluation.run_phase5_pipeline

# Phase 6: Prospective 7-day geographic forecasts, conformal intervals, maps & 14/14 gate
python -m src.forecasting.run_phase6_pipeline
```
