# Final Project Report — Cybercrime Cash-Withdrawal Location Forecasting

**Program:** Smart India Hackathon (SIH) 2026  
**Problem Statement ID:** SIH26184  
**Project Title:** Cybercrime Cash-Withdrawal Location Forecasting  
**Methodology:** Supervised Machine Learning (Binary Classification + Count Regression)  
**Document Date:** 2026-11-29  

---

## 1. Abstract

Cyber-enabled financial fraud increasingly relies on rapid multi-hop cash-out networks operating through ATMs, Aadhaar Enabled Payment System (AEPS) touchpoints, and mule bank accounts. This project presents an end-to-end supervised machine learning prototype for **SIH26184** that estimates geographic areas with elevated cybercrime-related cash-withdrawal reporting activity over a future 7-day horizon using aggregated complaint metadata (time, reported amount, banking channel, bank concentration, and district-level geography). The system explicitly preserves two separate supervised tasks—**binary classification** (probability that a district will reach `>= 13` reported withdrawal events in the next 7 days) and **count regression** (expected 7-day reported withdrawal count with split-conformal 80% and 90% prediction intervals)—without collapsing outputs into an unvalidated composite risk score. Evaluated on strict chronological splits with 7-day embargoes (`Train: 2,600 rows`, `Validation: 680 rows`, `Locked Test: 600 rows`) over a **45,047-row explicitly synthetic Indian cybercrime metadata prototype** (supplemented by a 34,182-row real City of Chicago deceptive-practice reference dataset for spatiotemporal sparsity validation), the selected classifier (`logistic_regression_tuned`, decision threshold `0.42`) achieved **Locked Test ROC-AUC 0.8578, PR-AUC 0.6785, F1 0.6048, Precision@10 0.6133**, outperforming all non-ML baselines. On count regression, the selected ML model (`xgboost_regressor_tuned`) achieved **Locked Test MAE 3.5417, RMSE 4.9534, R² 0.4630, Top-10 Capture 41.27%** with zero negative predictions, while honestly noting that the expanding historical mean baseline remained competitive (`Val MAE 3.0735` vs. `3.1689`). Prospective forecasts for `2026-01-01` to `2026-01-07` across 40 Indian districts passed all **14/14 Phase 6 validation checks** and are served through a hardened full-stack React + Express intelligence dashboard with automated PDF, CSV, Markdown, and JSON report exports.

---

## 2. Introduction

Online financial scams (phishing, UPI/card fraud, impersonation, and investment fraud) convert stolen digital balances into physical cash quickly to evade account freezes. Law-enforcement coordination bodies such as the Indian Cyber Crime Coordination Centre (I4C) and National Cyber Crime Reporting Portal (NCRP, Helpline 1930) receive structured complaint metadata containing timestamps, transaction amounts, bank identifiers, and district-level geography. Forecasting where reported cash-withdrawal activity is likely to concentrate over the next 7 days enables preventive bank-branch coordination, citizen advisories, and analytical triage planning—provided predictions are framed transparently as statistical estimates of historical reporting patterns rather than confirmed future crimes or individual profiling.

---

## 3. Problem Statement

**SIH26184:** *Estimate likely geographic withdrawal clusters from cybercrime complaint metadata such as time, amount, bank and geography.*

The problem requires:
1. A supervised machine learning classification and regression prototype.
2. Leakage-free geographic, temporal, and banking feature engineering.
3. Rigorous evaluation of geographic cluster prediction against non-ML baselines.
4. An actionable, privacy-preserving intelligence dashboard and report generator.

---

## 4. Objectives

1. Define a leakage-free supervised learning formulation separating **high-activity classification** and **future 7-day withdrawal count regression** at the administrative district level.
2. Validate dataset provenance, strictly separating complaint locations, reported transaction locations, and withdrawal-related records, with explicit synthetic labeling and zero PII.
3. Build reproducible, train-only fitted preprocessing pipelines producing 58 spatiotemporal, financial, and banking-channel features across chronological train/validation/test splits separated by 7-day embargoes.
4. Train, compare, tune, explain (SHAP & permutation importance), and lock supervised ML classifiers and regressors against strong statistical baselines.
5. Generate prospective 7-day district forecasts (`2026-01-01` to `2026-01-07`) with calibrated split-conformal uncertainty intervals, separate classification/regression rankings, and interactive maps.
6. Deliver a responsive web dashboard, validated REST API, downloadable PDF/CSV/Markdown/JSON intelligence reports, and automated verification test suites.

---

## 5. Existing System and Limitations

Conventional cybercrime reporting dashboards rely on reactive, retrospective tallies (e.g., last week's complaint count per state or city):
- **Purely Reactive:** Summarize past complaints without forward-looking 7-day forecasting or calibrated uncertainty bounds.
- **No Separation of Signal Types:** Often blend complaint volume, withdrawal volume, and arbitrary heuristics into opaque "risk scores."
- **Vulnerability to Reporting Noise:** Short-term 7-day persistence baselines suffer high variance (`Val MAE 4.0618`, `R² 0.0487`), while simple moving averages lag seasonal shifts.
- **Limited Explainability & Governance:** Rarely provide SHAP feature attributions, formal model-disagreement diagnostics, or small-count privacy suppression (`<5`).

---

## 6. Proposed System

The SIH26184 solution introduces a modular, eight-phase supervised ML pipeline and decision-support web platform:
- **Dual Supervised Modeling:** Independent tuned `LogisticRegression` classifier (threshold `0.42`, trained on `tau >= 13` derived from training 80th quantile) and tuned `XGBRegressor` count model (`objective=reg:squarederror` / count-calibrated non-negative outputs), benchmarked transparently against persistence, 4-week moving average, and expanding-mean baselines.
- **Strict Anti-Leakage Architecture:** Point-in-time feature windows (`<= cutoff 23:59:59`), 7-day split embargoes (`80` rows excluded at boundaries), and train-only imputers/encoders/scalers.
- **Calibrated Uncertainty:** Validation-calibrated split-conformal 80% (`±4.62` events/7d) and 90% (`±6.62` events/7d) regression intervals plus Wilson 95% empirical rate intervals per probability band.
- **Privacy-First Delivery:** Zero PII, administrative district centroid aggregation, and `<5 (suppressed)` small-count masking across APIs, UI tables, CSV, Markdown, and PDF reports.

---

## 7. System Architecture

The platform follows a decoupled two-tier architecture:
1. **Offline Supervised ML & Geospatial Pipeline (Python):** Data ingestion (`src/data/`), preprocessing & feature engineering (`src/preprocessing/`), model training (`src/models/`), evaluation & SHAP explainability (`src/evaluation/`), and prospective geospatial forecasting (`src/forecasting/`).
2. **Online Intelligence Server & Web Dashboard (Node.js Express + React TypeScript):** `server.ts` loads verified read-only Phase 5–6 artifacts, enforces strict input validation, path confinement, and small-count JSON masking, exposes 15 REST endpoints (including binary PDF 1.4 generation), and serves the 7-workspace React + Tailwind + Leaflet + Recharts SPA.

See `docs/final/system_architecture.md` for full diagrams and data-flow contracts.

---

## 8. Dataset Description

Two explicitly labeled datasets are maintained in `data/raw/`:
1. **Primary Modeling Dataset (EXPLICITLY SYNTHETIC):** `synthetic_india_cybercrime_withdrawals_2024_2025.csv` — `45,047` raw rows, `17` columns, covering `2024-01-01` to `2025-12-31` across `40` Indian districts in `10` states. Contains documented synthetic imperfections (missing banks/amounts/coords, 179 exact duplicates, 14 negative-amount anomalies, 12 timestamp anomalies). Generated strictly for pipeline prototyping because real NCRP/I4C case-level records are restricted.
2. **Real-World Open Reference Dataset:** `chicago_deceptive_practice_2023_2024.csv` — `34,182` real City of Chicago Police Department `DECEPTIVE PRACTICE` records (`2023-01-01` to `2024-12-31`, `22` columns). Used strictly for spatiotemporal sparsity and ATM/bank location context stress-testing; never mixed into Indian training splits.

See `docs/final/dataset_documentation.md`.

---

## 9. Data Preprocessing

From `45,047` raw rows:
- Removed `179` exact duplicates (`44,868` unique cleaned events).
- Normalized district/bank casing and whitespace, corrected negative amounts and inverted reporting timestamps, and preserved missingness flags.
- Filtered strictly `is_withdrawal_related == True` (`35,900` withdrawal events) for target construction while retaining the `8,968` non-withdrawal complaints separately as a contextual 30-day feature.
- Aggregated into a weekly Sunday-cutoff district panel (`3,880` post-embargo district-week rows: `Train 2,600`, `Val 680`, `Test 600`; `80` embargo rows excluded).
- Fitted `linear_standard`, `linear_minmax`, and `tree_unscaled` `ColumnTransformer` pipelines strictly on the training split (`preprocessing_pipelines.joblib`).

See `docs/final/preprocessing_documentation.md`.

---

## 10. Feature Engineering

Fifty-eight leakage-free features (`53` numeric + `4` one-hot nominal + `1` train-only frequency-encoded district feature) were engineered strictly from events `<= reference_date 23:59:59`:
- **Temporal & Lag Dynamics:** `count_prev_7d`, `count_prev_14d`, `count_prev_30d`, `lag_2w_count`..`lag_4w_count`, `rolling_mean_7d_4w`, `rolling_std_7d_4w`, `wow_count_change`, `trend_ratio_7d_vs_30d`, `days_since_last_event`, cyclical month/hour encodings (`sin_month`, `cos_month`, `sin_mean_hour_30d`, `cos_mean_hour_30d`), time-of-day shares.
- **Transaction & Banking Metadata:** `log1p_{median,mean,max,total}_amount_30d`, amount bracket shares (`<10k`, `10k-50k`, `50k-2L`, `>2L`), `unique_banks_30d`, `top_bank_count_30d`, `bank_concentration_hhi_30d`, public/private/payment bank shares, ATM/AEPS/mule channel shares, `non_withdrawal_complaint_count_30d`.
- **Geographic & Hierarchical Context:** `district_centroid_lat`, `district_centroid_lon`, `expanding_area_mean_7d` (strictly past expanding mean), `area_nonzero_rate_12w`, `area_ratio_vs_expanding_mean`, `state_total_prev_7d`, `state_total_prev_30d`, `area_share_of_state_30d`, `district_rank_in_state_30d`.

---

## 11. Supervised ML Methodology

- **Chronological Partitioning:** Train (`2024-02-04` to `2025-04-27`, 65 weeks), 7-day embargo (`2025-05-04`), Validation (`2025-05-11` to `2025-08-31`, 17 weeks), 7-day embargo (`2025-09-07`), Locked Test (`2025-09-14` to `2025-12-21`, 15 weeks).
- **Cross-Validation:** 5-fold embargoed expanding-window temporal CV inside the training partition for hyperparameter tuning.
- **Single-Pass Locked Test:** Model architecture, hyperparameters, and classification decision threshold (`0.42`) were frozen using Validation only before touching the Locked Test set once.

---

## 12. Classification Algorithms

Four supervised classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`) were trained and tuned against three non-ML baselines (`baseline_majority_dummy`, `baseline_prev_7d_threshold`, `baseline_ma4w_ranker`). Target: `high_activity = 1` if `future_7d_withdrawal_count >= 13` (training 80th quantile; positive prevalence: Train `21.50%`, Val `16.62%`, Test `25.17%`).

**Selected Final Classifier:** `logistic_regression_tuned` (threshold `0.42`) — chosen for highest CV PR-AUC (`0.6748`), strongest Validation PR-AUC (`0.5526`), best calibration (`Val Brier 0.1073`), and lowest train-to-validation overfitting gap.

---

## 13. Regression Algorithms

Five supervised regressors (`LinearRegression`, `PoissonRegressor`, `DecisionTreeRegressor`, `RandomForestRegressor`, `XGBRegressor`) were compared against three historical baselines (`baseline_prev_7d`, `baseline_ma4w`, `baseline_expanding_mean`). Target: exact `future_7d_withdrawal_count >= 0` (Train mean `8.54`, variance `35.23`, overdispersion `4.12`).

**Selected Final Supervised ML Regressor:** `xgboost_regressor_tuned` — best CV MAE (`3.3167`), best ML Validation MAE (`3.1689`) and RMSE (`4.2198`), zero negative predictions (`min=3.6361` on Test), and native multi-feature non-linear modeling.

---

## 14. Model Evaluation

### Locked Test Set Results (600 District-Weeks: `2025-09-14` to `2025-12-21`)

| Task | Model | Key Locked Test Metrics |
| :--- | :--- | :--- |
| **Classification** | `logistic_regression_tuned` (th=0.42) | Accuracy `0.8083`, Precision `0.6286`, Recall `0.5828`, F1 `0.6048`, Specificity `0.8842`, ROC-AUC `0.8578`, PR-AUC `0.6785`, Brier `0.1275`, Precision@5 `0.7067`, Precision@10 `0.6133`, Recall@10 `0.6308` (CM: `TP=88, TN=397, FP=52, FN=63`) |
| **Regression** | `xgboost_regressor_tuned` | MAE `3.5417`, RMSE `4.9534`, R² `0.4630`, Poisson Deviance `2.2388`, Top-10 Capture `41.27%`, Mean Bias `-0.3823`, Negative Preds `0` (`min=3.6361, max=20.2038`) |
| **Latest Week Backtest** (`2025-12-22..28`, n=40) | Both Frozen Models | Reg MAE `2.7586`, RMSE `3.3997`, R² `0.4828`; Cls Accuracy `0.8500`, F1 `0.5000`, ROC-AUC `0.8457`, Top-10 Reg Overlap `6/10` |

**Honest Baseline Note:** On the summer 2025 Validation split, the non-ML `baseline_expanding_mean` (`Val MAE 3.0735`, `RMSE 4.1331`) slightly outperformed `xgboost_regressor_tuned` (`Val MAE 3.1689`, `RMSE 4.2198`), while `xgboost_regressor_tuned` outperformed it on 5-fold expanding CV (`3.3167` vs `3.3620`) and significantly outperformed `baseline_ma4w` (`3.4062`) and `baseline_prev_7d` (`4.0618`). This reflects strong structural geographic persistence in the synthetic series and is transparently documented across the dashboard and reports.

---

## 15. Geographic Analysis

Across `2024-01-01` to `2025-12-31` (`35,900` observed withdrawal events across 40 districts in 10 states):
- Strong Pareto concentration: Top 10 districts account for `41.6%` of total observed withdrawal activity.
- All 40 districts are anchored to verified `district_administrative_centroid` coordinates inside India (`lat 6.0–37.5`, `lon 68.0–97.5`), matched 1-to-1 with `data/geographic/reference/geographic_master_districts.csv`.

---

## 16. Forecasting Methodology

Using the strictly point-in-time feature cutoff `2025-12-31 23:59:59` (`max_abs_diff = 0.0` bit-for-bit parity with Phase 3):
- **Prospective Horizon:** `2026-01-01` to `2026-01-07` (7 unseen future days).
- **Flagged High-Activity Districts (`P >= 0.42`):** **7 districts** — Bengaluru Urban (`77.8%`, `16.50` events), Hyderabad (`75.8%`, `17.00`), Gurugram (`68.2%`, `15.12`), Gautam Buddha Nagar (`56.2%`, `15.10`), Mumbai Suburban (`55.3%`, `12.57`), Chennai (`47.3%`, `11.55`), and Jaipur (`44.0%`, `13.52`).
- **Separate Ranking Agreement:** Spearman `ρ = 0.9694`, `9/10` Top-10 overlap, `7` transparently flagged disagreements (`2` threshold divergences: Mumbai Suburban & Chennai; `5` ordinal rank gaps).
- **Uncertainty Bounds:** Split-conformal 80% half-width `±4.62` events/7d (Locked Test empirical coverage `73.3%`, Validation `80.3%`) and 90% half-width `±6.62` events/7d (Locked Test empirical coverage `87.0%`, Validation `90.3%`).

---

## 17. Dashboard Implementation

A 7-workspace React + TypeScript + Tailwind + Leaflet + Recharts web application served by Express (`server.ts` on port `3000`):
1. **Executive Overview:** KPI deck, 24-month historical trend, Top-5 separate classification/regression cards, and governance disclosures.
2. **Geographic Map:** Interactive Leaflet OpenStreetMap centroid map, 26-week district trend + prospective conformal bands, and embedded Phase 6 Folium & Plotly maps.
3. **District Rankings:** Searchable, filterable 40-district table showing separate rankings, 80%/90% intervals, `<5 (suppressed)` counts, disagreement flags, and latest-week backtest audit.
4. **Model Performance:** Full classification/regression benchmark tables, Locked Test ROC/PR curves, confusion matrix, and probability reliability calibration diagnostics.
5. **Explainability (SHAP):** Multi-model permutation consensus, LinearExplainer/TreeExplainer global SHAP attributions, and local district case explanations.
6. **Intelligence Reports:** Live configurable briefing with direct binary **PDF**, **CSV**, **Markdown**, and **JSON** downloads, 10 Phase 6 static charts lightbox, and 14/14 validation gate audit.
7. **About Project:** Full problem framing, synthetic-data disclosure, responsible-use principles, and 8-phase audit status.

---

## 18. Results Based on Actual Evaluation

All numbers in this report come verbatim from executed pipeline artifacts (`outputs/phase_4/`, `outputs/phase_6/`, `src/data/phase5VerifiedSummary.json`) and were independently verified in Phase 8 by **32 automated tests** (`20/21` Python unittest passes with `1` honest runtime skip for live `.joblib` load in the Node preview container + `11/11` Node API & End-to-End parity passes). Zero metrics were fabricated.

---

## 19. Limitations

1. **Synthetic Modeling Data:** Primary models were trained on an explicitly synthetic Indian prototype; metrics do **not** establish real-world NCRP/I4C accuracy.
2. **District-Centroid Precision:** Coordinates represent administrative district centroids rather than ATM/branch street locations or polygon boundaries.
3. **Baseline Parity in Regression:** Strong historical district persistence allows the expanding mean baseline to match ML regressors on stationary summer validation periods.
4. **Conformal Under-Coverage Under Seasonal Shift:** Locked Test 80% empirical coverage (`73.3%`) fell slightly below nominal `80%` due to Q4 seasonal surge drift relative to summer validation.
5. **Container Artifact Snapshot Gap:** `models/final/`, `outputs/phase_5/`, `docs/phase_4/`, and `docs/phase_5/` were absent from the restored workspace snapshot (mitigated via verified `src/data/phase5VerifiedSummary.json` and preserved Phase 4 `.joblib` models + Phase 6 forecast outputs); live `.joblib` inference requires a Python ML environment (`requirements.txt`).

---

## 20. Future Scope

1. Retraining and calibration on authorized, de-identified NCRP/I4C historical complaint feeds inside secure government infrastructure.
2. Incorporating official Survey of India / Census district polygon boundaries (`GeoJSON`) and verified bank/ATM density covariates.
3. Adaptive online conformal prediction (ACI) to maintain exact 80%/90% coverage across seasonal festival surges.
4. Role-based access control (RBAC) and encrypted audit logging for multi-agency deployment.

---

## 21. Conclusion

The SIH26184 Cybercrime Cash-Withdrawal Location Forecasting prototype demonstrates a rigorous, leakage-free, privacy-preserving supervised machine learning workflow from raw metadata validation through calibrated geospatial forecasting and actionable intelligence reporting. By keeping classification and regression outputs distinct, quantifying uncertainty transparently, enforcing small-count privacy suppression, and auditing every pipeline stage with automated tests, the system provides a trustworthy foundation ready for authorized institutional data onboarding.

---

## 22. References (Verified Sources)

1. **City of Chicago Data Portal** — *Crimes - 2001 to Present (`ijzp-q8t2`, filtered `DECEPTIVE PRACTICE`, 2023–2024)*. Chicago Police Department. URL: `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2`
2. **National Cyber Crime Reporting Portal (NCRP) & I4C**, Ministry of Home Affairs, Government of India — *Public Cybercrime Reporting Framework (Helpline 1930)*. URL: `https://cybercrime.gov.in`
3. **Pedregosa et al. (2011)** — *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research, 12, 2825–2830.
4. **Chen, T., & Guestrin, C. (2016)** — *XGBoost: A Scalable Tree Boosting System*, Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
5. **Lundberg, S. M., & Lee, S.-I. (2017)** — *A Unified Approach to Interpreting Model Predictions (SHAP)*, Advances in Neural Information Processing Systems (NeurIPS 30).
6. **Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018)** — *Distribution-Free Predictive Inference for Regression*, Journal of the American Statistical Association, 113(523), 1094–1111.
