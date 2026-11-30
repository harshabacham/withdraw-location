# SIH 2026 Final Presentation Pack — SIH26184

**Problem Statement ID:** SIH26184  
**Project Title:** Cybercrime Cash-Withdrawal Location Forecasting  

---

## PART A — 10-SLIDE SIH PRESENTATION DECK CONTENT

### Slide 1: Project Title & Team Information
- **Title:** Cybercrime Cash-Withdrawal Location Forecasting
- **Problem Statement ID:** SIH26184 (Smart India Hackathon 2026)
- **Subtitle:** Supervised Machine Learning Classification & Count Regression for District-Level 7-Day Withdrawal Activity Forecasting
- **Team Name:** `[PLACEHOLDER: Insert SIH Team Name]`
- **Team Leader & Members:** `[PLACEHOLDER: Insert Member Names & Roles]`
- **Institution / Mentor:** `[PLACEHOLDER: Insert College / Institute & Mentor Details]`

### Slide 2: Problem Statement & Motivation
- **Challenge:** Online financial fraud converts digital transfers into physical cash rapidly via ATMs, AEPS touchpoints, and mule bank accounts, making retrospective response too slow.
- **SIH26184 Mandate:** Estimate likely geographic withdrawal clusters from cybercrime complaint metadata (time, amount, bank, geography) using supervised ML classification & regression plus an actionable intelligence report.
- **Why Proactive 7-Day District Forecasting Matters:** Enables cyber-coordination cells and bank nodal officers to focus preventive advisories and triage capacity ahead of reporting surges—without profiling individuals.

### Slide 3: Existing System & Its Limitations
- **Purely Reactive Dashboards:** Current portals report past counts without 7-day forward forecasts or uncertainty intervals.
- **Conflated Signals:** Frequently blend general complaints and verified withdrawals, or collapse metrics into opaque, unvalidated "risk scores."
- **High Variance in Simple Heuristics:** Last-7-day persistence suffers high forecast error (`Val MAE 4.0618`, `R² 0.0487`).
- **Explainability & Privacy Gaps:** Lack SHAP driver attribution, model disagreement audits, and `<5` small-count suppression.

### Slide 4: Proposed Solution
- **Dual Supervised ML Engine (Strictly Separate Outputs):**
  - **Classification (`logistic_regression_tuned`, `th = 0.42`):** Forecasts probability of elevated district reporting (`>= 13` events/7d).
  - **Regression (`xgboost_regressor_tuned`):** Forecasts expected 7-day withdrawal event count with validation-calibrated split-conformal 80% (`±4.62`) & 90% (`±6.62`) intervals.
- **Zero-Leakage Temporal Design:** Strict chronological splits + 7-day embargoes (`80` boundary rows dropped) + train-only preprocessing.
- **Actionable Intelligence Platform:** 7-workspace React + Express web dashboard with interactive Leaflet/Folium/Plotly maps, SHAP explanations, and downloadable PDF/CSV/Markdown/JSON briefings.

### Slide 5: Dataset & Data Preprocessing
- **Explicitly Labeled Dual Datasets:**
  - **Primary Prototype (EXPLICITLY SYNTHETIC):** `45,047` raw rows -> `44,868` deduplicated (`179` duplicates removed) -> `35,900` withdrawal-related events across `40` Indian districts (`10` states), `2024-01-01` to `2025-12-31`.
  - **Real Open Reference:** `34,182` real City of Chicago `DECEPTIVE PRACTICE` records (`2023–2024`) used strictly for spatiotemporal sparsity stress-testing.
- **58 Leakage-Free Features:** Lag/rolling counts, cyclical time encodings, `log1p` transaction amounts, bank HHI concentration, ATM/AEPS/mule channel shares, non-withdrawal complaint buildup, and district-in-state hierarchy.
- **Zero PII & Strict Location Separation:** Complaint vs. withdrawal records kept distinct; `0` PII columns; train-only imputers/scalers/frequency encoders (`preprocessing_pipelines.joblib`).

### Slide 6: Supervised Machine Learning Methodology
- **Chronological Partitioning (`3,880` post-embargo district-weeks):**
  - `Train`: `2,600` rows (`2024-02-04` to `2025-04-27`) | 7d Embargo | `Val`: `680` rows (`2025-05-11` to `2025-08-31`) | 7d Embargo | `Locked Test`: `600` rows (`2025-09-14` to `2025-12-21`).
- **Target Threshold (`tau = 13`):** Derived strictly from `Train` 80th percentile (`Train 21.5%`, `Val 16.6%`, `Test 25.2%` positive).
- **Algorithms Evaluated:**
  - *Classifiers:* Logistic Regression, Decision Tree, Random Forest, XGBoost vs. Majority, Prev-7d, MA4W baselines.
  - *Regressors:* Linear, Poisson GLM, Decision Tree, Random Forest, XGBoost vs. Prev-7d, MA4W, Expanding-Mean baselines.
- **Explainability:** Multi-model permutation consensus + SHAP (`LinearExplainer` & `TreeExplainer`).

### Slide 7: Model Evaluation & Actual Results
- **Classification — `logistic_regression_tuned` (Locked Test, `n = 600`, `th = 0.42`):**
  - **ROC-AUC:** `0.8578` | **PR-AUC:** `0.6785` | **F1:** `0.6048` | **Accuracy:** `80.83%`
  - **Precision / Recall:** `0.6286` / `0.5828` | **Precision@5:** `70.67%` | **Precision@10:** `61.33%` | **Brier:** `0.1275`
  - Beats strongest non-ML baseline (`baseline_ma4w_ranker`, Val PR-AUC `0.4645` vs `0.5526`).
- **Regression — `xgboost_regressor_tuned` (Locked Test, `n = 600`):**
  - **MAE:** `3.5417` | **RMSE:** `4.9534` | **R²:** `0.4630` | **Top-10 Capture:** `41.27%` | **Negative Preds:** `0`
  - **Honest Baseline Finding:** `baseline_expanding_mean` achieved `Val MAE 3.0735` vs ML `3.1689`, while `xgboost_regressor_tuned` won 5-fold expanding CV (`3.3167` vs `3.3620`) and latest-week backtest (`MAE 2.7586`).
- *Suggested Visuals:* `outputs/phase_6/visualizations/10_calibration_and_interval_coverage.png` & Dashboard Model Performance screenshot `[PLACEHOLDER: Insert Dashboard Screenshot]`.

### Slide 8: Geographic Forecasting & Live Dashboard
- **Prospective Forecast (`2026-01-01` to `2026-01-07`, Cutoff `2025-12-31`, `14/14` Gate Passed):**
  - **7 Districts Flagged High-Activity (`P >= 0.42`):** Bengaluru Urban (`77.8%`, `16.50`), Hyderabad (`75.8%`, `17.00`), Gurugram (`68.2%`, `15.12`), Gautam Buddha Nagar (`56.2%`, `15.10`), Mumbai Suburban (`55.3%`, `12.57`), Chennai (`47.3%`, `11.55`), Jaipur (`44.0%`, `13.52`).
  - **Separate Ranking Agreement:** Spearman `ρ = 0.9694`, `9/10` Top-10 overlap, `2` threshold divergences surfaced transparently.
- **7-Workspace Web Dashboard:** Overview, Interactive Leaflet/Folium/Plotly Maps, District Rankings, Model Performance, SHAP Explainability, Intelligence Reports (PDF/CSV/MD/JSON), About Project.
- *Suggested Visuals:* `outputs/phase_6/visualizations/06_top_areas_predicted_count_and_uncertainty.png` & `08_classification_vs_regression_agreement.png`.

### Slide 9: Innovation, Impact, Limitations & Future Scope
- **Key Innovations:** Strictly separate classification & count regression with split-conformal intervals, explicit model-disagreement transparency, `<5` small-count API & report privacy masking, and automated end-to-end verification (`31/32` tests executed & passed; `1` honest ML-runtime skip).
- **Honest Limitations:** Trained on an explicitly synthetic Indian prototype (does not prove real-world NCRP accuracy); district-centroid spatial resolution; conformal coverage drops slightly under Q4 seasonal shift (`73.3%` vs `80%`).
- **Future Scope:** Retrain on authorized de-identified NCRP/I4C data inside government infrastructure, integrate Census GeoJSON polygons & RBI ATM density, adopt Adaptive Conformal Inference (ACI), and add RBAC.

### Slide 10: Conclusion & Live Demonstration Workflow
- **Conclusion:** A complete, reproducible, leakage-free, privacy-first supervised ML forecasting platform ready for institutional data onboarding.
- **Live Demo Path (3 Minutes):**
  1. Executive Overview & Mandatory Synthetic Disclosure
  2. Geographic Map (Leaflet District Drill-Down + 26-Week Trend + Folium/Plotly Views)
  3. District Rankings & Model Disagreement Audit (Mumbai Suburban & Chennai)
  4. Model Performance (Locked Test ROC/PR & Honest Regression Baseline Comparison)
  5. SHAP Explainability & Instant Binary PDF/CSV Report Download

---

## PART B — PROJECT ABSTRACT (SHORT)

Cybercrime cash-out networks rapidly liquidate stolen digital funds across geographic hubs. For **SIH26184**, we built an end-to-end supervised machine learning forecasting system that estimates next-7-day district-level cybercrime cash-withdrawal reporting clusters from aggregated complaint metadata (time, amount, bank, channel, and geography). Enforcing strict chronological splits with 7-day embargoes, zero PII, and separate classification (`logistic_regression_tuned`, Locked Test ROC-AUC `0.8578`, PR-AUC `0.6785`) and count regression (`xgboost_regressor_tuned`, Locked Test MAE `3.5417`, split-conformal 80%/90% intervals) models on an explicitly synthetic 45,047-row Indian prototype, the system delivers 14/14 validated prospective district forecasts through a 7-workspace React + Express dashboard with downloadable PDF, CSV, Markdown, and JSON intelligence briefings.

---

## PART C — 2-MINUTE ELEVATOR PITCH

> "Good morning judges. Our project for **SIH26184 — Cybercrime Cash-Withdrawal Location Forecasting** addresses a critical gap in cybercrime analytics: existing dashboards only look backward at complaints after stolen money has already been withdrawn.
>
> Instead of using unsupervised clustering or inventing an opaque risk score, we designed a strict **dual supervised machine learning architecture**. First, a tuned Logistic Regression classifier estimates the probability that each Indian district will cross an elevated 7-day withdrawal reporting threshold—achieving **0.8578 ROC-AUC, 0.6785 PR-AUC, and 70.7% Precision@5** on a strictly locked chronological test set, beating every non-ML baseline. Second, a tuned XGBoost count regressor estimates the exact expected 7-day withdrawal count with **split-conformal 80% and 90% uncertainty intervals**, while honestly benchmarking itself against historical expanding-mean baselines.
>
> Everything is engineered with zero data leakage: 58 temporal, banking, and geographic features computed strictly up to the cutoff timestamp, separated by 7-day embargoes between train, validation, and locked test splits. Because real NCRP case data is restricted, we explicitly label our 45,047-row Indian dataset as synthetic and validated spatial sparsity against 34,182 real Chicago deceptive-practice records.
>
> Finally, analysts interact with a live 7-page web dashboard featuring interactive district maps, SHAP explainability, transparent model-disagreement alerts, `<5` small-count privacy masking, and one-click downloadable PDF and CSV intelligence reports—backed by 31 passing automated verification tests."

---

## PART D — 5-MINUTE TECHNICAL EXPLANATION

1. **Problem Formulation & Anti-Leakage Engineering (60s):** Explain why weekly district panels (`40 districts × 97 usable weeks = 3,880 post-embargo rows`) with strict `event_timestamp <= cutoff_ts` filtering, two 7-day embargoes (`80` rows dropped), and train-only `tau = 13` (80th percentile) eliminate look-ahead bias. Distinguish complaint location vs. withdrawal-related records (`35,900` withdrawal events vs. `8,968` non-withdrawal complaints used as a lagged feature).
2. **Feature Engineering & Preprocessing Pipelines (60s):** Walk through the 58 features—lag/rolling counts, cyclical month/hour encodings, `log1p` amounts, bank concentration HHI, ATM/AEPS/mule channel shares, and district-in-state relative rank—and explain train-only `ColumnTransformer` pipelines (`linear_standard` vs `tree_unscaled`, `TrainOnlyFrequencyEncoder` returning `0.0` for unseen categories).
3. **Supervised Model Selection, Explainability & Honesty (75s):** Present the 5-fold embargoed expanding-window CV results showing why regularized `logistic_regression_tuned` (CV PR-AUC `0.6748`, Val Brier `0.1073`, threshold `0.42`) beat overfit untuned trees (`xgboost_classifier` Train `0.9101` vs CV `0.6241`). Share the honest regression finding: `baseline_expanding_mean` achieved `Val MAE 3.0735` vs `xgboost_regressor_tuned` `3.1689`, while XGBoost won 5-fold CV (`3.3167` vs `3.3620`) and delivered zero negative counts on Locked Test (`MAE 3.5417`, `R² 0.4630`). Show SHAP top drivers (`expanding_area_mean_7d`, `count_prev_7d`, `non_withdrawal_complaint_count_30d`, `log1p_total_amount_30d`).
4. **Prospective Forecasting, Uncertainty & Disagreement Transparency (55s):** Explain the `2026-01-01..07` prospective run (`14/14` validation gate), split-conformal intervals (`±4.62` at 80%, `±6.62` at 90%), why Mumbai Suburban & Chennai show threshold divergence (`P >= 0.42` vs count `< 13` with 80% CI crossing `13`), and why we never merge rankings into an unvalidated composite score.
5. **Security, Privacy & Full-Stack Verification (50s):** Cover Express + React architecture, strict input validation, `path.resolve` file confinement, `<5` small-count masking in both JSON APIs and PDF/CSV reports, zero PII, zero dependency vulnerabilities (`bun audit`), and live execution of `npm run test:python` + `npm run test:api`.

---

## PART E — LIVE DEMONSTRATION SCRIPT

1. **Start at Executive Overview:** Point out the synthetic dataset disclosure banner, the 7 flagged high-activity districts (`2026-01-01 to 2026-01-07`), the 24-month historical volume trend, and separate Top-5 Classification vs. Top-5 Regression cards.
2. **Switch to Geographic Map:** Toggle between Classification Probability and Regression Count layers on the Leaflet map. Click **Bengaluru Urban (`IND_DIST_013`)** to load its live 26-week historical trend + prospective conformal bounds via `/api/districts/IND_DIST_013/series`. Switch to the embedded Phase 6 Folium and Plotly interactive maps.
3. **Switch to District Rankings:** Filter by **Disagreements Only** to highlight **Mumbai Suburban** and **Chennai**, explaining how keeping classification and regression separate surfaces nuance that a single risk score would hide. Point out `<5 (suppressed)` small-count privacy protection and the latest completed-week backtest (`MAE 2.76`, `85%` accuracy).
4. **Switch to Model Performance & Explainability:** Show the Locked Test ROC (`0.8578`) and PR (`0.6785`) curves, the 2×2 operational confusion matrix, and the honest regression baseline verdict. Open **Explainability (SHAP)** to show local feature attributions for Bengaluru Urban and a false-alert case in Mumbai Suburban.
5. **Switch to Intelligence Reports & About Project:** Select a state filter (e.g., `Maharashtra` or `All India`), click **Download PDF** and **Export CSV** to demonstrate real downloadable binary PDF 1.4 and CSV files, inspect the `14/14` Validation Gate tab, and finish on **About Project** showing full Phase 1–8 governance and audit status.

---

## PART F — FREQUENTLY ASKED TECHNICAL QUESTIONS (WITH HONEST ANSWERS)

**Q1: Is this trained on real NCRP / I4C cybercrime data?**  
*A:* No. Real NCRP/I4C case-level withdrawal records are restricted government data. We explicitly generated and labeled a 45,047-row synthetic Indian prototype (`is_synthetic: true`) for pipeline prototyping, and supplemented it with 34,182 real public Chicago Police Department `DECEPTIVE PRACTICE` records to stress-test spatiotemporal sparsity. We explicitly state across the dashboard and reports that synthetic metrics do not prove real-world accuracy; the pipeline is architected to retrain cleanly once authorized institutional data is plugged in.

**Q2: Why did you choose Logistic Regression over XGBoost for classification?**  
*A:* On 5-fold embargoed temporal CV and summer Validation, untuned XGBoost overfit heavily (Train PR-AUC `0.9101` vs CV `0.6241`). Even after tuning, `logistic_regression_tuned` achieved the highest CV PR-AUC (`0.6748`), strongest Validation PR-AUC (`0.5526`), best probability calibration (`Val Brier 0.1073`, `Test ECE 0.0478`), and clean linear SHAP explainability.

**Q3: Why did the simple expanding-mean baseline beat XGBoost on Validation MAE?**  
*A:* Because district-level reporting volumes in the synthetic panel exhibit strong long-run persistence, making `expanding_area_mean_7d` the dominant signal. Rather than hiding that result, we report it transparently. `xgboost_regressor_tuned` won 5-fold expanding-window CV (`3.3167` vs `3.3620`), beat `MA4W` and `Prev7d` decisively, produced zero negative counts, and captures multi-feature shifts (like non-withdrawal complaints and recent momentum) that a univariate mean cannot.

**Q4: Why not combine classification probability and regression count into one 0–100 Risk Score?**  
*A:* Arbitrary weighted risk scores destroy calibration and mask meaningful disagreements. For instance, Mumbai Suburban has `P(High) = 55.3%` (flagged) but an expected count of `12.57` (just under `13`, with 80% CI `[7.9, 17.2]`). Keeping both outputs separate lets analysts see both the momentum alert and the conservative point estimate.

**Q5: How do you prevent data leakage and protect citizen privacy?**  
*A:* Leakage is prevented via strict `event_timestamp <= cutoff_ts` filtering, two 7-day embargoes (`80` rows removed), train-only `tau = 13`, and train-only imputers/scalers/encoders—verified by automated tests. Privacy is protected by zero PII ingestion, administrative district-centroid aggregation, zero individual profiling, and masking observed 7-day counts `< 5` to `null` in JSON APIs and `<5 (suppressed)` in UI/PDF/CSV outputs.
