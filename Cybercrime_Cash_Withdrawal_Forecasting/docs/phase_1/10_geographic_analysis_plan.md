# 10. Geographic Feature Engineering & Spatial Analysis Plan — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Purpose & Core Design Rule

The geographic analysis layer bridges tabular complaint metadata, supervised ML models, and operational spatial visualization. Two non-negotiable rules govern this plan:
1. **Supervised Forecasting Only as Core Engine:** Geographic forecasts are driven by our **supervised classification and regression models**—NOT by replacing supervised forecasting with unsupervised clustering (K-Means / DBSCAN).
2. **Granularity Fidelity:** Spatial outputs strictly reflect the precision supported by the dataset (e.g., district-level or city-level polygons/centroids) and explicitly distinguish *observed historical activity*, *model-predicted future activity*, *uncertainty*, and *verified forensic information*.

---

## 2. Geographic Aggregation & Standardization Strategy

Raw cybercrime records frequently contain inconsistent naming (`"Bengaluru Urban"`, `"Bangalore"`, `"BLR"`, `"Gurugram"`, `"Gurgaon"`). Before any modeling or mapping:
1. **Canonical Name Normalization:** Trim whitespace, normalize case, apply curated synonym/alias tables, and map states/districts to official **India Local Government Directory (LGD)** codes (`lgdirectory.gov.in`) or verified municipal registries.
2. **Unmatched Record Audit:** Any record failing geographic mapping is quarantined into an audit table (never silently assigned to a default district) and reported in the Dataset Quality summary.
3. **Hierarchical Roll-up:** Maintain clean parent-child keys (`state_code -> district_code -> [optional city_code / grid_id]`) so analysts can drill down from national/state overview to district/city detail while preserving strict consistency.

---

## 3. Geographic Feature Generation Plan

### 3.1 District-Level & City-Level Features (Standard Tier)
Generated strictly from historical records with timestamp $\le t$:
- **Historical Area Activity Baseline:** Expanding historical mean weekly count (`expanding_area_mean_7d`), trailing 7d/14d/30d/90d counts, and historical non-zero active-week ratio.
- **Relative Regional Context:** Parent state's trailing 7d/30d total (`state_total_prev_7d`) and area $g$'s historical share of state volume (`area_share_of_state_30d`) to distinguish localized anomalies from statewide surges.
- **Local Volatility & Recency:** Days elapsed since the last reported withdrawal event in area $g$ (`days_since_last_event`), trailing 4-week standard deviation, and week-over-week acceleration.
- **Spatial Neighbor Spillover (If Adjacency Polygons Available):** Using official district boundary GeoJSON polygons (queen/rook contiguity), compute **spatial lag features**—specifically the trailing 7d and 30d mean/sum of reported activity in immediately adjacent neighboring districts (`neighbor_mean_prev_7d`), strictly $\le t$. This captures cross-border cash-out displacement without requiring raw street coordinates.

### 3.2 Coordinate-Based Features (Conditional Tier — Only If Reliable & Authorized)
Enabled **strictly** when Phase 2 confirms valid, authorized coordinates representing reported withdrawal locations:
- **Coordinate Validation:** Reject `(0, 0)`, out-of-bounds coordinates outside the country/region bounding box, and known geocoder default fallbacks.
- **Coarse Centroid Context:** Area centroid latitude/longitude and distance to nearest major urban/transit center (if externally verified).
- **Privacy Guardrail:** Never plot or store raw victim residential points; aggregate to administrative polygons or minimum-threshold spatial grids.

### 3.3 Geographic Grid Systems (Conditional Tier — Only If Justified)
- **When Justified:** Only if the dataset has dense, verified point coordinates (e.g., $\ge 85\%$ coordinate coverage over a metropolitan area) where administrative boundaries are too coarse.
- **Standard Grid Choice:** Uniform **H3 hexagonal grid** (e.g., resolution 6 or 7, ~3–5 km edge) or equal-area square grid (5 km × 5 km) to eliminate irregular polygon-size distortion (Modifiable Areal Unit Problem — MAUP).
- **Privacy Suppression:** Suppress or roll up grid cells with fewer than a minimum historical threshold (e.g., $< 3$ historical events) in public/shared exports to prevent re-identification.

---

## 4. Producing a Geographic Activity Forecast From Supervised Outputs

For each supported geographic unit $g$ at forecast reference date $t$ (targeting horizon $(t, t+7]$), the Geographic Forecasting Engine executes a transparent four-step pipeline:

1. **Supervised Classification Inference:** Outputs $\hat{p}_{g,t} = P(\text{high\_activity}_{g,t} = 1 \mid \mathbf{x}_{g,t})$ and binary flag $\hat{y}_{g,t}$.
2. **Supervised Regression Inference:** Outputs expected event count $\hat{c}_{g,t} = \widehat{\text{future\_7d\_withdrawal\_count}}_{g,t} \ge 0$.
3. **Uncertainty & Context Attachment:**
   - Attach historical baseline comparison: $\text{delta\_vs\_ma4w}_{g,t} = \hat{c}_{g,t} - \text{rolling\_mean\_7d\_4w}_{g,t}$.
   - Attach model-calibrated uncertainty indicator: e.g., validation MAE/RMSE band for similar-volume districts, ensemble tree spread (IQR across Random Forest trees), or low-sample warning flag when area $g$ has sparse historical data.
   - Attach top-5 local SHAP / feature-attribution drivers explaining *why* the models scored area $g$ at this level.
4. **Area-Wise Prediction Ranking & Priority Tiering:**
   - Rank areas primarily by **Classifier High-Activity Probability ($\hat{p}_{g,t}$)** and **Expected Count ($\hat{c}_{g,t}$)** (with transparent sorting toggles in the dashboard so analysts can sort by probability, expected count, or projected increase over historical baseline).
   - Assign clear, non-accusatory analytical tiers (e.g., *Tier 1: Priority Analytical Review*, *Tier 2: Elevated Watch*, *Tier 3: Baseline Monitoring*) using validation-calibrated thresholds.

---

## 5. Strict Epistemic Separation in Visualization & Reporting

Every map layer, KPI card, table column, and report section MUST visually and textually separate four distinct categories of information:

| Information Category | Visual & Textual Treatment | Example Label |
| :--- | :--- | :--- |
| **1. Historical Observed Activity** | Rendered on dedicated "Historical Analysis" layer using sequential neutral/blue palette; exact past date range printed prominently. | *"Observed Reported Events (Past 30 Days: 2025-05-16 to 2025-06-15)"* |
| **2. Model-Predicted Future Activity** | Rendered on dedicated "Forecasting" layer using distinct amber/orange/crimson sequential ramp with dashed/hatched styling or explicit badge; future target window printed prominently. | *"Model-Predicted Expected Count & High-Activity Probability (Forecast Window: 2025-06-16 to 2025-06-22)"* |
| **3. Model Uncertainty & Limitations** | Displayed alongside every area's forecast via confidence/error range, data-sparsity warning badge, and location-type disclosure. | *"Expected: 4.2 events (Validation MAE ±1.4) • Sparse History Caution • Based on Reported Metadata"* |
| **4. Verified Information** | Explicitly marked as **Unavailable / Pending Law-Enforcement Verification** unless an authorized external forensic verification flag exists in the ingested dataset. | *"Verification Status: Unverified Analytical Lead — Requires Bank Switch / Investigator Confirmation"* |

---

## 6. Geographic Visualization Plan (Folium + Plotly)

1. **Choropleth Map (Primary for District/State Units):** Color-coded administrative boundaries (GeoJSON) showing side-by-side or toggleable layers for *Historical Observed Counts* vs. *Forecasted High-Activity Probability* vs. *Predicted 7-Day Count*.
2. **Interactive Area Hover / Pop-Up Cards:** Clicking any district/city displays:
   - Standardized area name & LGD code.
   - Historical counts (prev 7d, prev 30d, 4-week avg).
   - Forecasted `high_activity` probability & expected 7-day count with validation error band.
   - Top 3–5 model drivers (e.g., recent 7d surge, rising bank concentration, high-value transaction shift).
   - Location-type & verification disclaimer.
3. **Area-Wise Ranked Table & Comparison Bar Chart (Plotly):** Sortable watchlist of Top-$K$ forecasted regions paired with historical vs. forecasted comparison bars so analysts can rapidly inspect spatial shifts.
