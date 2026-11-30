# 03 — Historical Geographic Baseline Analysis
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Strictly Observed Scope & Data Separation

All metrics in this report represent **strictly OBSERVED historical reported withdrawal activity** from **`2024-01-01` through `2025-12-31`** (`731` calendar days / `104.43` weeks; `35,900` withdrawal-related events across `40` districts and `10` states). Zero predicted values are mixed into historical files.

- **Script:** `src/forecasting/historical_geographic_analysis.py`
- **Outputs:**
  - `outputs/phase_6/historical_analysis/historical_district_summary.csv`
  - `outputs/phase_6/historical_analysis/historical_state_summary.csv`
  - `outputs/phase_6/historical_analysis/historical_monthly_series.csv`
  - `outputs/phase_6/historical_analysis/historical_weekly_district_series.csv`
  - `outputs/phase_6/historical_analysis/historical_geographic_summary.json`

---

## 2. Geographic Concentration Findings

- **Top 5 Districts Share:** **23.87%** of all national reported withdrawal events.
- **Top 10 Districts Share:** **41.60%** of all national reported withdrawal events.
- **Bottom 10 Districts Share:** **11.84%** of all national reported withdrawal events.
- **Spatial Disparity (Max-to-Min Ratio):** **5.77×** (`Bengaluru Urban`: `2,070` events vs. `Tiruchirappalli`: `359` events).
- **Small-Count Privacy Audit:** `10` districts recorded `<5` observed withdrawal events in the most recent trailing 7-day window (`2025-12-25` to `2025-12-31`) and are masked as `<5 (suppressed)` in public display fields.

---

## 3. Top 10 Observed Historical Districts (2024–2025)

| Hist Rank | Geographic ID | District | State | Total Observed Events | Full Hist Weekly Avg | Recent 4w Avg (Dec 2025) | Last 7d Observed | Hist High-Activity Rate (`>=13`) | Top Reported Bank | Median Reported Amt (INR) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | `IND_DIST_013` | Bengaluru Urban | Karnataka | 2,070 | 19.82 | 23.50 | 9 | 80.41% | State Bank of India | ₹18,734 |
| 2 | `IND_DIST_017` | Mumbai Suburban | Maharashtra | 1,858 | 17.79 | 11.50 | 9 | 77.32% | State Bank of India | ₹17,999 |
| 3 | `IND_DIST_029` | Hyderabad | Telangana | 1,671 | 16.00 | 15.75 | 19 | 74.23% | State Bank of India | ₹18,524 |
| 4 | `IND_DIST_033` | Gautam Buddha Nagar | Uttar Pradesh | 1,533 | 14.68 | 13.75 | 14 | 56.70% | State Bank of India | ₹19,804 |
| 5 | `IND_DIST_019` | Pune | Maharashtra | 1,436 | 13.75 | 10.25 | 11 | 50.52% | State Bank of India | ₹19,585 |
| 6 | `IND_DIST_003` | South Delhi | Delhi | 1,363 | 13.05 | 10.00 | 10 | 48.45% | State Bank of India | ₹18,228 |
| 7 | `IND_DIST_025` | Chennai | Tamil Nadu | 1,301 | 12.46 | 9.50 | 14 | 41.24% | State Bank of India | ₹18,082 |
| 8 | `IND_DIST_006` | Gurugram | Haryana | 1,299 | 12.44 | 14.00 | 25 | 44.33% | State Bank of India | ₹18,626 |
| 9 | `IND_DIST_038` | Kolkata | West Bengal | 1,244 | 11.91 | 10.25 | 9 | 42.27% | HDFC Bank | ₹19,158 |
| 10 | `IND_DIST_004` | West Delhi | Delhi | 1,161 | 11.12 | 10.50 | 10 | 34.02% | State Bank of India | ₹17,878 |

---

## 4. State-Level Observed Distribution (2024–2025)

| State Rank | State | Districts | Observed Events | National Share (%) | Weekly Avg | Last 30d Events | Mean District High-Activity Rate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Maharashtra | 4 | 5,019 | 13.98% | 48.06 | 171 | 40.21% |
| 2 | Delhi | 4 | 4,127 | 11.50% | 39.52 | 144 | 25.52% |
| 3 | Telangana | 4 | 3,983 | 11.09% | 38.14 | 168 | 30.93% |
| 4 | Uttar Pradesh | 4 | 3,975 | 11.07% | 38.06 | 150 | 23.97% |
| 5 | Haryana | 4 | 3,723 | 10.37% | 35.65 | 162 | 20.88% |
| 6 | Karnataka | 4 | 3,260 | 9.08% | 31.22 | 160 | 20.62% |
| 7 | West Bengal | 4 | 3,124 | 8.70% | 29.92 | 121 | 14.43% |
| 8 | Rajasthan | 4 | 3,016 | 8.40% | 28.88 | 125 | 11.34% |
| 9 | Jharkhand | 4 | 2,899 | 8.08% | 27.76 | 89 | 12.11% |
| 10 | Tamil Nadu | 4 | 2,774 | 7.73% | 26.56 | 100 | 12.12% |

---

## 5. Key Baseline Takeaways & Visualizations

- **Persistent Urban Metro Hubs + Late-December Surge Signals:** Metro districts (Bengaluru Urban, Mumbai Suburban, Hyderabad, Gautam Buddha Nagar) anchor structural activity, while **Gurugram** (`25` events in the final 7 days vs. `12.44/wk` historical mean) and **Hyderabad** (`19` in the final 7 days) showed elevated late-December momentum heading into `2026-01-01`.
- **Visual Artifacts:**
  - `outputs/phase_6/visualizations/01_historical_geographic_distribution.png`
  - `outputs/phase_6/visualizations/02_top_areas_historical_counts.png`
  - `outputs/phase_6/visualizations/03_historical_counts_over_time.png`
  - `outputs/phase_6/visualizations/04_historical_bank_and_amount_by_area.png`
