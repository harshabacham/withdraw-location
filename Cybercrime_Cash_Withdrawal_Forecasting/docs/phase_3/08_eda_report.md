# 08. Exploratory Data Analysis (EDA) Report
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Dataset Disclosure:** All statistics and charts below come directly from executing Phase 3 scripts on the **Synthetic Indian Cybercrime Cash-Withdrawal Prototype Dataset** (`44,868` cleaned deduplicated events; `35,900` withdrawal-related events; `3,880` post-embargo district-week panel rows).  
> **Supporting Artifacts:** `outputs/phase_3/reports/eda_summary_stats.json` and 13 PNG figures in `outputs/phase_3/visualizations/01_*.png` through `13_*.png`.

---

## 1. Event Composition & Channel Separation

Of the **`44,868`** deduplicated cleaned events spanning **`2024-01-01`** to **`2025-12-31`**:
- **`35,900` (`80.012%`)** are **withdrawal-related events** (`is_withdrawal_related == True`) used to construct the withdrawal targets.
- **`8,968` (`19.988%`)** are **non-withdrawal cybercrime complaints** (`UPI Digital Transfer (Non-Cash)`: `5,839`; `Phishing Attempt (No Withdrawal)`: `3,129`), strictly excluded from target counts and used only as a trailing 30-day leading-indicator feature (`non_withdrawal_complaint_count_30d`).

| Withdrawal Channel | Withdrawal Event Count | Share of Withdrawals | Valid Amount Count | Median Reported Amount (₹) | Mean Reported Amount (₹) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ATM** | `15,121` | `42.12%` | `14,818` | `₹16,908.53` | `₹22,007.15` |
| **AePS/BC** | `9,111` | `25.38%` | `8,930` | `₹8,509.97` | `₹10,023.67` |
| **Mule Cash-Out** | `7,620` | `21.23%` | `7,450` | `₹56,099.23` | `₹83,137.33` |
| **Branch Counter** | `4,048` | `11.28%` | `3,962` | `₹60,102.40` | `₹87,495.87` |

**Insight (`04_bivariate_amount_by_channel_and_bank_cat.png`):** Reported transaction amounts are sharply stratified by **withdrawal channel**—Branch Counter (`₹60,102` median) and Mule Cash-Out (`₹56,099` median) carry `6.6×–7.1×` higher median ticket sizes than AePS/BC (`₹8,510`), whereas median reported amounts are nearly flat across bank categories (`₹18,245–₹18,921`).

---

## 2. Temporal Patterns (Monthly, Weekly, Diurnal & Reporting Lag)

- **Monthly Volume (`08_temporal_monthly_volume_and_median_amount.png`):** Withdrawal volume ranges from a low of **`1,241`** events (`2024-04`) to a festive-season peak of **`1,908`** events (`2025-10`), while monthly median reported amounts remain stable around `₹17,517–₹19,812`.
- **Day-of-Week Effect (`06_bivariate_dow_and_hour_patterns.png`):** Clear weekend surge—**Saturday (`5,617`)** and **Sunday (`5,585`)** average `~13.5%` higher withdrawal counts than weekdays (`Monday 5,034`, `Tuesday 5,140`, `Wednesday 4,927`, `Thursday 4,799`, `Friday 4,798`).
- **Diurnal Profile (`06_bivariate_dow_and_hour_patterns.png`):** Activity concentrates heavily in **Afternoon 12:00–17:59 (`13,811`, `38.47%`)** and **Morning 06:00–11:59 (`11,201`, `31.20%`)**, peaking at **11:00 (`2,605` events)** and reaching a trough at **02:00 (`338` events)**.
- **Reporting Latency:** Median complaint reporting lag is **`12.47 hours`**, with 90th percentile at **`41.87 hours`** (tail up to `198.70 hours`), reinforcing why near-real-time forecasting models must respect reporting delays and why district-week aggregation stabilizes short-term reporting noise.

---

## 3. Geographic Concentration & Spatial Structure

- **State Distribution (`09_geographic_state_and_pareto_concentration.png`):** Across `10` states, **Maharashtra (`5,019`)**, **Delhi (`4,127`)**, **Telangana (`3,983`)**, **Uttar Pradesh (`3,975`)**, and **Haryana (`3,723`)** lead overall volume; **Tamil Nadu (`2,774`)** and **Jharkhand (`2,899`)** form the lower tier.
- **District Pareto Concentration (`09_geographic_state_and_pareto_concentration.png` & `10_geographic_district_centroid_activity_map.png`):**
  - **Top 5 districts** (`Bengaluru Urban 2,070`, `Mumbai Suburban 1,858`, `Hyderabad 1,671`, `Gautam Buddha Nagar 1,533`, `Pune 1,436`) account for **`23.87%`** of all withdrawal events.
  - **Top 10 districts** (adding `South Delhi 1,363`, `Chennai 1,301`, `Gurugram 1,299`, `Kolkata 1,244`, `West Delhi 1,161`) capture **`41.60%`** of all withdrawals.
  - **Top 20 districts (50% of areas)** capture **`69.10%`** of total volume, compared with the bottom 5 districts (`Dakshina Kannada 402`, `Madurai 400`, `Warangal 385`, `Dharwad 366`, `Tiruchirappalli 359`).

---

## 4. Banking Sector Footprint

- **Bank Categories (`03_categorical_distributions.png`):** Public Sector banks account for **`16,769` (`46.71%`)**, Private Sector **`13,257` (`36.93%`)**, Payment Banks **`3,184` (`8.87%`)**, Cooperative/RRBs **`1,437` (`4.00%`)**, and `Unknown` **`1,253` (`3.49%`)**.
- **Top Canonical Banks (`05_bivariate_bank_and_top_districts.png`):** `State Bank of India` (`8,323`), `HDFC Bank` (`4,922`), `ICICI Bank` (`3,904`), `Punjab National Bank` (`3,513`), and `Axis Bank` (`2,661`).

---

## 5. Modeling-Relevant EDA Findings for Phase 4

1. **Strong Temporal Autocorrelation & Spatial Persistence (`11_correlation_matrix_train_features.png`):** On the training split, `expanding_area_mean_7d` (`r = 0.6529` with future count, `0.5259` with `high_activity`), `count_prev_30d` (`r = 0.6210`), `rolling_mean_7d_4w` (`r = 0.6197`), `count_prev_14d` (`r = 0.5999`), and `count_prev_7d` (`r = 0.5858`) demonstrate strong, genuine predictive signal without any leakage.
2. **Precursor Complaint Signal:** `non_withdrawal_complaint_count_30d` correlates strongly (`r = 0.5659`) with next-7-day withdrawal counts, validating retention of non-withdrawal cybercrime complaints as contextual features.
3. **Count Overdispersion (`13_target_distributions_across_splits.png`):** Across the panel, `future_7d_withdrawal_count` has `mean = 8.64`, `median = 7.0`, `variance = 36.39`, and **overdispersion `Var / Mean = 4.21`** (`4.12` Train, `3.85` Val, `4.82` Test), with `1.37%` valid zero-count rows. Phase 4 regression should therefore benchmark Poisson/Tweedie/Negative-Binomial-aware loss functions alongside Ridge and Gradient-Boosted/Random-Forest regressors.
4. **Class Balance & Temporal Drift (`07_temporal_weekly_trend_with_splits.png` & `13_target_distributions_across_splits.png`):** Using the frozen training threshold `τ_train = 13`, `high_activity` positive prevalence is **`21.50%` (Train)**, **`16.62%` (Val, May–Aug 2025)**, and **`25.17%` (Test, Sep–Dec 2025 festive surge)**—realistic seasonal shift that makes **PR-AUC, F1, Recall@Top-K, and Brier Score** far more informative than raw accuracy in Phase 4.

---

## 6. Visual Artifact Index (`outputs/phase_3/visualizations/`)

1. `01_univariate_amount_raw_vs_log.png` — Raw vs `log1p` reported amount histograms & boxplots.
2. `02_missing_values_before_after.png` — Missingness % before vs after event-level handling.
3. `03_categorical_distributions.png` — Event categories, withdrawal channels, and bank categories.
4. `04_bivariate_amount_by_channel_and_bank_cat.png` — `log1p(Amount)` by channel & bank category.
5. `05_bivariate_bank_and_top_districts.png` — Canonical bank frequencies & Top-15 districts.
6. `06_bivariate_dow_and_hour_patterns.png` — Day-of-week & 24-hour diurnal patterns.
7. `07_temporal_weekly_trend_with_splits.png` — Weekly total withdrawal counts with Train/Embargo/Val/Embargo/Test regions.
8. `08_temporal_monthly_volume_and_median_amount.png` — 24-month volume bar & median amount line.
9. `09_geographic_state_and_pareto_concentration.png` — State totals & 40-district Pareto concentration curve.
10. `10_geographic_district_centroid_activity_map.png` — District administrative centroid footprint map.
11. `11_correlation_matrix_train_features.png` — Training-split Pearson correlation heatmap.
12. `12_feature_selection_mi_and_fscores_train.png` — Train-only Top-15 Mutual Information rankings.
13. `13_target_distributions_across_splits.png` — `high_activity` class balance & count density across Train/Val/Test.
