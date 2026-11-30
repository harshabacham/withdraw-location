# 04. Outlier Analysis Report
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/detect_outliers.py` | **Audit Artifact:** `outputs/phase_3/reports/outlier_audit.json` | **Chart:** `outputs/phase_3/visualizations/01_univariate_amount_raw_vs_log.png`

---

## 1. Non-Destructive Outlier Policy

**Policy:** `NON_DESTRUCTIVE_RETAIN_AND_TRANSFORM`.  
Genuine high-value financial fraud transactions (e.g., ₹2L–₹19.9L mule account / branch cash-outs) and metropolitan surge weeks (e.g., 30–47 withdrawal events in a single district-week) are **never deleted**. Deleting them would erase the exact elevated-risk phenomena that investigators need to forecast. Only **physically impossible data-entry errors** (`14` negative transaction amounts and `12` inverted reported timestamps) were coerced to `NaN`/`NaT` with audit flags during Step 2 (Data Cleaning).

---

## 2. Quantitative Outlier Diagnostics (IQR & Z-Score)

| Feature Analyzed | Valid `N` | Min | Q1 | Median | Mean | Q3 | P99 | Max | Raw Skewness | IQR Upper Fence | Above IQR Fence (`N` / `%`) | `|Z| > 3` Raw (`N` / `%`) | `log1p` Skewness | `|Z| > 3` After `log1p` (`N` / `%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`transaction_amount` (Withdrawal > 0, ₹)** | `35,160` | `914.79` | `9,719.92` | `18,689.11` | `39,295.94` | `42,154.21` | `297,460.99` | `1,989,747.64` | `6.4564` | `90,805.66` | `3,611` (`10.27%`) | `693` (`1.971%`) | **`0.4357`** | `78` (`0.222%`) |
| **`reporting_lag_hours` (All valid, hrs)** | `43,735` | `0.25` | `5.19` | `12.47` | `18.09` | `25.12` | `83.45` | `198.70` | `2.0333` | `55.02` | `2,075` (`4.744%`) | `788` (`1.802%`) | **`-0.3015`** | `0` (`0.000%`) |
| **`panel_count_prev_7d` (events/wk)** | `3,880` | `0` | `4` | `7` | `8.61` | `12` | `29` | `47` | `1.4481` | `24.0` | `84` (`2.165%`) | `62` (`1.598%`) | `-0.4341` | `53` (`1.366%`) |
| **`panel_count_prev_30d` (events/30d)** | `3,880` | `2` | `21` | `33` | `37.20` | `48` | `103.21` | `140` | `1.1760` | `88.5` | `109` (`2.809%`) | `54` (`1.392%`) | `-0.1626` | `9` (`0.232%`) |
| **`panel_future_7d_withdrawal_count` (Target)** | `3,880` | `0` | `4` | `7` | `8.64` | `12` | `29` | `47` | `1.4245` | `24.0` | `84` (`2.165%`) | `61` (`1.572%`) | `-0.4382` | `53` (`1.366%`) |

---

## 3. Domain Causes & Transformation Decisions

1. **Reported Withdrawal Transaction Amounts (`skewness = 6.46 → 0.44` via `log1p`):**
   - **Cause:** Heterogeneous withdrawal channels create a natural heavy right tail—`AePS/BC` cash-outs have a median of `₹8,510` and `ATM` cash-outs have a median of `₹16,909`, whereas `Mule Cash-Out` (`₹56,099` median) and `Branch Counter` (`₹60,102` median) extend up to `₹19.90 lakh`.
   - **Handling:** Retain 100% of genuine positive transactions; engineer all panel monetary summaries on the **`log1p`** scale (`log1p_median_amount_30d`, `log1p_mean_amount_30d`, `log1p_max_amount_30d`, `log1p_total_amount_30d`), collapsing skewness from `6.46` to `0.44` and reducing `|Z| > 3` tail points from `1.97%` to `0.22%`.
2. **Complaint Reporting Lag Hours (`skewness = 2.03 → -0.30` via `log1p`):**
   - **Cause:** Victims often discover unauthorized transactions or investment scams several days post-withdrawal (median `12.47` hrs, P90 `41.87` hrs, max `198.70` hrs).
   - **Handling:** Retain all delayed reports; aggregate at the district-week level using the **median** (`median_reporting_lag_hrs_30d`), which is naturally robust to extreme upper-tail delays.
3. **District Weekly Event Counts (`panel_count_prev_7d` & `future_7d_withdrawal_count`):**
   - **Cause:** Metropolitan cybercrime hubs (Bengaluru Urban, Mumbai Suburban, Hyderabad, Gautam Buddha Nagar) and seasonal surge periods (e.g., October 2025) generate legitimate weekly counts of `25–47` events.
   - **Handling:** **Retain 100% of upper-tail counts.** These surge weeks represent the exact `high_activity == 1` clusters and upper-tail regression values that Phase 4 models must forecast accurately. Note also that the target variance (`36.39`) greatly exceeds the mean (`8.64`, **overdispersion ratio `4.21 > 1`**), guiding Phase 4 to consider Negative Binomial / Poisson-deviance / tree-based count regressors alongside standard RMSE models.
