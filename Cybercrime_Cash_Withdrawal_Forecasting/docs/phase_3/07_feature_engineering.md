# 07. Feature Engineering Specification (Temporal, Geographic & Transaction)
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Modules:** `src/preprocessing/temporal_features.py`, `src/preprocessing/transaction_features.py`, `src/preprocessing/geographic_features.py`  
> **Granularity:** District-level (`40` canonical Indian districts across `10` states) × non-overlapping weekly Sunday reference cutoff dates `t` (`99` raw snapshots `2024-02-04` to `2025-12-21`, yielding `97` modeling snapshots / `3,880` rows after excluding `2` embargo weeks = `80` rows).

---

## 1. Strict Point-in-Time Construction Contract

For every `(district, reference_date t)` observation:
- **Feature Cutoff Timestamp:** `feature_cutoff_ts = t 23:59:59`.
- **Historical Data Permitted:** ONLY deduplicated events satisfying `event_timestamp <= feature_cutoff_ts`.
- **Target Window (Strictly Excluded from Features):** `(t 23:59:59, t + 7 days 23:59:59]` (`target_window_start = t + 1d`, `target_window_end = t + 7d`).
- **Warm-Up Period:** `30` days (`2024-01-01` to `2024-02-03`) reserved so the very first weekly snapshot (`2024-02-04`) has a complete 30-day trailing history.

---

## 2. Engineered Feature Inventory (`58` Final Selected Features: `53` Numeric + `5` Categorical)

*(Initially `54` candidate numeric + `5` categorical = `59` features were engineered; `lag_1w_count` was pruned during train-only feature selection because it is mathematically identical to `count_prev_7d` with `|r| = 1.0000`.)*

### A. Temporal, Calendar, Lag, Rolling & Diurnal Features (`26` Selected: `25` Numeric + `1` Categorical)

| Feature Name | Type | Formula / Point-in-Time Definition (`<= cutoff_ts`) | Domain Rationale |
| :--- | :--- | :--- | :--- |
| `ref_year`, `ref_month`, `ref_week_of_year` | Numeric | Calendar attributes of cutoff date `t`. | Captures macro annual drift & calendar seasonality. |
| `sin_month`, `cos_month` | Numeric | $\sin(2\pi m/12), \cos(2\pi m/12)$. | Smooth cyclical seasonality without Dec→Jan discontinuity. |
| `is_month_boundary` | Binary | `1` if `day(t) >= 26` or `day(t) <= 5` else `0`. | Captures salary-cycle / billing-cycle ATM withdrawal surges. |
| `count_prev_7d`, `count_prev_14d`, `count_prev_30d` | Numeric | Exact district withdrawal counts in `[t-6, t]`, `[t-13, t]`, `[t-29, t]`. | Multi-horizon recent activity intensity. |
| `lag_2w_count`, `lag_3w_count`, `lag_4w_count` | Numeric | Non-overlapping prior 7-day block counts (`t-13..t-7`, `t-20..t-14`, `t-27..t-21`). | Autoregressive weekly persistence & decay structure. |
| `rolling_mean_7d_4w`, `rolling_std_7d_4w` | Numeric | Mean and sample SD across the 4 trailing 7-day blocks ending at `t`. | Local baseline level and week-to-week volatility. |
| `wow_count_change` | Numeric | `count_prev_7d - lag_2w_count`. | Short-term acceleration / deceleration signal. |
| `trend_ratio_7d_vs_30d` | Numeric | `count_prev_7d / ((count_prev_30d / (30/7)) + 1)`. | Normalized surge ratio relative to trailing 30-day run-rate. |
| `days_since_last_event` | Numeric | Days elapsed since most recent withdrawal in district (`<= t`, capped at `90` if none). | Recency / dormancy signal for intermittent districts. |
| `weekend_event_share_30d` | Numeric | Fraction of past 30-day district withdrawals occurring on Sat/Sun. | Differentiates weekend-heavy ATM spikes from weekday branch cash-outs. |
| `sin_mean_hour_30d`, `cos_mean_hour_30d` | Numeric | Circular mean of past 30-day event hours (`0–23`). | Smooth cyclical representation of district peak withdrawal hour. |
| `share_morning_30d`, `share_afternoon_30d`, `share_evening_30d`, `share_night_30d` | Numeric | Proportions of past 30-day events in `06–11`, `12–17`, `18–23`, `00–05`. | Diurnal behavioral fingerprint per district. |
| `peak_tod_mode_30d` | Categorical (OHE) | Dominant time-of-day bucket in trailing 30 days. | Interpretable peak-hour regime indicator. |
| `median_reporting_lag_hrs_30d` | Numeric | Median `(complaint_reported_timestamp - event_timestamp)` in hours (`<= t`, valid pairs only). | Robust measure of local reporting latency (resistant to tail delays). |

### B. Transaction Amount, Banking & Channel Features (`21` Selected: `19` Numeric + `2` Categorical)

*(All amounts reflect **reported** complaint/withdrawal amounts, never claimed as verified forensic losses.)*

| Feature Name | Type | Formula / Point-in-Time Definition (`<= cutoff_ts`) | Domain Rationale |
| :--- | :--- | :--- | :--- |
| `log1p_median_amount_30d`, `log1p_mean_amount_30d`, `log1p_max_amount_30d`, `log1p_total_amount_30d` | Numeric | `log1p` of median, mean, max, and cumulative positive reported amounts over `[t-29, t]`. | Stabilizes heavy right-skew (`6.46 → 0.44`) while preserving financial scale signal. |
| `share_amt_lt_10k_30d`, `share_amt_10k_50k_30d`, `share_amt_50k_2l_30d`, `share_amt_gt_2l_30d` | Numeric | Share of valid past 30d withdrawal amounts in `<₹10k`, `₹10k–50k`, `₹50k–2L`, `≥₹2L`. | Distinguishes low-ticket AePS/ATM micro-cash-outs from high-ticket mule/branch cash-outs. |
| `unique_banks_30d` | Numeric | Distinct known canonical banks (`!= 'Unknown_Bank'`) in district over past 30d. | Institutional breadth of fraud exposure. |
| `top_bank_count_30d` | Numeric | Event count of the single most-affected bank in district over past 30d. | Concentration of localized bank-targeted campaigns. |
| `bank_concentration_hhi_30d` | Numeric | Herfindahl-Hirschman Index $\sum_b s_b^2$ across known banks in past 30d. | `1.0` = single-bank concentration; lower = diversified multi-bank activity. |
| `share_public_bank_30d`, `share_private_bank_30d`, `share_payment_bank_30d` | Numeric | Trailing 30d shares by RBI bank sector category. | Captures public vs private vs payment-bank targeting mix. |
| `dominant_bank_category_30d` | Categorical (OHE) | Modal bank category over trailing 30d. | Nominal sector regime indicator. |
| `bank_missing_rate_30d` | Numeric | Fraction of past 30d district withdrawals with `flag_bank_missing == True`. | Tracks metadata reporting completeness without imputing fake banks. |
| `share_atm_channel_30d`, `share_aeps_channel_30d`, `share_mule_channel_30d` | Numeric | Trailing 30d proportions of `ATM`, `AePS/BC`, and `Mule Cash-Out` withdrawals (`Branch Counter` is reference). | Channel-mix signature strongly linked to urban vs semi-urban cash-out patterns. |
| `dominant_channel_30d` | Categorical (OHE) | Modal withdrawal channel in past 30d. | Nominal channel regime indicator. |
| `non_withdrawal_complaint_count_30d` | Numeric | Trailing 30d count of **non-withdrawal** complaints (UPI digital transfer + phishing) in the same district. | Leading precursor signal: phishing/UPI spikes often precede local cash-out waves. |

### C. Geographic Context Features (`11` Selected: `9` Numeric + `2` Categorical)

*(Strictly verified district-level granularity; zero fabricated street/ATM coordinates.)*

| Feature Name | Type | Formula / Point-in-Time Definition (`<= cutoff_ts`) | Domain Rationale |
| :--- | :--- | :--- | :--- |
| `district` | Categorical (Freq) | Canonical Indian district name (`40` districts), train-only frequency encoded. | Primary spatial entity key. |
| `state` | Categorical (OHE) | Canonical parent state (`10` states), one-hot encoded on Train. | Macro regional & state-police jurisdiction indicator. |
| `district_centroid_lat`, `district_centroid_lon` | Numeric | Verified district administrative centroid coordinates (India `[6–38°N, 68–98°E]`). | Enables tree models to learn spatial proximity without inventing ATM coordinates. |
| `expanding_area_mean_7d` | Numeric | Strictly causal expanding historical mean of `count_prev_7d` per district up to `t`. | Strongest structural baseline of district activity (**no future leakage**). |
| `area_nonzero_rate_12w` | Numeric | Trailing 12-week (~90d) fraction of weeks with `count_prev_7d > 0`. | Persistence / activity continuity metric. |
| `area_ratio_vs_expanding_mean` | Numeric | `count_prev_7d / (expanding_area_mean_7d + 1)`. | Detects abnormal local surge above a district's own historical baseline. |
| `state_total_prev_7d`, `state_total_prev_30d` | Numeric | Aggregate trailing 7d / 30d withdrawal counts across all districts in parent state (`<= t`). | Regional spillover / state-wide campaign context. |
| `area_share_of_state_30d` | Numeric | `count_prev_30d / (state_total_prev_30d + 1)`. | District's relative dominance inside its parent state. |
| `district_rank_in_state_30d` | Numeric | Dense rank (`1 = highest`) of district's trailing 30d count inside its parent state at `t`. | Relative intrastate priority rank. |
