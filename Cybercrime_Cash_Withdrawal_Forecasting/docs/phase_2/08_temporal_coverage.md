# 08. Temporal Coverage Assessment — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  

---

## 1. Historical Time Range Summary

| Temporal Metric | Real Chicago Reference (`date`) | Synthetic Indian Prototype (`event_timestamp`) |
| :--- | :--- | :--- |
| **Earliest Available Date** | `2023-01-01 00:00:00` | `2024-01-01 00:13:12` |
| **Latest Available Date** | `2024-12-31 23:11:00` | `2025-12-31 21:57:41` |
| **Total Duration** | **730 days** (24 complete calendar months) | **730 days** (24 complete calendar months) |
| **Valid Timestamps** | `34,182 / 34,182` (`100.00%`) | `45,047 / 45,047` (`100.00%`) |
| **Secondary Timestamp Column** | `updated_on` (`2023-08-19` to `2026-11-26` — excluded as post-event leakage) | `complaint_reported_timestamp` (`2024-01-01` to `2026-01-05`; 2.51% missing; 12 inverted anomalies) |
| **Monthly Volume (Min / Median / Max)** | `1,230` / `1,418.5` / `1,620` records/month | `1,575` / `1,853.0` / `2,386` records/month |
| **Weekly Volume — All Records (Min / Median / Max)** | `64` / `320.0` / `481` records/week | `178` / `434.0` / `559` records/week |
| **Weekly Volume — Withdrawal-Related Only** | N/A (ATM/Bank subset = `1,571` total over 106 wks) | **`146` / `344.0` / `458` records/week** |
| **Missing Calendar Months (Zero-Record Gaps)** | **`0`** | **`0`** |
| **Missing Calendar Weeks (Zero-Record Gaps)** | **`0`** | **`0`** |
| **Seasonal Coverage** | **2 full annual cycles** (2023 + 2024) | **2 full annual cycles** (2024 + 2025) |

---

## 2. Feasibility of a Seven-Day Forecasting Horizon

**Verdict: FEASIBLE** for chronological supervised 7-day forecasting on the 24-month datasets (with synthetic prototype disclosure on the Indian dataset and non-Indian/missing-feature caveats on the Chicago reference).

### Evidence Supporting 7-Day Horizon Feasibility:
1. **Continuous Coverage Without Outages:** Zero missing weeks or months across 105–106 consecutive weeks ensures rolling 7d, 14d, 30d, and 90d lookback windows can be computed cleanly without false zero-outage distortion.
2. **Full Annual Seasonality Inside Training:** Spanning 24 months allows the training block (~16 months after 30–90d warm-up) to cover an entire 12-month seasonal cycle before predicting out-of-time validation and test windows.
3. **Sufficient Non-Overlapping Weekly Snapshots:** After reserving an initial 30-day feature warm-up window (4–5 weeks) and two mandatory **7-day embargo gaps** (2 weeks total), ~98 usable weekly reference dates remain across 40 districts (~3,920 non-overlapping `(district, reference_date)` supervised rows).

---

## 3. Proposed Chronological Split Boundaries (To Be Executed in Phase 3)

*(Strict zero-leakage protocol: every training target window ends strictly before the validation feature/reference window begins, separated by a 7-day embargo.)*

| Partition | Approximate Reference Date Range (Synthetic 2024–2025) | Usable Weekly Snapshots | District-Week Rows (40 Districts) | Permitted Operations |
| :--- | :--- | :---: | :---: | :--- |
| **Warm-up Buffer** | `2024-01-01` to `2024-01-31` | 0 emitted | 0 | History initialization for 30d rolling/lag features only |
| **Training Period** | `2024-02-04` to `2025-04-27` (~15 mos) | ~65 weeks | ~2,600 | Fit imputers/scalers/encoders, compute $\tau_{\text{train}}$, run expanding-window CV, train models |
| **Embargo Gap 1** | `2025-04-28` to `2025-05-04` (7 days) | 0 emitted | 0 | Prevents Train target window overlap with Validation |
| **Validation Period** | `2025-05-11` to `2025-08-24` (~3.5 mos) | ~16 weeks | ~640 | Tune hyperparameters, select probability threshold $\theta_{\text{val}}$, compare against naive baselines |
| **Embargo Gap 2** | `2025-08-25` to `2025-08-31` (7 days) | 0 emitted | 0 | Prevents Validation target window overlap with Locked Test |
| **Locked Test Period** | `2025-09-07` to `2025-12-21` (~3.5 mos)* | ~16 weeks | ~640 | Single untouched final evaluation (`future_7d` up to `2025-12-28`) |

*\*Final reference date stops 7 days prior to `2025-12-31` so the final test target window `(t, t+7]` is 100% observed with zero right-censoring.*

---

## 4. Reporting-Lag Temporal Consideration

In the synthetic Indian prototype, `complaint_reported_timestamp` lags `event_timestamp` by an average of ~18 hours (and `1,131` rows are missing `complaint_reported_timestamp`, while `12` rows have inverted timestamps). In Phase 3, we will document whether features are anchored strictly on `event_timestamp <= t` (retrospective event-time benchmark) and add an optional sensitivity note regarding operational reporting latency (Dal Pozzolo et al., 2014).
