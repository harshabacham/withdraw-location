# 10. Phase 2 Completion Report — SIH 2026 (SIH26184)
## Dataset Collection, Inspection & Feasibility Analysis

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase Completed:** Phase 2 — Dataset Collection & Understanding  
**Status:** Complete — Awaiting User Review Before Phase 3  

---

## 1. Dataset Sources Investigated (12 Legitimate Sources Audited)

1. Indian Cyber Crime Coordination Centre (I4C) — NCRP / Helpline 1930 / CFCFRMS
2. National Crime Records Bureau (NCRB) — *Crime in India* (Chapter 9A: Cyber Crimes)
3. Open Government Data (OGD) Platform India (`data.gov.in`)
4. Reserve Bank of India (RBI) — Annual Report Fraud Statistics, DBIE & IFSC/MICR Directory
5. Local Government Directory (LGD), Ministry of Panchayati Raj, Govt. of India
6. FBI Internet Crime Complaint Center (IC3) Annual Reports
7. City of Chicago Data Portal — *Crimes - 2001 to Present* (`DECEPTIVE PRACTICE`)
8. NYC Open Data — *NYPD Complaint Data*
9. MLG-ULB Credit Card Fraud Detection Dataset (Kaggle)
10. PaySim Mobile Money Fraud Simulator Dataset (BTH / Kaggle)
11. Sparkov Synthetic Credit Card Fraud Dataset (GitHub / Kaggle)
12. Feedzai NeurIPS 2022 Bank Account Fraud (BAF) Dataset Suite

*(Full 15-point audit per source: `docs/phase_2/01_dataset_source_research.md`.)*

---

## 2. Official Source Links Verified

- I4C / NCRP: `https://cybercrime.gov.in` & PIB releases (`PRID=2238477`, `PRID=2238711`)
- NCRB: `https://ncrb.gov.in` & `https://ncrb.gov.in/crime-in-india-year-wise.html?year=2022&keyword=`
- OGD India: `https://data.gov.in`
- RBI: `https://www.rbi.org.in` | `https://www.rbi.org.in/scripts/AnnualReportPublications.aspx` | `https://www.dbie.rbi.org.in` | `https://www.rbi.org.in/Scripts/IFSCMICRDetails.aspx`
- India LGD: `https://lgdirectory.gov.in`
- FBI IC3: `https://www.ic3.gov`
- City of Chicago Data Portal: `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2`
- NYC Open Data: `https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/5uac-wuy4`
- ULB Credit Card Fraud: `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`
- PaySim: `https://www.kaggle.com/datasets/ealaxi/paysim1` (`urn:nbn:se:bth-13651`)
- Sparkov: `https://github.com/namebrandon/Sparkov_Data_Generation`
- Feedzai BAF: `https://github.com/feedzai/bank-account-fraud`

---

## 3. Datasets Successfully Accessed

1. **Real Public Open-Government Reference (Downloaded & Preserved Untouched):**
   - `data/raw/real/chicago_deceptive_practice_2023_2024.csv` (`HTTP 200 OK`, `10,270,920` bytes, SHA-256 logged in `data/metadata/real_chicago_provenance.json`).
2. **RBI Public Portal (`https://www.rbi.org.in`):** Verified reachable (`HTTP 200 OK`); confirmed to host annual aggregate fraud summaries and static branch directories only.
3. **Documented Synthetic Prototype Dataset (Generated Cleanly in Isolated Folder):**
   - `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` (reproducible seed `20260218`, metadata logged in `data/metadata/synthetic_dataset_provenance.json`).

---

## 4. Datasets Unavailable (With Verified Reasons)

1. **I4C / NCRP (1930) Event-Level Withdrawal Logs:** Strictly restricted to authorized law-enforcement agencies and banking nodal officers under investigative confidentiality and DPDP Act 2023 (and automated HTTP probe timed out `000ERR`).
2. **NCRB / OGD India (`ncrb.gov.in`, `data.gov.in`):** Automated cloud HTTP probes timed out (`000ERR`); more fundamentally, both publish **annual aggregate statistics only**—no event timestamps, amounts, banks, or cash-withdrawal locations.
3. **NYC Open Data Legacy YTD CSV (`5kqy-mqhx`):** Returned `HTTP 404` on live check; also lacks Indian jurisdiction, transaction amounts, and bank identifiers.
4. **Kaggle Datasets (ULB, PaySim, Sparkov, BAF):** Require Kaggle authentication and were classified **Category D (Not Suitable)** due to zero geography (ULB/PaySim/BAF), 2-day or 30-day duration (ULB/PaySim), or wrong domain (U.S. retail POS / account opening).

---

## 5. Selected Datasets & Rationale

Because **zero publicly accessible Category A real Indian event-level datasets exist**, we selected a strictly isolated **Two-Dataset Track** (never merged):
1. **Real Public Reference (Category B — Partially Suitable):** `data/raw/real/chicago_deceptive_practice_2023_2024.csv` — provides genuine messy open-government financial/deceptive-practice crime records for spatiotemporal stress-testing and empirically confirms that victim complaint locations (`APARTMENT`/`RESIDENCE` = 50.42%) must not be conflated with `ATM`/`BANK` locations (`4.60%`).
2. **Synthetic Indian Prototype (Software Prototyping & Architecture Validation Only):** `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` — matches the canonical Phase 1 institutional schema (timestamps, 40 Indian districts across 10 states, INR amounts, 11 banks / 4 RBI categories, explicit `location_type`, and 80%/20% withdrawal vs. non-withdrawal mix) so Phases 3–8 can be built, audited, and demonstrated rigorously while remaining drop-in ready for authorized institutional data.

---

## 6. Verified Record & Column Counts

- **Real Chicago Reference:** **`34,182` rows × `22` columns** (`23.156 MB` in memory; `utf-8`).
- **Synthetic Indian Prototype:** **`45,047` rows × `17` columns** (`38.4994 MB` in memory; `utf-8`).

---

## 7. Dataset Time Coverage

- **Real Chicago Reference:** `2023-01-01 00:00:00` to `2024-12-31 23:11:00` (**730 days**, 24 continuous months, 0 missing weeks; `1,230–1,620` rows/month; `64–481` rows/week).
- **Synthetic Indian Prototype:** `2024-01-01 00:13:12` to `2025-12-31 21:57:41` (**730 days**, 24 continuous months, 0 missing weeks; `1,575–2,386` rows/month; `178–559` total rows/week; `146–458` withdrawal-related rows/week).

---

## 8. Geographic Granularity

- **Finest Reliable Granularity Selected:** **District-Level (`district`)** — 40 canonical Indian districts (across 10 states) in the synthetic prototype; 24 Police Districts in the Chicago reference.
- **Coordinate Reality:** Coordinates in the synthetic dataset are **static district centroids** (40 unique points); coordinates in Chicago are **block-anonymized street points**. Neither dataset supports ATM-level or terminal-level prediction, and no coordinates were invented.

---

## 9. Data Dictionary Summary

Documented completely in `docs/phase_2/04_data_dictionary.md` across four separated sections:
- **Section A (Raw Columns):** All 17 synthetic prototype columns + 22 Chicago reference columns with dtypes, valid examples, missingness, cardinality, and validation rules.
- **Section B (Derived Feature Candidates):** Planned point-in-time ($\le t$) temporal, amount, bank, and geographic features (not yet engineered).
- **Section C (Future Targets):** `future_7d_withdrawal_count` and `high_activity` (not yet constructed).
- **Section D (Excluded Columns):** `record_ref_id`, `is_synthetic_record`, `id`, `case_number`, `arrest`, `updated_on`, `block`, `location`, and all PII categories.

---

## 10. Missing-Value Summary

- **Synthetic Indian Prototype (`1.3359%` overall; 0 columns >20%):** `withdrawal_channel` `6.975%` (`3,142` rows — caused by Pandas parsing literal `"None"` on non-withdrawal phishing rows as `NaN`), `bank_name` `3.510%` (`1,581`), `bank_category` `3.510%` (`1,581`), `complaint_reported_timestamp` `2.511%` (`1,131`), `transaction_amount` `1.998%` (`900`), `city` `1.796%` (`809`), `geo_latitude`/`geo_longitude` `1.205%` (`543`). Core `event_timestamp`, `state`, and `district` are `0.00%` missing.
- **Real Chicago Reference (`1.3052%` overall; 0 columns >20%):** `location_description` `7.984%` (`2,729`), coordinate columns `4.143%` (`1,416`), `community_area` `0.018%` (`6`).

---

## 11. Duplicate Record Summary

- **Synthetic Indian Prototype:** **`179` exact duplicate extra rows (`0.3974%`)** (preserved untouched in raw file; documented for Phase 3 deduplication).
- **Real Chicago Reference:** **`0` exact duplicates (`0.00%`)**.

---

## 12. Data Quality Problems Identified (Preserved Raw for Phase 3 Handling)

1. **Formatting Collisions (Synthetic):** `district` has **`80` raw unique values instead of `40`** due to `675` rows with whitespace/lowercase variants; `bank_name` has **`22` raw unique values instead of `11`** due to uppercase variants.
2. **Invalid Values (Synthetic):** **`14` negative transaction amounts** and **`12` inverted timestamps** (`complaint_reported_timestamp < event_timestamp`).
3. **CSV `"None"` Parsing Trap (Synthetic):** `3,142` non-withdrawal phishing rows had literal `"None"` parsed as `NaN` in `withdrawal_channel`.
4. **Right-Skewed Amount Outliers (Synthetic):** `4,431` rows exceed 1.5×IQR (`₹92,326`), up to `₹25,72,386.55` (genuine heavy-tailed financial fraud; **do NOT delete**—apply `log1p` and train-only winsorization in Phase 3).
5. **Post-Event Leakage Columns (Real Chicago):** `arrest` and `updated_on` must be excluded from any modeling.

---

## 13. Sensitive Fields Identified

- **Direct Personal PII Found:** **Zero (`0`)** in both datasets (verified by automated column-name + regex value scan in `src/data/inspect_dataset.py`).
- **Quasi-Identifiers / IDs Marked for Exclusion:** `record_ref_id` (synthetic), `id`, `case_number`, `block`, `location` (Chicago). Institutional `bank_name` and administrative district centroids are confirmed non-PII.

---

## 14. Classification Target (`high_activity`) Feasibility

- **Public Real Indian Data:** **Not Feasible** (annual aggregates only).
- **Real Chicago Reference:** **Feasible with Limitations** (U.S. districts only; no amount/bank predictors; 59% zero-week sparsity on the 4.6% ATM/Bank subset).
- **Synthetic Indian Prototype:** **Feasible (Prototype Software Validation Only)** — training-only Q80 threshold ($\tau_{\text{train}} = 13.0$) yields balanced minority positive rates of `21.50%` (Train), `16.56%` (Val), `23.97%` (Test); Q85 ($\tau_{\text{train}} = 14.0$) yields `17.89%` / `14.06%` / `19.26%`.

---

## 15. Regression Target (`future_7d_withdrawal_count`) Feasibility

- **Public Real Indian Data:** **Not Feasible**.
- **Real Chicago Reference:** **Feasible with Limitations** (missing bank/amount features; U.S. scope).
- **Synthetic Indian Prototype:** **Feasible (Prototype Software Validation Only)** — 40 districts × 105 weeks yields `1.52%` zero-event district-weeks, mean `8.582`, variance `36.592` (**overdispersion ratio `4.26 > 1`**, motivating Poisson GLM vs. tree-ensemble comparison in Phase 4).

---

## 16. Seven-Day Forecast Feasibility

**Feasible** on both 24-month event-level datasets (`730` continuous days, `0` missing weeks, 2 full seasonal cycles), providing ~97–98 usable non-overlapping weekly snapshots after a 30-day warm-up and two mandatory **7-day embargo gaps** between Train (~65 wks), Validation (~16 wks), and Locked Test (~16 wks).

---

## 17. Dataset Limitations

1. Real Indian event-level cybercrime cash-withdrawal data is legally restricted and unavailable publicly.
2. Real Chicago open data proves that generic financial-fraud complaints are predominantly logged at victims' residences (`50.42%`), not ATMs/banks (`4.60%`), and lacks Indian geography, transaction amounts, and bank metadata.
3. Neither dataset provides ATM-terminal coordinates or forensically verified cash-withdrawal locations.
4. Synthetic prototype data validates software engineering, anti-leakage pipelines, and analytical workflows ONLY—it **cannot** prove real-world criminal predictability.

---

## 18. Synthetic Data Requirement Confirmation

**Required for Prototyping — Strictly Isolated & Disclosed:** Because real NCRP/1930/bank cash-withdrawal logs are legally inaccessible publicly, the reproducible synthetic prototype (`data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv`) is required to build and test the complete Phase 3–8 supervised pipeline. It is physically isolated from `data/raw/real/`, tagged `is_synthetic_record = True`, free of pre-baked target labels, and designed for zero-code swap-in if an authorized SIH/institutional dataset is supplied later.

---

## 19. Phase 3 Preparation Checklist

- [x] Python 3.11.2 environment verified and pinned in `requirements.txt` (`pandas==3.1.1`, `numpy==2.4.6`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `plotly==7.2.0`, `scikit-learn==1.9.1`, `openpyxl==3.1.5`, `requests==2.34.2`).
- [x] Reusable read-only inspection, profiling, quality, and geographic modules built and verified warning-free under `src/data/`.
- [x] Raw real and synthetic datasets preserved untouched with SHA-256/seed provenance JSONs in `data/metadata/`.
- [x] All 11 provenance-labeled initial visualizations generated in `outputs/phase_2/visualizations/`.
- [x] Exact data quality fixes scoped for Phase 3: exact deduplication (`179` rows), `district` & `bank_name` trim/case/LGD standardization (`80->40`, `22->11`), explicit `"None"` handling for `withdrawal_channel`, quarantining `14` negative amounts & `12` inverted timestamps, filtering `is_withdrawal_related == True`, and excluding IDs/metadata flags.
- [ ] **Awaiting User Review & Approval** before beginning Phase 3 (Data Preprocessing, Point-in-Time Feature Engineering & Leakage-Free Target Construction).
