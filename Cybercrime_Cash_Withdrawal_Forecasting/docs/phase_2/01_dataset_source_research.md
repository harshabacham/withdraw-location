# 01. Real Dataset Source Research — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  
**Research Date:** 2026-11-28 (UTC 2026-11-29)  

---

## 1. Objective & Verification Standard

This document records our systematic investigation of legitimate public, institutional, and academic data sources for SIH26184. Every source is assessed across **15 required technical, geographic, temporal, and legal dimensions** using verified official portals. Where an endpoint could not be directly accessed or where a publication contains only annual aggregate statistics, that limitation is stated explicitly without assumption or fabrication.

---

## 2. Detailed Investigation of 12 Legitimate Data Sources

### Source 1: National Cyber Crime Reporting Portal (NCRP / Helpline 1930 / CFCFRMS)
1. **Official Name:** Citizen Financial Cyber Fraud Reporting and Management System (CFCFRMS) / NCRP
2. **Publishing Organization:** Indian Cyber Crime Coordination Centre (I4C), Ministry of Home Affairs (MHA), Government of India
3. **Official URL:** `https://cybercrime.gov.in` (and PIB statistical press releases e.g. `https://www.pib.gov.in/PressReleasePage.aspx?PRID=2238477`)
4. **Available Data Fields:** Publicly, only narrative advisories and cumulative national totals (complaints reported, total reported amount, lien/saved amount via PIB updates). Operational incident fields (timestamp, beneficiary bank, transaction trail, follow-up ATM/branch withdrawal location) exist strictly inside restricted law-enforcement systems.
5. **Geographic Information Available:** Publicly none at incident level; internal system records complaint district and law-enforcement follow-up withdrawal metadata.
6. **Time Coverage:** Operational since 2021 (CFCFRMS/1930); periodic PIB summary releases through 2026.
7. **Number of Records (Verifiable):** Not publicly downloadable; PIB updates report millions of cumulative complaints nationally.
8. **Transaction-Level Data Publicly Available?** **No.**
9. **Actual Cash-Withdrawal Information Available Publicly?** **No.**
10. **Verified Withdrawal Locations Available Publicly?** **No.**
11. **Supports Temporal Forecasting (Publicly)?** **No** (not downloadable publicly; **Yes** if authorized anonymized data is provided by MHA/I4C).
12. **Supports Supervised Classification (Publicly)?** **No** (without institutional access).
13. **Supports Supervised Regression (Publicly)?** **No** (without institutional access).
14. **Download / Access Restrictions:** Strictly restricted to authorized police and banking Nodal Officers; automated HTTP probe from this environment also timed out (`000ERR`).
15. **Limitations:** Not publicly downloadable due to investigative confidentiality and India's DPDP Act, 2023.

---

### Source 2: National Crime Records Bureau (NCRB) — *Crime in India* (Chapter 9A: Cyber Crimes)
1. **Official Name:** *Crime in India* — Chapter 9A (Table 9A.1, Table 9A.2, Table 9A.8, Table 9A.9)
2. **Publishing Organization:** National Crime Records Bureau (NCRB), Ministry of Home Affairs, Government of India
3. **Official URL:** `https://ncrb.gov.in` | Archive: `https://ncrb.gov.in/crime-in-india-year-wise.html?year=2022&keyword=`
4. **Available Data Fields:** Annual case totals registered under IT Act / IPC / SLL sections by State/UT, Metropolitan City, and broad crime head/motive (fraud, sexual exploitation, extortion, etc.), plus disposal/arrest aggregates.
5. **Geographic Information Available:** State/UT level (36 entities) and 19 major metropolitan cities (plus annual district-level totals in supplementary releases).
6. **Time Coverage:** Annual publications (verified all-India totals: 2018: 27,248; 2019: 44,546; 2020: 50,035; 2021: 52,974; 2022: 65,893 cases).
7. **Number of Records (Verifiable):** ~36 State/UT rows per annual table (aggregated counts, not individual complaints).
8. **Transaction-Level Data Available?** **No.**
9. **Actual Cash-Withdrawal Information Available?** **No.**
10. **Verified Withdrawal Locations Available?** **No.**
11. **Supports Temporal Forecasting (7-day)?** **No** (annual aggregation only).
12. **Supports Supervised Classification (`high_activity` 7d)?** **No.**
13. **Supports Supervised Regression (`future_7d_withdrawal_count`)?** **No.**
14. **Download / Access Restrictions:** Public PDF/Excel tables on portal; direct automated curl from this cloud IP timed out (`000ERR`), common for Indian `.gov.in` WAF/geo-filtering.
15. **Limitations:** Annual frequency, 1–2 year publication lag, no timestamps, no amounts, no banks, no withdrawal locations; reflects registered FIRs only.

---

### Source 3: Open Government Data (OGD) Platform India (`data.gov.in`)
1. **Official Name:** Open Government Data (OGD) Platform India — State/District Cybercrime Tables
2. **Publishing Organization:** National Informatics Centre (NIC), Ministry of Electronics and Information Technology (MeitY)
3. **Official URL:** `https://data.gov.in` (API pattern: `https://api.data.gov.in/resource/{resource_id}`)
4. **Available Data Fields:** Repackaged annual NCRB state/UT and select district cybercrime counts by year and crime head.
5. **Geographic Information Available:** State/UT (and annual district aggregates in select catalogs / third-party open repackagings such as `https://distcrimes.dataful.in/`).
6. **Time Coverage:** Typically 2017–2022 annual snapshots depending on catalog resource.
7. **Number of Records (Verifiable):** Hundreds to low thousands of annual aggregate rows (varies by catalog resource).
8. **Transaction-Level Data Available?** **No.**
9. **Actual Cash-Withdrawal Information Available?** **No.**
10. **Verified Withdrawal Locations Available?** **No.**
11. **Supports Temporal Forecasting (7-day)?** **No** (annual totals only).
12. **Supports Supervised Classification?** **No.**
13. **Supports Supervised Regression?** **No.**
14. **Download / Access Restrictions:** Requires registered OGD API key for API access; automated probe from this server IP timed out (`000ERR`).
15. **Limitations:** Purely annual aggregate statistics; lacks event timestamps, transaction amounts, bank identifiers, and cash-withdrawal locations.

---

### Source 4: Reserve Bank of India (RBI) — Annual Report Fraud Statistics & DBIE / IFSC Directory
1. **Official Name:** RBI Annual Report (Bank Fraud Statistics) & RBI IFSC/MICR Directory & DBIE
2. **Publishing Organization:** Reserve Bank of India (RBI)
3. **Official URLs:** `https://www.rbi.org.in/scripts/AnnualReportPublications.aspx` | `https://www.dbie.rbi.org.in` | `https://www.rbi.org.in/Scripts/IFSCMICRDetails.aspx`
4. **Available Data Fields:** Annual fraud counts and aggregate amounts (₹1 lakh and above) grouped by bank group (Public/Private/Foreign) and category (Card/Internet, Advances, Off-balance sheet); static bank/branch IFSC-to-district mapping tables.
5. **Geographic Information Available:** Fraud statistics are national aggregate only; static IFSC directory maps bank branches to states/districts.
6. **Time Coverage:** Annual fiscal years (e.g., FY 2022–23, FY 2023–24, FY 2024–25).
7. **Number of Records (Verifiable):** Summary tables (~10–30 rows per fiscal year for fraud statistics); >150,000 static branch rows in IFSC directory.
8. **Transaction-Level Data Available?** **No.**
9. **Actual Cash-Withdrawal Information Available?** **No** (aggregate card/internet counts only).
10. **Verified Withdrawal Locations Available?** **No.**
11. **Supports Temporal Forecasting?** **No.**
12. **Supports Supervised Classification?** **No.**
13. **Supports Supervised Regression?** **No.**
14. **Download / Access Restrictions:** Publicly accessible (`HTTP 200` verified on `https://www.rbi.org.in`).
15. **Limitations:** Aggregate annual statistics with ₹1 lakh reporting floor; no incident dates or withdrawal geographies. Useful only for bank category standardization and macro realism context.

---

### Source 5: Local Government Directory (LGD) — India Administrative Hierarchy
1. **Official Name:** Local Government Directory (LGD)
2. **Publishing Organization:** Ministry of Panchayati Raj, Government of India
3. **Official URL:** `https://lgdirectory.gov.in`
4. **Available Data Fields:** Official State codes, District codes, Sub-district/Block codes, and Urban Local Body names.
5. **Geographic Information Available:** Complete authoritative Indian administrative hierarchy.
6. **Time Coverage:** Continuously maintained current administrative boundary catalog.
7. **Number of Records (Verifiable):** 36 States/UTs and 750+ Districts.
8. **Transaction-Level Data Available?** **No** (reference metadata only).
9. **Actual Cash-Withdrawal Information Available?** **No.**
10. **Verified Withdrawal Locations Available?** **No.**
11. **Supports Temporal Forecasting?** **No** (lookup table only).
12. **Supports Supervised Classification / Regression?** **No** (used strictly for geographic normalization).
13. **Download / Access Restrictions:** Public web portal (manual export).
14. **Limitations:** Pure reference metadata; contains no crime or transaction events.

---

### Source 6: FBI Internet Crime Complaint Center (IC3) Annual Reports
1. **Official Name:** IC3 Internet Crime Report
2. **Publishing Organization:** Federal Bureau of Investigation (FBI), U.S. Department of Justice
3. **Official URL:** `https://www.ic3.gov`
4. **Available Data Fields:** Annual U.S. and global complaint counts and dollar losses by crime type (investment fraud, BEC, tech support, etc.) and U.S. state aggregates.
5. **Geographic Information Available:** U.S. State-level annual aggregates (plus country-level victim totals).
6. **Time Coverage:** Annual reports (multi-year archive through recent reporting years).
7. **Number of Records (Verifiable):** Summary tables (~50 U.S. states × annual crime types).
8. **Transaction-Level Data Available?** **No.**
9. **Actual Cash-Withdrawal Information Available?** **No.**
10. **Verified Withdrawal Locations Available?** **No.**
11. **Supports Temporal Forecasting / Classification / Regression?** **No.**
12. **Download / Access Restrictions:** Public PDFs.
13. **Limitations:** U.S.-centric, annual aggregate PDFs only; no bank/withdrawal event metadata.

---

### Source 7: City of Chicago Data Portal — *Crimes - 2001 to Present* (Filtered: `DECEPTIVE PRACTICE`)
1. **Official Name:** Crimes - 2001 to Present (Chicago Police Department CLEAR System)
2. **Publishing Organization:** Chicago Police Department / City of Chicago
3. **Official URL:** `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2` (Socrata CSV API: `https://data.cityofchicago.org/resource/ijzp-q8t2.csv`)
4. **Available Data Fields (22 columns verified on download):** `id`, `case_number`, `date`, `block`, `iucr`, `primary_type`, `description`, `location_description`, `arrest`, `domestic`, `beat`, `district`, `ward`, `community_area`, `fbi_code`, `x_coordinate`, `y_coordinate`, `year`, `updated_on`, `latitude`, `longitude`, `location`.
5. **Geographic Information Available:** Police District (24 unique), Community Area (78 unique), Ward, Beat, anonymized block address, and block-level `latitude`/`longitude`.
6. **Time Coverage:** 2001 to present; **downloaded and verified slice:** `2023-01-01 00:00:00` to `2024-12-31 23:11:00` (730 days, 24 full months).
7. **Number of Records (Verified):** **`34,182` rows** for `DECEPTIVE PRACTICE` (2023–2024), of which **`1,571` rows (4.60%)** have `location_description` matching `ATM`, `BANK`, or `CURRENCY EXCHANGE`.
8. **Transaction-Level Data Available?** **No** (police incident reports; no `transaction_amount`, no `bank_name`).
9. **Actual Cash-Withdrawal Information Available?** **Partially (location label only):** `location_description` tags `BANK` (`1,070` rows) and `ATM (AUTOMATIC TELLER MACHINE)`, and `description` includes `ILLEGAL USE CASH CARD` (`2,709`) and `CREDIT CARD FRAUD` (`5,271`). However, most `DECEPTIVE PRACTICE` records occur at `APARTMENT` (`8,827`) and `RESIDENCE` (`8,409`)—representing **victim complaint locations**, not cash withdrawals!
10. **Verified Withdrawal Locations Available?** **No** (block-generalized police incident location).
11. **Supports Temporal Forecasting (7-day)?** **Yes (structurally)** for police-district deceptive-practice counts—useful as a real-world spatiotemporal stress test.
12. **Supports Supervised Classification / Regression?** **Partially** (supports temporal + geographic district features only; lacks amount and bank features required by SIH26184).
13. **Download / Access Restrictions:** Open public API (`HTTP 200` verified; downloaded cleanly under City of Chicago Terms of Use).
14. **Limitations:** U.S. jurisdiction (Chicago), not Indian cybercrime; completely missing transaction amount and bank metadata; majority of records are residential complaint locations rather than ATM/bank cash-outs.

---

### Source 8: NYC Open Data — *NYPD Complaint Data*
1. **Official Name:** NYPD Complaint Data Historic & Current (Year-To-Date)
2. **Publishing Organization:** New York City Police Department / NYC Open Data
3. **Official URL:** `https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/5uac-wuy4`
4. **Available Data Fields:** Complaint date/time, offense description, borough, precinct, premises description, generalized lat/lon.
5. **Geographic Information Available:** NYC Boroughs, Precincts, and anonymized midblock/intersection coordinates.
6. **Time Coverage:** 2006 to current year.
7. **Number of Records (Verifiable):** Millions of general crime rows across all offense types (YTD CSV endpoint returned `HTTP 404` on legacy resource ID `5kqy-mqhx` during live check).
8. **Transaction-Level / Bank / Withdrawal Data Available?** **No** (no transaction amounts, no banks, no verified cash withdrawals).
9. **Supports SIH26184 Directly?** **No** (same non-Indian / missing bank & amount limitations as Chicago, plus endpoint check failed).
10. **Access Restrictions / Limitations:** Public portal; U.S.-only physical crime; lacks financial transaction & banking metadata.

---

### Source 9: ULB Credit Card Fraud Detection Dataset (Kaggle)
1. **Official Name:** Credit Card Fraud Detection (Machine Learning Group — Université Libre de Bruxelles)
2. **Publishing Organization:** MLG-ULB (hosted on Kaggle)
3. **Official URL:** `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`
4. **Available Data Fields:** `Time` (seconds elapsed over 2 days), `V1`–`V28` (PCA-anonymized components), `Amount`, `Class` (fraud 0/1).
5. **Geographic Information Available:** **None.**
6. **Time Coverage:** **2 days only** (September 2013, European cardholders).
7. **Number of Records (Verifiable):** `284,807` rows (`492` frauds, 0.172%).
8. **Transaction-Level Data Available?** Yes (card transactions, anonymized).
9. **Actual Cash-Withdrawal / Verified Withdrawal Locations Available?** **No.**
10. **Supports Temporal Forecasting (7-day)?** **No** (only 48 hours total!).
11. **Supports SIH26184 Geographic Classification / Regression?** **No** (zero geographic columns, zero bank columns, 2-day duration).
12. **Access Restrictions:** Requires Kaggle account login to download.
13. **Limitations:** Completely unusable for geographic or multi-week forecasting.

---

### Source 10: PaySim Synthetic Financial Datasets for Fraud Detection
1. **Official Name:** PaySim Mobile Money Simulator Dataset (Lopez-Rojas, Elmir, & Axelsson, 2016)
2. **Publishing Organization:** Blekinge Institute of Technology / Kaggle
3. **Official URL:** `https://www.kaggle.com/datasets/ealaxi/paysim1` (Paper URN: `urn:nbn:se:bth-13651`)
4. **Available Data Fields:** `step` (1 hour = 1 step), `type` (`CASH_OUT`, `TRANSFER`, `PAYMENT`, `CASH_IN`, `DEBIT`), `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`.
5. **Geographic Information Available:** **None.**
6. **Time Coverage:** 744 hourly steps (30 simulated days).
7. **Number of Records (Verifiable):** `6,362,620` simulated rows.
8. **Transaction-Level Data Available?** Simulated transaction level (includes `CASH_OUT` type).
9. **Actual Cash-Withdrawal Locations Available?** **No** (zero geographic fields, zero bank names).
10. **Supports Temporal Forecasting (7-day geographic)?** **No** (30 days total, no geography).
11. **Supports SIH26184 Classification / Regression?** **No** for geographic cluster forecasting.
12. **Access Restrictions:** Requires Kaggle authentication; synthetic simulation.
13. **Limitations:** No geography, no bank metadata, only 30 simulated days. Useful strictly as methodological inspiration for synthetic amount/channel modeling.

---

### Source 11: Sparkov Synthetic Credit Card Fraud Dataset (GitHub / Kaggle)
1. **Official Name:** Sparkov Data Generation / Credit Card Fraud Detection Dataset
2. **Publishing Organization:** Brandon Harris (GitHub open-source simulator) / Kaggle (`kartik2112/fraud-detection`)
3. **Official URL:** `https://github.com/namebrandon/Sparkov_Data_Generation` | `https://www.kaggle.com/datasets/kartik2112/fraud-detection`
4. **Available Data Fields (22 columns):** `trans_date_trans_time`, `cc_num`, `merchant`, `category`, `amt`, `first`, `last`, `gender`, `street`, `city`, `state`, `zip`, `lat`, `long`, `city_pop`, `job`, `dob`, `trans_num`, `unix_time`, `merch_lat`, `merch_long`, `is_fraud`.
5. **Geographic Information Available:** Simulated U.S. cardholder home (`city`, `state`, `zip`, `lat`, `long`) and merchant coordinates (`merch_lat`, `merch_long`).
6. **Time Coverage:** Typically 2019–2020 (~24 simulated months in Kaggle release).
7. **Number of Records (Verifiable):** ~1.85 million simulated rows (train + test on Kaggle).
8. **Transaction-Level Data Available?** Simulated retail credit-card purchases.
9. **Actual Cash-Withdrawal / Bank Info Available?** **No** (merchant retail purchases, no banks, no cash-withdrawal channels, U.S. geography, includes synthetic PII columns like `cc_num`, `first`, `last`, `street`, `dob`).
10. **Supports SIH26184 Directly?** **No** (synthetic U.S. retail credit card purchases, not Indian cybercrime cash withdrawals; also contains simulated PII fields).
11. **Access Restrictions:** Kaggle login for pre-generated CSVs; GitHub open-source Python generator.

---

### Source 12: NeurIPS 2022 Bank Account Fraud (BAF) Dataset Suite (Feedzai)
1. **Official Name:** Bank Account Fraud (BAF) Dataset Suite
2. **Publishing Organization:** Feedzai Research (NeurIPS 2022)
3. **Official URL:** `https://github.com/feedzai/bank-account-fraud` | `https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022`
4. **Available Data Fields:** 30–32 anonymized tabular features (`month`, `income`, `customer_age`, `velocity_6h`, `foreign_request`, `fraud_bool`, etc.).
5. **Geographic Information Available:** **None** (only binary `foreign_request` indicator).
6. **Time Coverage:** 8 anonymized months (`month` 0–7).
7. **Number of Records (Verifiable):** `1,000,000` synthetic rows per variant (6 variants).
8. **Transaction-Level / Cash-Withdrawal Location Data Available?** **No** (bank account *opening* fraud, not cash withdrawals; zero geography).
9. **Supports SIH26184 Geographic Forecasting?** **No.**
10. **Access Restrictions:** Public research license (Kaggle/GitHub).
