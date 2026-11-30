# 02. Dataset Suitability Analysis & Selection — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  

---

## 1. Comprehensive Suitability Matrix

Every discovered real and research dataset is evaluated below and assigned one of four strict categories:
- **Category A:** Directly suitable for SIH26184 end-to-end modeling.
- **Category B:** Partially suitable (covers subset of required dimensions; usable as stress-test or secondary reference only).
- **Category C:** Useful only as supporting contextual or normalization information.
- **Category D:** Not suitable for this project.

| Dataset Name | Source | Data Type | Time Coverage | Geographic Granularity | Transaction Info | Bank Info | Cash-Withdrawal Relevance | Records | Cls Feasible | Reg Feasible | 7d Forecast Feasible | Privacy / Access Limits | Suitability Class |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: | :--- | :---: |
| **I4C / NCRP (1930) CFCFRMS** | MHA / I4C (`cybercrime.gov.in`) | Restricted Event Logs | 2021–Present (internal) | District / Follow-up Geo (internal) | Yes (internal) | Yes (internal) | **High** (internal) | Millions (not downloadable) | Yes* (if authorized) | Yes* (if authorized) | Yes* (if authorized) | Strictly restricted to law enforcement; no public download | **A* (Unavailable Publicly)** |
| **Chicago Crimes — `DECEPTIVE PRACTICE` (2023–2024)** | Chicago Police / Data Portal (`data.cityofchicago.org`) | Real Event Logs (Downloaded) | 2023-01-01 to 2024-12-31 (24 mos) | 24 Police Districts, 78 Community Areas, block coords | **No** (no amount) | **No** | **Low–Partial** (4.6% ATM/Bank/Currency Exch; mostly residence) | **34,182** (verified) | Partial (no bank/amt) | Partial (no bank/amt) | Yes (structurally, U.S. districts) | Public open data; block-anonymized | **B (Partially Suitable — Real Stress-Test Reference)** |
| **NCRB *Crime in India* (Table 9A)** | NCRB / MHA (`ncrb.gov.in`) | Real Annual Aggregates | Annual (e.g., 2018–2022) | State/UT & 19 Metros (annual) | No | No | Low (broad fraud totals only) | ~36 State rows/yr | No | No | No | Public PDFs/XLSX (portal WAF/timeout from cloud IP) | **C (Supporting Context Only)** |
| **OGD Platform India (`data.gov.in`)** | NIC / MeitY (`data.gov.in`) | Real Annual Aggregates | Annual (~2017–2022) | State/UT (some annual district) | No | No | Low | Hundreds of aggregate rows | No | No | No | API key required; cloud IP timeout | **C (Supporting Context Only)** |
| **RBI Fraud Stats & IFSC Directory** | RBI (`rbi.org.in`) | Aggregate Stats + Static Ref | Annual FYs + Static Branch List | National (fraud) / District (IFSC ref) | Aggregate ₹1L+ only | Bank groups + Static IFSC | Low (card/internet totals) | ~20 summary rows + >150k branches | No | No | No | Public (`HTTP 200`) | **C (Supporting Reference Only)** |
| **India LGD Directory** | Ministry of Panchayati Raj (`lgdirectory.gov.in`) | Static Geo Lookup | Current | State / District / Sub-district | No | No | None | 36 States, 750+ Districts | No | No | No | Public web portal | **C (Supporting Geo Lookup Only)** |
| **FBI IC3 Reports** | FBI (`ic3.gov`) | Annual PDF Aggregates | Annual | U.S. States | Aggregate loss only | No | Low | ~50 state rows/yr | No | No | No | Public PDFs | **C (Supporting Context Only)** |
| **NYC NYPD Complaint Data** | NYPD (`data.cityofnewyork.us`) | Real Event Logs | 2006–Present | NYC Precincts / Boroughs | No | No | Low | Millions (YTD API 404 on test) | Partial (U.S. only) | Partial (U.S. only) | Structural only | Public portal; lacks bank & amount | **D (Redundant w/ Chicago & Non-Indian)** |
| **PaySim Mobile Money** | BTH / Kaggle | Synthetic Txns | 30 simulated days | **None** | Amount + `CASH_OUT` | No | Medium (synthetic cash-out) | 6,362,620 | No (no geo) | No (no geo) | No (30d, no geo) | Kaggle login; synthetic | **D (No Geography / Short Window)** |
| **Sparkov Credit Card Fraud** | GitHub / Kaggle | Synthetic Txns | ~24 simulated mos | Simulated U.S. home & merchant coords | Retail card purchases | No | Low (retail POS, not cash-out) | ~1.85M | No (retail U.S., no bank) | No | No | Contains synthetic PII (`cc_num`, names, DOB) | **D (Wrong Domain & U.S. Retail)** |
| **ULB Credit Card Fraud** | MLG-ULB / Kaggle | Real Anonymized Txns | **2 days** | **None** | Amount + PCA `V1–V28` | No | None | 284,807 | No (no geo) | No | No (48h only) | Kaggle login | **D (Not Suitable)** |
| **NeurIPS 2022 Bank Account Fraud (BAF)** | Feedzai / Kaggle | Synthetic Tabular | 8 months | **None** | Account opening only | No | None | 1,000,000 / variant | No (no geo) | No | No | Open research license | **D (Not Suitable)** |

---

## 2. Why Unrelated Datasets Are NOT Combined

We explicitly **reject** merging or concatenating unrelated public datasets (e.g., joining annual NCRB state totals with PaySim transactions or Chicago police records) because:
1. They represent incompatible populations, jurisdictions, time ranges, and event definitions.
2. Disaggregating annual NCRB totals onto individual transactions creates fabricated correlations and violates scientific integrity.
3. Each collected dataset must remain strictly isolated in its own provenance folder (`data/raw/real/` vs. `data/raw/synthetic/`).

---

## 3. Selected Datasets for Phase 2 & Phase 3 Progression

Because **zero publicly accessible Category A real datasets exist** (real Indian NCRP/1930/bank cash-withdrawal metadata is restricted by law), we adopt a strictly separated **Two-Dataset Strategy**:

### Selection 1 (Real Public Reference — Category B):
- **File:** `data/raw/real/chicago_deceptive_practice_2023_2024.csv` (Untouched original download)
- **Source:** City of Chicago Data Portal (`https://data.cityofchicago.org/resource/ijzp-q8t2.csv`)
- **Verified Size:** `34,182` rows × `22` columns (`2023-01-01` to `2024-12-31`)
- **Why Selected:**
  1. Verifiably real, messy, timestamped, multi-district financial-fraud/deceptive-practice open government data (`HTTP 200` direct access).
  2. Empirically proves a core Phase 1 domain principle: even inside `DECEPTIVE PRACTICE` complaints, **only 4.60% (`1,571` rows)** list an `ATM`, `BANK`, or `CURRENCY EXCHANGE` location, whereas **50.42%** list victim residences (`APARTMENT` + `RESIDENCE`)—demonstrating why complaint location must never be conflated with cash-withdrawal location.
  3. Provides a real non-synthetic spatiotemporal stress-test benchmark for our reusable inspection and temporal-aggregation scripts.
- **Explicit Scope Limit:** Cannot serve as the sole SIH26184 training dataset because it is U.S. data and lacks `transaction_amount` and `bank_name`.

### Selection 2 (Clearly Separated Synthetic Prototype — Software Prototyping Only):
- **File:** `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv`
- **Generator:** `src/data/generate_synthetic_prototype.py` (fixed seed `20260218`, fully documented)
- **Verified Size:** `45,047` rows × `17` columns (`2024-01-01` to `2025-12-31`, 40 Indian districts across 10 states)
- **Why Required:**
  1. Authorized real Indian cybercrime cash-withdrawal metadata (NCRP/1930 + bank withdrawal logs) is legally unavailable to the public.
  2. Developing, unit-testing, and demonstrating the complete SIH26184 supervised pipeline (time + amount + bank + Indian district geography $\rightarrow$ `high_activity` classification & `future_7d_withdrawal_count` regression $\rightarrow$ Folium dashboard & intelligence reports) requires a schema-complete dataset matching the canonical institutional contract defined in Phase 1 (`07_dataset_requirements.md`).
- **Strict Ethical Rules Applied:**
  1. Stored strictly under `data/raw/synthetic/`—never mixed with `data/raw/real/`.
  2. Tagged on every row (`is_synthetic_record = True`) and in `location_type` (`synthetic_reported_withdrawal_location`, `synthetic_reported_transaction_location`, `synthetic_complaint_location`).
  3. Does **NOT** contain pre-generated target labels (`high_activity` or `future_7d_withdrawal_count`) and does **NOT** inject artificial deterministic shortcuts; models are tested on realistic noisy non-homogeneous Poisson spatiotemporal processes.
  4. Never presented as real cybercrime data or real-world operational forecasting accuracy. If an authorized SIH/institutional dataset is supplied later, it drops directly into the identical schema pipeline.

---

## 4. Provenance Registry Summary

| Dataset | Local Path | Provenance Metadata File | Real or Synthetic | License / Usage Note |
| :--- | :--- | :--- | :---: | :--- |
| Chicago Deceptive Practice (2023–2024) | `data/raw/real/chicago_deceptive_practice_2023_2024.csv` | `data/metadata/real_chicago_provenance.json` | **Real Public Data** | City of Chicago Data Portal Terms of Use (Public Open Data) |
| Synthetic Indian Cybercrime Withdrawals (2024–2025) | `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` | `data/metadata/synthetic_dataset_provenance.json` | **Synthetic Prototype** | Internal SIH26184 software prototyping & testing only |
