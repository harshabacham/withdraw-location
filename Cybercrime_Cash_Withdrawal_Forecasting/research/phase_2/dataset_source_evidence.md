# Dataset Source Verification & Evidence Log — SIH 2026 (SIH26184)

**Phase:** Phase 2 — Dataset Collection & Understanding  
**Verification Timestamp (UTC):** `2026-11-29T04:51:58Z` – `2026-11-29T04:58:26Z`  

---

## 1. Live HTTP Access Verification Results (Tested From Execution Environment)

Every candidate public URL was probed directly via `curl` / `requests` during Phase 2. Failures and restrictions are logged transparently without embellishment:

| Portal / Endpoint Tested | Official URL | Observed HTTP Result | Download Status & Reason |
| :--- | :--- | :---: | :--- |
| **City of Chicago Data Portal (Socrata CSV API)** | `https://data.cityofchicago.org/resource/ijzp-q8t2.csv?$where=primary_type='DECEPTIVE PRACTICE' AND date >= '2023-01-01T00:00:00' AND date < '2025-01-01T00:00:00'&$limit=50000&$order=date ASC` | **`HTTP 200 OK`** | **Downloaded cleanly** (`34,182` rows, `10,270,920` bytes) to `data/raw/real/chicago_deceptive_practice_2023_2024.csv`. |
| **Reserve Bank of India (RBI)** | `https://www.rbi.org.in` | **`HTTP 200 OK`** | Portal accessible; publishes annual aggregate bank fraud summaries & static IFSC directory only (no event-level withdrawal logs). |
| **National Crime Records Bureau (NCRB)** | `https://ncrb.gov.in` | **`000ERR` (Timeout / Blocked)** | Automated cloud-server HTTP probe timed out (common Indian `.gov.in` WAF/geo-filtering). Verified via search that Table 9A contains annual state/metro aggregates only. |
| **Open Government Data India (OGD)** | `https://data.gov.in` | **`000ERR` (Timeout / Blocked)** | Automated cloud-server HTTP probe timed out; requires API key and hosts annual aggregate tables only. |
| **I4C / National Cyber Crime Reporting Portal (NCRP)** | `https://cybercrime.gov.in` | **`000ERR` (Timeout / Blocked)** | Automated probe timed out; operational CFCFRMS/1930 event logs are strictly restricted to law-enforcement and banking nodal officers. |
| **NYC Open Data (YTD Endpoint Legacy ID)** | `https://data.cityofnewyork.us/resource/5kqy-mqhx.csv?$limit=5` | **`HTTP 404`** | Legacy YTD endpoint returned 404; not pursued further because NYC data has the same non-Indian / missing bank & amount limitations already documented via Chicago Data Portal. |

---

## 2. Verified Provenance & Cryptographic Integrity of Collected Files

### 2.1 Real Public Reference File (Preserved Untouched)
- **Local Path:** `data/raw/real/chicago_deceptive_practice_2023_2024.csv`
- **Provenance JSON:** `data/metadata/real_chicago_provenance.json`
- **Official Source Page:** `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2`
- **Rows × Columns:** `34,182 × 22`
- **File Size:** `10,270,920` bytes
- **License / Terms:** City of Chicago Data Portal Terms of Use (Public Open Government Data; addresses generalized to block level for privacy).
- **Automated Audit Artifacts:**
  - `outputs/phase_2/dataset_profiles/real_chicago_deceptive_practice_2023_2024_profile.json`
  - `outputs/phase_2/dataset_profiles/real_chicago_deceptive_practice_2023_2024_profile.md`
  - `outputs/phase_2/quality_reports/real_chicago_quality.json`
  - `outputs/phase_2/quality_reports/real_chicago_geography.json`

### 2.2 Synthetic Prototype File (Strictly Separated)
- **Local Path:** `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv`
- **Provenance JSON:** `data/metadata/synthetic_dataset_provenance.json`
- **Generator Code:** `src/data/generate_synthetic_prototype.py` (deterministic seed `20260218`)
- **Rows × Columns:** `45,047 × 17`
- **License / Scope:** Internal SIH26184 prototype software testing & pipeline verification ONLY. Never represented as real cybercrime records.
- **Automated Audit Artifacts:**
  - `outputs/phase_2/dataset_profiles/synthetic_india_cybercrime_2024_2025_profile.json`
  - `outputs/phase_2/dataset_profiles/synthetic_india_cybercrime_2024_2025_profile.md`
  - `outputs/phase_2/quality_reports/synthetic_india_quality.json`
  - `outputs/phase_2/quality_reports/synthetic_india_geography.json`

---

## 3. Verified Secondary Reference Citations (Non-Downloaded Statistical / Academic Portals)

- **NCRB *Crime in India* 2022 Archive:** `https://ncrb.gov.in/crime-in-india-year-wise.html?year=2022&keyword=` (verified all-India cybercrime totals: 2018: 27,248; 2019: 44,546; 2020: 50,035; 2021: 52,974; 2022: 65,893).
- **PIB Official I4C / CFCFRMS Updates:** `https://www.pib.gov.in/PressReleasePage.aspx?PRID=2238477` and `https://www.pib.gov.in/PressReleasePage.aspx?PRID=2238711`.
- **RBI Annual Reports & DBIE:** `https://www.rbi.org.in/scripts/AnnualReportPublications.aspx` and `https://www.dbie.rbi.org.in`.
- **India LGD Portal:** `https://lgdirectory.gov.in`.
- **ULB Credit Card Fraud (284,807 rows, 2 days, no geo):** `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`.
- **PaySim Mobile Money Simulator (6,362,620 rows, 30 days, no geo):** `https://www.kaggle.com/datasets/ealaxi/paysim1` (`urn:nbn:se:bth-13651`).
- **Sparkov Credit Card Fraud Simulator (U.S. retail POS, synthetic PII):** `https://github.com/namebrandon/Sparkov_Data_Generation` / `https://www.kaggle.com/datasets/kartik2112/fraud-detection`.
- **NeurIPS 2022 Bank Account Fraud Suite (Feedzai, account opening, no geo):** `https://github.com/feedzai/bank-account-fraud` / `https://arxiv.org/abs/2211.13358`.
