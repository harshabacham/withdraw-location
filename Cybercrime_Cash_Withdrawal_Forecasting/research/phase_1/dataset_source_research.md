# Dataset Source Research & Availability Assessment — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Phase:** Phase 1 — Problem Understanding & Research  
**Policy:** No datasets are downloaded or fabricated in Phase 1. Every source listed below is real, verified, and honestly assessed for whether it actually contains transaction or cash-withdrawal locations.

---

## 1. Executive Finding on Real-World Data Availability

**Key Finding:**  
After auditing official Indian government portals, central bank statistical disclosures, international cybercrime agencies, and public research repositories, **no publicly downloadable dataset currently provides real, granular, event-level Indian cybercrime records linking exact timestamp, transaction amount, bank identifier, and physical cash-withdrawal district/ATM location**.

This gap exists for legitimate legal and operational reasons:
1. Active financial cybercrime logs (e.g., NCRP / Helpline 1930 / I4C CFCFRMS) contain sensitive victim/account data and active criminal investigation records.
2. Bank switch and ATM cash-out logs (NPCI/NFS/scheduled banks) are protected by financial secrecy norms and India's Digital Personal Data Protection Act, 2023.

Consequently, Phase 2 must follow a **Dual-Track Data Readiness Strategy**:
- **Track 1 (Primary Institutional Target):** Build our validation and ingestion pipeline to accept an **authorized SIH/institutional dataset** matching the canonical schema defined in `docs/phase_1/07_dataset_requirements.md`.
- **Track 2 (Software Prototyping Fallback):** If no authorized real dataset is provided before Phase 2 starts, construct an **ethically generated, statistically documented synthetic dataset** strictly for software pipeline verification, anti-leakage testing, and UI/report demonstration—explicitly labeled everywhere as synthetic and **never** presented as real-world operational accuracy.

---

## 2. Evaluation of Potential Legitimate Data Sources

### Source 1: National Crime Records Bureau (NCRB) — *Crime in India*
- **Official Name:** National Crime Records Bureau (NCRB), Ministry of Home Affairs, Government of India
- **Official URL:** `https://ncrb.gov.in`
- **What Data It Provides:** Annual official crime statistics compiled across India, including state/UT-wise and metropolitan city-wise cybercrime counts categorized by IT Act / IPC sections and broad motives (e.g., fraud, extortion, personal revenge).
- **Contains Actual Transaction or Withdrawal Locations?** **No.** Provides annual aggregate totals by state/metro city only; contains no event timestamps, no transaction amounts, no bank identifiers, and no physical cash-withdrawal locations.
- **Useful for Our Prediction Task?** **Not directly trainable** for 7-day district-level supervised forecasting. **Highly useful** as an official macro reference for contextualizing state-level reporting shares and calibrating realistic macro proportions in a prototype synthetic generator.
- **Access Restrictions / Limitations:** Publicly accessible PDFs/tables, typically published with a 1–2 year lag; coarse annual/state granularity.

### Source 2: Open Government Data (OGD) Platform India
- **Official Name:** Open Government Data (OGD) Platform India, National Informatics Centre (NIC)
- **Official URL:** `https://data.gov.in`
- **What Data It Provides:** Machine-readable CSV/JSON tables derived from government ministries, including periodic NCRB cybercrime tables and banking/district demographic reference tables.
- **Contains Actual Transaction or Withdrawal Locations?** **No.** Hosts aggregated statistical tables rather than individual complaint or ATM withdrawal logs.
- **Useful for Our Prediction Task?** **Supplementary only** (contextual statistics, district/state reference lists, and baseline demographic context—not sufficient as primary supervised event data).
- **Access Restrictions / Limitations:** Public API/CSV access under National Data Sharing and Accessibility Policy (NDSAP); tables are often irregularly updated and aggregated at annual/state levels.

### Source 3: Indian Cyber Crime Coordination Centre (I4C) — National Cyber Crime Reporting Portal (NCRP / 1930)
- **Official Name:** Indian Cyber Crime Coordination Centre (I4C), Ministry of Home Affairs — Citizen Financial Cyber Fraud Reporting and Management System (CFCFRMS)
- **Official URL:** `https://cybercrime.gov.in`
- **What Data It Provides:** In real operational use, NCRP / 1930 captures citizen financial fraud reports (timestamps, transaction references, beneficiary banks, complaint geography) and coordinates with banks/law enforcement for lien/freeze tracking.
- **Contains Actual Transaction or Withdrawal Locations?** **Operationally (internal/restricted):** Enriched law-enforcement workflows link complaints to bank transaction logs and follow-up ATM/branch withdrawal locations. **Publicly:** **No**—the public portal provides awareness, reporting forms, and high-level advisories, not downloadable incident datasets.
- **Useful for Our Prediction Task?** **Directly aligned** as the canonical real-world institutional source if anonymized, authorized metadata is provided by MHA/I4C/SIH problem-statement owners.
- **Access Restrictions / Limitations:** Strictly restricted to authorized law-enforcement agencies and participating financial institutions; not publicly downloadable.

### Source 4: Reserve Bank of India (RBI) — Annual Report Fraud Statistics & IFSC/MICR Directory
- **Official Name:** Reserve Bank of India (RBI)
- **Official URLs:** `https://www.rbi.org.in` and `https://www.rbi.org.in/Scripts/IFSCMICRDetails.aspx`
- **What Data It Provides:** (a) Annual aggregate banking fraud statistics (volume and value for frauds ₹1 lakh and above, broken down by bank group—Public/Private/Foreign—and category such as Card/Internet vs. Advances); (b) Official IFSC/MICR bank and branch directory mapping bank codes to canonical names, districts, and states.
- **Contains Actual Transaction or Withdrawal Locations?** **No** event-level fraud withdrawal locations. The IFSC directory provides static bank-branch metadata only.
- **Useful for Our Prediction Task?** **Very useful as a reference enrichment source** for standardizing bank identifiers (`bank_id -> bank_category`) and validating realistic bank-group fraud distributions. Not usable as event-level training records.
- **Access Restrictions / Limitations:** Publicly accessible aggregate reports and static directories; no incident-level transaction feeds.

### Source 5: Local Government Directory (LGD) — India Official Geographic Reference
- **Official Name:** Local Government Directory (LGD), Ministry of Panchayati Raj, Government of India
- **Official URL:** `https://lgdirectory.gov.in`
- **What Data It Provides:** Authoritative hierarchy of Indian States, Union Territories, Districts, Sub-districts, and Urban Local Bodies with unique official numeric codes.
- **Contains Actual Transaction or Withdrawal Locations?** **No** (pure geographic reference standard).
- **Useful for Our Prediction Task?** **Essential infrastructure** for Phase 2–3 geographic normalization (eliminating spelling inconsistencies in district/city names across complaint datasets).
- **Access Restrictions / Limitations:** Publicly accessible reference directory; district boundaries evolve periodically and require version pinning.

### Source 6: FBI Internet Crime Complaint Center (IC3) Annual Reports
- **Official Name:** Federal Bureau of Investigation — Internet Crime Complaint Center (IC3)
- **Official URL:** `https://www.ic3.gov`
- **What Data It Provides:** Annual statistical summaries of U.S. and global internet crime complaints, loss amounts, state-wise U.S. victim counts, and fraud typologies (investment, BEC, tech support, etc.).
- **Contains Actual Transaction or Withdrawal Locations?** **No.** Aggregate annual PDFs/statistics only; no cash-withdrawal locations.
- **Useful for Our Prediction Task?** **Background domain reference only** (taxonomy comparison and financial loss skew context).
- **Access Restrictions / Limitations:** Public aggregate annual reports only; U.S.-centric.

### Source 7: PaySim Synthetic Financial Mobile Money Dataset (Academic Research Benchmark)
- **Official Name:** PaySim Mobile Money Simulator (Lopez-Rojas, Elmir, & Axelsson, 2016)
- **Official URL / Identifier:** `urn:nbn:se:bth-13651` (Blekinge Institute of Technology DiVA Portal; widely distributed open academic benchmark)
- **What Data It Provides:** Simulated mobile-money transaction logs including `CASH_OUT` and `TRANSFER` event types, hourly time steps, transaction amounts, and fraud labels generated from aggregated logs of a real mobile-money service.
- **Contains Actual Transaction or Withdrawal Locations?** **No.** Contains synthetic transaction steps and amounts, **no real geographic coordinates, no districts, and no bank metadata**.
- **Useful for Our Prediction Task?** **Partially useful as a methodological reference** for transaction-amount distributions and synthetic simulation design, but **cannot** directly support geographic location forecasting without geographic dimensions.
- **Access Restrictions / Limitations:** Synthetic simulation (not real Indian cybercrime); lacks spatial and banking attributes.

### Source 8: Open Government Metropolitan Crime Portals (Chicago, NYC, UK Police)
- **Official Names & URLs:**
  - Chicago Data Portal (*Crimes - 2001 to Present*): `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2`
  - NYC Open Data (*NYPD Complaint Data Historic*): `https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/5uac-wuy4`
  - UK Police Open Data Portal: `https://data.police.uk`
- **What Data They Provide:** Event-level timestamped police incident records with privacy-generalized spatial locations (block-level/snap-point coordinates, police districts, boroughs) and crime categories (including some general "fraud/deceptive practice" categories).
- **Contains Actual Transaction or Withdrawal Locations?** **No.** They record general physical/reported police incident locations—not bank cash-withdrawal metadata, bank identifiers, or transaction amounts.
- **Useful for Our Prediction Task?** **Useful strictly for spatiotemporal pipeline stress-testing** (validating rolling temporal windows, chronological splits, and spatial aggregation on real noisy time series), **NOT** as a substitute for Indian cybercrime banking withdrawal metadata.
- **Access Restrictions / Limitations:** Open public licenses; non-Indian geography; no transaction amounts or bank metadata; spatial anonymization generalizes locations to blocks/snap-points.

---

## 3. Summary Comparison Matrix of Candidate Sources

| Data Source | Official URL | Granularity | Has Timestamps? | Has Amount & Bank? | Has Actual Withdrawal Locations? | Role in SIH26184 |
| :--- | :--- | :--- | :-: | :-: | :-: | :--- |
| **NCRB Crime in India** | `ncrb.gov.in` | Annual / State | No | No | No | Macro context & calibration |
| **OGD India** | `data.gov.in` | Annual / State | No | No | No | Supplementary reference tables |
| **I4C / NCRP (1930)** | `cybercrime.gov.in` | Restricted (Institutional) | Internal only | Internal only | Internal follow-up only | Primary target schema (authorized use) |
| **RBI Annual Report & IFSC** | `rbi.org.in` | Annual / Static Ref | No | Aggregate / Bank Ref | No | Bank normalization & macro shares |
| **India LGD Directory** | `lgdirectory.gov.in` | State / District / ULB | No | No | No | Canonical geo code standardization |
| **FBI IC3** | `ic3.gov` | Annual / State (US) | No | Aggregate only | No | Taxonomy background only |
| **PaySim (Academic)** | `urn:nbn:se:bth-13651` | Simulated Txns | Hourly step | Amount only (No Bank) | No (No Geo) | Simulation methodology reference |
| **Chicago / NYC / UK Police** | `data.cityofchicago.org` / `data.cityofnewyork.us` / `data.police.uk` | Event / Block-District | Yes | No | No (Incident loc only) | Optional spatial-temporal stress test |
| **Documented Synthetic Generator (Phase 2 Fallback)** | Local prototype generator | Event / District-City | Yes (Synthetic) | Yes (Synthetic) | Synthetic `reported_withdrawal_location` | **Software testing & architecture demo ONLY** |

---

## 4. Ethical Synthetic Dataset Protocol (If Real Institutional Data Is Unavailable in Phase 2)

If an authorized real dataset is not provided by SIH mentors/partners at the start of Phase 2, our synthetic prototyping dataset will obey five strict integrity rules:
1. **Explicit Provenance Tag:** Dataset metadata permanently sets `is_synthetic = true` and `location_type = "synthetic_reported_withdrawal_location"`.
2. **Transparent Statistical Documentation:** All generative assumptions (temporal seasonality, weekend shifts, district concentration skew, bank-category mix, realistic INR amount brackets, reporting lag, and controlled noise/regime shifts) will be fully documented in Phase 2 so judges can inspect them—avoiding trivially deterministic "toy" data.
3. **Zero PII:** Contains zero real personal names, phone numbers, account numbers, or real victim incidents.
4. **Honest Reporting Mandate:** Every evaluation chart, dashboard page, and exported report running on synthetic data will prominently disclose that metrics verify **software correctness and methodological validity only**, NOT real-world law-enforcement predictive accuracy.
5. **Drop-In Real-Data Compatibility:** Identical canonical schema to authorized institutional metadata so real authorized data can replace the synthetic CSV seamlessly without code changes.
