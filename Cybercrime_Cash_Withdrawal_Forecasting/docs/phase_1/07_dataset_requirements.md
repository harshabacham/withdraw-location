# 07. Dataset Requirements Specification — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Scope & Non-Fabrication Commitment

No dataset is downloaded, synthesized, or fabricated during Phase 1. This document defines the **exact data schema, temporal coverage, geographic precision, quality checks, and legal/privacy constraints** required to execute Phases 2–8 credibly. A detailed investigation of real-world candidate public and institutional data sources is documented separately in `research/phase_1/dataset_source_research.md`.

---

## 2. Schema Requirements

### 2.1 Required Columns (Minimum Viable Supervised Forecasting Schema)

| Column Name (Canonical) | Expected Data Type | Semantic Meaning | Validation Rules |
| :--- | :--- | :--- | :--- |
| `event_timestamp` (or `complaint_date`) | ISO-8601 Datetime / Date | Timestamp of the reported withdrawal event (preferred) or complaint filing date (must be explicitly tagged). | Valid parseable date; not in the future; timezone standardized (e.g., IST/UTC). |
| `state` | String (Categorical) | Standardized State / Union Territory name or official LGD code. | Non-null; maps to official geographic lookup directory. |
| `district` (or `city`) | String (Categorical) | Primary geographic prediction unit (district preferred; city if urban dataset). | Non-null for $\ge 90\%$ of rows; standardized via canonical lookup to eliminate spelling variants. |
| `location_type` | Categorical Enum | Explicit semantic tag declaring whether the geography field represents `complaint_location`, `reported_transaction_location`, `reported_withdrawal_location`, or `verified_withdrawal_location`. | Mandatory dataset-level or row-level metadata tag so UI/reports never misrepresent location meaning. |
| `event_category` / `is_withdrawal_related` | Categorical / Boolean | Identifies whether the record corresponds to cash-withdrawal-related financial fraud (ATM/branch/AePS cash-out) vs. non-withdrawal cybercrime. | Required to avoid counting unrelated cybercrimes as cash withdrawals. |

### 2.2 Strongly Recommended / High-Value Analytical Columns (Directly Named in SIH26184)

| Column Name (Canonical) | Expected Data Type | Semantic Meaning | Validation Rules |
| :--- | :--- | :--- | :--- |
| `transaction_amount` | Float ($\ge 0$) | Reported financial amount (in INR or documented currency). | Numeric, non-negative; extreme outliers flagged for audit/winsorization. |
| `bank_name` / `bank_id` | String (Categorical) | Standardized financial institution identifier (e.g., canonical bank name or 4-letter IFSC bank prefix—**never** customer account number). | Normalized against official RBI bank registry. |
| `bank_category` | String (Categorical) | Institution tier (Public Sector, Private Sector, Payment Bank, Cooperative/RRB, Foreign/Other). | Derived from bank registry or provided directly. |
| `withdrawal_channel` | String (Categorical) | Reported cash-out or transfer mode (e.g., ATM, AePS/BC, Branch Counter, UPI-to-Cash Mule, Unknown). | Standardized enum; preserves `"Unknown"` cleanly. |
| `complaint_reported_timestamp` | ISO-8601 Datetime | Timestamp when the complaint was formally logged (enables measuring reporting lag when `event_timestamp` is transaction/withdrawal time). | Must satisfy `complaint_reported_timestamp >= event_timestamp` (flags anomalies otherwise). |

### 2.3 Optional Enrichment Columns (Used ONLY When Verified & Authorized)

| Column Name (Canonical) | Expected Data Type | Conditions for Use |
| :--- | :--- | :--- |
| `city` / `urban_tier` | String | Used alongside `district` if cleanly populated. |
| `geo_latitude`, `geo_longitude` | Float | Used **only** if coordinates represent authorized area centroids, grid centers, or de-identified withdrawal clusters—never raw victim home coordinates. Must pass bounding-box validation. |
| `fraud_typology` | String | High-level modus operandi (e.g., Phishing, Investment Scam, KYC Fraud, Impersonation) for analytical context. |

### 2.4 Explicitly Prohibited Columns (Must Be Stripped Before Ingestion)
- Victim or complainant full name, phone number, email address, residential street address.
- Aadhaar number, PAN, passport, voter ID, or other government identity numbers.
- Bank account numbers, debit/credit card numbers (PAN), CVV, UPI handles, or exact IFSC + account combinations capable of re-identifying an individual.
- Free-text complaint narratives containing unredacted personal details.

---

## 3. Geographic Precision Requirements

1. **Precision-Matching Mandate:** Model predictions must strictly match the coarsest reliable geographic unit present in the dataset.
2. **Preferred Operational Unit:** **District-level** (mapped to India's Local Government Directory—LGD—codes) or standardized **City-level**.
3. **Sub-District / Grid Eligibility:** Spatial grid cells (e.g., 5 km or 10 km grid / H3 hexagons) are permitted **only** if $\ge 85\%$ of withdrawal-related records have verified, authorized geographic coordinates representing actual reported withdrawal locations (not victim residences).
4. **No Over-Claiming:** If a dataset contains only State-level annual aggregates (e.g., published NCRB tables), it is **insufficient** for weekly district-level supervised forecasting and can be used only for macro contextual validation or calibrating realistic state-level proportions.

---

## 4. Temporal Coverage & Record Volume Justification

### 4.1 Minimum Date Coverage
To support rolling 30-day historical features, a 7-day forecast horizon, chronological Train / Validation / Test splits with 7-day embargo gaps, and at least partial seasonal coverage:
- **Absolute Minimum Prototype Coverage:** **12 continuous months (52 weeks)** of event-level records (e.g., ~8 months Train, ~2 months Validation, ~2 months Test—after dropping initial 30-day feature warm-up and two 7-day embargo gaps).
- **Recommended Coverage:** **24+ continuous months (104+ weeks)** so models observe full annual seasonality (tax/fiscal year-end, festival periods, holiday cycles) inside the training set before validating on subsequent months.

### 4.2 Minimum Record Count Justification
Because the supervised panel dataset has rows equal to $(\text{Number of Active Geographic Units } G) \times (\text{Number of Reference Dates } T)$:
- Suppose $G = 50$ active districts/cities and we take weekly non-overlapping reference dates across 52 weeks (leaving ~44 usable weekly snapshots after 30-day warm-up and embargo gaps). This yields $50 \times 44 = 2,200$ panel rows (~1,400 train, ~400 validation, ~400 test).
- To ensure non-trivial positive examples (`high_activity = 1` at, say, 15% prevalence $\approx 60$ positive instances in validation and ~60 in test) and meaningful per-district weekly counts rather than 99% zeros:
  - **Minimum Justifiable Event Volume:** Roughly **5,000–10,000+ validated withdrawal-relevant records** across the active geographic units over 12+ months (averaging at least ~2–4 events per active unit per week on average across the monitored set, acknowledging real skew).
  - **Recommended Volume:** **25,000–100,000+ records** across 100+ districts/cities over 24+ months for robust tree-ensemble generalization and bank/amount interaction modeling.
- *Caveat:* Exact feasibility will be formally verified during Phase 2 inspection once an authorized dataset (or documented synthetic prototype) is examined.

---

## 5. Target Variable Feasibility Checks

Before training any model in Phase 4, Phase 2–3 must verify:
1. **Non-Degenerate Positive Class Rate:** `high_activity = 1` occurs in roughly 5%–35% of training `(geo_unit, reference_date)` rows (neither virtually 0% nor trivial 50%+).
2. **Sufficient Temporal Continuity:** No multi-month silent data outages inside the middle of the series that falsely appear as "zero crime."
3. **Meaningful Non-Zero Count Variance:** `future_7d_withdrawal_count` exhibits sufficient variation across time and areas to evaluate MAE/RMSE against naive baselines.
4. **Semantic Alignment:** Analysts confirm whether the target represents *reported cash-withdrawal locations* or a clearly disclosed proxy (e.g., *reported complaint locations* when withdrawal data is unavailable).

---

## 6. Missing Data & Data Quality Checks

Every ingested dataset must pass an automated Phase 2 **Validation Gate** checking:
1. **Schema Completeness:** Required columns present with valid dtypes.
2. **Timestamp Integrity:** Zero unparseable dates; zero future timestamps beyond ingestion date; logical ordering (`reported_date >= event_date` where both exist).
3. **Duplicate Detection:** Exact duplicate rows removed; near-duplicate complaint IDs/transactions flagged to avoid double-counting amounts or events.
4. **Geographic Normalization Audit:** Percentage of state/district/city strings successfully matched to official reference codes; unmatched rows logged and reviewed.
5. **Financial Sanity Checks:** Zero negative transaction amounts; extreme top-0.1% outliers flagged for domain verification.
6. **Missingness Thresholds:** Columns exceeding >40% missingness flagged for exclusion or missingness-indicator handling; rows missing both timestamp and geographic unit rejected and logged.
7. **PII Scan Gate:** Automated regex/column-name scan blocking ingestion if phone numbers, emails, Aadhaar/PAN patterns, or account-number columns are detected.

---

## 7. Privacy, Access Restrictions & Synthetic Fallback Policy

### 7.1 Real-World Data Reality
As verified in `research/phase_1/dataset_source_research.md`, **granular, event-level Indian cybercrime cash-withdrawal datasets (linking timestamp, amount, bank, and withdrawal district/ATM) are NOT publicly downloadable** due to:
- Law-enforcement investigative confidentiality (I4C / NCRP / state cyber police).
- Banking secrecy and financial privacy regulations (RBI guidelines, DPDP Act 2023).
- Risk of revealing investigative methods or victim identities.

### 7.2 Ethical Synthetic Dataset Policy (Software Prototyping Only)
If an authorized institutional or SIH-provided real dataset is unavailable during development:
1. We will build a **transparently documented, domain-grounded synthetic dataset generator** in Phase 2 strictly for **software pipeline verification, architecture demonstration, and end-to-end testing**.
2. Its macro statistical distributions (e.g., state proportions, bank categories, realistic amount ranges) may be inspired by publicly published aggregate reports (NCRB / RBI), with all synthetic generation assumptions explicitly documented.
3. **Mandatory Non-Misrepresentation Rule:** Every UI screen, model metric table, and generated intelligence report running on synthetic data MUST carry a prominent banner: *"PROTOTYPE / SYNTHETIC DATA MODE — Metrics validate software functionality only and do NOT represent real-world operational forecasting accuracy."*
4. The pipeline must remain **schema-agnostic and drop-in ready** so that an authorized law-enforcement or SIH evaluation dataset matching the canonical schema can be ingested directly without rewriting core code.
