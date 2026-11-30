# 09. Privacy & Security Assessment — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  
**Audit Tool Used:** `src/data/inspect_dataset.py` (`scan_sensitive_columns`)  

---

## 1. Automated PII & Sensitive-Field Inspection Results

Both collected datasets were scanned automatically across **column names** and **sampled cell values** (email regex, Indian 10-digit mobile regex, 12-digit Aadhaar regex, 10-char PAN regex, UPI handle regex). Zero raw sensitive values were printed to terminals, logs, charts, or reports.

| Sensitive PII Category Checked | Real Chicago Reference (`34,182` rows) | Synthetic Indian Prototype (`45,047` rows) | Status |
| :--- | :---: | :---: | :---: |
| Personal Names (victim/complainant/holder) | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |
| Phone / Mobile Numbers | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |
| Email Addresses | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |
| Bank Account / Card Numbers / CVV | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |
| UPI Identifiers / VPA Handles | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |
| Residential Street Addresses | Anonymized block only (`block`, e.g., `001XX N STATE ST`) — **Exclude** | `0` columns / `0` matches | **Safe / Excluded** |
| Government IDs (Aadhaar / PAN / SSN / DOB) | `0` columns / `0` matches | `0` columns / `0` matches | **Clean** |

---

## 2. Sensitive / Quasi-Identifier Column Inventory (Column Names & Categories Only)

Although neither collected Phase 2 dataset contains direct personal PII, the following columns require explicit exclusion or governance handling before Phase 3 modeling:

| Dataset | Column Name | Sensitivity / Risk Category | Recommended Action Before Phase 3 |
| :--- | :--- | :--- | :--- |
| Real Chicago | `id`, `case_number` | Incident Record Identifier | **Remove** before any modeling (retained only for raw audit). |
| Real Chicago | `block` | Generalized Street-Block Location (Quasi-Identifier) | **Remove** before modeling; use aggregated `district` only. |
| Real Chicago | `latitude`, `longitude`, `location` | Block-Snapped Coordinates | **Do not expose raw point maps**; aggregate strictly to police district. |
| Synthetic India | `record_ref_id` | Synthetic Record Reference Identifier | **Remove** before modeling (use strictly for deduplication check). |
| Synthetic India | `bank_name` | Institutional Entity Name *(NOT personal PII)* | Safe for aggregated district-level bank diversity/HHI features; never link to individual accounts. |
| Synthetic India | `geo_latitude`, `geo_longitude` | Static District Administrative Centroids *(NOT personal/ATM coordinates)* | Safe for district-level choropleth/centroid maps; never label as street/ATM locations. |

---

## 3. Scanner Refinement Note From Phase 2 Audit

During initial Phase 2 execution, our conservative regex heuristic flagged institutional column `bank_name` under the generic `name` rule (with `0` PII value matches). The pattern in `src/data/inspect_dataset.py` was refined to match personal name indicators (`first_name`, `last_name`, `full_name`, `victim_name`, `complainant_name`, `holder_name`, `customer_name`) while keeping all value-level regex checks active—preventing false alarms on institutional metadata while strictly blocking personal names.

---

## 4. Safeguards for Future Authorized Institutional Data Ingestion

If an authorized law-enforcement or SIH dataset is provided in Phases 2–8, our Phase 3 ingestion gate will enforce:
1. **Hard Block on PII Columns:** Automatic rejection of any CSV/Excel upload containing victim names, mobile numbers, emails, Aadhaar/PAN patterns, card/account numbers, UPI handles, or unredacted free-text complaint narratives.
2. **Read-Only Raw Vault:** Raw datasets under `data/raw/` remain immutable; all processing writes strictly to `data/interim/` and `data/processed/`.
3. **Strict Real vs. Synthetic Isolation:** Physical directory separation (`data/raw/real/` vs. `data/raw/synthetic/`) and provenance JSON tracking (`data/metadata/`) prevent accidental mixing.
4. **Authorized Use Only:** Only public open-government data (City of Chicago Data Portal) and explicitly labeled internal synthetic data were used in Phase 2—zero scraping, zero unauthorized banking records, and zero access-control bypasses.
