# 03. Duplicate Detection & Handling Analysis
## SIH 2026 — Problem ID: SIH26184 (Cybercrime Cash-Withdrawal Location Forecasting)

> **Source Module:** `src/preprocessing/handle_duplicates.py` | **Audit Artifact:** `outputs/phase_3/reports/duplicate_audit.json`

---

## 1. Duplicate Taxonomy & Audit Results

In cybercrime complaint logs, blindly deduplicating on `(date, district, amount)` is dangerous because multiple distinct victims in a populous district frequently experience identical structured ATM cash-outs (e.g., ₹10,000 or ₹20,000 per card limit) on the same day. Therefore, Phase 3 explicitly separates three duplicate categories:

| Duplicate Category | Definition | Count Detected | Action Taken | Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **1. Exact Full-Row Duplicates** | Every single column (including `record_ref_id`, timestamps, bank, amount, district) matches identically. | `179` extra rows (`358` rows involved) | **Removed (`keep="first"`)** | Matches duplicate portal export re-uploads; keeping copies inflates district counts and distorts targets. |
| **2. Duplicate `record_ref_id` with Conflicting Values** | Same `record_ref_id` appearing with different attribute values (non-exact conflict). | `0` rows | **None needed (verified `0`)** | All `179` duplicate `record_ref_id` entries were 100% identical exact full-row copies. |
| **3. Same `(date, district, transaction_amount)` Coincidences** | Distinct `record_ref_id` and timestamps sharing the same calendar date, district, and amount. | `235` rows | **Retained (`0` removed)** | Legitimate independent complaints can share the same date, district, and amount; removing them would bias counts downward. |

---

## 2. Before vs After Deduplication Dimensions

| Stage | Total Event Rows | Withdrawal-Related Rows | Non-Withdrawal Rows |
| :--- | :---: | :---: | :---: |
| **Raw Input (After Cleaning)** | `45,047` | `36,044` | `9,003` |
| **Exact Duplicates Removed** | `-179` (`-0.3974%`) | `-144` | `-35` |
| **Deduplicated Clean Dataset** | **`44,868`** | **`35,900`** (`80.012%`) | **`8,968`** (`19.988%`) |

---

## 3. Panel-Level Key Uniqueness Check

After temporal aggregation into the weekly district panel (`aggregated_district_weekly_panel.csv`), Check #2 of `src/preprocessing/validate_processed_data.py` verified:
- **Duplicate `(district, reference_date)` composite keys:** **`0`** across all `3,880` modeling rows (`40` districts × `97` non-embargo weekly Sunday cutoffs).
