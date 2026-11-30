# 11 — Privacy, Ethics & Responsible Geographic Intelligence Safeguards
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Privacy-by-Design Controls Implemented in Code

1. **Zero PII or Record-Level Exposure:** Automated PII scanner (`audit_columns_for_pii` in `src/forecasting/forecast_metadata.py`, enforced via `VAL-11`) verifies that **zero** victim, complainant, suspect, account, card, UPI, phone, ATM terminal, street address, or `record_ref_id` columns appear in any Phase 6 CSV, JSON, chart, or interactive HTML map.
2. **District-Level Aggregation Only:** All outputs are aggregated strictly to the 40 administrative districts (`district_administrative_centroid`), preventing re-identification of victims, individuals, or specific bank branches.
3. **Small-Count Display Suppression (`<5` Rule):** Any observed short-window district count strictly between `1` and `4` (`0 < count < 5`) is masked as `<5 (suppressed)` in public-facing display fields (`observed_last_7d_display`) and map popups (`10` districts affected in `2025-12-25`..`2025-12-31`), while exact numeric aggregates remain strictly inside internal model pipelines.

---

## 2. Prevention of Geographic Stigmatization & Overclaiming

1. **No Accusatory Labels:** Outputs avoid inflammatory labels (e.g., "criminal hotspot", "fraudster hub", "confirmed mule zone") and instead use neutral analytical terminology: *"Predicted High Reported Withdrawal Activity (`>= 13` events/7d)"*.
2. **Explicit Reporting-Bias Awareness:** Observed counts reflect *reported* cybercrime withdrawal events, which are shaped by population size, digital-banking adoption, citizen awareness of NCRP/1930 reporting channels, and police intake capacity—not solely underlying criminal prevalence.
3. **Clear Geographic Semantics:** Every metadata file, map banner, and popup distinguishes:
   - *Complaint-associated / reported withdrawal geography* (present at district centroid level in the synthetic prototype dataset)
   - *Field-verified physical cash-withdrawal locations* (**NOT present**; requires banking switch logs, CCTV, and lawful investigation).

---

## 3. Mandatory Human-in-the-Loop Governance

- **Decision Support Only:** Forecasts are analytical prioritization leads for proactive cybercrime cell staffing, bank-nodal-officer coordination, and public awareness campaigns—**never** automated enforcement triggers or evidence of guilt.
- **Uncertainty Transparency:** Every point count forecast is accompanied by 80% (`±4.62`) and 90% (`±6.62`) conformal intervals, and every classification alert includes threshold proximity flags (`6` borderline districts within `±0.10` of `0.42`) and explicit model disagreement notes (`7` flagged cases).
- **Synthetic Data Disclosure:** Every JSON manifest, map header, and report explicitly states that predictions derive from the **Documented Synthetic Indian Prototype Dataset** (`phase3_v1_synthetic_india_2024_2025`) and must be re-validated on authorized real NCRP/I4C operational data before production law-enforcement deployment.
