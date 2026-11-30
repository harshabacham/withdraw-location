# 06. Geographic Data Assessment — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  
**Audit Script Used:** `src/data/geographic_inspection.py`  

---

## 1. Geographic Field Inventory Across Collected Datasets

| Geographic Field Category | Real Public Reference (`chicago_deceptive_practice_2023_2024.csv`) | Synthetic Indian Prototype (`synthetic_india_cybercrime_withdrawals_2024_2025.csv`) | Operational Meaning & Caution |
| :--- | :--- | :--- | :--- |
| **State** | Not applicable (single city: Chicago, IL) | **Present (`state`)** — 10 Indian States, 0.00% missing | Macro administrative grouping only; too coarse for operational triage. |
| **District** | **Present (`district`)** — 24 Police Districts, 0.00% missing | **Present (`district`)** — 40 canonical Indian Districts (80 raw strings pre-trim/case), 0.00% missing | **Finest reliable administrative forecasting unit** for SIH26184. |
| **City / Community Area** | **Present (`community_area`)** — 78 areas, 0.02% missing (`ward`, `beat` also present) | **Present (`city`)** — 37 cities, 1.80% missing | Useful secondary display label; less standardized than district in raw portal logs. |
| **PIN / ZIP Code** | Not present | Not present | Not required when standardized district codes are present. |
| **Latitude & Longitude** | **Present (`latitude`, `longitude`)** — 95.86% non-null, 100% inside Chicago bounds; **block-level anonymized** | **Present (`geo_latitude`, `geo_longitude`)** — 98.79% non-null, 100% inside India bounds (`[6–38°N, 68–98°E]`); **district administrative centroids only** | **NOT ATM or street-level withdrawal coordinates.** Must NEVER be used to claim ATM-level or micro-grid prediction. |
| **ATM Location** | Only coarse premise label in `location_description` (`ATM (AUTOMATIC TELLER MACHINE)` / `BANK` / `CURRENCY EXCHANGE` = `1,571` rows, 4.60%); zero ATM terminal IDs | Not present (only channel category `"ATM"`) | ATM-level prediction is **unsupported** and strictly excluded. |
| **Bank Branch Location** | Not present | Not present | Branch-level prediction is unsupported. |
| **Transaction Location** | Not separated from complaint premise | Tagged via `location_type == "synthetic_reported_transaction_location"` (`5,778` rows, 12.83%) | Represents reported digital/branch metadata, not verified physical cash-out. |
| **Complaint Location** | Dominant reality: `APARTMENT` (`8,827`) + `RESIDENCE` (`8,409`) = **50.42%** of all `DECEPTIVE PRACTICE` reports | Tagged via `location_type == "synthetic_complaint_location"` (`9,003` rows, 19.99%) for non-withdrawal complaints | **Never infer cash-withdrawal location from victim complaint location.** |
| **Reported Withdrawal Location** | Only partial proxy where `location_description` explicitly mentions `ATM`/`BANK` | Tagged via `location_type == "synthetic_reported_withdrawal_location"` (`30,266` rows, 67.19%) | Primary synthetic prototype target proxy (unverified until forensic confirmation). |

---

## 2. Empirical Proof of the Location-Distinction Problem (From Real Chicago Data)

Inspecting the real downloaded `chicago_deceptive_practice_2023_2024.csv` (`34,182` rows) empirically validates the core Phase 1 warning:
- Even after filtering exclusively to financial/fraud incidents (`primary_type = 'DECEPTIVE PRACTICE'`), the top reported premise locations are:
  - `APARTMENT`: `8,827` (`25.82%`)
  - `RESIDENCE`: `8,409` (`24.60%`)
  - `STREET`: `1,815` (`5.31%`)
  - `OTHER (SPECIFY)`: `1,778` (`5.20%`)
  - `COMMERCIAL / BUSINESS OFFICE`: `1,286` (`3.76%`)
  - `BANK`: `1,070` (`3.13%`)
- Combined `ATM` + `BANK` + `CURRENCY EXCHANGE` incidents represent only **`1,571` of `34,182` rows (`4.60%`)**.
- **Analytical Implication:** Treating generic financial-fraud complaint coordinates as physical cash-withdrawal locations would misclassify >90% of incidents as cash-outs at victims' apartments/homes. Explicit `is_withdrawal_related` filtering and `location_type` tagging are mandatory before any Phase 3 aggregation.

---

## 3. Determination of Finest Reliable Geographic Granularity

1. **Selected Primary Forecasting Unit for Phase 3–7:** **District-Level (`district`)**.
   - **Evidence:** In the Indian prototype dataset, `district` has `0.00%` missingness, maps cleanly to `40` canonical Indian districts across `10` states (once leading/trailing spaces and casing variants are normalized in Phase 3), and aligns directly with police cyber-cell jurisdictions and India LGD codes.
   - **Coordinate Provenance Audit:** Although `geo_latitude` and `geo_longitude` are 98.79% populated in the synthetic dataset, they are **static administrative district centroids** (40 unique coordinate pairs—one per district). Therefore, subdividing them into 5 km spatial grids or claiming street/ATM precision would be mathematically meaningless and scientifically dishonest.
2. **Coordinate Rule for Real Chicago Stress-Test Reference:** Chicago's `latitude`/`longitude` are block-generalized police incident locations; if Chicago data is used for optional spatiotemporal pipeline verification, **Chicago Police District (`district`, 24 districts)** is the clean administrative unit.
3. **Zero Coordinate Invention Rule:** Missing coordinates (`543` rows in synthetic; `1,416` rows in Chicago) are **never fabricated as street addresses**. In Phase 3, district-level forecasting uses standardized `district` keys directly, and Folium choropleths/centroids map strictly to official district polygons or centroids.

---

## 4. Documented Geographic Limitations

1. **No Sub-District / ATM / Branch Coordinates:** Neither real open data nor the synthetic prototype contains verified ATM terminal IDs or physical withdrawal coordinates.
2. **String Normalization Required Before Grouping:** Raw `district` in the synthetic dataset currently shows **`80` unique raw values** instead of **`40`** due to `675` rows with whitespace/lowercase variants. Grouping without Phase 3 normalization would split district counts in half!
3. **Cross-District Displacement Unobserved in Single-Location Records:** A complaint listing one district does not capture multi-hop mule transfers across multiple districts unless linked transaction-graph data is provided by an institutional partner.
4. **Geographic Scope of Synthetic Prototype:** Covers 40 representative districts across 10 major Indian states (not all 750+ Indian districts), sized for clear prototype modeling and visualization.
