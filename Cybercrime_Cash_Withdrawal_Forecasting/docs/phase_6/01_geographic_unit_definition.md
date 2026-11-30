# 01 — Geographic Unit Definition
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Selected Forecasting Geographic Unit

- **Supported Geographic Unit:** **Administrative District (`geographic_level = "district"`)**
- **Country & Coverage:** India — **40 verified districts** across **10 states** (`Delhi`, `Haryana`, `Jharkhand`, `Karnataka`, `Maharashtra`, `Rajasthan`, `Tamil Nadu`, `Telangana`, `Uttar Pradesh`, `West Bengal`).
- **Spatial Representation:** Verified district administrative centroids (`latitude`, `longitude`) derived deterministically from `geo_latitude` and `geo_longitude` in `data/processed/processed_events_withdrawal.csv` (`coordinate_precision_level = "district_administrative_centroid"`).
- **Machine-Readable Specification:** `data/geographic/metadata/geographic_unit_spec.json`

---

## 2. Why District Level Is the Only Scientifically Supported Granularity

1. **Exact Column Verification:** Every withdrawal record in `processed_events_withdrawal.csv` (`35,900` rows) maps to exactly one `(state, district, city, geo_latitude, geo_longitude)` tuple (`max_unique_lat_per_district = 1`, `max_unique_lon_per_district = 1`). There are zero sub-district coordinates, zero ATM terminal IDs, and zero street/locality fields.
2. **Statistical Volume Stability:** Across the two-year observation span (`2024-01-01` to `2025-12-31`), district withdrawal totals range from **359** (Tiruchirappalli) to **2,070** (Bengaluru Urban), supporting stable weekly 7-day count forecasting (`3,880` panel rows across `97` historical Sundays).
3. **Training-to-Inference Consistency:** Both frozen Phase 5 supervised models (`models/final/classification_model.joblib` and `models/final/regression_model.joblib`) were trained, validated, and evaluated strictly at the `(district, 7-day forecast window)` level.

---

## 3. Unsupported Granularities (Explicit Non-Claims)

The Phase 6 forecasting engine **does NOT predict or claim precision at any of the following levels**:
- ATM machine / terminal ID or cash-dispenser coordinates
- Bank branch street address or micro-locality
- PIN-code / census-ward / 100m grid cells
- Suspect, mule, or victim residential locations

---

## 4. Distinction Between Geographic Concepts

| Geographic Concept | Presence in Dataset | Exact Meaning in SIH26184 |
| :--- | :--- | :--- |
| **Complaint Geography** | Present (contextual) | State/district associated with the reported cybercrime complaint record (`44,868` total events including `8,968` non-withdrawal complaints). |
| **Reported Withdrawal Geography** | Present (`35,900` events) | District administrative centroid tagged in the prototype dataset as `synthetic_reported_withdrawal_location` (`30,144` events, `83.97%`) or `synthetic_reported_transaction_location` (`5,756` events, `16.03%`). |
| **Verified Physical Withdrawal Location** | **NOT PRESENT** | Requires bank switch logs, NPCI/ATM journal reconciliation, CCTV verification, and formal law-enforcement investigation. |

---

## 5. Dataset & Boundary Disclosure

- **Data Source:** Documented Synthetic Indian Prototype Dataset (`phase3_v1_synthetic_india_2024_2025`).
- **Boundary Polygons:** Official Survey of India / Census of India district polygon GeoJSON/Shapefile geometries are **not bundled** (`boundary_geometry_available = false`). In accordance with strict anti-fabrication standards, **no synthetic or hand-drawn district boundaries were created**; all interactive maps render verified district administrative centroids with proportional symbols (`data/geographic/boundaries/boundary_status.json`).
