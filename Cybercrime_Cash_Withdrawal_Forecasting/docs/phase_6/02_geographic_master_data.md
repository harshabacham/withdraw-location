# 02 — Geographic Master Reference Dataset
## Project: Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 – SIH26184)
## Phase 6: Geographic Analysis & Forecasting

---

## 1. Purpose & Artifacts

The Geographic Master Reference Dataset serves as the single canonical join key table for all historical analyses, prospective forecasts, rankings, maps, and future Phase 7 dashboard components.

- **Builder Script:** `src/forecasting/geographic_master_data.py`
- **CSV Reference:** `data/geographic/reference/geographic_master_districts.csv` (`40` rows × `22` columns)
- **JSON Reference:** `data/geographic/reference/geographic_master_districts.json`
- **Boundary Status Specification:** `data/geographic/boundaries/boundary_status.json` and `data/geographic/boundaries/README.md`
- **Unit Specification & Fingerprints:** `data/geographic/metadata/geographic_unit_spec.json`

---

## 2. Schema & Integrity Guarantees

| Column | Type | Description |
| :--- | :--- | :--- |
| `geographic_id` | String (PK) | Deterministic canonical ID (`IND_DIST_001` .. `IND_DIST_040`), ordered alphabetically by `(state, district)`. |
| `geographic_name` | String | Standardized Indian district name matching Phase 3 & Phase 5 training data. |
| `geographic_level` | String | Constant `"district"` for all 40 areas. |
| `country`, `state`, `district`, `city` | String | Standardized administrative hierarchy verified from processed events. |
| `latitude`, `longitude` | Float (6 dp) | Verified district administrative centroid (`geo_latitude`, `geo_longitude`). |
| `coordinate_precision_level` | String | Constant `"district_administrative_centroid"`. |
| `boundary_geometry_available` | Boolean | `false` — transparently documents absence of polygon shapefiles. |
| `historical_withdrawal_events` | Integer | Total observed withdrawal-related events (`2024-01-01` to `2025-12-31`). |
| `historical_non_withdrawal_events` | Integer | Contextual non-withdrawal cybercrime complaints in the same district. |
| `reported_withdrawal_loc_share` | Float | Fraction tagged `synthetic_reported_withdrawal_location` (national overall: `83.97%`). |
| `reported_transaction_loc_share` | Float | Fraction tagged `synthetic_reported_transaction_location` (national overall: `16.03%`). |
| `first_observed_date`, `last_observed_date` | Date | Verified temporal bounds (`2024-01-01` to `2025-12-31`). |

---

## 3. Automated Integrity Verifications Executed

1. **Primary Key Uniqueness:** `40/40` unique `geographic_id` values and `40/40` unique `district` names.
2. **Zero Missing Coordinates:** `0` NaN values in `latitude` or `longitude`.
3. **India Spatial Bounding Box Audit:** All 40 centroids verified strictly inside `[6.0°N, 38.0°N]` and `[68.0°E, 98.0°E]`.
4. **Coordinate Consistency:** `max_unique_lat_per_district = 1` and `max_unique_lon_per_district = 1` across all 35,900 events.
5. **SHA-256 Provenance Fingerprints:**
   - `processed_events_withdrawal.csv`: `d688800b1d996eb47e4d2ce62ff9134136dadd6360ed4f519c3f57cb6246afc1`
   - `cleaned_events_all.csv`: `4b264df563af8276f586ea2a4464efd1a1aade7a50942d06ed0c603651264f1b`
   - `geographic_master_districts.csv`: `afb95e798ee5134168360ad1b2786a94963d1da04ba55855d45696f15dbee741`

---

## 4. Coverage Summary by State (10 States, 4 Districts Each)

All 10 states contribute 4 districts each (`40` districts total):
- **Delhi:** East Delhi, North West Delhi, South Delhi, West Delhi
- **Haryana:** Faridabad, Gurugram, Nuh, Panipat
- **Jharkhand:** Deoghar, Dhanbad, Jamtara, Ranchi
- **Karnataka:** Bengaluru Urban, Dakshina Kannada, Hubballi-Dharwad, Mysuru
- **Maharashtra:** Mumbai Suburban, Nagpur, Pune, Thane
- **Rajasthan:** Alwar, Bharatpur, Jaipur, Jodhpur
- **Tamil Nadu:** Chennai, Coimbatore, Madurai, Tiruchirappalli
- **Telangana:** Hyderabad, Medchal-Malkajgiri, Rangareddy, Warangal
- **Uttar Pradesh:** Gautam Buddha Nagar, Ghaziabad, Lucknow, Varanasi
- **West Bengal:** Howrah, Kolkata, North 24 Parganas, Siliguri (Darjeeling)
