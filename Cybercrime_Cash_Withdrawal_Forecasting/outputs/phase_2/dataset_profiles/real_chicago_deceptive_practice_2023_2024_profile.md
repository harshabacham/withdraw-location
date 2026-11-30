# Dataset Profile Report: Chicago Police Deceptive Practice Incidents (2023-2024)

- **Generated (UTC):** `2026-11-29T04:58:22.881975+00:00`
- **Provenance Type:** `real_public_open_crime_reference`
- **Source File:** `chicago_deceptive_practice_2023_2024.csv`
- **Format / Encoding:** `csv` / `utf-8`
- **Shape:** `34,182` rows × `22` columns
- **Memory Usage:** `23.156 MB`
- **Exact Duplicate Rows:** `0` (0.0%)

## Column Missingness & Types

| Column | Dtype | Missing Count | Missing % | Unique Values |
| :--- | :--- | ---: | ---: | ---: |
| `id` | `int64` | 0 | 0.00% | numeric |
| `case_number` | `str` | 0 | 0.00% | 34182 |
| `date` | `str` | 0 | 0.00% | 22033 |
| `block` | `str` | 0 | 0.00% | 14658 |
| `iucr` | `int64` | 0 | 0.00% | numeric |
| `primary_type` | `str` | 0 | 0.00% | 1 |
| `description` | `str` | 0 | 0.00% | 37 |
| `location_description` | `str` | 2,729 | 7.98% | 96 |
| `arrest` | `bool` | 0 | 0.00% | 2 |
| `domestic` | `bool` | 0 | 0.00% | 2 |
| `beat` | `int64` | 0 | 0.00% | numeric |
| `district` | `int64` | 0 | 0.00% | numeric |
| `ward` | `int64` | 0 | 0.00% | numeric |
| `community_area` | `float64` | 6 | 0.02% | numeric |
| `fbi_code` | `int64` | 0 | 0.00% | numeric |
| `x_coordinate` | `float64` | 1,416 | 4.14% | numeric |
| `y_coordinate` | `float64` | 1,416 | 4.14% | numeric |
| `year` | `int64` | 0 | 0.00% | numeric |
| `updated_on` | `str` | 0 | 0.00% | 1407 |
| `latitude` | `float64` | 1,416 | 4.14% | numeric |
| `longitude` | `float64` | 1,416 | 4.14% | numeric |
| `location` | `str` | 1,416 | 4.14% | 22833 |

## Date Coverage

- **`date`**: {"parsed_as": "datetime", "valid_count": 34182, "invalid_or_null_count": 0, "earliest": "2023-01-01 00:00:00", "latest": "2024-12-31 23:11:00", "duration_days": 730}
- **`year`**: {"parsed_as": "numeric_temporal", "min": 2023.0, "max": 2024.0, "non_null_count": 34182}
- **`updated_on`**: {"parsed_as": "datetime", "valid_count": 34182, "invalid_or_null_count": 0, "earliest": "2023-08-19 15:40:26", "latest": "2026-11-26 15:41:57", "duration_days": 1195}

## Geographic Summary

- **Detected Geographic Columns:** `{'district': ['district'], 'city': ['community_area'], 'latitude': ['latitude'], 'longitude': ['longitude']}`
- **Finest Reliable Granularity Assessment:** `coordinates_present_verify_provenance_before_grid`

## Privacy & Sensitive Field Scan

- No PII / direct identifier columns detected by automated scan.

## Key Data Quality Highlights

- **Excessive Missingness (>20%):** `[]`
- **Formatting Inconsistencies Detected:** `['block', 'location']`
- **Invalid Value Flags:** `{'date_checks': {'column': 'date', 'unparseable_non_null': 0, 'future_dates_after_now': 0, 'dates_before_2000': 0}, 'coordinate_checks': {'lat_col': 'latitude', 'lon_col': 'longitude', 'out_of_global_bounds': 0, 'zero_zero_null_island': 0}}`
