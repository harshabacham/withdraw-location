# Dataset Profile Report: Synthetic Indian Cybercrime Cash-Withdrawal Metadata Prototype (2024-2025)

- **Generated (UTC):** `2026-11-29T04:58:24.502705+00:00`
- **Provenance Type:** `synthetic_prototype_data`
- **Source File:** `synthetic_india_cybercrime_withdrawals_2024_2025.csv`
- **Format / Encoding:** `csv` / `utf-8`
- **Shape:** `45,047` rows × `17` columns
- **Memory Usage:** `38.4994 MB`
- **Exact Duplicate Rows:** `179` (0.3974%)

## Column Missingness & Types

| Column | Dtype | Missing Count | Missing % | Unique Values |
| :--- | :--- | ---: | ---: | ---: |
| `record_ref_id` | `str` | 0 | 0.00% | 44868 |
| `event_timestamp` | `str` | 0 | 0.00% | 44844 |
| `complaint_reported_timestamp` | `str` | 1,131 | 2.51% | 43733 |
| `state` | `str` | 0 | 0.00% | 10 |
| `district` | `str` | 0 | 0.00% | 80 |
| `city` | `str` | 809 | 1.80% | 37 |
| `geo_latitude` | `float64` | 543 | 1.21% | numeric |
| `geo_longitude` | `float64` | 543 | 1.21% | numeric |
| `location_type` | `str` | 0 | 0.00% | 3 |
| `event_category` | `str` | 0 | 0.00% | 6 |
| `is_withdrawal_related` | `bool` | 0 | 0.00% | 2 |
| `withdrawal_channel` | `str` | 3,142 | 6.97% | 5 |
| `fraud_typology` | `str` | 0 | 0.00% | 6 |
| `bank_name` | `str` | 1,581 | 3.51% | 22 |
| `bank_category` | `str` | 1,581 | 3.51% | 4 |
| `transaction_amount` | `float64` | 900 | 2.00% | numeric |
| `is_synthetic_record` | `bool` | 0 | 0.00% | 1 |

## Date Coverage

- **`event_timestamp`**: {"parsed_as": "datetime", "valid_count": 45047, "invalid_or_null_count": 0, "earliest": "2024-01-01 00:13:12", "latest": "2025-12-31 21:57:41", "duration_days": 730}
- **`complaint_reported_timestamp`**: {"parsed_as": "datetime", "valid_count": 43916, "invalid_or_null_count": 1131, "earliest": "2024-01-01 09:49:13", "latest": "2026-01-05 15:01:34", "duration_days": 735}

## Geographic Summary

- **Detected Geographic Columns:** `{'state': ['state'], 'district': ['district'], 'city': ['city'], 'latitude': ['geo_latitude'], 'longitude': ['geo_longitude'], 'location_type_meta': ['location_type']}`
- **Finest Reliable Granularity Assessment:** `coordinates_present_verify_provenance_before_grid`

## Privacy & Sensitive Field Scan

- No PII / direct identifier columns detected by automated scan.

## Key Data Quality Highlights

- **Excessive Missingness (>20%):** `[]`
- **Formatting Inconsistencies Detected:** `['district', 'bank_name']`
- **Invalid Value Flags:** `{'amount_checks': {'column': 'transaction_amount', 'non_numeric_non_null': 0, 'negative_count': 14, 'zero_count': 3079}, 'date_checks': {'column': 'event_timestamp', 'unparseable_non_null': 0, 'future_dates_after_now': 0, 'dates_before_2000': 0}, 'temporal_order_check': {'reported_before_event_count': 12}, 'coordinate_checks': {'lat_col': 'geo_latitude', 'lon_col': 'geo_longitude', 'out_of_global_bounds': 0, 'zero_zero_null_island': 0}}`
