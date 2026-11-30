"""
geographic_inspection.py — Geographic Precision & Coverage Auditor
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 2)

Detects available geographic fields, evaluates their completeness and cardinality,
validates coordinate ranges (when present), and assesses the finest reliable
geographic forecasting granularity without inventing coordinates.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.data.inspect_dataset import load_dataset

GEO_FIELD_PATTERNS: Dict[str, re.Pattern[str]] = {
    "state": re.compile(r"(^|_)(state|state_name|state_code|state_ut)(_|$)", re.I),
    "district": re.compile(r"(^|_)(district|district_name|district_code|police_district)(_|$)", re.I),
    "city": re.compile(r"(^|_)(city|town|municipality|borough|community_area)(_|$)", re.I),
    "pin_or_zip": re.compile(r"(^|_)(pin|pincode|pin_code|zip|zipcode|postal)(_|$)", re.I),
    "latitude": re.compile(r"(^|_)(lat|latitude|geo_latitude|merch_lat)(_|$)", re.I),
    "longitude": re.compile(r"(^|_)(lon|lng|long|longitude|geo_longitude|merch_long)(_|$)", re.I),
    "atm_location": re.compile(r"(atm_loc|atm_id|atm_terminal|terminal_loc)", re.I),
    "branch_location": re.compile(r"(branch_loc|branch_city|branch_district|ifsc)", re.I),
    "transaction_location": re.compile(r"(txn_loc|transaction_loc|pos_loc|merchant_loc)", re.I),
    "complaint_location": re.compile(r"(complaint_loc|victim_city|victim_district|victim_state|police_station)", re.I),
    "location_type_meta": re.compile(r"(location_type|geo_precision|location_source)", re.I),
}

# Approximate India geographic bounding box for coordinate validation when India data is inspected
INDIA_BOUNDS = {"lat_min": 6.0, "lat_max": 38.0, "lon_min": 68.0, "lon_max": 98.0}


def inspect_geography(df: pd.DataFrame, india_bounds_check: bool = True) -> Dict[str, Any]:
    """Inspect all geographic columns present in df and determine finest reliable granularity."""
    detected: Dict[str, List[str]] = {}
    field_stats: Dict[str, Dict[str, Any]] = {}
    n_rows = max(len(df), 1)

    for category, pat in GEO_FIELD_PATTERNS.items():
        matches = [str(c) for c in df.columns if pat.search(str(c))]
        if matches:
            detected[category] = matches
            for col in matches:
                s = df[col]
                miss = int(s.isna().sum())
                non_null = s.dropna()
                info: Dict[str, Any] = {
                    "category": category,
                    "missing_count": miss,
                    "missing_pct": round(miss / n_rows * 100.0, 3),
                    "unique_count": int(non_null.nunique()),
                }
                if category not in ("latitude", "longitude"):
                    vc = non_null.astype(str).value_counts().head(10)
                    info["top_10_values"] = {str(k): int(v) for k, v in vc.items()}
                else:
                    num = pd.to_numeric(non_null, errors="coerce").dropna()
                    info["min"] = float(num.min()) if not num.empty else None
                    info["max"] = float(num.max()) if not num.empty else None
                field_stats[col] = info

    coord_validation: Dict[str, Any] = {"coordinates_present": False}
    if "latitude" in detected and "longitude" in detected:
        lat_col = detected["latitude"][0]
        lon_col = detected["longitude"][0]
        lat = pd.to_numeric(df[lat_col], errors="coerce")
        lon = pd.to_numeric(df[lon_col], errors="coerce")
        valid_pairs = lat.notna() & lon.notna()
        in_global = valid_pairs & lat.between(-90, 90) & lon.between(-180, 180)
        zero_zero = valid_pairs & (lat == 0) & (lon == 0)

        coord_validation = {
            "coordinates_present": True,
            "lat_column": lat_col,
            "lon_column": lon_col,
            "valid_pair_count": int(valid_pairs.sum()),
            "valid_pair_pct": round(int(valid_pairs.sum()) / n_rows * 100.0, 3),
            "in_global_bounds_count": int(in_global.sum()),
            "zero_zero_count": int(zero_zero.sum()),
        }
        if india_bounds_check:
            in_india = (
                valid_pairs
                & lat.between(INDIA_BOUNDS["lat_min"], INDIA_BOUNDS["lat_max"])
                & lon.between(INDIA_BOUNDS["lon_min"], INDIA_BOUNDS["lon_max"])
            )
            coord_validation["in_india_bounds_count"] = int(in_india.sum())
            coord_validation["in_india_bounds_pct"] = round(int(in_india.sum()) / n_rows * 100.0, 3)

    # Determine finest reliable granularity strictly from available columns
    if "atm_location" in detected:
        finest = "atm_or_terminal_requires_verification"
    elif "latitude" in detected and "longitude" in detected and coord_validation.get("valid_pair_pct", 0) >= 85.0:
        finest = "coordinates_present_verify_provenance_before_grid"
    elif "city" in detected and "district" in detected:
        finest = "district_and_city_administrative"
    elif "district" in detected:
        finest = "district_administrative"
    elif "city" in detected:
        finest = "city_administrative"
    elif "state" in detected:
        finest = "state_administrative_only"
    else:
        finest = "no_geographic_fields_detected"

    return {
        "detected_geo_columns": detected,
        "field_statistics": field_stats,
        "coordinate_validation": coord_validation,
        "finest_granularity_candidate": finest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect geographic columns and granularity.")
    parser.add_argument("--input", required=True, help="Input CSV/Excel dataset path")
    parser.add_argument("--output-json", required=True, help="Output JSON path")
    args = parser.parse_args()

    df, _ = load_dataset(args.input)
    report = inspect_geography(df)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Finest Granularity Candidate: {report['finest_granularity_candidate']}")
    print(f"Saved geographic inspection report to: {out}")


if __name__ == "__main__":
    main()
