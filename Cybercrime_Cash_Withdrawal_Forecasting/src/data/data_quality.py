"""
data_quality.py — Non-Destructive Data Quality Assessment Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 2)

Audits missing values, exact & near duplicates, invalid values, formatting
inconsistencies, and statistical outliers WITHOUT removing or mutating raw data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.inspect_dataset import load_dataset


def check_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize missing counts, percentages, and high-missingness columns."""
    n = max(len(df), 1)
    miss_counts = df.isna().sum()
    miss_pct = (miss_counts / n * 100.0).round(3)

    per_col = {
        str(c): {"missing_count": int(miss_counts[c]), "missing_pct": float(miss_pct[c])}
        for c in df.columns
        if int(miss_counts[c]) > 0
    }
    above_5 = [str(c) for c in df.columns if float(miss_pct[c]) > 5.0]
    above_20 = [str(c) for c in df.columns if float(miss_pct[c]) > 20.0]
    above_40 = [str(c) for c in df.columns if float(miss_pct[c]) > 40.0]

    return {
        "total_cells": int(df.shape[0] * df.shape[1]),
        "total_missing_cells": int(miss_counts.sum()),
        "overall_missing_pct": round(float(miss_counts.sum()) / max(df.shape[0] * df.shape[1], 1) * 100.0, 4),
        "columns_with_missing": per_col,
        "columns_above_5pct": above_5,
        "columns_above_20pct": above_20,
        "columns_above_40pct": above_40,
    }


def check_duplicates(
    df: pd.DataFrame,
    subset_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Identify exact duplicates and optional business-key near-duplicates."""
    exact_count = int(df.duplicated(keep="first").sum())
    exact_groups = int(df.duplicated(keep=False).sum())

    result: Dict[str, Any] = {
        "exact_duplicate_extra_rows": exact_count,
        "exact_duplicate_involved_rows": exact_groups,
        "exact_duplicate_pct": round(exact_count / max(len(df), 1) * 100.0, 4),
        "near_duplicate_check": None,
    }

    if subset_keys:
        valid_keys = [k for k in subset_keys if k in df.columns]
        if valid_keys:
            near_count = int(df.duplicated(subset=valid_keys, keep="first").sum())
            result["near_duplicate_check"] = {
                "checked_columns": valid_keys,
                "near_duplicate_extra_rows": near_count,
                "near_duplicate_pct": round(near_count / max(len(df), 1) * 100.0, 4),
            }

    return result


def check_invalid_values(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    amount_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Check for negative amounts, impossible/future dates, and out-of-range coordinates."""
    invalids: Dict[str, Any] = {}

    if amount_col and amount_col in df.columns:
        amt = pd.to_numeric(df[amount_col], errors="coerce")
        invalids["amount_checks"] = {
            "column": amount_col,
            "non_numeric_non_null": int(df[amount_col].notna().sum() - amt.notna().sum()),
            "negative_count": int((amt < 0).sum()),
            "zero_count": int((amt == 0).sum()),
        }

    if date_col and date_col in df.columns:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        now_ts = pd.Timestamp.now(tz=None)
        invalids["date_checks"] = {
            "column": date_col,
            "unparseable_non_null": int(df[date_col].notna().sum() - parsed.notna().sum()),
            "future_dates_after_now": int((parsed > now_ts).sum()),
            "dates_before_2000": int((parsed < pd.Timestamp("2000-01-01")).sum()),
        }

    # Check reported vs event date order if both columns exist
    if "event_timestamp" in df.columns and "complaint_reported_timestamp" in df.columns:
        ev = pd.to_datetime(df["event_timestamp"], errors="coerce")
        rep = pd.to_datetime(df["complaint_reported_timestamp"], errors="coerce")
        both_valid = ev.notna() & rep.notna()
        invalids["temporal_order_check"] = {
            "reported_before_event_count": int((rep[both_valid] < ev[both_valid]).sum()),
        }

    # Coordinate range sanity checks if present
    lat_cols = [c for c in df.columns if str(c).lower() in ("lat", "latitude", "geo_latitude")]
    lon_cols = [c for c in df.columns if str(c).lower() in ("lon", "lng", "long", "longitude", "geo_longitude")]
    if lat_cols and lon_cols:
        lat = pd.to_numeric(df[lat_cols[0]], errors="coerce")
        lon = pd.to_numeric(df[lon_cols[0]], errors="coerce")
        invalids["coordinate_checks"] = {
            "lat_col": lat_cols[0],
            "lon_col": lon_cols[0],
            "out_of_global_bounds": int(((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)).sum()),
            "zero_zero_null_island": int(((lat == 0) & (lon == 0)).sum()),
        }

    return invalids


def check_formatting_inconsistencies(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect leading/trailing whitespace and mixed-case variants in string columns."""
    issues: Dict[str, Any] = {}
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue

        ws_count = int((s != s.str.strip()).sum())
        raw_unique = int(s.nunique())
        norm_unique = int(s.str.strip().str.lower().nunique())
        case_or_ws_collisions = raw_unique - norm_unique

        if ws_count > 0 or case_or_ws_collisions > 0:
            issues[str(col)] = {
                "leading_or_trailing_whitespace_rows": ws_count,
                "raw_unique_values": raw_unique,
                "normalized_lower_strip_unique": norm_unique,
                "variant_spelling_or_case_collisions": case_or_ws_collisions,
            }
    return issues


def check_outliers(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute IQR and 99th-percentile outlier counts on numeric columns without deleting any rows."""
    outliers: Dict[str, Any] = {}
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = df[col].dropna()
        if len(s) < 10:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        p99 = float(s.quantile(0.99))
        p999 = float(s.quantile(0.999))
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        outliers[str(col)] = {
            "q1": round(q1, 4),
            "median": round(float(s.median()), 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "iqr_lower_fence": round(lower_fence, 4),
            "iqr_upper_fence": round(upper_fence, 4),
            "below_lower_fence_count": int((s < lower_fence).sum()),
            "above_upper_fence_count": int((s > upper_fence).sum()),
            "p99": round(p99, 4),
            "p999": round(p999, 4),
            "max": round(float(s.max()), 4),
        }
    return outliers


def assess_data_quality(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    amount_col: Optional[str] = None,
    near_dup_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run all non-destructive quality checks and return a structured audit dictionary."""
    if near_dup_keys is None:
        candidate = [c for c in ("event_timestamp", "district", "bank_name", "transaction_amount") if c in df.columns]
        near_dup_keys = candidate if len(candidate) >= 3 else None

    return {
        "missing_analysis": check_missing_values(df),
        "duplicate_analysis": check_duplicates(df, subset_keys=near_dup_keys),
        "invalid_values": check_invalid_values(df, date_col=date_col, amount_col=amount_col),
        "formatting_issues": check_formatting_inconsistencies(df),
        "outlier_analysis": check_outliers(df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run non-destructive data quality assessment.")
    parser.add_argument("--input", required=True, help="Input CSV/Excel dataset path")
    parser.add_argument("--date-col", default=None, help="Date column to validate")
    parser.add_argument("--amount-col", default=None, help="Amount column to validate")
    parser.add_argument("--output-json", required=True, help="Output JSON quality report path")
    args = parser.parse_args()

    df, _ = load_dataset(args.input)
    report = assess_data_quality(df, date_col=args.date_col, amount_col=args.amount_col)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved data quality report to: {out}")


if __name__ == "__main__":
    main()
