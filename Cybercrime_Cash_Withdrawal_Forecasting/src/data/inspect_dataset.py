"""
inspect_dataset.py — Core Dataset Loader, Safe Preview & Structural Inspector
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 2)

Responsibilities:
- Safely load CSV and Excel (.xlsx/.xls) datasets without modifying raw files.
- Detect practical text encoding for CSV files (UTF-8, UTF-8-SIG, CP1252, Latin-1).
- Inspect structural metadata: shape, columns, dtypes, memory usage, duplicates,
  missing values, numerical min/max, categorical cardinality, date range, and geography.
- Mask or redact any potentially sensitive / PII columns before printing previews.
- Never performs destructive cleaning or overwrites source files.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Column-name patterns that indicate potential PII or sensitive financial identifiers
SENSITIVE_NAME_PATTERNS: Dict[str, re.Pattern[str]] = {
    "name": re.compile(r"(^|_)(first_?name|last_?name|full_?name|victim_?name|complainant_?name|holder_?name|customer_?name)(_|$)", re.I),
    "phone": re.compile(r"(phone|mobile|contact_?no|tel|cell)", re.I),
    "email": re.compile(r"(e?mail)", re.I),
    "account_or_card": re.compile(r"(acct|account_?no|account_?num|card_?no|cc_?num|pan_?card|cvv|iban)", re.I),
    "upi_or_wallet": re.compile(r"(upi|vpa|wallet_?id)", re.I),
    "address": re.compile(r"(street|home_?addr|residential_?addr|address)", re.I),
    "government_id": re.compile(r"(aadhaar|aadhar|pan_?no|ssn|passport|voter_?id|gov_?id|dob|birth)", re.I),
}

# Value-level regex detectors (used strictly for match-count auditing; values are never logged)
SENSITIVE_VALUE_PATTERNS: Dict[str, re.Pattern[str]] = {
    "email_pattern": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "indian_mobile_pattern": re.compile(r"(?<!\d)(?:\+91[\-\s]?)?[6-9]\d{9}(?!\d)"),
    "aadhaar_like_12digit": re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    "pan_like_pattern": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "upi_like_pattern": re.compile(r"\b[a-zA-Z0-9.\-_]{3,}@(?:ok|ybl|upi|ibl|axl|paytm|sbi|hdfc|icici)\w*\b", re.I),
}

CANDIDATE_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def detect_csv_encoding(file_path: Path, sample_bytes: int = 65536) -> str:
    """Detect a practical text encoding for a CSV file by reading a sample buffer."""
    raw = file_path.read_bytes()[:sample_bytes]
    for enc in CANDIDATE_ENCODINGS:
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def load_dataset(
    file_path: str | Path,
    sheet_name: int | str = 0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a CSV or Excel dataset in read-only mode and return (DataFrame, load_metadata).

    Never modifies or overwrites the original file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    meta: Dict[str, Any] = {
        "file_path": str(path),
        "file_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "file_format": suffix.lstrip("."),
        "encoding": None,
    }

    if suffix == ".csv":
        encoding = detect_csv_encoding(path)
        meta["encoding"] = encoding
        df = pd.read_csv(path, encoding=encoding, low_memory=False)
    elif suffix in (".xlsx", ".xls"):
        meta["encoding"] = "binary-excel"
        df = pd.read_excel(path, sheet_name=sheet_name)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported: .csv, .xlsx, .xls")

    return df, meta


def scan_sensitive_columns(df: pd.DataFrame, sample_size: int = 2000) -> Dict[str, Dict[str, Any]]:
    """
    Identify columns that may contain PII or sensitive identifiers using
    column-name heuristics and sampled value-pattern checks.

    Returns ONLY column names, detected categories, and match counts—never raw values.
    """
    findings: Dict[str, Dict[str, Any]] = {}
    sample_df = df.head(sample_size) if len(df) > sample_size else df

    for col in df.columns:
        col_str = str(col)
        matched_name_cats: List[str] = [
            cat for cat, pat in SENSITIVE_NAME_PATTERNS.items() if pat.search(col_str)
        ]

        matched_val_counts: Dict[str, int] = {}
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            non_null = sample_df[col].dropna().astype(str)
            if not non_null.empty:
                for cat, pat in SENSITIVE_VALUE_PATTERNS.items():
                    cnt = int(non_null.str.contains(pat, regex=True).sum())
                    if cnt > 0:
                        matched_val_counts[cat] = cnt

        if matched_name_cats or matched_val_counts:
            findings[col_str] = {
                "name_categories": matched_name_cats,
                "value_pattern_matches_in_sample": matched_val_counts,
                "recommended_action": "REMOVE_OR_MASK_BEFORE_MODELING",
            }

    return findings


def create_safe_preview(
    df: pd.DataFrame,
    sensitive_cols: Optional[List[str]] = None,
    n: int = 5,
    mode: str = "head",
    random_state: int = 42,
) -> pd.DataFrame:
    """Return a preview DataFrame with any flagged sensitive columns masked."""
    if sensitive_cols is None:
        sensitive_cols = list(scan_sensitive_columns(df).keys())

    if mode == "head":
        sub = df.head(n).copy()
    elif mode == "tail":
        sub = df.tail(n).copy()
    elif mode == "sample":
        k = min(n, len(df))
        sub = df.sample(n=k, random_state=random_state).copy() if k > 0 else df.copy()
    else:
        raise ValueError("mode must be one of 'head', 'tail', 'sample'")

    for col in sensitive_cols:
        if col in sub.columns:
            sub[col] = "[REDACTED_SENSITIVE]"
    return sub


def detect_date_columns(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Inspect columns whose name or dtype suggests date/time values without altering df."""
    date_summary: Dict[str, Dict[str, Any]] = {}
    date_name_re = re.compile(r"(date|time|timestamp|dt|month|year)", re.I)

    for col in df.columns:
        col_str = str(col)
        is_dt = pd.api.types.is_datetime64_any_dtype(df[col])
        if not is_dt and not date_name_re.search(col_str):
            continue

        # Skip pure numeric year/hour columns unless clearly datetime strings
        if pd.api.types.is_numeric_dtype(df[col]) and col_str.lower() in ("year", "month", "hour", "unix_time"):
            vals = df[col].dropna()
            date_summary[col_str] = {
                "parsed_as": "numeric_temporal",
                "min": float(vals.min()) if not vals.empty else None,
                "max": float(vals.max()) if not vals.empty else None,
                "non_null_count": int(vals.shape[0]),
            }
            continue

        parsed = pd.to_datetime(df[col], errors="coerce")
        valid_count = int(parsed.notna().sum())
        if valid_count == 0:
            continue

        min_dt = parsed.min()
        max_dt = parsed.max()
        duration_days = int((max_dt - min_dt).days)
        date_summary[col_str] = {
            "parsed_as": "datetime",
            "valid_count": valid_count,
            "invalid_or_null_count": int(len(df) - valid_count),
            "earliest": str(min_dt),
            "latest": str(max_dt),
            "duration_days": duration_days,
        }

    return date_summary


def inspect_structure(df: pd.DataFrame, load_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Produce a comprehensive, PII-safe structural inspection dictionary."""
    n_rows, n_cols = df.shape
    mem_bytes = int(df.memory_usage(deep=True).sum())
    exact_dups = int(df.duplicated().sum())
    sensitive = scan_sensitive_columns(df)

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(n_rows, 1) * 100.0).round(3)

    numeric_summary: Dict[str, Dict[str, Any]] = {}
    categorical_summary: Dict[str, Dict[str, Any]] = {}

    for col in df.columns:
        col_str = str(col)
        if col_str in sensitive:
            categorical_summary[col_str] = {
                "unique_count": int(df[col].nunique(dropna=True)),
                "top_values": "[REDACTED_SENSITIVE]",
            }
            continue

        if pd.api.types.is_bool_dtype(df[col]):
            vc = df[col].value_counts(dropna=False).head(5)
            categorical_summary[col_str] = {
                "unique_count": int(df[col].nunique(dropna=True)),
                "top_values": {str(k): int(v) for k, v in vc.items()},
            }
        elif pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].dropna()
            numeric_summary[col_str] = {
                "count": int(s.count()),
                "min": float(s.min()) if not s.empty else None,
                "q25": float(s.quantile(0.25)) if not s.empty else None,
                "median": float(s.median()) if not s.empty else None,
                "mean": round(float(s.mean()), 4) if not s.empty else None,
                "q75": float(s.quantile(0.75)) if not s.empty else None,
                "max": float(s.max()) if not s.empty else None,
                "std": round(float(s.std()), 4) if len(s) > 1 else None,
                "negative_count": int((s < 0).sum()) if not s.empty else 0,
                "zero_count": int((s == 0).sum()) if not s.empty else 0,
            }
        else:
            vc = df[col].astype("string").value_counts(dropna=True).head(10)
            categorical_summary[col_str] = {
                "unique_count": int(df[col].nunique(dropna=True)),
                "top_values": {str(k): int(v) for k, v in vc.items()},
            }

    return {
        "load_metadata": load_meta or {},
        "shape": {"rows": int(n_rows), "columns": int(n_cols)},
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "memory_usage_bytes": mem_bytes,
        "memory_usage_mb": round(mem_bytes / (1024 * 1024), 4),
        "exact_duplicate_rows": exact_dups,
        "exact_duplicate_pct": round(exact_dups / max(n_rows, 1) * 100.0, 4),
        "missing_values": {
            str(c): {"count": int(missing_counts[c]), "pct": float(missing_pct[c])}
            for c in df.columns
        },
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "date_coverage": detect_date_columns(df),
        "sensitive_columns_flagged": sensitive,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect structure of a CSV or Excel dataset safely.")
    parser.add_argument("--input", required=True, help="Path to CSV or Excel file")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON inspection report")
    parser.add_argument("--show-preview", action="store_true", help="Print safe head/tail/sample previews")
    args = parser.parse_args()

    df, load_meta = load_dataset(args.input)
    report = inspect_structure(df, load_meta)

    print(f"Dataset: {load_meta['file_name']} | Shape: {report['shape']['rows']} x {report['shape']['columns']}")
    print(f"Encoding: {load_meta['encoding']} | Memory: {report['memory_usage_mb']} MB | Exact Duplicates: {report['exact_duplicate_rows']}")
    print(f"Sensitive Columns Flagged: {list(report['sensitive_columns_flagged'].keys())}")

    if args.show_preview:
        sens_cols = list(report["sensitive_columns_flagged"].keys())
        print("\n--- Safe Head (5 rows) ---")
        print(create_safe_preview(df, sens_cols, n=5, mode="head").to_string(index=False))
        print("\n--- Safe Tail (5 rows) ---")
        print(create_safe_preview(df, sens_cols, n=5, mode="tail").to_string(index=False))
        print("\n--- Safe Random Sample (5 rows) ---")
        print(create_safe_preview(df, sens_cols, n=5, mode="sample").to_string(index=False))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved inspection JSON to: {out_path}")


if __name__ == "__main__":
    main()
