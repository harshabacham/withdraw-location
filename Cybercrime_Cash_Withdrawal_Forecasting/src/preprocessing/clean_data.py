"""
clean_data.py — Non-Destructive Event-Level Data Cleaning Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Performs transparent, logged cleaning on raw complaint/withdrawal metadata:
- Preserves original raw files untouched (read-only input).
- Handles literal "None" string in withdrawal_channel safely.
- Trims whitespace and standardizes canonical casing for district, state, city, bank_name.
- Parses and validates ISO timestamps; flags inverted reported < event timestamps without dropping rows.
- Flags invalid negative transaction amounts and coerces them to NaN (with audit flag) so monetary
  aggregates are not corrupted while event counts remain intact.
- Validates geographic coordinate bounds without fabricating street coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

INDIA_LAT_BOUNDS = (6.0, 38.0)
INDIA_LON_BOUNDS = (68.0, 98.0)

# Canonical Indian bank display-name map (case-insensitive normalization)
CANONICAL_BANK_MAP: Dict[str, str] = {
    "state bank of india": "State Bank of India",
    "punjab national bank": "Punjab National Bank",
    "bank of baroda": "Bank of Baroda",
    "canara bank": "Canara Bank",
    "hdfc bank": "HDFC Bank",
    "icici bank": "ICICI Bank",
    "axis bank": "Axis Bank",
    "kotak mahindra bank": "Kotak Mahindra Bank",
    "india post payments bank": "India Post Payments Bank",
    "airtel payments bank": "Airtel Payments Bank",
    "regional cooperative bank": "Regional Cooperative Bank",
}

# Canonical Indian district name fixes where .title() alters official hyphenated/cased forms
CANONICAL_DISTRICT_OVERRIDES: Dict[str, str] = {
    "medchal-malkajgiri": "Medchal-Malkajgiri",
    "north 24 parganas": "North 24 Parganas",
    "north west delhi": "North West Delhi",
    "gautam buddha nagar": "Gautam Buddha Nagar",
    "dakshina kannada": "Dakshina Kannada",
    "paschim bardhaman": "Paschim Bardhaman",
    "mumbai suburban": "Mumbai Suburban",
    "bengaluru urban": "Bengaluru Urban",
    "south delhi": "South Delhi",
    "west delhi": "West Delhi",
    "east delhi": "East Delhi",
}


def load_raw_safely(input_path: str | Path) -> pd.DataFrame:
    """Load raw CSV preserving literal 'None' string values (so 'None' channel is not misread as NaN)."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    # Keep standard empty/NA tokens as NaN, but preserve literal 'None' in string columns
    na_vals = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
               "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "n/a", "nan", "null"]
    return pd.read_csv(path, keep_default_na=False, na_values=na_vals, low_memory=False)


def _normalize_district_name(val: Any) -> Any:
    if pd.isna(val):
        return np.nan
    s = " ".join(str(val).strip().split())
    low = s.lower()
    if low in CANONICAL_DISTRICT_OVERRIDES:
        return CANONICAL_DISTRICT_OVERRIDES[low]
    return s.title()


def _normalize_bank_name(val: Any) -> Any:
    if pd.isna(val):
        return np.nan
    s = " ".join(str(val).strip().split())
    low = s.lower()
    return CANONICAL_BANK_MAP.get(low, s)


def clean_event_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw event-level complaint/withdrawal dataset and return (cleaned_df, cleaning_audit_log).

    Every modification records: original issue, cleaning method, affected count, and rationale.
    """
    df = raw_df.copy()
    audit: Dict[str, Any] = {
        "rows_input": int(len(df)),
        "columns_input": int(df.shape[1]),
        "operations": [],
    }

    # 1. Standardize column names (snake_case, stripped)
    orig_cols = list(df.columns)
    clean_cols = [str(c).strip().lower().replace(" ", "_") for c in orig_cols]
    renamed = {o: n for o, n in zip(orig_cols, clean_cols) if o != n}
    df.columns = clean_cols
    audit["operations"].append({
        "step": "standardize_column_names",
        "original_issue": "Potential mixed-case or whitespace in column headers.",
        "cleaning_method": "Strip whitespace and convert headers to snake_case.",
        "affected_records": int(len(renamed)),
        "details": {"renamed_columns": renamed},
        "reason": "Guarantees deterministic schema references across all pipeline stages.",
    })

    # 2. Explicit handling of literal 'None' in withdrawal_channel
    if "withdrawal_channel" in df.columns:
        none_mask = df["withdrawal_channel"].astype(str).str.strip().str.lower().eq("none")
        affected_none = int(none_mask.sum())
        df.loc[none_mask, "withdrawal_channel"] = "No_Withdrawal"
        audit["operations"].append({
            "step": "resolve_literal_none_channel",
            "original_issue": "Literal 'None' in CSV withdrawal_channel was misread as NaN by default pandas NA parsing in Phase 2.",
            "cleaning_method": "Read CSV with explicit NA list preserving literal 'None', then recode to 'No_Withdrawal'.",
            "affected_records": affected_none,
            "reason": "Distinguishes true non-withdrawal phishing complaints from genuinely missing channel metadata.",
        })

    # 3. Normalize whitespace & casing in state, district, city, bank_name, bank_category
    if "district" in df.columns:
        raw_unique = int(df["district"].nunique(dropna=True))
        norm_dist = df["district"].map(_normalize_district_name)
        changed = int((df["district"].astype(str) != norm_dist.astype(str)).sum())
        df["district"] = norm_dist
        clean_unique = int(df["district"].nunique(dropna=True))
        audit["operations"].append({
            "step": "normalize_district_names",
            "original_issue": f"Raw district had {raw_unique} unique variants due to leading/trailing spaces and lowercase casing.",
            "cleaning_method": "Strip whitespace, collapse spaces, and apply canonical Indian district title-casing/overrides.",
            "affected_records": changed,
            "details": {"unique_before": raw_unique, "unique_after": clean_unique},
            "reason": "Prevents splitting a single district's event counts across multiple spelling variants.",
        })

    if "bank_name" in df.columns:
        raw_b_uniq = int(df["bank_name"].nunique(dropna=True))
        norm_bank = df["bank_name"].map(_normalize_bank_name)
        changed_b = int(((df["bank_name"].notna()) & (df["bank_name"].astype(str) != norm_bank.astype(str))).sum())
        df["bank_name"] = norm_bank
        clean_b_uniq = int(df["bank_name"].nunique(dropna=True))
        audit["operations"].append({
            "step": "normalize_bank_names",
            "original_issue": f"Raw bank_name had {raw_b_uniq} variants due to UPPERCASE duplicates.",
            "cleaning_method": "Map stripped case-insensitive strings to canonical RBI bank names.",
            "affected_records": changed_b,
            "details": {"unique_before": raw_b_uniq, "unique_after": clean_b_uniq},
            "reason": "Ensures accurate unique bank counts and Herfindahl-Hirschman bank concentration (HHI).",
        })

    for text_col in ("state", "city", "bank_category", "event_category", "fraud_typology", "location_type"):
        if text_col in df.columns:
            before = df[text_col].copy()
            df[text_col] = df[text_col].map(lambda v: " ".join(str(v).strip().split()) if pd.notna(v) else np.nan)
            diff = int(((before.notna()) & (before.astype(str) != df[text_col].astype(str))).sum())
            if diff > 0:
                audit["operations"].append({
                    "step": f"trim_{text_col}",
                    "original_issue": f"Extra whitespace in {text_col}.",
                    "cleaning_method": "Strip leading/trailing whitespace and collapse internal spaces.",
                    "affected_records": diff,
                    "reason": "Prevents spurious category fragmentation.",
                })

    # 4. Parse & validate timestamps + flag inverted complaint_reported_timestamp < event_timestamp
    if "event_timestamp" in df.columns:
        parsed_ev = pd.to_datetime(df["event_timestamp"], errors="coerce")
        invalid_ev = int(df["event_timestamp"].notna().sum() - parsed_ev.notna().sum())
        df["event_timestamp"] = parsed_ev
        audit["operations"].append({
            "step": "parse_event_timestamp",
            "original_issue": "Timestamps stored as raw strings.",
            "cleaning_method": "Parse to pandas datetime64[ns] via pd.to_datetime(errors='coerce').",
            "affected_records": int(parsed_ev.notna().sum()),
            "details": {"unparseable_count": invalid_ev},
            "reason": "Enables exact chronological sorting, cutoff filtering, and temporal feature extraction.",
        })

    if "complaint_reported_timestamp" in df.columns and "event_timestamp" in df.columns:
        parsed_rep = pd.to_datetime(df["complaint_reported_timestamp"], errors="coerce")
        df["complaint_reported_timestamp"] = parsed_rep
        inverted_mask = parsed_rep.notna() & df["event_timestamp"].notna() & (parsed_rep < df["event_timestamp"])
        inverted_cnt = int(inverted_mask.sum())
        df["flag_reported_before_event"] = inverted_mask
        # Null out invalid inverted reported timestamps so reporting_lag_hours is never negative
        df.loc[inverted_mask, "complaint_reported_timestamp"] = pd.NaT
        audit["operations"].append({
            "step": "flag_and_null_inverted_reported_timestamps",
            "original_issue": f"{inverted_cnt} records had complaint_reported_timestamp earlier than event_timestamp.",
            "cleaning_method": "Set boolean audit flag 'flag_reported_before_event' and set invalid reported timestamp to NaT (retaining row & valid event_timestamp).",
            "affected_records": inverted_cnt,
            "reason": "Prevents impossible negative reporting lags while preserving valid geographic-temporal incident counts.",
        })

    # 5. Correct numeric/boolean dtypes and handle invalid negative transaction_amount
    if "is_withdrawal_related" in df.columns:
        df["is_withdrawal_related"] = df["is_withdrawal_related"].astype(bool)

    if "transaction_amount" in df.columns:
        df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
        neg_mask = df["transaction_amount"].notna() & (df["transaction_amount"] < 0)
        neg_cnt = int(neg_mask.sum())
        df["flag_negative_amount_raw"] = neg_mask
        # Coerce invalid negative amounts to NaN rather than deleting rows or flipping signs blindly
        df.loc[neg_mask, "transaction_amount"] = np.nan
        audit["operations"].append({
            "step": "flag_and_null_negative_amounts",
            "original_issue": f"{neg_cnt} records contained impossible negative transaction_amount values.",
            "cleaning_method": "Record audit flag 'flag_negative_amount_raw' and set negative amounts to NaN instead of deleting rows or guessing positive sign.",
            "affected_records": neg_cnt,
            "reason": "Avoids distorting financial means/totals while preserving valid event counts and audit traceability.",
        })

    # 6. Validate geographic coordinate bounds (do NOT fabricate coordinates)
    if "geo_latitude" in df.columns and "geo_longitude" in df.columns:
        df["geo_latitude"] = pd.to_numeric(df["geo_latitude"], errors="coerce")
        df["geo_longitude"] = pd.to_numeric(df["geo_longitude"], errors="coerce")
        valid_mask = df["geo_latitude"].notna() & df["geo_longitude"].notna()
        oob_mask = valid_mask & ~(
            df["geo_latitude"].between(*INDIA_LAT_BOUNDS) & df["geo_longitude"].between(*INDIA_LON_BOUNDS)
        )
        oob_cnt = int(oob_mask.sum())
        if oob_cnt > 0:
            df.loc[oob_mask, ["geo_latitude", "geo_longitude"]] = np.nan
        audit["operations"].append({
            "step": "validate_india_coordinate_bounds",
            "original_issue": "Verify all populated district centroids lie within India bounding box [6-38N, 68-98E].",
            "cleaning_method": "Coerce to float64 and null out any out-of-bounds entries without inventing coordinates.",
            "affected_records": oob_cnt,
            "reason": "Ensures coordinate validity prior to geographic aggregation.",
        })

    audit["rows_output"] = int(len(df))
    audit["columns_output"] = int(df.shape[1])
    return df, audit


if __name__ == "__main__":
    raw = load_raw_safely("Cybercrime_Cash_Withdrawal_Forecasting/data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv")
    cleaned, log = clean_event_dataset(raw)
    print(json.dumps(log, indent=2))
