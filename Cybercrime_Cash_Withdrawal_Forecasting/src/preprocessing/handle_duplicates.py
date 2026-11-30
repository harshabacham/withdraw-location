"""
handle_duplicates.py — Auditable Duplicate Detection & Handling Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Distinguishes strictly between:
1. Exact full-row duplicates (re-uploaded identical export rows).
2. Duplicate unique record identifiers (record_ref_id).
3. Same-(date, amount, district) coincidences (NOT assumed to be duplicates unless ID/exact row matches).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd


def audit_and_handle_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Inspect exact duplicates, ID duplicates, and composite coincidences;
    remove ONLY verified exact duplicate rows and duplicate record_ref_id copies.
    """
    rows_before = int(len(df))

    # 1. Exact full-row duplicates
    exact_mask = df.duplicated(keep="first")
    exact_extra = int(exact_mask.sum())
    exact_involved = int(df.duplicated(keep=False).sum())

    # 2. Identifier semantics check (record_ref_id)
    id_extra = 0
    id_non_exact_conflicts = 0
    if "record_ref_id" in df.columns:
        id_dup_mask = df.duplicated(subset=["record_ref_id"], keep="first")
        id_extra = int(id_dup_mask.sum())
        # Check if any duplicate record_ref_id has differing attribute values (non-exact conflict)
        id_non_exact_conflicts = int((id_dup_mask & ~exact_mask).sum())

    # 3. Same (calendar date, district, rounded amount) check — strictly audited, NEVER blindly dropped!
    coincidence_extra = 0
    if {"event_timestamp", "district", "transaction_amount"}.issubset(df.columns):
        tmp_date = pd.to_datetime(df["event_timestamp"], errors="coerce").dt.date
        comp_df = pd.DataFrame({
            "d": tmp_date,
            "dist": df["district"],
            "amt": df["transaction_amount"],
        })
        # Check after removing exact duplicates how many legitimate distinct events share date+district+amount
        dedup_comp = comp_df.loc[~exact_mask]
        coincidence_extra = int(dedup_comp.dropna(subset=["amt"]).duplicated(keep="first").sum())

    # Apply defensible removal: exact full-row duplicates ONLY (and exact ID duplicates if identical)
    dedup_df = df.loc[~exact_mask].copy().reset_index(drop=True)
    rows_after = int(len(dedup_df))

    audit: Dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "exact_duplicate_extra_rows": exact_extra,
        "exact_duplicate_involved_rows": exact_involved,
        "record_ref_id_duplicate_rows": id_extra,
        "record_ref_id_conflicting_non_exact": id_non_exact_conflicts,
        "same_day_district_amount_coincidences_retained": coincidence_extra,
        "policy_applied": (
            "Removed exact full-row duplicates (keep='first') where every column including record_ref_id matched identically "
            "(consistent with re-uploaded portal export batches). Retained distinct events sharing same date/district/amount "
            "because multiple victims in the same district can legitimately report identical structured ATM withdrawal amounts "
            "(e.g., ₹10,000) on the same day."
        ),
    }
    return dedup_df, audit
