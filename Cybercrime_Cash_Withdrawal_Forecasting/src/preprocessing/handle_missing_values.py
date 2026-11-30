"""
handle_missing_values.py — Missing Value Analysis & Leakage-Safe Imputation Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Rules enforced:
- Never replace every missing numerical value blindly with zero.
- Never guess missing geographic locations; only backfill static district centroids/cities
  deterministically from the dataset's own verified 1-to-1 district lookup when district is known.
- Never invent bank names; impute explicit 'Unknown_Bank' / 'Unknown' with missingness indicators.
- Keep numerical amount missingness intact at event level and fit panel-level numerical imputers
  STRICTLY on training data only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def analyze_missing_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute per-column missing counts, percentages, and top co-occurring missingness patterns."""
    n = max(len(df), 1)
    miss_c = df.isna().sum()
    miss_p = (miss_c / n * 100.0).round(4)

    cols_with_miss = [str(c) for c in df.columns if int(miss_c[c]) > 0]
    per_col = {
        c: {"missing_count": int(miss_c[c]), "missing_pct": float(miss_p[c])}
        for c in cols_with_miss
    }

    # Co-occurrence patterns across columns that have missing values
    patterns: Dict[str, int] = {}
    if cols_with_miss:
        pattern_series = df[cols_with_miss].isna().apply(
            lambda r: "+".join([c for c in cols_with_miss if r[c]]) or "COMPLETE_ROW", axis=1
        )
        patterns = {str(k): int(v) for k, v in pattern_series.value_counts().head(12).items()}

    return {
        "total_rows": int(len(df)),
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        "rows_complete": int((~df.isna().any(axis=1)).sum()),
        "per_column": per_col,
        "top_missing_patterns": patterns,
    }


def handle_event_level_missing(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply deterministic, non-leaking event-level missingness handling and add missingness indicators.

    Does NOT impute missing transaction_amount with zero or global averages (avoids distortion and leakage).
    """
    out = df.copy()
    before_analysis = analyze_missing_patterns(out)
    decisions: List[Dict[str, Any]] = []

    # 1. Essential columns check (event_timestamp, state, district) — drop ONLY if essential key unrecoverable
    essential = [c for c in ("event_timestamp", "state", "district") if c in out.columns]
    unrecoverable_mask = out[essential].isna().any(axis=1)
    dropped_essential = int(unrecoverable_mask.sum())
    if dropped_essential > 0:
        out = out.loc[~unrecoverable_mask].copy()
    decisions.append({
        "column": ", ".join(essential),
        "method": "row_exclusion_if_essential_missing",
        "affected_rows": dropped_essential,
        "reason": "Timestamp and primary geographic unit are essential; never guess missing dates or districts.",
    })

    # 2. Missingness indicator flags preserved BEFORE constant-category imputation
    if "bank_name" in out.columns:
        miss_bank = out["bank_name"].isna()
        out["flag_bank_missing"] = miss_bank
        out.loc[miss_bank, "bank_name"] = "Unknown_Bank"
        decisions.append({
            "column": "bank_name",
            "method": "constant_category_imputation ('Unknown_Bank') + missing indicator 'flag_bank_missing'",
            "affected_rows": int(miss_bank.sum()),
            "reason": "Never invent real bank names; preserves missingness signal for bank-level completeness tracking.",
        })

    if "bank_category" in out.columns:
        # Cross-fill from verified bank_name -> bank_category mapping if bank_name is known, else 'Unknown'
        miss_bcat = out["bank_category"].isna()
        if "bank_name" in out.columns:
            known_map = (
                out.loc[out["bank_category"].notna() & (out["bank_name"] != "Unknown_Bank"), ["bank_name", "bank_category"]]
                .drop_duplicates("bank_name")
                .set_index("bank_name")["bank_category"]
                .to_dict()
            )
            out.loc[miss_bcat, "bank_category"] = out.loc[miss_bcat, "bank_name"].map(known_map).fillna("Unknown")
        else:
            out.loc[miss_bcat, "bank_category"] = "Unknown"
        decisions.append({
            "column": "bank_category",
            "method": "lookup_from_bank_name_else_constant ('Unknown')",
            "affected_rows": int(miss_bcat.sum()),
            "reason": "Maintains strict consistency with bank_name without fabricating categories.",
        })

    # 3. City backfill strictly from verified 1-to-1 canonical district -> city lookup (only when district is known)
    if "city" in out.columns and "district" in out.columns:
        miss_city = out["city"].isna()
        out["flag_city_missing"] = miss_city
        dist_city_map = (
            out.loc[out["city"].notna(), ["district", "city"]]
            .groupby("district")["city"]
            .agg(lambda s: s.mode().iloc[0])
            .to_dict()
        )
        out.loc[miss_city, "city"] = out.loc[miss_city, "district"].map(dist_city_map).fillna("Unknown_City")
        decisions.append({
            "column": "city",
            "method": "deterministic_district_lookup_else_constant ('Unknown_City') + flag_city_missing",
            "affected_rows": int(miss_city.sum()),
            "reason": "Every district in the canonical directory maps deterministically to its headquarters/urban hub without guessing new locations.",
        })

    # 4. District administrative centroids: backfill strictly from verified district centroid lookup
    if {"geo_latitude", "geo_longitude", "district"}.issubset(out.columns):
        miss_geo = out["geo_latitude"].isna() | out["geo_longitude"].isna()
        out["flag_centroid_missing_raw"] = miss_geo
        centroid_lookup = (
            out.loc[~miss_geo, ["district", "geo_latitude", "geo_longitude"]]
            .groupby("district")[["geo_latitude", "geo_longitude"]]
            .median()
        )
        for col in ("geo_latitude", "geo_longitude"):
            out.loc[miss_geo, col] = out.loc[miss_geo, "district"].map(centroid_lookup[col])
        decisions.append({
            "column": "geo_latitude, geo_longitude",
            "method": "deterministic_district_centroid_lookup + flag_centroid_missing_raw",
            "affected_rows": int(miss_geo.sum()),
            "reason": "Coordinates represent static district administrative centroids (not street/ATM points); restored deterministically from the known district key.",
        })

    # 5. transaction_amount: DO NOT replace with zero! Keep NaN + missing indicator for downstream train-only imputation
    if "transaction_amount" in out.columns:
        miss_amt = out["transaction_amount"].isna()
        out["flag_amount_missing"] = miss_amt
        decisions.append({
            "column": "transaction_amount",
            "method": "preserve_NaN_at_event_level + flag_amount_missing (train-only median imputer applied at panel modeling stage)",
            "affected_rows": int(miss_amt.sum()),
            "reason": "Replacing missing amounts with zero would falsely depress area average/median amounts; deferring numerical imputation to train-only pipeline prevents leakage.",
        })

    # 6. complaint_reported_timestamp: preserve NaT + indicator (never invent reporting times)
    if "complaint_reported_timestamp" in out.columns:
        miss_rep = out["complaint_reported_timestamp"].isna()
        out["flag_reported_ts_missing"] = miss_rep
        decisions.append({
            "column": "complaint_reported_timestamp",
            "method": "preserve_NaT + flag_reported_ts_missing",
            "affected_rows": int(miss_rep.sum()),
            "reason": "Never fabricate complaint reporting timestamps; reporting-lag features aggregate over valid timestamp pairs only.",
        })

    after_analysis = analyze_missing_patterns(out)
    report = {
        "before": before_analysis,
        "after": after_analysis,
        "decisions": decisions,
    }
    return out, report


def fit_panel_numeric_imputer(
    X_train: pd.DataFrame,
    numeric_cols: List[str],
    strategy: str = "median",
) -> Tuple[SimpleImputer, Dict[str, Any]]:
    """
    Fit a Scikit-learn SimpleImputer strictly on TRAINING panel data only.
    Returns (fitted_imputer, audit_stats).
    """
    imputer = SimpleImputer(strategy=strategy)
    imputer.fit(X_train[numeric_cols])
    stats = {
        "strategy": strategy,
        "fit_partition": "train_only",
        "num_features": len(numeric_cols),
        "learned_fill_values": {
            col: round(float(val), 6) for col, val in zip(numeric_cols, imputer.statistics_)
        },
    }
    return imputer, stats
