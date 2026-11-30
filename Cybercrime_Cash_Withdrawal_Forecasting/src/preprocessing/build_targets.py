"""
build_targets.py — Leakage-Free Supervised Target Construction & Chronological Splitting
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Constructs:
1. Regression Target: future_7d_withdrawal_count (non-negative integer count of deduplicated
   is_withdrawal_related == True events in district during strictly future window (t, t + 7 days]).
   Valid zero-event district-windows are explicitly retained as 0.
2. Chronological Partitioning: Train (~65%) | 7d Embargo | Validation (~17%) | 7d Embargo | Locked Test (~17%).
3. Classification Target: high_activity = 1 if future_7d_withdrawal_count >= tau_train else 0,
   where tau_train is computed EXCLUSIVELY from TRAINING-period counts (80th percentile, floor >= 3).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_future_7d_counts(
    wd_events: pd.DataFrame,
    panel_keys: pd.DataFrame,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """
    Compute exact future withdrawal event counts strictly inside:
        (reference_date 23:59:59,  reference_date + horizon_days 23:59:59]
    and attach audit timestamps verifying zero overlap with feature cutoff.
    """
    ev = wd_events.copy()
    ev["event_date"] = ev["event_timestamp"].dt.normalize()
    districts = sorted(panel_keys["district"].unique().tolist())

    all_days = pd.date_range(ev["event_date"].min(), ev["event_date"].max(), freq="D")
    daily = (
        ev.groupby(["district", "event_date"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=districts, columns=all_days, fill_value=0)
    )
    daily_cumsum = daily.cumsum(axis=1)

    target_rows = []
    for ref_day in sorted(panel_keys["reference_date"].unique()):
        ref_ts = pd.Timestamp(ref_day)
        t_start = ref_ts + pd.Timedelta(days=1)
        t_end = ref_ts + pd.Timedelta(days=horizon_days)

        # Ensure full future horizon is genuinely observed inside dataset bounds
        if t_end > all_days[-1]:
            continue

        upper = daily_cumsum[t_end]
        lower = daily_cumsum[ref_ts] if ref_ts >= all_days[0] else 0
        counts = (upper - lower).astype(int)

        for dist in districts:
            target_rows.append({
                "district": dist,
                "reference_date": ref_ts,
                "target_window_start": t_start,
                "target_window_end": t_end,
                "future_7d_withdrawal_count": int(counts[dist]),
            })

    return pd.DataFrame(target_rows)


def assign_chronological_splits_and_targets(
    panel_df: pd.DataFrame,
    train_frac: float = 0.66,
    val_frac: float = 0.17,
    horizon_days: int = 7,
    high_activity_quantile: float = 0.80,
    min_threshold_floor: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Assign strict chronological Train / Validation / Locked Test splits separated by
    a mandatory `horizon_days` embargo gap, then compute `tau_train` STRICTLY on Train
    counts to derive `high_activity`.
    """
    df = panel_df.sort_values(["reference_date", "district"]).reset_index(drop=True)
    unique_dates = sorted(df["reference_date"].unique())
    n_dates = len(unique_dates)
    if n_dates < 20:
        raise ValueError(f"Insufficient weekly snapshots ({n_dates}) for chronological Train/Val/Test with embargo.")

    # Reserve 1 weekly snapshot (= 7-day embargo) between Train and Val, and between Val and Test
    n_train = int(round(n_dates * train_frac))
    train_dates = unique_dates[:n_train]
    embargo_1_dates = [unique_dates[n_train]]  # 7-day embargo gap

    rem_start = n_train + 1
    n_val = int(round(n_dates * val_frac))
    val_dates = unique_dates[rem_start : rem_start + n_val]
    embargo_2_idx = rem_start + n_val
    embargo_2_dates = [unique_dates[embargo_2_idx]]  # 7-day embargo gap
    test_dates = unique_dates[embargo_2_idx + 1 :]

    split_map: Dict[pd.Timestamp, str] = {}
    for d in train_dates:
        split_map[d] = "train"
    for d in embargo_1_dates:
        split_map[d] = "embargo_1"
    for d in val_dates:
        split_map[d] = "val"
    for d in embargo_2_dates:
        split_map[d] = "embargo_2"
    for d in test_dates:
        split_map[d] = "test"

    df["split"] = df["reference_date"].map(split_map)

    # Drop embargo rows from modeling splits so Train target windows never overlap Val features,
    # and Val target windows never overlap Test features!
    embargo_rows_dropped = int(df["split"].isin(["embargo_1", "embargo_2"]).sum())
    df_clean = df[df["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)

    # Compute high_activity threshold STRICTLY on TRAINING split only!
    train_counts = df_clean.loc[df_clean["split"] == "train", "future_7d_withdrawal_count"].to_numpy()
    raw_q = float(np.quantile(train_counts, high_activity_quantile))
    tau_train = int(max(np.ceil(raw_q), min_threshold_floor))

    # Also log Q85 sensitivity reference strictly on Train (informational only)
    tau_q85_ref = int(max(np.ceil(float(np.quantile(train_counts, 0.85))), min_threshold_floor))

    # Deterministically derive high_activity across all splits using frozen tau_train
    df_clean["high_activity"] = (df_clean["future_7d_withdrawal_count"] >= tau_train).astype(int)

    # Class & count distribution summaries per split
    split_summaries: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sub = df_clean[df_clean["split"] == sp]
        vc = sub["high_activity"].value_counts().to_dict()
        cnt = sub["future_7d_withdrawal_count"]
        split_summaries[sp] = {
            "rows": int(len(sub)),
            "unique_reference_dates": int(sub["reference_date"].nunique()),
            "date_start": str(sub["reference_date"].min().date()),
            "date_end": str(sub["reference_date"].max().date()),
            "target_window_end_max": str(sub["target_window_end"].max().date()),
            "high_activity_counts": {str(int(k)): int(v) for k, v in vc.items()},
            "high_activity_positive_pct": round(float(sub["high_activity"].mean() * 100.0), 3),
            "regression_target_stats": {
                "min": int(cnt.min()),
                "median": float(cnt.median()),
                "mean": round(float(cnt.mean()), 4),
                "variance": round(float(cnt.var(ddof=1)), 4),
                "overdispersion_var_over_mean": round(float(cnt.var(ddof=1) / max(cnt.mean(), 1e-9)), 4),
                "max": int(cnt.max()),
                "zero_count_rows": int((cnt == 0).sum()),
                "zero_count_pct": round(float((cnt == 0).mean() * 100.0), 3),
            },
        }

    target_metadata: Dict[str, Any] = {
        "forecast_horizon_days": horizon_days,
        "geographic_unit": "district",
        "event_inclusion_criteria": "Deduplicated cleaned events with is_withdrawal_related == True",
        "classification_target": {
            "name": "high_activity",
            "definition": f"1 if future_7d_withdrawal_count >= {tau_train} else 0",
            "threshold_tau_train": tau_train,
            "threshold_quantile_used": high_activity_quantile,
            "threshold_fit_partition": "train_only",
            "alternative_q85_train_threshold_ref": tau_q85_ref,
        },
        "regression_target": {
            "name": "future_7d_withdrawal_count",
            "definition": "Exact count of withdrawal-related reported events in district during (reference_date, reference_date + 7d]",
            "domain": "non-negative integer (>= 0)",
        },
        "embargo_policy": {
            "embargo_days": horizon_days,
            "embargo_1_dates": [str(pd.Timestamp(d).date()) for d in embargo_1_dates],
            "embargo_2_dates": [str(pd.Timestamp(d).date()) for d in embargo_2_dates],
            "embargo_rows_excluded": embargo_rows_dropped,
        },
        "splits": split_summaries,
    }
    return df_clean, target_metadata
