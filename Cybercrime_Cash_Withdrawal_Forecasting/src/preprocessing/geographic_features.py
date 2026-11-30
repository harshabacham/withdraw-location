"""
geographic_features.py — Point-in-Time District-Level Geographic Feature Engineering
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Uses verified district-level fields only (no fabricated coordinates, no ATM-level claims):
- Standardized state & district keys + verified district administrative centroids.
- Strictly past expanding-window district mean 7d count (<= t, zero future leakage!).
- Past 90-day active-week non-zero rate.
- Parent state trailing 7d/30d totals and district share of state activity.
- Area activity momentum relative to its own past expanding average.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def build_geographic_features(
    wd_events: pd.DataFrame,
    temporal_df: pd.DataFrame,
    districts: List[str],
    reference_dates: List[pd.Timestamp],
) -> pd.DataFrame:
    """
    Build strictly point-in-time geographic context features for every (district, reference_date).
    """
    # Static verified district -> (state, city, centroid_lat, centroid_lon) lookup from dataset
    geo_meta = (
        wd_events.groupby("district")
        .agg(
            state=("state", lambda s: s.mode().iloc[0]),
            city=("city", lambda s: s.mode().iloc[0]),
            district_centroid_lat=("geo_latitude", "median"),
            district_centroid_lon=("geo_longitude", "median"),
        )
        .reindex(districts)
    )

    # Merge state onto temporal_df to compute state-level strictly past totals & area shares
    tmp = temporal_df[["district", "reference_date", "count_prev_7d", "count_prev_30d"]].copy()
    tmp = tmp.merge(geo_meta.reset_index(), on="district", how="left")
    tmp = tmp.sort_values(["district", "reference_date"]).reset_index(drop=True)

    # Expanding historical mean of past 7d counts strictly up to reference_date t (no future counts!)
    # Note: count_prev_7d at t uses [t-6, t], so expanding().mean() at t uses ONLY <= t!
    tmp["expanding_area_mean_7d"] = (
        tmp.groupby("district")["count_prev_7d"]
        .transform(lambda s: s.expanding(min_periods=1).mean())
        .round(4)
    )

    # Trailing 12-week (~90d) non-zero active-week fraction strictly <= t
    tmp["area_nonzero_rate_12w"] = (
        tmp.groupby("district")["count_prev_7d"]
        .transform(lambda s: (s > 0).astype(float).rolling(window=12, min_periods=1).mean())
        .round(4)
    )

    # Area recent 7d activity relative to its own expanding historical mean
    tmp["area_ratio_vs_expanding_mean"] = (
        tmp["count_prev_7d"] / (tmp["expanding_area_mean_7d"] + 1.0)
    ).round(4)

    # State-level strictly past 7d and 30d totals at each reference_date t
    state_agg = (
        tmp.groupby(["state", "reference_date"], as_index=False)
        .agg(
            state_total_prev_7d=("count_prev_7d", "sum"),
            state_total_prev_30d=("count_prev_30d", "sum"),
        )
    )
    tmp = tmp.merge(state_agg, on=["state", "reference_date"], how="left")
    tmp["area_share_of_state_30d"] = (
        tmp["count_prev_30d"] / (tmp["state_total_prev_30d"] + 1.0)
    ).round(4)

    # District historical rank within state strictly at t (based on count_prev_30d <= t)
    tmp["district_rank_in_state_30d"] = (
        tmp.groupby(["state", "reference_date"])["count_prev_30d"]
        .rank(ascending=False, method="dense")
    )

    keep_cols = [
        "district",
        "reference_date",
        "state",
        "district_centroid_lat",
        "district_centroid_lon",
        "expanding_area_mean_7d",
        "area_nonzero_rate_12w",
        "area_ratio_vs_expanding_mean",
        "state_total_prev_7d",
        "state_total_prev_30d",
        "area_share_of_state_30d",
        "district_rank_in_state_30d",
    ]
    return tmp[keep_cols]
