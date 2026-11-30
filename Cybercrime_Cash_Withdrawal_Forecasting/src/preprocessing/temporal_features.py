"""
temporal_features.py — Strictly Point-in-Time Temporal Feature Engineering Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

ANTI-LEAKAGE GUARANTEE:
For every (district, reference_date t) row, EVERY historical count, lag, rolling mean,
std, calendar/diurnal share, and recency feature is computed strictly from events with:
    event_timestamp <= cutoff_ts(t)   [where cutoff_ts(t) = t 23:59:59]
Zero records from (t, t + 7 days] are ever accessed here.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def generate_reference_dates(
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    warmup_days: int = 30,
    horizon_days: int = 7,
    step_days: int = 7,
) -> List[pd.Timestamp]:
    """
    Create non-overlapping chronological weekly reference cutoff dates t.

    Starts at least `warmup_days` after `min_date` so 30-day rolling features have full history,
    and stops at least `horizon_days` before `max_date` so the full 7-day target window is observed.
    """
    first_ref = (min_date.normalize() + pd.Timedelta(days=warmup_days))
    # Align cleanly to Sunday cutoffs for weekly calendar consistency
    days_to_sun = (6 - first_ref.day_of_week) % 7
    first_ref = first_ref + pd.Timedelta(days=days_to_sun)
    last_ref = max_date.normalize() - pd.Timedelta(days=horizon_days)

    refs: List[pd.Timestamp] = []
    cur = first_ref
    while cur <= last_ref:
        refs.append(cur)
        cur = cur + pd.Timedelta(days=step_days)
    return refs


def _time_of_day_bucket(hour: pd.Series) -> pd.Series:
    return pd.cut(
        hour,
        bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    ).astype(str)


def build_temporal_features(
    wd_events: pd.DataFrame,
    districts: List[str],
    reference_dates: List[pd.Timestamp],
) -> pd.DataFrame:
    """
    Build point-in-time temporal, calendar, lag, rolling, and diurnal features for every
    (district, reference_date) combination using strictly past withdrawal events (<= cutoff_ts).
    """
    ev = wd_events.copy()
    ev["event_date"] = ev["event_timestamp"].dt.normalize()
    ev["event_hour"] = ev["event_timestamp"].dt.hour
    ev["is_weekend_ev"] = (ev["event_timestamp"].dt.day_of_week >= 5).astype(int)
    ev["tod_bucket"] = _time_of_day_bucket(ev["event_hour"])

    if "complaint_reported_timestamp" in ev.columns:
        ev["reporting_lag_hrs"] = (
            ev["complaint_reported_timestamp"] - ev["event_timestamp"]
        ).dt.total_seconds() / 3600.0
    else:
        ev["reporting_lag_hrs"] = np.nan

    # Pre-aggregate daily counts per district on a dense date grid for fast, bug-free exact lags
    all_days = pd.date_range(ev["event_date"].min(), ev["event_date"].max(), freq="D")
    daily = (
        ev.groupby(["district", "event_date"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=districts, columns=all_days, fill_value=0)
    )
    # Cumulative sum along days makes any trailing window [t - W + 1, t] exact in O(1)
    daily_cumsum = daily.cumsum(axis=1)

    def _window_sum(ref_day: pd.Timestamp, window_days: int, shift_days: int = 0) -> pd.Series:
        end_d = ref_day - pd.Timedelta(days=shift_days)
        start_d = end_d - pd.Timedelta(days=window_days - 1)
        if end_d < all_days[0]:
            return pd.Series(0, index=districts, dtype=float)
        end_clamped = min(end_d, all_days[-1])
        prev_day = start_d - pd.Timedelta(days=1)
        upper = daily_cumsum[end_clamped]
        lower = daily_cumsum[prev_day] if prev_day >= all_days[0] else 0
        return (upper - lower).astype(float)

    rows = []
    for ref_day in reference_dates:
        cutoff_ts = ref_day + pd.Timedelta(hours=23, minutes=59, seconds=59)
        win_30_start = ref_day - pd.Timedelta(days=29)

        # Past 30-day events strictly <= cutoff_ts
        sub_30 = ev[(ev["event_timestamp"] >= win_30_start) & (ev["event_timestamp"] <= cutoff_ts)]
        sub_past_all = ev[ev["event_timestamp"] <= cutoff_ts]

        # Exact trailing window counts strictly ending on ref_day (t)
        c_7d = _window_sum(ref_day, 7, shift_days=0)
        c_14d = _window_sum(ref_day, 14, shift_days=0)
        c_30d = _window_sum(ref_day, 30, shift_days=0)
        lag_1w = c_7d.copy()
        lag_2w = _window_sum(ref_day, 7, shift_days=7)
        lag_3w = _window_sum(ref_day, 7, shift_days=14)
        lag_4w = _window_sum(ref_day, 7, shift_days=21)

        # 4-week rolling mean & std strictly over the 4 trailing weeks ending at ref_day
        four_wk_mat = np.vstack([lag_1w.values, lag_2w.values, lag_3w.values, lag_4w.values])
        roll_mean_4w = pd.Series(four_wk_mat.mean(axis=0), index=districts)
        roll_std_4w = pd.Series(four_wk_mat.std(axis=0, ddof=1), index=districts)
        trend_7d_vs_30d = c_7d / ((c_30d / (30.0 / 7.0)) + 1.0)
        wow_diff = lag_1w - lag_2w

        # Days since last event strictly <= ref_day
        last_ev_day = sub_past_all.groupby("district")["event_date"].max()

        # Diurnal / weekend / reporting-lag stats over trailing 30d strictly <= cutoff_ts
        g30 = sub_30.groupby("district")
        wknd_share = g30["is_weekend_ev"].mean()
        med_lag = g30["reporting_lag_hrs"].median()

        # Cyclical peak hour (circular mean of event hours in past 30d)
        sin_h = sub_30.assign(_sh=np.sin(2 * np.pi * sub_30["event_hour"] / 24.0)).groupby("district")["_sh"].mean()
        cos_h = sub_30.assign(_ch=np.cos(2 * np.pi * sub_30["event_hour"] / 24.0)).groupby("district")["_ch"].mean()

        tod_counts = sub_30.groupby(["district", "tod_bucket"]).size().unstack(fill_value=0)
        tod_totals = tod_counts.sum(axis=1).replace(0, np.nan)
        tod_shares = tod_counts.div(tod_totals, axis=0)
        tod_mode = tod_counts.idxmax(axis=1) if not tod_counts.empty else pd.Series(dtype=str)

        # Calendar attributes of reference_date t (known at forecast time)
        ref_year = int(ref_day.year)
        ref_month = int(ref_day.month)
        ref_week = int(ref_day.isocalendar().week)
        ref_day_num = int(ref_day.day)
        sin_month = float(np.sin(2 * np.pi * ref_month / 12.0))
        cos_month = float(np.cos(2 * np.pi * ref_month / 12.0))
        is_month_boundary = int((ref_day_num >= 26) or (ref_day_num <= 5))

        for dist in districts:
            last_d = last_ev_day.get(dist, pd.NaT)
            days_since = float((ref_day - last_d).days) if pd.notna(last_d) else 90.0

            rows.append({
                "district": dist,
                "reference_date": ref_day,
                "feature_cutoff_ts": cutoff_ts,
                "ref_year": ref_year,
                "ref_month": ref_month,
                "ref_week_of_year": ref_week,
                "sin_month": round(sin_month, 6),
                "cos_month": round(cos_month, 6),
                "is_month_boundary": is_month_boundary,
                "count_prev_7d": float(c_7d[dist]),
                "count_prev_14d": float(c_14d[dist]),
                "count_prev_30d": float(c_30d[dist]),
                "lag_1w_count": float(lag_1w[dist]),
                "lag_2w_count": float(lag_2w[dist]),
                "lag_3w_count": float(lag_3w[dist]),
                "lag_4w_count": float(lag_4w[dist]),
                "rolling_mean_7d_4w": round(float(roll_mean_4w[dist]), 4),
                "rolling_std_7d_4w": round(float(roll_std_4w[dist]), 4),
                "wow_count_change": float(wow_diff[dist]),
                "trend_ratio_7d_vs_30d": round(float(trend_7d_vs_30d[dist]), 4),
                "days_since_last_event": days_since,
                "weekend_event_share_30d": round(float(wknd_share.get(dist, 0.0)), 4),
                "sin_mean_hour_30d": round(float(sin_h.get(dist, 0.0)), 4),
                "cos_mean_hour_30d": round(float(cos_h.get(dist, 0.0)), 4),
                "share_morning_30d": round(float(tod_shares.loc[dist, "Morning"]) if (dist in tod_shares.index and "Morning" in tod_shares.columns) else 0.0, 4),
                "share_afternoon_30d": round(float(tod_shares.loc[dist, "Afternoon"]) if (dist in tod_shares.index and "Afternoon" in tod_shares.columns) else 0.0, 4),
                "share_evening_30d": round(float(tod_shares.loc[dist, "Evening"]) if (dist in tod_shares.index and "Evening" in tod_shares.columns) else 0.0, 4),
                "share_night_30d": round(float(tod_shares.loc[dist, "Night"]) if (dist in tod_shares.index and "Night" in tod_shares.columns) else 0.0, 4),
                "peak_tod_mode_30d": str(tod_mode.get(dist, "Unknown")),
                "median_reporting_lag_hrs_30d": round(float(med_lag.get(dist, np.nan)), 4) if pd.notna(med_lag.get(dist, np.nan)) else np.nan,
            })

    return pd.DataFrame(rows)
