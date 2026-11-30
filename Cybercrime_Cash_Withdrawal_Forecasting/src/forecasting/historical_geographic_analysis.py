"""
historical_geographic_analysis.py — Historical Geographic Baseline & Pattern Analysis
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Analyzes strictly observed historical withdrawal activity (2024-01-01 to 2025-12-31)
across all 40 districts and 10 states. All outputs are explicitly labeled as OBSERVED
historical data (never mixed with predicted outputs).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.forecasting.forecast_metadata import (
    DATA_DIR,
    DATASET_DISCLOSURE,
    OUTPUTS_P6_DIR,
    SMALL_COUNT_SUPPRESSION_THRESHOLD,
    save_json,
    suppress_small_count_display,
)


def run_historical_geographic_analysis(
    geo_master: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    wd_path = DATA_DIR / "processed" / "processed_events_withdrawal.csv"
    panel_path = DATA_DIR / "processed" / "aggregated_district_weekly_panel.csv"

    wd = pd.read_csv(wd_path, parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    panel = pd.read_csv(panel_path, parse_dates=["reference_date"])

    out_dir = OUTPUTS_P6_DIR / "historical_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    max_ts = wd["event_timestamp"].max()
    min_ts = wd["event_timestamp"].min()
    total_days = int((max_ts.normalize() - min_ts.normalize()).days) + 1
    total_weeks = total_days / 7.0

    # Trailing observed windows strictly <= 2025-12-31 23:59:59
    cutoff_day = pd.Timestamp("2025-12-31")
    cutoff_ts = cutoff_day + pd.Timedelta(hours=23, minutes=59, seconds=59)
    win_7d_start = cutoff_day - pd.Timedelta(days=6)      # 2025-12-25..2025-12-31
    win_28d_start = cutoff_day - pd.Timedelta(days=27)    # 2025-12-04..2025-12-31 (4 full weeks)
    win_30d_start = cutoff_day - pd.Timedelta(days=29)    # 2025-12-02..2025-12-31
    win_90d_start = cutoff_day - pd.Timedelta(days=89)    # 2025-10-03..2025-12-31

    wd["event_date"] = wd["event_timestamp"].dt.normalize()
    wd["event_month"] = wd["event_timestamp"].dt.to_period("M").astype(str)
    wd["event_week_start"] = (
        wd["event_timestamp"].dt.normalize()
        - pd.to_timedelta(wd["event_timestamp"].dt.dayofweek, unit="D")
    )

    wd_7d = wd[(wd["event_timestamp"] >= win_7d_start) & (wd["event_timestamp"] <= cutoff_ts)]
    wd_28d = wd[(wd["event_timestamp"] >= win_28d_start) & (wd["event_timestamp"] <= cutoff_ts)]
    wd_30d = wd[(wd["event_timestamp"] >= win_30d_start) & (wd["event_timestamp"] <= cutoff_ts)]
    wd_90d = wd[(wd["event_timestamp"] >= win_90d_start) & (wd["event_timestamp"] <= cutoff_ts)]

    # Historical high-activity week frequency from Phase 3 labeled panel (tau >= 13)
    panel_stats = (
        panel.groupby("district", as_index=False)
        .agg(
            observed_panel_weeks=("reference_date", "count"),
            observed_panel_mean_7d=("future_7d_withdrawal_count", "mean"),
            observed_panel_std_7d=("future_7d_withdrawal_count", "std"),
            observed_panel_max_7d=("future_7d_withdrawal_count", "max"),
            observed_panel_min_7d=("future_7d_withdrawal_count", "min"),
            observed_high_activity_weeks=("high_activity", "sum"),
            observed_high_activity_rate=("high_activity", "mean"),
        )
    )

    rows = []
    for _, g_row in geo_master.iterrows():
        dist = g_row["district"]
        sub = wd[wd["district"] == dist]
        sub_7 = wd_7d[wd_7d["district"] == dist]
        sub_28 = wd_28d[wd_28d["district"] == dist]
        sub_30 = wd_30d[wd_30d["district"] == dist]
        sub_90 = wd_90d[wd_90d["district"] == dist]

        valid_amt = sub["transaction_amount"].dropna()
        valid_amt = valid_amt[valid_amt > 0]

        known_banks = sub[sub["bank_name"] != "Unknown_Bank"]["bank_name"]
        bank_vc = known_banks.value_counts()
        top_bank_name = str(bank_vc.index[0]) if len(bank_vc) > 0 else "Unknown"
        top_bank_share = float(bank_vc.iloc[0] / bank_vc.sum()) if len(bank_vc) > 0 else 0.0
        bank_hhi = float(((bank_vc / bank_vc.sum()) ** 2).sum()) if len(bank_vc) > 0 else 0.0

        chan_vc = sub["withdrawal_channel"].value_counts()
        dom_channel = str(chan_vc.index[0]) if len(chan_vc) > 0 else "Unknown"
        dom_channel_share = float(chan_vc.iloc[0] / chan_vc.sum()) if len(chan_vc) > 0 else 0.0

        obs_total = int(len(sub))
        obs_weekly_avg = obs_total / total_weeks
        obs_daily_avg = obs_total / total_days
        obs_last_7d = int(len(sub_7))
        obs_last_28d = int(len(sub_28))
        obs_recent_4w_avg = obs_last_28d / 4.0
        obs_last_30d = int(len(sub_30))
        obs_last_90d = int(len(sub_90))
        obs_recent_90d_weekly_avg = obs_last_90d / (90.0 / 7.0)

        # Recent 4-week trend vs full historical weekly average
        recent_vs_hist_ratio = obs_recent_4w_avg / obs_weekly_avg if obs_weekly_avg > 0 else 0.0
        recent_vs_hist_pct_change = (recent_vs_hist_ratio - 1.0) * 100.0

        if recent_vs_hist_pct_change >= 15.0:
            trend_label = "Above Historical Average (+>=15%)"
        elif recent_vs_hist_pct_change <= -15.0:
            trend_label = "Below Historical Average (<=-15%)"
        else:
            trend_label = "Near Historical Average (+/-15%)"

        rows.append({
            "geographic_id": g_row["geographic_id"],
            "geographic_name": dist,
            "geographic_level": "district",
            "state": g_row["state"],
            "city": g_row["city"],
            "latitude": float(g_row["latitude"]),
            "longitude": float(g_row["longitude"]),
            "data_type": "OBSERVED_HISTORICAL",
            "observed_start_date": min_ts.strftime("%Y-%m-%d"),
            "observed_end_date": max_ts.strftime("%Y-%m-%d"),
            "observed_total_withdrawal_events": obs_total,
            "observed_total_withdrawal_events_display": suppress_small_count_display(obs_total),
            "observed_share_of_national_events_pct": round(obs_total / len(wd) * 100.0, 3),
            "observed_daily_avg_events": round(obs_daily_avg, 4),
            "observed_weekly_avg_events": round(obs_weekly_avg, 4),
            "observed_last_7d_events": obs_last_7d,
            "observed_last_7d_display": suppress_small_count_display(obs_last_7d),
            "observed_last_28d_events": obs_last_28d,
            "observed_recent_4w_weekly_avg": round(obs_recent_4w_avg, 4),
            "observed_last_30d_events": obs_last_30d,
            "observed_last_90d_events": obs_last_90d,
            "observed_recent_90d_weekly_avg": round(obs_recent_90d_weekly_avg, 4),
            "observed_recent_4w_vs_hist_ratio": round(recent_vs_hist_ratio, 4),
            "observed_recent_4w_vs_hist_pct_diff": round(recent_vs_hist_pct_change, 2),
            "observed_recent_trend_category": trend_label,
            "observed_mean_amount_inr": round(float(valid_amt.mean()), 2) if len(valid_amt) > 0 else np.nan,
            "observed_median_amount_inr": round(float(valid_amt.median()), 2) if len(valid_amt) > 0 else np.nan,
            "observed_total_amount_inr": round(float(valid_amt.sum()), 2),
            "observed_unique_banks": int(known_banks.nunique()),
            "top_bank_name": top_bank_name,
            "observed_top_bank_share": round(top_bank_share, 4),
            "observed_bank_hhi": round(bank_hhi, 4),
            "observed_dominant_channel": dom_channel,
            "observed_dominant_channel_share": round(dom_channel_share, 4),
            "small_count_flag_last_7d": bool(0 < obs_last_7d < SMALL_COUNT_SUPPRESSION_THRESHOLD),
        })

    district_hist = pd.DataFrame(rows).merge(
        panel_stats, left_on="geographic_name", right_on="district", how="left"
    ).drop(columns=["district"])

    district_hist["observed_panel_mean_7d"] = district_hist["observed_panel_mean_7d"].round(4)
    district_hist["observed_panel_std_7d"] = district_hist["observed_panel_std_7d"].round(4)
    district_hist["observed_high_activity_rate"] = district_hist["observed_high_activity_rate"].round(4)

    district_hist = district_hist.sort_values(
        "observed_total_withdrawal_events", ascending=False
    ).reset_index(drop=True)
    district_hist["observed_historical_rank"] = np.arange(1, len(district_hist) + 1)

    # State-level rollup (strictly observed)
    state_hist = (
        district_hist.groupby("state", as_index=False)
        .agg(
            districts_in_state=("geographic_id", "count"),
            observed_total_withdrawal_events=("observed_total_withdrawal_events", "sum"),
            observed_last_30d_events=("observed_last_30d_events", "sum"),
            observed_last_7d_events=("observed_last_7d_events", "sum"),
            observed_weekly_avg_events=("observed_weekly_avg_events", "sum"),
            observed_total_amount_inr=("observed_total_amount_inr", "sum"),
            observed_mean_high_activity_rate=("observed_high_activity_rate", "mean"),
        )
        .sort_values("observed_total_withdrawal_events", ascending=False)
        .reset_index(drop=True)
    )
    state_hist["observed_share_of_national_events_pct"] = (
        state_hist["observed_total_withdrawal_events"]
        / state_hist["observed_total_withdrawal_events"].sum()
        * 100.0
    ).round(2)
    state_hist["observed_weekly_avg_events"] = state_hist["observed_weekly_avg_events"].round(2)
    state_hist["observed_mean_high_activity_rate"] = state_hist["observed_mean_high_activity_rate"].round(4)
    state_hist["observed_state_rank"] = np.arange(1, len(state_hist) + 1)

    # Monthly and weekly national & district observed series
    monthly_series = (
        wd.groupby("event_month", as_index=False)
        .agg(
            observed_withdrawal_events=("record_ref_id", "count"),
            observed_total_amount_inr=("transaction_amount", "sum"),
            observed_median_amount_inr=("transaction_amount", "median"),
            active_districts=("district", "nunique"),
        )
        .sort_values("event_month")
        .reset_index(drop=True)
    )

    weekly_district_series = (
        wd.groupby(["event_week_start", "district"], as_index=False)
        .agg(observed_withdrawal_events=("record_ref_id", "count"))
        .sort_values(["event_week_start", "district"])
        .reset_index(drop=True)
    )
    weekly_district_series["event_week_start"] = weekly_district_series["event_week_start"].dt.strftime("%Y-%m-%d")

    # Save CSVs & JSON summary
    district_hist.to_csv(out_dir / "historical_district_summary.csv", index=False)
    state_hist.to_csv(out_dir / "historical_state_summary.csv", index=False)
    monthly_series.to_csv(out_dir / "historical_monthly_series.csv", index=False)
    weekly_district_series.to_csv(out_dir / "historical_weekly_district_series.csv", index=False)

    top10_share = float(
        district_hist.head(10)["observed_total_withdrawal_events"].sum()
        / district_hist["observed_total_withdrawal_events"].sum()
        * 100.0
    )
    top5_share = float(
        district_hist.head(5)["observed_total_withdrawal_events"].sum()
        / district_hist["observed_total_withdrawal_events"].sum()
        * 100.0
    )
    bottom10_share = float(
        district_hist.tail(10)["observed_total_withdrawal_events"].sum()
        / district_hist["observed_total_withdrawal_events"].sum()
        * 100.0
    )

    summary_json: Dict[str, Any] = {
        "data_type": "OBSERVED_HISTORICAL",
        "dataset_disclosure": DATASET_DISCLOSURE,
        "coverage": {
            "start_date": min_ts.strftime("%Y-%m-%d"),
            "end_date": max_ts.strftime("%Y-%m-%d"),
            "total_days": total_days,
            "total_weeks": round(total_weeks, 2),
            "total_observed_withdrawal_events": int(len(wd)),
            "districts_analyzed": int(len(district_hist)),
            "states_analyzed": int(len(state_hist)),
        },
        "concentration_metrics": {
            "top_5_districts_share_pct": round(top5_share, 2),
            "top_10_districts_share_pct": round(top10_share, 2),
            "bottom_10_districts_share_pct": round(bottom10_share, 2),
            "highest_activity_district": str(district_hist.iloc[0]["geographic_name"]),
            "highest_activity_district_events": int(district_hist.iloc[0]["observed_total_withdrawal_events"]),
            "lowest_activity_district": str(district_hist.iloc[-1]["geographic_name"]),
            "lowest_activity_district_events": int(district_hist.iloc[-1]["observed_total_withdrawal_events"]),
            "max_to_min_district_ratio": round(
                float(
                    district_hist.iloc[0]["observed_total_withdrawal_events"]
                    / district_hist.iloc[-1]["observed_total_withdrawal_events"]
                ),
                2,
            ),
            "districts_with_small_last_7d_count_lt_5": int(district_hist["small_count_flag_last_7d"].sum()),
        },
        "top_10_observed_districts": district_hist.head(10)[
            [
                "observed_historical_rank",
                "geographic_id",
                "geographic_name",
                "state",
                "observed_total_withdrawal_events",
                "observed_weekly_avg_events",
                "observed_recent_4w_weekly_avg",
                "observed_last_7d_events",
                "observed_high_activity_rate",
                "top_bank_name",
                "observed_median_amount_inr",
            ]
        ].to_dict(orient="records"),
        "state_summary": state_hist.to_dict(orient="records"),
    }
    save_json(summary_json, out_dir / "historical_geographic_summary.json")

    return district_hist, state_hist, monthly_series, weekly_district_series, summary_json
