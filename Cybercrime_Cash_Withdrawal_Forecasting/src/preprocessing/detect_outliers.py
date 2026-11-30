"""
detect_outliers.py — Non-Destructive Outlier Analysis Module (IQR & Z-Score)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Inspects numerical distributions (transaction_amount, reporting_lag_hours, weekly district counts)
using IQR and Z-score (raw & log1p scales). NEVER deletes genuine high-value financial transactions;
recommends statistically justified transformations and training-only winsorization bounds.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def summarize_numeric_outliers(series: pd.Series, name: str, check_log1p: bool = False) -> Dict[str, Any]:
    """Compute summary statistics, IQR fence counts, and Z-score (>3 SD) counts."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"feature": name, "count": 0}

    q1 = float(s.quantile(0.25))
    med = float(s.median())
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr

    mean = float(s.mean())
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    z_outliers = int(((s - mean).abs() > 3.0 * std).sum()) if std > 0 else 0

    result: Dict[str, Any] = {
        "feature": name,
        "count": int(len(s)),
        "min": round(float(s.min()), 4),
        "p01": round(float(s.quantile(0.01)), 4),
        "q1": round(q1, 4),
        "median": round(med, 4),
        "mean": round(mean, 4),
        "q3": round(q3, 4),
        "p95": round(float(s.quantile(0.95)), 4),
        "p99": round(float(s.quantile(0.99)), 4),
        "p995": round(float(s.quantile(0.995)), 4),
        "max": round(float(s.max()), 4),
        "std": round(std, 4),
        "skewness": round(float(s.skew()), 4),
        "iqr": round(iqr, 4),
        "iqr_lower_fence": round(low_fence, 4),
        "iqr_upper_fence": round(high_fence, 4),
        "iqr_below_count": int((s < low_fence).sum()),
        "iqr_above_count": int((s > high_fence).sum()),
        "iqr_above_pct": round(float((s > high_fence).mean() * 100.0), 3),
        "zscore_gt3_count": z_outliers,
        "zscore_gt3_pct": round(float(z_outliers / len(s) * 100.0), 3),
    }

    if check_log1p:
        pos = s[s >= 0]
        ls = np.log1p(pos)
        l_mean = float(ls.mean())
        l_std = float(ls.std(ddof=1)) if len(ls) > 1 else 0.0
        l_z = int(((ls - l_mean).abs() > 3.0 * l_std).sum()) if l_std > 0 else 0
        result["log1p_diagnostics"] = {
            "log1p_skewness": round(float(ls.skew()), 4),
            "log1p_zscore_gt3_count": l_z,
            "log1p_zscore_gt3_pct": round(float(l_z / max(len(ls), 1) * 100.0), 3),
        }

    return result


def run_outlier_audit(
    events_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Run non-destructive outlier analysis across event-level and panel-level numerical features."""
    findings: List[Dict[str, Any]] = []

    # 1. Event-level positive withdrawal transaction amounts
    if "transaction_amount" in events_df.columns:
        wd_amt = events_df.loc[
            (events_df["is_withdrawal_related"] == True) & (events_df["transaction_amount"] > 0),
            "transaction_amount",
        ]
        amt_stats = summarize_numeric_outliers(wd_amt, "transaction_amount_withdrawal_positive", check_log1p=True)
        amt_stats["possible_causes"] = (
            "Financial fraud losses naturally follow a heavy right-tailed (log-normal) distribution: "
            "high-value investment/mule cash-outs span ₹2L–₹25L+ while ATM/AePS cash-outs cluster at ₹5k–₹30k."
        )
        amt_stats["recommendation"] = (
            "RETAIN ALL genuine high-value transactions (do NOT delete). Apply log1p transformation for "
            "skew reduction and optional training-only P99.5 winsorization when fitting linear/Poisson models."
        )
        findings.append(amt_stats)

    # 2. Event-level reporting lag hours
    if {"event_timestamp", "complaint_reported_timestamp"}.issubset(events_df.columns):
        lag_hrs = (
            pd.to_datetime(events_df["complaint_reported_timestamp"])
            - pd.to_datetime(events_df["event_timestamp"])
        ).dt.total_seconds() / 3600.0
        lag_stats = summarize_numeric_outliers(lag_hrs.dropna(), "reporting_lag_hours", check_log1p=True)
        lag_stats["possible_causes"] = (
            "Victims frequently discover unauthorized debits or investment fraud days after withdrawal, creating a long right tail."
        )
        lag_stats["recommendation"] = (
            "RETAIN genuine delayed reports; use median reporting lag in area-window features for robustness against tail delays."
        )
        findings.append(lag_stats)

    # 3. Panel-level weekly withdrawal counts & rolling activity (if panel provided)
    if panel_df is not None:
        for col in ("count_prev_7d", "count_prev_30d", "future_7d_withdrawal_count"):
            if col in panel_df.columns:
                p_stats = summarize_numeric_outliers(panel_df[col], f"panel_{col}", check_log1p=True)
                p_stats["possible_causes"] = (
                    "Metropolitan hubs (e.g., Bengaluru Urban, Mumbai Suburban, Hyderabad) and localized surge waves "
                    "produce legitimate high weekly counts compared to smaller districts."
                )
                p_stats["recommendation"] = (
                    "RETAIN ALL high-activity surges—these extreme upper-tail periods are precisely the elevated clusters "
                    "our classification and regression models must forecast!"
                )
                findings.append(p_stats)

    return {"outlier_policy": "NON_DESTRUCTIVE_RETAIN_AND_TRANSFORM", "features": findings}
