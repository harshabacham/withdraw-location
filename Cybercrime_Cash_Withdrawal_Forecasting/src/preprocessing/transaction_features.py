"""
transaction_features.py — Point-in-Time Transaction Amount & Banking Feature Engineering
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Computes trailing 30-day financial & banking features strictly from events <= cutoff_ts(t):
- Log-transformed reported transaction amount aggregates (median, mean, max, total).
- Amount bracket shares (<₹10k, ₹10k–₹50k, ₹50k–₹2L, >₹2L).
- Banking diversity (unique_banks_30d), top-bank concentration (HHI), bank-category shares.
- Withdrawal channel shares (ATM, AePS/BC, Mule Cash-Out) and non-withdrawal complaint context.

Semantics Note: Amounts reflect *reported* complaint/withdrawal amounts, NOT verified forensic losses.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def build_transaction_and_banking_features(
    all_clean_events: pd.DataFrame,
    wd_events: pd.DataFrame,
    districts: List[str],
    reference_dates: List[pd.Timestamp],
) -> pd.DataFrame:
    """
    Generate strictly point-in-time (<= cutoff_ts) transaction, channel, and banking features
    for every (district, reference_date) pair.
    """
    ev = wd_events.copy()
    non_wd = all_clean_events[all_clean_events["is_withdrawal_related"] == False].copy()

    # Pre-classify valid positive reported amounts into domain brackets
    amt = ev["transaction_amount"]
    ev["amt_lt_10k"] = ((amt > 0) & (amt < 10_000)).astype(int)
    ev["amt_10k_50k"] = ((amt >= 10_000) & (amt < 50_000)).astype(int)
    ev["amt_50k_2l"] = ((amt >= 50_000) & (amt < 200_000)).astype(int)
    ev["amt_gt_2l"] = (amt >= 200_000).astype(int)
    ev["amt_valid"] = (amt.notna() & (amt > 0)).astype(int)

    rows = []
    for ref_day in reference_dates:
        cutoff_ts = ref_day + pd.Timedelta(hours=23, minutes=59, seconds=59)
        win_30_start = ref_day - pd.Timedelta(days=29)

        sub = ev[(ev["event_timestamp"] >= win_30_start) & (ev["event_timestamp"] <= cutoff_ts)]
        sub_non_wd = non_wd[(non_wd["event_timestamp"] >= win_30_start) & (non_wd["event_timestamp"] <= cutoff_ts)]

        # Monetary stats on valid positive amounts strictly <= cutoff_ts
        sub_amt = sub[sub["amt_valid"] == 1]
        g_amt = sub_amt.groupby("district")["transaction_amount"]
        med_amt = g_amt.median()
        mean_amt = g_amt.mean()
        max_amt = g_amt.max()
        sum_amt = g_amt.sum()

        g_brk = sub.groupby("district")[["amt_lt_10k", "amt_10k_50k", "amt_50k_2l", "amt_gt_2l", "amt_valid"]].sum()

        # Banking diversity & concentration (exclude 'Unknown_Bank' from distinct bank count)
        known_b = sub[sub["bank_name"] != "Unknown_Bank"]
        uniq_banks = known_b.groupby("district")["bank_name"].nunique()
        bank_ct = known_b.groupby(["district", "bank_name"]).size().unstack(fill_value=0)
        if not bank_ct.empty:
            top_bank_cnt = bank_ct.max(axis=1)
            bank_shares = bank_ct.div(bank_ct.sum(axis=1).replace(0, np.nan), axis=0)
            bank_hhi = (bank_shares ** 2).sum(axis=1)
        else:
            top_bank_cnt = pd.Series(dtype=float)
            bank_hhi = pd.Series(dtype=float)

        bcat_ct = sub.groupby(["district", "bank_category"]).size().unstack(fill_value=0)
        bcat_sh = bcat_ct.div(bcat_ct.sum(axis=1).replace(0, np.nan), axis=0)
        dom_bcat = bcat_ct.idxmax(axis=1) if not bcat_ct.empty else pd.Series(dtype=str)
        bank_miss_rate = sub.groupby("district")["flag_bank_missing"].mean() if "flag_bank_missing" in sub.columns else pd.Series(dtype=float)

        # Channel mix
        chan_ct = sub.groupby(["district", "withdrawal_channel"]).size().unstack(fill_value=0)
        chan_sh = chan_ct.div(chan_ct.sum(axis=1).replace(0, np.nan), axis=0)
        dom_chan = chan_ct.idxmax(axis=1) if not chan_ct.empty else pd.Series(dtype=str)

        # Contextual non-withdrawal cybercrime complaints in same district over past 30d
        non_wd_cnt = sub_non_wd.groupby("district").size()

        for dist in districts:
            denom = float(g_brk.loc[dist, "amt_valid"]) if dist in g_brk.index else 0.0
            m_val = float(med_amt.get(dist, np.nan)) if pd.notna(med_amt.get(dist, np.nan)) else np.nan
            mn_val = float(mean_amt.get(dist, np.nan)) if pd.notna(mean_amt.get(dist, np.nan)) else np.nan
            mx_val = float(max_amt.get(dist, np.nan)) if pd.notna(max_amt.get(dist, np.nan)) else np.nan
            sm_val = float(sum_amt.get(dist, 0.0))

            rows.append({
                "district": dist,
                "reference_date": ref_day,
                "log1p_median_amount_30d": round(float(np.log1p(m_val)), 4) if pd.notna(m_val) else np.nan,
                "log1p_mean_amount_30d": round(float(np.log1p(mn_val)), 4) if pd.notna(mn_val) else np.nan,
                "log1p_max_amount_30d": round(float(np.log1p(mx_val)), 4) if pd.notna(mx_val) else np.nan,
                "log1p_total_amount_30d": round(float(np.log1p(sm_val)), 4),
                "share_amt_lt_10k_30d": round(float(g_brk.loc[dist, "amt_lt_10k"] / denom), 4) if denom > 0 else 0.0,
                "share_amt_10k_50k_30d": round(float(g_brk.loc[dist, "amt_10k_50k"] / denom), 4) if denom > 0 else 0.0,
                "share_amt_50k_2l_30d": round(float(g_brk.loc[dist, "amt_50k_2l"] / denom), 4) if denom > 0 else 0.0,
                "share_amt_gt_2l_30d": round(float(g_brk.loc[dist, "amt_gt_2l"] / denom), 4) if denom > 0 else 0.0,
                "unique_banks_30d": float(uniq_banks.get(dist, 0.0)),
                "top_bank_count_30d": float(top_bank_cnt.get(dist, 0.0)),
                "bank_concentration_hhi_30d": round(float(bank_hhi.get(dist, 0.0)), 4),
                "share_public_bank_30d": round(float(bcat_sh.loc[dist, "Public Sector"]) if (dist in bcat_sh.index and "Public Sector" in bcat_sh.columns) else 0.0, 4),
                "share_private_bank_30d": round(float(bcat_sh.loc[dist, "Private Sector"]) if (dist in bcat_sh.index and "Private Sector" in bcat_sh.columns) else 0.0, 4),
                "share_payment_bank_30d": round(float(bcat_sh.loc[dist, "Payment Bank"]) if (dist in bcat_sh.index and "Payment Bank" in bcat_sh.columns) else 0.0, 4),
                "dominant_bank_category_30d": str(dom_bcat.get(dist, "Unknown")),
                "bank_missing_rate_30d": round(float(bank_miss_rate.get(dist, 0.0)), 4),
                "share_atm_channel_30d": round(float(chan_sh.loc[dist, "ATM"]) if (dist in chan_sh.index and "ATM" in chan_sh.columns) else 0.0, 4),
                "share_aeps_channel_30d": round(float(chan_sh.loc[dist, "AePS/BC"]) if (dist in chan_sh.index and "AePS/BC" in chan_sh.columns) else 0.0, 4),
                "share_mule_channel_30d": round(float(chan_sh.loc[dist, "Mule Cash-Out"]) if (dist in chan_sh.index and "Mule Cash-Out" in chan_sh.columns) else 0.0, 4),
                "dominant_channel_30d": str(dom_chan.get(dist, "Unknown")),
                "non_withdrawal_complaint_count_30d": float(non_wd_cnt.get(dist, 0.0)),
            })

    return pd.DataFrame(rows)
