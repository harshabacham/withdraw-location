"""
geographic_visualizations.py — 10 Publication-Grade Phase 6 Geographic & Forecast Charts
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Generates 10 clean, clearly labeled matplotlib/seaborn PNG visualizations under
outputs/phase_6/visualizations/, strictly distinguishing OBSERVED vs PREDICTED data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.forecasting.forecast_metadata import (
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    OUTPUTS_P6_DIR,
)


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 160,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })


def generate_phase6_visualizations(
    hist_district: pd.DataFrame,
    hist_state: pd.DataFrame,
    monthly_series: pd.DataFrame,
    weekly_district_series: pd.DataFrame,
    combined_df: pd.DataFrame,
    cls_rank: pd.DataFrame,
    reg_rank: pd.DataFrame,
    unc_report: Dict[str, Any],
) -> List[Path]:
    _configure_style()
    out_dir = OUTPUTS_P6_DIR / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Historical Geographic Distribution (State totals + District Pareto curve)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    st_s = hist_state.sort_values("observed_total_withdrawal_events", ascending=True)
    axes[0].barh(st_s["state"], st_s["observed_total_withdrawal_events"], color="#2563eb", alpha=0.88)
    for i, (_, r) in enumerate(st_s.iterrows()):
        axes[0].text(
            r["observed_total_withdrawal_events"] + 60, i,
            f"{int(r['observed_total_withdrawal_events']):,} ({r['observed_share_of_national_events_pct']:.1f}%)",
            va="center", fontsize=8.5, color="#1e293b"
        )
    axes[0].set_title("OBSERVED: Withdrawal Events by State (2024–2025)")
    axes[0].set_xlabel("Observed Reported Withdrawal Events")
    axes[0].set_xlim(0, st_s["observed_total_withdrawal_events"].max() * 1.24)

    dist_s = hist_district.sort_values("observed_total_withdrawal_events", ascending=False).reset_index(drop=True)
    cum_pct = dist_s["observed_total_withdrawal_events"].cumsum() / dist_s["observed_total_withdrawal_events"].sum() * 100.0
    x_idx = np.arange(1, len(dist_s) + 1)
    axes[1].bar(x_idx, dist_s["observed_total_withdrawal_events"], color="#60a5fa", alpha=0.85, label="District Events")
    ax2 = axes[1].twinx()
    ax2.plot(x_idx, cum_pct, color="#1e3a8a", marker="o", markersize=3, linewidth=2, label="Cumulative Share (%)")
    ax2.axhline(50, color="#64748b", linestyle="--", linewidth=1)
    ax2.set_ylabel("Cumulative National Share (%)", color="#1e3a8a")
    ax2.set_ylim(0, 105)
    axes[1].set_title("OBSERVED: District Concentration Pareto (40 Districts)")
    axes[1].set_xlabel("District Rank (1 = Highest Observed Volume)")
    axes[1].set_ylabel("Observed Reported Withdrawal Events")
    fig.suptitle("Historical Geographic Distribution of Reported Cash-Withdrawal Events (OBSERVED 2024–2025)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    p1 = out_dir / "01_historical_geographic_distribution.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Top 15 Areas by Observed Historical Counts & Weekly Average
    top15 = hist_district.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    bars = ax.barh(
        top15["geographic_name"] + " (" + top15["state"] + ")",
        top15["observed_total_withdrawal_events"],
        color="#1d4ed8", alpha=0.86,
    )
    for bar, (_, r) in zip(bars, top15.iterrows()):
        ax.text(
            bar.get_width() + 25,
            bar.get_y() + bar.get_height() / 2,
            f"{int(r['observed_total_withdrawal_events']):,} total | {r['observed_weekly_avg_events']:.1f}/wk",
            va="center", fontsize=8.5, color="#0f172a"
        )
    ax.set_title("OBSERVED: Top 15 Districts by Historical Reported Cash-Withdrawal Counts (2024–2025)")
    ax.set_xlabel("Total Observed Reported Withdrawal Events")
    ax.set_xlim(0, top15["observed_total_withdrawal_events"].max() * 1.28)
    plt.tight_layout()
    p2 = out_dir / "02_top_areas_historical_counts.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Historical Event Counts Over Time (Monthly National + Top-5 Districts Weekly)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.6))
    axes[0].plot(monthly_series["event_month"], monthly_series["observed_withdrawal_events"], marker="o", linewidth=2.2, color="#1d4ed8")
    axes[0].fill_between(monthly_series["event_month"], monthly_series["observed_withdrawal_events"], alpha=0.14, color="#3b82f6")
    axes[0].set_title("OBSERVED: National Monthly Reported Withdrawal Events (Jan 2024 – Dec 2025)")
    axes[0].set_ylabel("Monthly Events")
    axes[0].tick_params(axis="x", rotation=45)

    top5_names = hist_district.head(5)["geographic_name"].tolist()
    wk_top5 = weekly_district_series[weekly_district_series["district"].isin(top5_names)].copy()
    wk_top5["event_week_start"] = pd.to_datetime(wk_top5["event_week_start"])
    for dname in top5_names:
        sub = wk_top5[wk_top5["district"] == dname].sort_values("event_week_start")
        axes[1].plot(sub["event_week_start"], sub["observed_withdrawal_events"], linewidth=1.5, alpha=0.85, label=dname)
    axes[1].axhline(13, color="#dc2626", linestyle="--", linewidth=1.2, label="High-Activity Threshold (tau=13)")
    axes[1].set_title("OBSERVED: Weekly Reported Withdrawal Trajectory — Top 5 Historical Districts")
    axes[1].set_ylabel("Weekly Observed Events")
    axes[1].legend(loc="upper left", ncol=3, frameon=True)
    plt.tight_layout()
    p3 = out_dir / "03_historical_counts_over_time.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Historical Bank Concentration & Median Transaction Amount Across Top 15 Districts
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.0))
    t15 = hist_district.head(15).iloc[::-1]
    axes[0].barh(t15["geographic_name"], t15["observed_median_amount_inr"] / 1000.0, color="#0f766e", alpha=0.86)
    axes[0].set_title("OBSERVED: Median Reported Amount (INR Thousands) — Top 15 Districts")
    axes[0].set_xlabel("Median Reported Transaction Amount (INR '000)")

    axes[1].barh(t15["geographic_name"], t15["observed_bank_hhi"], color="#7c3aed", alpha=0.82)
    for i, (_, r) in enumerate(t15.iterrows()):
        axes[1].text(
            r["observed_bank_hhi"] + 0.004, i,
            f"Top: {r['top_bank_name']} ({r['observed_top_bank_share']*100:.0f}%)",
            va="center", fontsize=8, color="#1e293b"
        )
    axes[1].set_title("OBSERVED: Reported Bank Concentration (HHI) & Top Bank")
    axes[1].set_xlabel("Herfindahl-Hirschman Index (HHI, Higher = More Concentrated)")
    axes[1].set_xlim(0, max(0.35, float(t15["observed_bank_hhi"].max()) * 1.6))
    plt.tight_layout()
    p4 = out_dir / "04_historical_bank_and_amount_by_area.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Historical vs Predicted Event Counts (Top 20 Districts, Normalized 7-Day Unit)
    top20 = combined_df.sort_values("predicted_event_count", ascending=False).head(20).iloc[::-1]
    y_pos = np.arange(len(top20))
    h = 0.27
    fig, ax = plt.subplots(figsize=(12.5, 8.0))
    ax.barh(y_pos + h, top20["observed_weekly_avg_events"], height=h, color="#60a5fa", label="OBSERVED: Full Historical Weekly Avg (2024–25)")
    ax.barh(y_pos, top20["observed_recent_4w_weekly_avg"], height=h, color="#1e40af", label="OBSERVED: Recent 4-Week Avg (Dec 2025)")
    ax.barh(
        y_pos - h, top20["predicted_event_count"], height=h, color="#dc2626", alpha=0.9,
        label=f"PREDICTED: Prospective 7d Count ({FORECAST_START_DATE}..{FORECAST_END_DATE})"
    )
    ax.axvline(13.0, color="#991b1b", linestyle="--", linewidth=1.2, label="High-Activity Cutoff (tau = 13)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top20["geographic_name"] + " (" + top20["state"] + ")")
    ax.set_xlabel("Reported Cash-Withdrawal Events per 7-Day Window (Same Unit)")
    ax.set_title("OBSERVED Baselines vs. PREDICTED 7-Day Withdrawal Counts — Top 20 Districts")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    p5 = out_dir / "05_historical_vs_predicted_counts.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Top 15 Areas by Predicted Event Count with 80% & 90% Conformal Uncertainty Intervals
    top15_reg = combined_df.sort_values("regression_rank").head(15).iloc[::-1]
    y_pos = np.arange(len(top15_reg))
    fig, ax = plt.subplots(figsize=(12, 6.8))
    # 90% interval bar (light), 80% interval bar (medium), point estimate dot
    ax.hlines(y_pos, top15_reg["reg_conformal_90_lower"], top15_reg["reg_conformal_90_upper"], color="#fca5a5", linewidth=6, label="90% Conformal Prediction Interval")
    ax.hlines(y_pos, top15_reg["reg_conformal_80_lower"], top15_reg["reg_conformal_80_upper"], color="#ef4444", linewidth=9, alpha=0.75, label="80% Conformal Prediction Interval")
    ax.scatter(top15_reg["predicted_event_count"], y_pos, color="#7f1d1d", s=70, zorder=5, label="Point Prediction (XGBoost Regressor)")
    ax.axvline(13.0, color="#0f172a", linestyle="--", linewidth=1.2, label="High-Activity Threshold (tau = 13)")
    for y, (_, r) in zip(y_pos, top15_reg.iterrows()):
        ax.text(
            r["reg_conformal_90_upper"] + 0.35, y,
            f"{r['predicted_event_count']:.2f}  [80%: {r['reg_conformal_80_lower']:.1f}-{r['reg_conformal_80_upper']:.1f}]",
            va="center", fontsize=8.3, color="#1e293b"
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        ["#" + str(int(r["regression_rank"])) + " " + r["geographic_name"] + " (" + r["state"] + ")" for _, r in top15_reg.iterrows()]
    )
    ax.set_xlabel("Predicted 7-Day Reported Withdrawal Count (Events)")
    ax.set_xlim(0, top15_reg["reg_conformal_90_upper"].max() + 7.5)
    ax.set_title(f"PREDICTED: Top 15 Districts by Regression Count & Conformal Uncertainty ({FORECAST_START_DATE}..{FORECAST_END_DATE})")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    p6 = out_dir / "06_top_areas_predicted_count_and_uncertainty.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # 7. Classification Probability Distribution Across All 40 Areas (Frozen th=0.42)
    cls_all = cls_rank.iloc[::-1]
    colors = ["#9333ea" if c == 1 else "#0d9488" for c in cls_all["predicted_class"]]
    fig, ax = plt.subplots(figsize=(11.5, 10.5))
    ax.barh(
        ["#" + str(int(r["classification_rank"])) + " " + r["geographic_name"] + " (" + r["state"] + ")" for _, r in cls_all.iterrows()],
        cls_all["predicted_probability"],
        color=colors, alpha=0.88
    )
    ax.axvline(0.42, color="#dc2626", linestyle="--", linewidth=1.6, label="Frozen Validation Decision Threshold (0.42)")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Predicted High-Activity Probability P(events >= 13 in next 7d)")
    ax.set_title(f"PREDICTED: Classification Probability Ranking Across All 40 Districts ({FORECAST_START_DATE}..{FORECAST_END_DATE})")
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#9333ea", label="Predicted High Activity (Class 1, P >= 0.42)"),
        Patch(facecolor="#0d9488", label="Predicted Low/Normal Activity (Class 0, P < 0.42)"),
        plt.Line2D([0], [0], color="#dc2626", linestyle="--", linewidth=1.6, label="Frozen Threshold = 0.42"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)
    plt.tight_layout()
    p7 = out_dir / "07_classification_probability_by_area.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    # 8. Classification Probability vs Regression Count Comparison (Highlighting Disagreements)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    agree_df = combined_df[~combined_df["disagreement_flag"]]
    dis_df = combined_df[combined_df["disagreement_flag"]]
    ax.scatter(
        agree_df["predicted_event_count"], agree_df["predicted_probability"],
        s=75, color="#2563eb", alpha=0.82, edgecolors="#0f172a", label="Consistent Model Alignment"
    )
    ax.scatter(
        dis_df["predicted_event_count"], dis_df["predicted_probability"],
        s=115, color="#ea580c", marker="D", edgecolors="#431407", label="Rank or Threshold Disagreement (Flagged)"
    )
    ax.axvline(13.0, color="#991b1b", linestyle="--", linewidth=1.2, label="Regression High-Activity Cutoff (tau = 13)")
    ax.axhline(0.42, color="#7e22ce", linestyle=":", linewidth=1.5, label="Classification Threshold (0.42)")

    # Label top & disagreement districts cleanly
    to_label = combined_df[
        (combined_df["regression_rank"] <= 10)
        | (combined_df["classification_rank"] <= 10)
        | (combined_df["disagreement_flag"])
    ]
    for _, r in to_label.iterrows():
        ax.annotate(
            f"{r['geographic_name']} (R{int(r['regression_rank'])}/C{int(r['classification_rank'])})",
            (r["predicted_event_count"], r["predicted_probability"]),
            xytext=(5, 4), textcoords="offset points", fontsize=7.8, color="#0f172a"
        )
    ax.set_xlabel("PREDICTED 7-Day Withdrawal Count (XGBoost Regressor)")
    ax.set_ylabel("PREDICTED High-Activity Probability (Logistic Regression)")
    ax.set_title("Separate Model Comparison: Predicted Count vs. Predicted High-Activity Probability")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    p8 = out_dir / "08_classification_vs_regression_agreement.png"
    fig.savefig(p8, bbox_inches="tight")
    plt.close(fig)
    saved.append(p8)

    # 9. Area-Wise Forecast Shift vs Recent 4-Week Observed Average
    delta_df = combined_df.sort_values("forecast_minus_recent_4w_avg", ascending=True)
    d_colors = ["#dc2626" if v >= 0 else "#2563eb" for v in delta_df["forecast_minus_recent_4w_avg"]]
    fig, ax = plt.subplots(figsize=(11.5, 10.2))
    ax.barh(delta_df["geographic_name"] + " (" + delta_df["state"] + ")", delta_df["forecast_minus_recent_4w_avg"], color=d_colors, alpha=0.86)
    ax.axvline(0.0, color="#0f172a", linewidth=1.2)
    ax.set_xlabel("Forecast Minus Recent 4-Week Observed Average (Events / 7 Days)")
    ax.set_title("ANALYTICAL COMPARISON: Prospective Forecast vs. Recent 4-Week Observed Average\n(Model Mean-Reversion / Momentum Signal — NOT Confirmed Crime Change)")
    plt.tight_layout()
    p9 = out_dir / "09_area_wise_change_historical_vs_predicted.png"
    fig.savefig(p9, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    # 10. Calibration Reliability Diagram & Conformal Interval Coverage Summary
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    val_bins = [b for b in unc_report["classification_uncertainty"]["validation_reliability_bins"] if b["n_samples"] > 0]
    tst_bins = [b for b in unc_report["classification_uncertainty"]["locked_test_reliability_bins"] if b["n_samples"] > 0]
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Perfect Calibration")
    axes[0].plot(
        [b["mean_predicted_probability"] for b in val_bins],
        [b["empirical_positive_rate"] for b in val_bins],
        marker="o", linewidth=2, color="#2563eb",
        label=f"Validation (ECE={unc_report['classification_uncertainty']['validation_ece_10bin']:.3f})"
    )
    axes[0].plot(
        [b["mean_predicted_probability"] for b in tst_bins],
        [b["empirical_positive_rate"] for b in tst_bins],
        marker="s", linewidth=2, color="#dc2626",
        label=f"Locked Test (ECE={unc_report['classification_uncertainty']['locked_test_ece_10bin']:.3f})"
    )
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Empirical Positive Rate")
    axes[0].set_title("Classification Probability Reliability Diagram")
    axes[0].legend(loc="upper left")

    reg_u = unc_report["regression_uncertainty"]
    labels_cov = ["80% Global\nConformal", "90% Global\nConformal", "80% Regime-\nStratified"]
    nom_vals = [80.0, 90.0, 80.0]
    tst_vals = [
        reg_u["locked_test_empirical_coverage_80"] * 100.0,
        reg_u["locked_test_empirical_coverage_90"] * 100.0,
        reg_u["locked_test_stratified_80_coverage"] * 100.0,
    ]
    x = np.arange(len(labels_cov))
    w = 0.34
    axes[1].bar(x - w / 2, nom_vals, width=w, color="#94a3b8", label="Nominal Target Coverage (%)")
    axes[1].bar(x + w / 2, tst_vals, width=w, color="#0f766e", label="Achieved Locked Test Coverage (%)")
    for xi, tv in zip(x, tst_vals):
        axes[1].text(xi + w / 2, tv + 1.5, f"{tv:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_cov)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].set_title("Regression Prediction Interval Coverage Audit (Locked Test, n=600)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    p10 = out_dir / "10_calibration_and_interval_coverage.png"
    fig.savefig(p10, bbox_inches="tight")
    plt.close(fig)
    saved.append(p10)

    return saved
