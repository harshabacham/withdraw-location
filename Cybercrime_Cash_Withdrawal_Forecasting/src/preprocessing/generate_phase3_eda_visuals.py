"""
generate_phase3_eda_visuals.py — Comprehensive Phase 3 EDA & Preprocessing Visualizations
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Generates publication-grade, clearly labeled PNG charts under outputs/phase_3/visualizations/:
A. Univariate:
   01_univariate_amount_raw_vs_log.png
   02_missing_values_before_after.png
   03_categorical_distributions.png
B. Bivariate:
   04_bivariate_amount_by_channel_and_bank_cat.png
   05_bivariate_bank_and_top_districts.png
   06_bivariate_dow_and_hour_patterns.png
C. Temporal:
   07_temporal_weekly_trend_with_splits.png
   08_temporal_monthly_volume_and_median_amount.png
D. Geographic:
   09_geographic_state_and_pareto_concentration.png
   10_geographic_district_centroid_activity_map.png
E. Numerical Relationships & Train-Only Feature Selection:
   11_correlation_matrix_train_features.png
   12_feature_selection_mi_and_fscores_train.png
F. Target Distributions:
   13_target_distributions_across_splits.png

Every chart explicitly discloses "[SYNTHETIC PROTOTYPE DATA — SIH26184]".
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
INTERIM_DIR = BASE_DIR / "data/interim"
PROCESSED_DIR = BASE_DIR / "data/processed"
REPORTS_DIR = BASE_DIR / "outputs/phase_3/reports"
VIZ_DIR = BASE_DIR / "outputs/phase_3/visualizations"

DISCLOSURE = "Source: Documented Synthetic Indian Prototype Dataset (2024–2025) [SYNTHETIC PROTOTYPE DATA — SIH26184]"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def _add_footer(fig: plt.Figure, text: str = DISCLOSURE) -> None:
    fig.text(0.5, 0.008, text, ha="center", va="bottom", fontsize=8, color="#475569", style="italic")


def _save(fig: plt.Figure, filename: str, bottom_pad: float = 0.06) -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, bottom_pad, 1, 0.96])
    _add_footer(fig)
    out = VIZ_DIR / filename
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def generate_all_visuals() -> None:
    clean_all = pd.read_csv(INTERIM_DIR / "cleaned_events_all.csv", parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    wd = pd.read_csv(PROCESSED_DIR / "processed_events_withdrawal.csv", parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    panel = pd.read_csv(
        PROCESSED_DIR / "aggregated_district_weekly_panel.csv",
        parse_dates=["reference_date", "feature_cutoff_ts", "target_window_start", "target_window_end"],
    )
    missing_audit = json.loads((REPORTS_DIR / "missing_audit.json").read_text(encoding="utf-8"))
    fs_report = json.loads((REPORTS_DIR / "feature_selection_report.json").read_text(encoding="utf-8"))
    target_meta = json.loads((PROCESSED_DIR / "target_metadata.json").read_text(encoding="utf-8"))
    tau_train = int(target_meta["classification_target"]["threshold_tau_train"])

    # ------------------------------------------------------------------
    # 01. Univariate: Transaction Amount Raw vs log1p + Boxplots
    # ------------------------------------------------------------------
    amt = wd["transaction_amount"].dropna()
    amt = amt[amt > 0]
    log_amt = np.log1p(amt)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("Univariate Distribution: Reported Withdrawal Transaction Amount (Raw vs log1p)", fontsize=14, fontweight="bold")

    axes[0, 0].hist(amt / 1000.0, bins=60, color="#1d4ed8", alpha=0.82, edgecolor="white")
    axes[0, 0].axvline(amt.median() / 1000.0, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Median: ₹{amt.median():,.0f}")
    axes[0, 0].axvline(amt.quantile(0.99) / 1000.0, color="#f59e0b", linestyle=":", linewidth=1.6, label=f"P99: ₹{amt.quantile(0.99):,.0f}")
    axes[0, 0].set_title("Raw Amount Distribution (Heavy Right Skew)")
    axes[0, 0].set_xlabel("Reported Transaction Amount (₹ Thousands)")
    axes[0, 0].set_ylabel("Event Count")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].hist(log_amt, bins=50, color="#0f766e", alpha=0.85, edgecolor="white")
    axes[0, 1].axvline(log_amt.median(), color="#dc2626", linestyle="--", linewidth=1.6, label=f"Median log1p: {log_amt.median():.2f}")
    axes[0, 1].set_title(f"log1p(Amount) Distribution (Skewness: {amt.skew():.2f} → {log_amt.skew():.2f})")
    axes[0, 1].set_xlabel("log1p(Transaction Amount in INR)")
    axes[0, 1].set_ylabel("Event Count")
    axes[0, 1].legend(fontsize=8)

    sns.boxplot(x=amt / 1000.0, ax=axes[1, 0], color="#60a5fa", fliersize=2.5)
    axes[1, 0].set_title("Raw Amount Boxplot (High-Value Tail Retained Non-Destructively)")
    axes[1, 0].set_xlabel("Reported Transaction Amount (₹ Thousands)")

    sns.boxplot(x=log_amt, ax=axes[1, 1], color="#34d399", fliersize=2.5)
    axes[1, 1].set_title("log1p(Amount) Boxplot (Symmetric Spread)")
    axes[1, 1].set_xlabel("log1p(Transaction Amount in INR)")
    _save(fig, "01_univariate_amount_raw_vs_log.png")

    # ------------------------------------------------------------------
    # 02. Missing Values Before vs After Event-Level Handling
    # ------------------------------------------------------------------
    before_m = missing_audit["before"]["per_column"]
    after_m = missing_audit["after"]["per_column"]
    cols_m = sorted(set(before_m.keys()) | set(after_m.keys()))
    before_pct = [before_m.get(c, {}).get("missing_pct", 0.0) for c in cols_m]
    after_pct = [after_m.get(c, {}).get("missing_pct", 0.0) for c in cols_m]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(cols_m))
    w = 0.38
    b1 = ax.bar(x - w / 2, before_pct, width=w, color="#dc2626", alpha=0.82, label="Before Missingness Handling (%)")
    b2 = ax.bar(x + w / 2, after_pct, width=w, color="#0f766e", alpha=0.85, label="After Event-Level Handling (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cols_m, rotation=22, ha="right")
    ax.set_ylabel("Missing Values (% of Deduplicated Events)")
    ax.set_title("Missingness Profile Before vs After Event-Level Handling\n(Amounts & Reporting Timestamps Preserved as NaN/NaT for Train-Only Imputation)")
    ax.legend()
    _save(fig, "02_missing_values_before_after.png", bottom_pad=0.09)

    # ------------------------------------------------------------------
    # 03. Categorical Frequencies (Event Category, Channel, Bank Category)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    fig.suptitle("Univariate Categorical Distributions (Cleaned Deduplicated Dataset)", fontsize=13, fontweight="bold")

    c1 = clean_all["event_category"].value_counts()
    axes[0].barh(c1.index[::-1], c1.values[::-1], color="#1e40af", alpha=0.85)
    axes[0].set_title("All Cleaned Events by Category")
    axes[0].set_xlabel("Event Count")

    c2 = wd["withdrawal_channel"].value_counts()
    axes[1].barh(c2.index[::-1], c2.values[::-1], color="#0f766e", alpha=0.85)
    axes[1].set_title("Withdrawal Events by Channel")
    axes[1].set_xlabel("Withdrawal Event Count")

    c3 = wd["bank_category"].value_counts()
    axes[2].barh(c3.index[::-1], c3.values[::-1], color="#b45309", alpha=0.85)
    axes[2].set_title("Withdrawal Events by Bank Category")
    axes[2].set_xlabel("Withdrawal Event Count")
    _save(fig, "03_categorical_distributions.png")

    # ------------------------------------------------------------------
    # 04. Bivariate: Reported Amount vs Withdrawal Channel & Bank Category
    # ------------------------------------------------------------------
    wd_pos = wd[wd["transaction_amount"] > 0].copy()
    wd_pos["log1p_amount"] = np.log1p(wd_pos["transaction_amount"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig.suptitle("Bivariate Financial Analysis: Reported Amount by Withdrawal Channel & Bank Category", fontsize=13, fontweight="bold")

    sns.boxplot(data=wd_pos, x="withdrawal_channel", y="log1p_amount", hue="withdrawal_channel", legend=False, ax=axes[0], palette="Set2")
    axes[0].set_title("log1p(Transaction Amount) by Withdrawal Channel")
    axes[0].set_xlabel("Withdrawal Channel")
    axes[0].set_ylabel("log1p(Reported Amount in INR)")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=wd_pos, x="bank_category", y="log1p_amount", hue="bank_category", legend=False, ax=axes[1], palette="muted")
    axes[1].set_title("log1p(Transaction Amount) by Bank Category")
    axes[1].set_xlabel("Bank Category")
    axes[1].set_ylabel("log1p(Reported Amount in INR)")
    axes[1].tick_params(axis="x", rotation=15)
    _save(fig, "04_bivariate_amount_by_channel_and_bank_cat.png")

    # ------------------------------------------------------------------
    # 05. Bivariate: Bank Frequency & Top 15 Districts
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.suptitle("Bivariate Breakdown: Withdrawal Activity by Canonical Bank and Top 15 Districts", fontsize=13, fontweight="bold")

    b_ct = wd["bank_name"].value_counts()
    axes[0].barh(b_ct.index[::-1], b_ct.values[::-1], color="#2563eb", alpha=0.85)
    axes[0].set_title("Withdrawal Events by Bank (Normalized Canonical Names)")
    axes[0].set_xlabel("Withdrawal Event Count")

    d_ct = wd["district"].value_counts().head(15)
    axes[1].barh(d_ct.index[::-1], d_ct.values[::-1], color="#dc2626", alpha=0.82)
    axes[1].set_title("Top 15 Districts by Reported Withdrawal Events (2024–2025)")
    axes[1].set_xlabel("Withdrawal Event Count")
    _save(fig, "05_bivariate_bank_and_top_districts.png")

    # ------------------------------------------------------------------
    # 06. Bivariate: Day-of-Week & Hour-of-Day Activity Patterns
    # ------------------------------------------------------------------
    wd["dow"] = wd["event_timestamp"].dt.day_name()
    wd["hour"] = wd["event_timestamp"].dt.hour
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_s = wd["dow"].value_counts().reindex(dow_order)
    hr_s = wd["hour"].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle("Temporal Diurnal & Weekly Activity Patterns (Withdrawal Events)", fontsize=13, fontweight="bold")

    colors_dow = ["#1d4ed8"] * 5 + ["#ea580c", "#ea580c"]
    axes[0].bar(dow_s.index, dow_s.values, color=colors_dow, alpha=0.85)
    axes[0].set_title("Withdrawal Events by Day of Week (Orange = Weekend)")
    axes[0].set_ylabel("Event Count")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].plot(hr_s.index, hr_s.values, marker="o", linewidth=2.2, color="#0f766e")
    axes[1].fill_between(hr_s.index, hr_s.values, alpha=0.18, color="#0f766e")
    axes[1].set_title("Withdrawal Events by Hour of Day (00:00 – 23:00)")
    axes[1].set_xlabel("Hour of Day (24h)")
    axes[1].set_ylabel("Event Count")
    axes[1].set_xticks(range(0, 24, 2))
    _save(fig, "06_bivariate_dow_and_hour_patterns.png")

    # ------------------------------------------------------------------
    # 07. Temporal: Weekly Trend with Train / Embargo / Val / Embargo / Test Shading
    # ------------------------------------------------------------------
    wk = panel.groupby(["reference_date", "split"], as_index=False)["future_7d_withdrawal_count"].sum()
    wk = wk.sort_values("reference_date")

    fig, ax = plt.subplots(figsize=(14, 5.6))
    split_colors = {"train": "#1d4ed8", "val": "#d97706", "test": "#059669"}
    for sp, grp in wk.groupby("split"):
        ax.plot(grp["reference_date"], grp["future_7d_withdrawal_count"], marker="o", markersize=3.5, linewidth=2.0,
                color=split_colors[sp], label=f"{sp.upper()} split ({len(grp)} weeks)")

    # Shade split regions and highlight 7-day embargo gaps
    tr_min, tr_max = wk.loc[wk["split"] == "train", "reference_date"].min(), wk.loc[wk["split"] == "train", "reference_date"].max()
    va_min, va_max = wk.loc[wk["split"] == "val", "reference_date"].min(), wk.loc[wk["split"] == "val", "reference_date"].max()
    te_min, te_max = wk.loc[wk["split"] == "test", "reference_date"].min(), wk.loc[wk["split"] == "test", "reference_date"].max()

    ax.axvspan(tr_min, tr_max, color="#dbeafe", alpha=0.35)
    ax.axvspan(tr_max, va_min, color="#fee2e2", alpha=0.7, label="7-Day Embargo Gap (Excluded)")
    ax.axvspan(va_min, va_max, color="#fef3c7", alpha=0.4)
    ax.axvspan(va_max, te_min, color="#fee2e2", alpha=0.7)
    ax.axvspan(te_min, te_max, color="#d1fae5", alpha=0.4)

    ax.set_title("Weekly Total Future 7-Day Withdrawal Volume Across Chronological Splits & Embargo Gaps")
    ax.set_xlabel("Reference Cutoff Date (Weekly Sunday t)")
    ax.set_ylabel("Total Withdrawal Events in (t, t + 7d] Across 40 Districts")
    ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, "07_temporal_weekly_trend_with_splits.png")

    # ------------------------------------------------------------------
    # 08. Temporal: Monthly Volume & Median Reported Amount
    # ------------------------------------------------------------------
    wd["month"] = wd["event_timestamp"].dt.to_period("M").astype(str)
    m_cnt = wd.groupby("month").size()
    m_med = wd.groupby("month")["transaction_amount"].median()

    fig, ax1 = plt.subplots(figsize=(14, 5.4))
    x = np.arange(len(m_cnt))
    ax1.bar(x, m_cnt.values, color="#3b82f6", alpha=0.72, label="Monthly Withdrawal Count")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_cnt.index, rotation=45, ha="right", fontsize=8.5)
    ax1.set_ylabel("Monthly Withdrawal Event Count", color="#1d4ed8")
    ax1.set_title("Monthly Withdrawal Event Volume & Median Reported Transaction Amount (2024–2025)")

    ax2 = ax1.twinx()
    ax2.plot(x, m_med.values / 1000.0, color="#dc2626", marker="s", linewidth=2.0, label="Median Amount (₹ Thousands)")
    ax2.set_ylabel("Median Reported Amount (₹ Thousands)", color="#dc2626")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    _save(fig, "08_temporal_monthly_volume_and_median_amount.png", bottom_pad=0.10)

    # ------------------------------------------------------------------
    # 09. Geographic: State Distribution & District Pareto Concentration Curve
    # ------------------------------------------------------------------
    st_ct = wd["state"].value_counts()
    d_all = wd["district"].value_counts()
    d_cum = d_all.cumsum() / d_all.sum() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fig.suptitle("Geographic Distribution: State Totals & District-Level Concentration Curve", fontsize=13, fontweight="bold")

    axes[0].barh(st_ct.index[::-1], st_ct.values[::-1], color="#0284c7", alpha=0.85)
    axes[0].set_title("Withdrawal Events by State (10 States)")
    axes[0].set_xlabel("Withdrawal Event Count")

    ranks = np.arange(1, len(d_cum) + 1)
    axes[1].plot(ranks, d_cum.values, marker="o", markersize=4, linewidth=2.2, color="#7c3aed", label="Cumulative Share (%)")
    axes[1].plot([1, len(d_cum)], [100 / len(d_cum), 100], linestyle="--", color="#64748b", label="Uniform Reference Line")
    axes[1].axvline(10, color="#dc2626", linestyle=":", linewidth=1.4)
    axes[1].annotate(
        f"Top 10 districts = {d_cum.iloc[9]:.1f}% of events",
        xy=(10, d_cum.iloc[9]),
        xytext=(14, d_cum.iloc[9] - 12),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=9,
        fontweight="bold",
        color="#dc2626",
    )
    axes[1].set_title("District Pareto Concentration Curve (40 Districts)")
    axes[1].set_xlabel("District Rank (Ordered Highest to Lowest Activity)")
    axes[1].set_ylabel("Cumulative % of All Withdrawal Events")
    axes[1].legend(fontsize=8.5)
    _save(fig, "09_geographic_state_and_pareto_concentration.png")

    # ------------------------------------------------------------------
    # 10. Geographic: District Centroid Activity Map (India Bounding Box)
    # ------------------------------------------------------------------
    geo_d = (
        wd.groupby(["district", "state"], as_index=False)
        .agg(
            lat=("geo_latitude", "median"),
            lon=("geo_longitude", "median"),
            events=("record_ref_id", "count"),
            med_amt=("transaction_amount", "median"),
        )
    )
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    sc = ax.scatter(
        geo_d["lon"],
        geo_d["lat"],
        s=geo_d["events"] * 0.22,
        c=geo_d["events"],
        cmap="YlOrRd",
        alpha=0.85,
        edgecolors="#1e293b",
        linewidth=0.7,
    )
    for _, row in geo_d.nlargest(12, "events").iterrows():
        ax.annotate(row["district"], (row["lon"] + 0.25, row["lat"] + 0.15), fontsize=8, fontweight="bold", color="#0f172a")
    cbar = plt.colorbar(sc, ax=ax, shrink=0.78)
    cbar.set_label("Total Withdrawal Events (2024–2025)")
    ax.set_title("District Administrative Centroid Activity Footprint\n(District-Level Precision Only — Not Street/ATM Coordinates)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(68, 92)
    ax.set_ylim(8, 33)
    _save(fig, "10_geographic_district_centroid_activity_map.png")

    # ------------------------------------------------------------------
    # 11. Correlation Matrix Heatmap (Top 18 Modeling Features + Targets — TRAIN ONLY)
    # ------------------------------------------------------------------
    train_df = panel[panel["split"] == "train"].copy()
    top_corr_cols = [
        "count_prev_7d", "count_prev_14d", "count_prev_30d", "lag_2w_count", "lag_3w_count",
        "rolling_mean_7d_4w", "rolling_std_7d_4w", "expanding_area_mean_7d",
        "area_share_of_state_30d", "state_total_prev_7d", "district_rank_in_state_30d",
        "log1p_total_amount_30d", "log1p_median_amount_30d", "unique_banks_30d",
        "top_bank_count_30d", "bank_concentration_hhi_30d", "non_withdrawal_complaint_count_30d",
        "days_since_last_event", "future_7d_withdrawal_count", "high_activity",
    ]
    corr_m = train_df[top_corr_cols].corr()
    fig, ax = plt.subplots(figsize=(13.5, 11))
    sns.heatmap(corr_m, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.4, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Pearson Correlation Matrix of Key Engineered Features & Targets (TRAINING SPLIT ONLY)")
    plt.xticks(rotation=38, ha="right")
    plt.yticks(rotation=0)
    _save(fig, "11_correlation_matrix_train_features.png", bottom_pad=0.05)

    # ------------------------------------------------------------------
    # 12. Train-Only Feature Selection: Top 15 MI for Classification & Regression
    # ------------------------------------------------------------------
    top_cls = pd.DataFrame(fs_report["top_15_classification_by_mi"]).iloc[::-1]
    top_reg = pd.DataFrame(fs_report["top_15_regression_by_mi"]).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle("Train-Only Feature Selection: Top 15 Features by Mutual Information", fontsize=13, fontweight="bold")

    axes[0].barh(top_cls["feature"], top_cls["mi_cls"], color="#2563eb", alpha=0.85)
    axes[0].set_title("Classification Target (high_activity) — Train MI")
    axes[0].set_xlabel("Mutual Information Score (nats)")

    axes[1].barh(top_reg["feature"], top_reg["mi_reg"], color="#059669", alpha=0.85)
    axes[1].set_title("Regression Target (future_7d_withdrawal_count) — Train MI")
    axes[1].set_xlabel("Mutual Information Score (nats)")
    _save(fig, "12_feature_selection_mi_and_fscores_train.png")

    # ------------------------------------------------------------------
    # 13. Target Distributions Across Train / Val / Test Splits
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"Supervised Target Distributions Across Chronological Splits (Frozen τ_train = {tau_train})", fontsize=13, fontweight="bold")

    sp_order = ["train", "val", "test"]
    pos_rates = [panel.loc[panel["split"] == sp, "high_activity"].mean() * 100.0 for sp in sp_order]
    neg_rates = [100.0 - p for p in pos_rates]
    x = np.arange(len(sp_order))
    axes[0].bar(x, neg_rates, color="#94a3b8", label="Class 0 (Normal Activity)")
    axes[0].bar(x, pos_rates, bottom=neg_rates, color="#dc2626", label=f"Class 1 (High Activity ≥ {tau_train}/7d)")
    for i, p in enumerate(pos_rates):
        axes[0].text(i, 100 - p / 2, f"{p:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        axes[0].text(i, (100 - p) / 2, f"{100 - p:.1f}%", ha="center", va="center", color="#0f172a", fontweight="bold", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{sp.upper()}\n(n={int((panel['split']==sp).sum())})" for sp in sp_order])
    axes[0].set_ylabel("Share of District-Week Observations (%)")
    axes[0].set_title("Classification Target (high_activity) Balance by Split")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for sp, col in zip(sp_order, ["#1d4ed8", "#d97706", "#059669"]):
        vals = panel.loc[panel["split"] == sp, "future_7d_withdrawal_count"]
        axes[1].hist(vals, bins=range(0, int(panel["future_7d_withdrawal_count"].max()) + 2),
                     density=True, alpha=0.45, color=col, label=f"{sp.upper()} (mean={vals.mean():.2f})")
    axes[1].axvline(tau_train, color="#dc2626", linestyle="--", linewidth=2.0, label=f"Frozen τ_train = {tau_train}")
    axes[1].set_title("Regression Target (future_7d_withdrawal_count) Density by Split")
    axes[1].set_xlabel("Future 7-Day Withdrawal Event Count (District-Level)")
    axes[1].set_ylabel("Probability Density")
    axes[1].legend(fontsize=8.5)
    _save(fig, "13_target_distributions_across_splits.png")

    print("All 13 Phase 3 EDA visualizations generated successfully.")


if __name__ == "__main__":
    generate_all_visuals()
