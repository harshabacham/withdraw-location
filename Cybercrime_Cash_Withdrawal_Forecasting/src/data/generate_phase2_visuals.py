"""
generate_phase2_visuals.py — Phase 2 Initial Exploratory Visualizations
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Generates clear, conservatively labeled initial exploration charts into
outputs/phase_2/visualizations/. Every figure explicitly states whether it depicts
REAL OBSERVED DATA or SYNTHETIC PROTOTYPE DATA.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_synthetic_overview(synth_csv: Path, out_dir: Path) -> None:
    """Create initial inspection visualizations for the synthetic Indian prototype dataset."""
    df = pd.read_csv(synth_csv, low_memory=False)
    df["event_dt"] = pd.to_datetime(df["event_timestamp"], errors="coerce")
    tag = "[SYNTHETIC PROTOTYPE DATA — NOT REAL CYBERCRIME RECORDS]"

    # 1. Records Over Time (Weekly)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    weekly_all = df.set_index("event_dt").resample("W").size()
    weekly_wd = df[df["is_withdrawal_related"] == True].set_index("event_dt").resample("W").size()
    ax.plot(weekly_all.index, weekly_all.values, label="All Synthetic Complaint Records", linewidth=1.8, color="#3b82f6")
    ax.plot(weekly_wd.index, weekly_wd.values, label="Withdrawal-Related Records Only", linewidth=1.8, color="#dc2626")
    ax.set_title(f"Weekly Record Volume Over Time (2024–2025)\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Weekly Record Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "01_synthetic_records_over_time.png", dpi=150)
    plt.close(fig)

    # 2. Records by State
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    state_counts = df["state"].value_counts()
    sns.barplot(x=state_counts.values, y=state_counts.index, ax=ax, color="#2563eb")
    ax.set_title(f"Records by State\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Record Count")
    ax.set_ylabel("State")
    fig.tight_layout()
    fig.savefig(out_dir / "02_synthetic_records_by_state.png", dpi=150)
    plt.close(fig)

    # 3. Top 15 Districts (showing raw uncleaned string grouping vs trimmed)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    top_dist = df["district"].astype(str).str.strip().str.title().value_counts().head(15)
    sns.barplot(x=top_dist.values, y=top_dist.index, ax=ax, color="#0d9488")
    ax.set_title(f"Top 15 Districts by Record Count (Case/Space Normalized Preview)\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Record Count")
    ax.set_ylabel("District")
    fig.tight_layout()
    fig.savefig(out_dir / "03_synthetic_top15_districts.png", dpi=150)
    plt.close(fig)

    # 4. Transaction Amount Distribution (Positive values, log10 scale)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    pos_amt = df["transaction_amount"].dropna()
    pos_amt = pos_amt[pos_amt > 0]
    sns.histplot(np.log10(pos_amt), bins=45, kde=True, ax=ax, color="#7c3aed")
    ax.set_title(f"Positive Transaction Amount Distribution (log10 INR)\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("log10(Transaction Amount in INR)  [e.g., 4 = ₹10,000, 5 = ₹1,00,000]")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(out_dir / "04_synthetic_amount_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Records by Bank (normalized case preview)
    fig, ax = plt.subplots(figsize=(10, 5.0))
    bank_counts = df["bank_name"].dropna().astype(str).str.strip().str.title().value_counts()
    sns.barplot(x=bank_counts.values, y=bank_counts.index, ax=ax, color="#ea580c")
    ax.set_title(f"Records by Bank (Non-Null, Case-Normalized Preview)\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Record Count")
    ax.set_ylabel("Bank Name")
    fig.tight_layout()
    fig.savefig(out_dir / "05_synthetic_records_by_bank.png", dpi=150)
    plt.close(fig)

    # 6. Records by Event / Transaction Category
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    cat_counts = df["event_category"].value_counts()
    colors = ["#dc2626" if "Non-Cash" not in c and "No Withdrawal" not in c else "#64748b" for c in cat_counts.index]
    ax.barh(cat_counts.index[::-1], cat_counts.values[::-1], color=colors[::-1])
    ax.set_title(f"Records by Event Category (Red = Withdrawal-Related, Grey = Non-Withdrawal)\n{tag}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Record Count")
    fig.tight_layout()
    fig.savefig(out_dir / "06_synthetic_records_by_category.png", dpi=150)
    plt.close(fig)

    # 7. Missing Values by Column
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    miss_pct = (df.isna().sum() / len(df) * 100.0).sort_values(ascending=True)
    miss_pct = miss_pct[miss_pct > 0]
    ax.barh(miss_pct.index, miss_pct.values, color="#e11d48")
    ax.set_title(f"Missing Value Percentage by Column (Columns with >0% Missing)\n{tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Missing %")
    fig.tight_layout()
    fig.savefig(out_dir / "07_synthetic_missing_values.png", dpi=150)
    plt.close(fig)

    # 8. Geographic Coverage (Administrative District Centroid Scatter)
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    geo_agg = (
        df.dropna(subset=["geo_latitude", "geo_longitude"])
        .groupby(["state", "geo_latitude", "geo_longitude"], as_index=False)
        .size()
    )
    scatter = ax.scatter(
        geo_agg["geo_longitude"],
        geo_agg["geo_latitude"],
        s=geo_agg["size"] * 0.18,
        c=geo_agg["size"],
        cmap="YlOrRd",
        alpha=0.82,
        edgecolors="#1e293b",
        linewidth=0.6,
    )
    plt.colorbar(scatter, ax=ax, label="24-Month Synthetic Record Count")
    ax.set_title(f"Geographic Coverage (40 Indian District Centroids)\n{tag}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(68, 92)
    ax.set_ylim(8, 32)
    fig.tight_layout()
    fig.savefig(out_dir / "08_synthetic_geographic_coverage.png", dpi=150)
    plt.close(fig)


def plot_real_chicago_reference(chicago_csv: Path, out_dir: Path) -> None:
    """Create initial inspection visualizations for the real public Chicago Deceptive Practice reference."""
    df = pd.read_csv(chicago_csv, low_memory=False)
    df["dt"] = pd.to_datetime(df["date"], errors="coerce")
    tag = "[REAL PUBLIC DATA — CHICAGO POLICE 'DECEPTIVE PRACTICE' 2023–2024 (NON-INDIAN REFERENCE)]"

    # 1. Weekly volume over time
    fig, ax = plt.subplots(figsize=(11, 4.5))
    weekly = df.set_index("dt").resample("W").size()
    ax.plot(weekly.index, weekly.values, color="#0f766e", linewidth=1.8)
    ax.set_title(f"Weekly 'Deceptive Practice' Reported Incidents (2023–2024)\n{tag}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Weekly Incident Count")
    fig.tight_layout()
    fig.savefig(out_dir / "09_real_chicago_weekly_trend.png", dpi=150)
    plt.close(fig)

    # 2. Top 12 Police Districts & Top Location Descriptions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    top_dist = df["district"].dropna().astype(int).astype(str).value_counts().head(12)
    sns.barplot(x=top_dist.values, y=top_dist.index, ax=axes[0], color="#1d4ed8")
    axes[0].set_title("Top 12 Police Districts (Real Data)")
    axes[0].set_xlabel("Reported Incident Count")
    axes[0].set_ylabel("Chicago Police District")

    top_loc = df["location_description"].fillna("MISSING").value_counts().head(10)
    sns.barplot(x=top_loc.values, y=top_loc.index, ax=axes[1], color="#b45309")
    axes[1].set_title("Top 10 Location Descriptions (Real Data)")
    axes[1].set_xlabel("Reported Incident Count")
    axes[1].set_ylabel("")

    fig.suptitle(f"Chicago Deceptive Practice Geographic & Location Breakdown\n{tag}", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "10_real_chicago_district_and_location.png", dpi=150)
    plt.close(fig)

    # 3. Missing values in real Chicago data
    fig, ax = plt.subplots(figsize=(9, 4.2))
    miss_pct = (df.isna().sum() / len(df) * 100.0).sort_values(ascending=True)
    miss_pct = miss_pct[miss_pct > 0]
    if not miss_pct.empty:
        ax.barh(miss_pct.index, miss_pct.values, color="#be123c")
    ax.set_title(f"Missing Value Percentage by Column (Columns >0% Missing)\n{tag}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Missing %")
    fig.tight_layout()
    fig.savefig(out_dir / "11_real_chicago_missing_values.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path("Cybercrime_Cash_Withdrawal_Forecasting")
    out_dir = root / "outputs/phase_2/visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_csv = root / "data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv"
    real_csv = root / "data/raw/real/chicago_deceptive_practice_2023_2024.csv"

    if synth_csv.exists():
        plot_synthetic_overview(synth_csv, out_dir)
    if real_csv.exists():
        plot_real_chicago_reference(real_csv, out_dir)
    print(f"Generated Phase 2 visualizations in: {out_dir}")
