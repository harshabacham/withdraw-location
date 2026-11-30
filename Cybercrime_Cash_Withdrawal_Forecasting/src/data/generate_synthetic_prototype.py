"""
generate_synthetic_prototype.py — Transparent Synthetic Indian Cybercrime Metadata Generator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 2)

IMPORTANT ETHICAL & SCIENTIFIC NOTICE:
- This script generates SYNTHETIC prototype data ONLY because real event-level Indian
  cybercrime cash-withdrawal records (NCRP/1930 + bank withdrawal metadata) are legally
  restricted and not publicly downloadable.
- Synthetic records MUST NEVER be presented as real cybercrime data or real-world
  predictive performance.
- All generative assumptions (temporal seasonality, district intensity tiers, bank
  shares, INR amount distributions, reporting lag, non-withdrawal complaint mix, and
  mild raw-data quality imperfections) are explicitly documented below.
- Target labels (high_activity, future_7d_withdrawal_count) are NOT generated here;
  they must be derived strictly from future event counts in Phase 3 without leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SEED = 20260218

# 40 real Indian districts across 10 states with approximate administrative centroids
# (Used strictly as coarse administrative centroids, NEVER as ATM/street coordinates)
DISTRICTS: List[Tuple[str, str, str, float, float, float]] = [
    # (state, district, city, centroid_lat, centroid_lon, base_daily_rate)
    ("Maharashtra", "Mumbai Suburban", "Mumbai", 19.1136, 72.8697, 2.40),
    ("Maharashtra", "Pune", "Pune", 18.5204, 73.8567, 1.85),
    ("Maharashtra", "Thane", "Thane", 19.2183, 72.9781, 1.45),
    ("Maharashtra", "Nagpur", "Nagpur", 21.1458, 79.0882, 0.90),
    ("Karnataka", "Bengaluru Urban", "Bengaluru", 12.9716, 77.5946, 2.55),
    ("Karnataka", "Mysuru", "Mysuru", 12.2958, 76.6394, 0.65),
    ("Karnataka", "Dakshina Kannada", "Mangaluru", 12.9141, 74.8560, 0.55),
    ("Karnataka", "Dharwad", "Hubballi", 15.3647, 75.1240, 0.50),
    ("Telangana", "Hyderabad", "Hyderabad", 17.3850, 78.4867, 2.15),
    ("Telangana", "Rangareddy", "Cyberabad", 17.3616, 78.4747, 1.50),
    ("Telangana", "Medchal-Malkajgiri", "Secunderabad", 17.4875, 78.5476, 1.15),
    ("Telangana", "Warangal", "Warangal", 17.9689, 79.5941, 0.55),
    ("Uttar Pradesh", "Gautam Buddha Nagar", "Noida", 28.5355, 77.3910, 1.95),
    ("Uttar Pradesh", "Ghaziabad", "Ghaziabad", 28.6692, 77.4538, 1.35),
    ("Uttar Pradesh", "Lucknow", "Lucknow", 26.8467, 80.9462, 1.25),
    ("Uttar Pradesh", "Varanasi", "Varanasi", 25.3176, 82.9739, 0.70),
    ("Delhi", "South Delhi", "New Delhi", 28.5245, 77.2066, 1.80),
    ("Delhi", "West Delhi", "New Delhi", 28.6517, 77.1025, 1.40),
    ("Delhi", "North West Delhi", "New Delhi", 28.7041, 77.1025, 1.15),
    ("Delhi", "East Delhi", "New Delhi", 28.6279, 77.2913, 1.00),
    ("Haryana", "Gurugram", "Gurugram", 28.4595, 77.0266, 1.75),
    ("Haryana", "Faridabad", "Faridabad", 28.4089, 77.3178, 1.15),
    ("Haryana", "Nuh", "Nuh", 28.1030, 77.0017, 1.30),
    ("Haryana", "Panipat", "Panipat", 29.3909, 76.9635, 0.55),
    ("Rajasthan", "Jaipur", "Jaipur", 26.9124, 75.7873, 1.50),
    ("Rajasthan", "Bharatpur", "Bharatpur", 27.2152, 77.5030, 1.20),
    ("Rajasthan", "Alwar", "Alwar", 27.5530, 76.6346, 0.95),
    ("Rajasthan", "Jodhpur", "Jodhpur", 26.2389, 73.0243, 0.60),
    ("Jharkhand", "Jamtara", "Jamtara", 23.9628, 86.8017, 1.25),
    ("Jharkhand", "Deoghar", "Deoghar", 24.4852, 86.6948, 1.05),
    ("Jharkhand", "Ranchi", "Ranchi", 23.3441, 85.3096, 0.85),
    ("Jharkhand", "Dhanbad", "Dhanbad", 23.7957, 86.4304, 0.70),
    ("Tamil Nadu", "Chennai", "Chennai", 13.0827, 80.2707, 1.65),
    ("Tamil Nadu", "Coimbatore", "Coimbatore", 11.0168, 76.9558, 0.85),
    ("Tamil Nadu", "Madurai", "Madurai", 9.9252, 78.1198, 0.55),
    ("Tamil Nadu", "Tiruchirappalli", "Tiruchirappalli", 10.7905, 78.7047, 0.45),
    ("West Bengal", "Kolkata", "Kolkata", 22.5726, 88.3639, 1.60),
    ("West Bengal", "North 24 Parganas", "Barasat", 22.7200, 88.4800, 1.05),
    ("West Bengal", "Howrah", "Howrah", 22.5958, 88.2636, 0.80),
    ("West Bengal", "Paschim Bardhaman", "Asansol", 23.6889, 86.9661, 0.65),
]

BANKS: List[Tuple[str, str, float]] = [
    ("State Bank of India", "Public Sector", 0.24),
    ("Punjab National Bank", "Public Sector", 0.10),
    ("Bank of Baroda", "Public Sector", 0.08),
    ("Canara Bank", "Public Sector", 0.07),
    ("HDFC Bank", "Private Sector", 0.14),
    ("ICICI Bank", "Private Sector", 0.11),
    ("Axis Bank", "Private Sector", 0.08),
    ("Kotak Mahindra Bank", "Private Sector", 0.05),
    ("India Post Payments Bank", "Payment Bank", 0.05),
    ("Airtel Payments Bank", "Payment Bank", 0.04),
    ("Regional Cooperative Bank", "Cooperative/RRB", 0.04),
]

EVENT_CATEGORIES: List[Tuple[str, bool, str, float]] = [
    # (event_category, is_withdrawal_related, withdrawal_channel, prob)
    ("ATM Cash Withdrawal", True, "ATM", 0.34),
    ("AePS / BC Cash-Out", True, "AePS/BC", 0.20),
    ("Mule Account Cash-Out", True, "Mule Cash-Out", 0.17),
    ("Branch Cash Withdrawal", True, "Branch Counter", 0.09),
    ("UPI Digital Transfer (Non-Cash)", False, "Digital Only", 0.13),
    ("Phishing Attempt (No Withdrawal)", False, "None", 0.07),
]

FRAUD_TYPOLOGIES = [
    ("UPI / QR Fraud", 0.26),
    ("Fake Investment / Trading App", 0.22),
    ("KYC / Bank Impersonation", 0.19),
    ("Card Skimming / Cloned ATM", 0.14),
    ("Digital Arrest / Law Enforcement Scam", 0.11),
    ("Job / Task Scam", 0.08),
]


def generate_synthetic_dataset(output_dir: Path, metadata_dir: Path) -> Path:
    """Generate a reproducible 24-month synthetic Indian cybercrime metadata CSV."""
    rng = np.random.default_rng(SEED)

    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n_days = len(dates)
    n_districts = len(DISTRICTS)

    # Simulate mildly persistent AR(1)-style log-intensity per district + calendar seasonality
    # Plus occasional temporary localized bursts (realistic non-homogeneous Poisson process)
    latent = np.zeros((n_districts, n_days), dtype=float)
    phi = 0.78  # temporal autocorrelation factor
    sigma = 0.24
    for d in range(n_districts):
        eps = rng.normal(0.0, sigma, size=n_days)
        for t in range(1, n_days):
            latent[d, t] = phi * latent[d, t - 1] + eps[t]
        # Add 2-3 random localized 10-to-21 day operational wave episodes per district
        n_waves = int(rng.integers(2, 4))
        for _ in range(n_waves):
            start = int(rng.integers(15, n_days - 25))
            dur = int(rng.integers(10, 22))
            amp = float(rng.uniform(0.35, 0.75))
            latent[d, start : start + dur] += amp

    # Calendar multipliers: mild weekend shift, month-end salary cycle, Oct-Nov festive uptick
    dow = dates.day_of_week.to_numpy()
    month = dates.month.to_numpy()
    day = dates.day.to_numpy()
    cal_mult = (
        1.0
        + np.where(dow >= 5, 0.14, 0.0)
        + np.where((day >= 27) | (day <= 4), 0.10, 0.0)
        + np.where(np.isin(month, [10, 11, 3]), 0.12, 0.0)
        + np.linspace(0.0, 0.12, n_days)  # gentle reporting growth over 2 years
    )

    bank_names = [b[0] for b in BANKS]
    bank_cats = {b[0]: b[1] for b in BANKS}
    bank_probs = np.array([b[2] for b in BANKS], dtype=float)
    bank_probs /= bank_probs.sum()

    cat_names = [c[0] for c in EVENT_CATEGORIES]
    cat_is_wd = {c[0]: c[1] for c in EVENT_CATEGORIES}
    cat_chan = {c[0]: c[2] for c in EVENT_CATEGORIES}
    cat_probs = np.array([c[3] for c in EVENT_CATEGORIES], dtype=float)

    typo_names = [t[0] for t in FRAUD_TYPOLOGIES]
    typo_probs = np.array([t[1] for t in FRAUD_TYPOLOGIES], dtype=float)

    # Diurnal hour probability weights (peaking late morning through evening)
    hour_weights = np.array([
        0.015, 0.012, 0.010, 0.010, 0.012, 0.018,
        0.028, 0.038, 0.048, 0.058, 0.068, 0.072,
        0.068, 0.064, 0.060, 0.062, 0.065, 0.068,
        0.066, 0.058, 0.044, 0.028, 0.016, 0.012,
    ])
    hour_weights /= hour_weights.sum()

    rows: List[Dict[str, object]] = []
    rec_counter = 100001

    for d_idx, (state, district, city, clat, clon, base_rate) in enumerate(DISTRICTS):
        # Slight district-specific bank preference tilt
        local_bank_p = bank_probs * rng.uniform(0.75, 1.35, size=len(bank_probs))
        local_bank_p /= local_bank_p.sum()

        rates = np.clip(base_rate * cal_mult * np.exp(np.clip(latent[d_idx], -1.2, 1.4)), 0.05, 18.0)
        daily_counts = rng.poisson(rates)

        for t_idx, count in enumerate(daily_counts):
            if count == 0:
                continue
            base_day = dates[t_idx]
            hours = rng.choice(24, size=count, p=hour_weights)
            mins = rng.integers(0, 60, size=count)
            secs = rng.integers(0, 60, size=count)
            chosen_cats = rng.choice(cat_names, size=count, p=cat_probs)
            chosen_banks = rng.choice(bank_names, size=count, p=local_bank_p)
            chosen_typos = rng.choice(typo_names, size=count, p=typo_probs)
            lag_hours = rng.exponential(scale=18.0, size=count).clip(0.25, 240.0)

            for k in range(count):
                ev_ts = base_day + pd.Timedelta(hours=int(hours[k]), minutes=int(mins[k]), seconds=int(secs[k]))
                rep_ts = ev_ts + pd.Timedelta(hours=float(lag_hours[k]))
                ecat = str(chosen_cats[k])
                is_wd = bool(cat_is_wd[ecat])
                chan = cat_chan[ecat]
                bname = str(chosen_banks[k])
                bcat = bank_cats[bname]

                # Realistic log-normal INR amounts conditioned loosely on channel
                if chan == "ATM":
                    amt = float(np.round(rng.lognormal(mean=9.75, sigma=0.72), 2))  # median ~₹17k
                elif chan == "AePS/BC":
                    amt = float(np.round(rng.lognormal(mean=9.05, sigma=0.58), 2))  # median ~₹8.5k
                elif chan in ("Branch Counter", "Mule Cash-Out"):
                    amt = float(np.round(rng.lognormal(mean=10.95, sigma=0.88), 2))  # median ~₹57k
                elif chan == "Digital Only":
                    amt = float(np.round(rng.lognormal(mean=10.35, sigma=1.05), 2))
                else:
                    amt = 0.0

                # Explicit location_type distinction
                if is_wd:
                    loc_type = str(
                        rng.choice(
                            ["synthetic_reported_withdrawal_location", "synthetic_reported_transaction_location"],
                            p=[0.84, 0.16],
                        )
                    )
                else:
                    loc_type = "synthetic_complaint_location"

                rows.append({
                    "record_ref_id": f"SYN-{rec_counter}",
                    "event_timestamp": ev_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "complaint_reported_timestamp": rep_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "state": state,
                    "district": district,
                    "city": city,
                    "geo_latitude": clat,
                    "geo_longitude": clon,
                    "location_type": loc_type,
                    "event_category": ecat,
                    "is_withdrawal_related": is_wd,
                    "withdrawal_channel": chan,
                    "fraud_typology": str(chosen_typos[k]),
                    "bank_name": bname,
                    "bank_category": bcat,
                    "transaction_amount": amt,
                    "is_synthetic_record": True,
                })
                rec_counter += 1

    df = pd.DataFrame(rows)

    # Inject realistic, documented, small-rate raw data quality imperfections
    # so Phase 2 quality auditing detects real-world metadata defects cleanly (NOT cleaned here!)
    n = len(df)
    # 1. Missing values: ~3.5% bank_name, ~2.0% transaction_amount, ~1.8% city, ~1.2% geo_coords, ~2.5% reported_ts
    df.loc[rng.choice(n, size=int(0.035 * n), replace=False), ["bank_name", "bank_category"]] = np.nan
    df.loc[rng.choice(n, size=int(0.020 * n), replace=False), "transaction_amount"] = np.nan
    df.loc[rng.choice(n, size=int(0.018 * n), replace=False), "city"] = np.nan
    miss_geo_idx = rng.choice(n, size=int(0.012 * n), replace=False)
    df.loc[miss_geo_idx, ["geo_latitude", "geo_longitude"]] = np.nan
    df.loc[rng.choice(n, size=int(0.025 * n), replace=False), "complaint_reported_timestamp"] = np.nan

    # 2. Minor string casing/whitespace variants (~1.5% district, ~2% bank_name)
    ws_dist_idx = rng.choice(n, size=int(0.015 * n), replace=False)
    df.loc[ws_dist_idx, "district"] = " " + df.loc[ws_dist_idx, "district"].astype(str).str.lower() + " "
    valid_bank_idx = df["bank_name"].dropna().index.to_numpy()
    ws_bank_idx = rng.choice(valid_bank_idx, size=int(0.020 * len(valid_bank_idx)), replace=False)
    df.loc[ws_bank_idx, "bank_name"] = df.loc[ws_bank_idx, "bank_name"].astype(str).str.upper()

    # 3. Tiny documented fraction of invalid records (14 negative amounts, 12 inverted timestamps)
    neg_idx = rng.choice(df["transaction_amount"].dropna().index.to_numpy(), size=14, replace=False)
    df.loc[neg_idx, "transaction_amount"] = -np.abs(df.loc[neg_idx, "transaction_amount"])

    valid_rep_idx = df["complaint_reported_timestamp"].dropna().index.to_numpy()
    inv_idx = rng.choice(valid_rep_idx, size=12, replace=False)
    df.loc[inv_idx, "complaint_reported_timestamp"] = (
        pd.to_datetime(df.loc[inv_idx, "event_timestamp"]) - pd.Timedelta(hours=6)
    ).dt.strftime("%Y-%m-%d %H:%M:%S")

    # 4. Small exact duplicate batch (~0.4% exact duplicate rows simulating re-uploaded portal exports)
    dup_rows = df.sample(n=int(0.004 * n), random_state=SEED)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Sort chronologically by event_timestamp
    df = df.sort_values("event_timestamp", kind="mergesort").reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "synthetic_india_cybercrime_withdrawals_2024_2025.csv"
    df.to_csv(csv_path, index=False)

    meta = {
        "dataset_name": "Synthetic Indian Cybercrime Cash-Withdrawal Metadata Prototype (2024-2025)",
        "file_path": str(csv_path),
        "is_synthetic": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "date_range": ["2024-01-01", "2025-12-31"],
        "states_count": len(set(d[0] for d in DISTRICTS)),
        "districts_count": len(DISTRICTS),
        "purpose": "Software pipeline testing, Phase 2 inspection validation, and end-to-end SIH26184 prototype development ONLY. Not real cybercrime records.",
        "injected_quality_imperfections_documented": {
            "missing_bank_pct": 3.5,
            "missing_amount_pct": 2.0,
            "missing_city_pct": 1.8,
            "missing_coords_pct": 1.2,
            "missing_reported_ts_pct": 2.5,
            "district_case_whitespace_variants_pct": 1.5,
            "bank_uppercase_variants_pct": 2.0,
            "negative_amount_anomalies": 14,
            "reported_before_event_anomalies": 12,
            "exact_duplicate_rows_pct": 0.4,
        },
        "target_labels_present": False,
        "note": "No supervised target labels are generated here; future_7d_withdrawal_count and high_activity must be computed chronologically in Phase 3.",
    }
    (metadata_dir / "synthetic_dataset_provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return csv_path


if __name__ == "__main__":
    root = Path("Cybercrime_Cash_Withdrawal_Forecasting")
    out = generate_synthetic_dataset(root / "data/raw/synthetic", root / "data/metadata")
    print(f"Generated synthetic prototype dataset: {out}")
