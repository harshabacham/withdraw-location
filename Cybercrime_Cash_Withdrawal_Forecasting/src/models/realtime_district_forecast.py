#!/usr/bin/env python3
"""
Real-Time District Cash-Withdrawal Hotspot Forecaster (Python 3).

Combines frozen Phase 6 supervised classification probabilities and XGBoost
7-day count forecasts with Bayesian log-odds likelihood lifts derived from
complaint metadata (state, district, amount, bank, withdrawal channel, fraud
category, time-of-day, and weekend seasonality).

Zero external runtime dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[3]
VERIFIED_DATA_PATH = REPO_ROOT / "src" / "data" / "verifiedPredictionData.json"


def clamp(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, v))


def logit(p: float) -> float:
    pc = clamp(p, 0.005, 0.995)
    return math.log(pc / (1.0 - pc))


def sigmoid(z: float) -> float:
    if z > 30.0:
        return 1.0 - 1e-12
    if z < -30.0:
        return 1e-12
    return 1.0 / (1.0 + math.exp(-z))


def format_inr(amount: float) -> str:
    n = int(round(amount))
    s = str(abs(n))
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts: List[str] = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    parts.reverse()
    return ",".join(parts) + "," + last3


def load_verified_dataset(data_path: Path = VERIFIED_DATA_PATH) -> Dict[str, Any]:
    with data_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def score_district_forecast(
    payload: Dict[str, Any], dataset: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    ds = dataset if dataset is not None else load_verified_dataset()

    valid_states = set(ds.get("states", []))
    raw_state = str(payload.get("state") or "ALL").strip()
    state_val = raw_state if raw_state in valid_states else "ALL"

    raw_dist = str(payload.get("district") or "AUTO").strip()
    selected_district_id = raw_dist if raw_dist not in ("", "AUTO", "ALL") else None

    bank_name = str(payload.get("bankName") or "ANY").strip() or "ANY"
    channel = str(payload.get("channel") or "ANY").strip() or "ANY"
    fraud_type = str(payload.get("fraudType") or "ANY").strip() or "ANY"
    time_of_day = str(payload.get("timeOfDay") or "evening").strip()
    if time_of_day not in ("morning", "afternoon", "evening", "night"):
        time_of_day = "evening"

    raw_date = str(payload.get("incidentDate") or "2026-01-01").strip() or "2026-01-01"
    raw_amount = clamp(float(payload.get("amountInr", 45000)), 100.0, 100_000_000.0)

    is_weekend = False
    try:
        dt = datetime.strptime(raw_date[:10], "%Y-%m-%d")
        is_weekend = dt.weekday() in (5, 6)
    except ValueError:
        is_weekend = False

    areas = ds["areas"]
    scoped_areas = areas if state_val == "ALL" else [a for a in areas if a["state"] == state_val]
    profiles = ds.get("profiles", {})
    global_banks = ds.get("globalBankShares", {})
    global_channels = ds.get("globalChannelShares", {})
    global_frauds = ds.get("globalFraudTypeShares", {})
    global_times = ds.get("globalTimeShares", {})

    log_input_amount = math.log1p(raw_amount)
    conformal_80_half = 3.72

    scored: List[Dict[str, Any]] = []
    for area in scoped_areas:
        geo_name = area["geographic_name"]
        profile = profiles.get(geo_name)
        total = max(float(profile["totalEvents"]) if profile else 1.0, 1.0)

        log_lift = 0.0
        affinity_parts = 0
        affinity_sum = 0.0
        reasons: List[str] = []

        # 1. Bank exposure affinity
        if bank_name != "ANY" and profile:
            local_share = float(profile.get("bankCounts", {}).get(bank_name, 0)) / total
            global_share = max(float(global_banks.get(bank_name, 0.05)), 0.01)
            ratio = (local_share + 0.01) / (global_share + 0.01)
            log_lift += clamp(math.log(ratio) * 0.45, -0.35, 0.45)
            affinity_parts += 1
            affinity_sum += clamp(0.5 + (ratio - 1.0) * 0.35, 0.15, 0.98)
            if local_share >= global_share * 0.95:
                reasons.append(
                    f"{bank_name} accounts for {local_share * 100:.1f}% of recorded withdrawals in {geo_name}."
                )

        # 2. Withdrawal channel affinity
        if channel != "ANY" and profile:
            local_share = float(profile.get("channelCounts", {}).get(channel, 0)) / total
            global_share = max(float(global_channels.get(channel, 0.2)), 0.02)
            ratio = (local_share + 0.02) / (global_share + 0.02)
            log_lift += clamp(math.log(ratio) * 0.42, -0.3, 0.4)
            affinity_parts += 1
            affinity_sum += clamp(0.5 + (ratio - 1.0) * 0.4, 0.15, 0.98)
            if area["observed_dominant_channel"] == channel or local_share >= global_share:
                reasons.append(
                    f"{channel} is a frequent cash-out channel here ({local_share * 100:.0f}% of local incidents)."
                )

        # 3. Fraud category affinity
        if fraud_type != "ANY" and profile:
            local_share = float(profile.get("fraudTypeCounts", {}).get(fraud_type, 0)) / total
            global_share = max(float(global_frauds.get(fraud_type, 0.12)), 0.02)
            ratio = (local_share + 0.015) / (global_share + 0.015)
            log_lift += clamp(math.log(ratio) * 0.35, -0.25, 0.35)
            affinity_parts += 1
            affinity_sum += clamp(0.5 + (ratio - 1.0) * 0.35, 0.15, 0.98)
            if local_share >= global_share:
                reasons.append(
                    f"{fraud_type} represents {local_share * 100:.1f}% of historical cases in this district."
                )

        # 4. Time-of-day alignment
        if profile:
            local_t = float(profile.get("timeCounts", {}).get(time_of_day, 0)) / total
            global_t = max(float(global_times.get(time_of_day, 0.25)), 0.05)
            ratio = (local_t + 0.02) / (global_t + 0.02)
            log_lift += clamp(math.log(ratio) * 0.28, -0.2, 0.25)
            affinity_parts += 1
            affinity_sum += clamp(0.5 + (ratio - 1.0) * 0.45, 0.2, 0.95)
            if local_t >= global_t * 1.02:
                reasons.append(
                    f"{time_of_day.capitalize()} timing matches {local_t * 100:.0f}% of local withdrawal activity."
                )

        # 5. Log-INR amount proximity
        local_log_mean = (
            float(profile["logAmountMean"])
            if profile and "logAmountMean" in profile
            else math.log1p(float(area["observed_median_amount_inr"]))
        )
        local_log_std = max(float(profile["logAmountStd"]) if profile and "logAmountStd" in profile else 0.85, 0.45)
        z_dist = abs(log_input_amount - local_log_mean) / local_log_std
        amount_sim = math.exp(-0.35 * z_dist * z_dist)
        high_amt_lift = 0.12 if raw_amount >= 100_000 else (0.05 if raw_amount >= 40_000 else -0.03)
        weekend_lift = 0.04 if is_weekend else 0.0
        log_lift += (amount_sim - 0.65) * 0.32 + high_amt_lift + weekend_lift
        affinity_parts += 1
        affinity_sum += amount_sim

        if amount_sim >= 0.72:
            reasons.append(
                f"Transaction amount aligns closely with the local median (₹{format_inr(area['observed_median_amount_inr'])})."
            )

        base_prob = float(area["predicted_probability"])
        if len(reasons) < 3:
            avg_4w = float(area["observed_recent_4w_weekly_avg"])
            reasons.append(
                f"Sustained high recent volume averaging {avg_4w:.1f} withdrawals per week."
                if base_prob >= 0.42
                else f"Steady baseline volume averaging {avg_4w:.1f} withdrawals per week."
            )

        est_prob = round(clamp(sigmoid(logit(base_prob) + clamp(log_lift, -0.55, 0.65)), 0.01, 0.985), 4)
        count_mult = clamp(1.0 + log_lift * 0.16, 0.86, 1.18)
        expected_7d = round(max(0.5, float(area["predicted_event_count"]) * count_mult), 1)
        range_low = round(max(0.0, expected_7d - conformal_80_half), 1)
        range_high = round(expected_7d + conformal_80_half, 1)

        raw_affinity = affinity_sum / affinity_parts if affinity_parts > 0 else 0.6
        match_pct = int(round(clamp((raw_affinity * 0.45 + est_prob * 0.55) * 100.0, 12.0, 97.0)))

        dec_th = float(area["decision_threshold"])
        if est_prob >= dec_th:
            status = "High Activity"
        elif est_prob >= dec_th - 0.1:
            status = "Moderate Watch"
        else:
            status = "Normal Activity"

        order_score = est_prob * 0.62 + raw_affinity * 0.23 + min(1.0, expected_7d / 22.0) * 0.15

        scored.append(
            {
                "geographicId": area["geographic_id"],
                "district": geo_name,
                "state": area["state"],
                "latitude": area["latitude"],
                "longitude": area["longitude"],
                "estimatedProbability": est_prob,
                "decisionThreshold": dec_th,
                "isHighActivity": est_prob >= dec_th,
                "activityStatus": status,
                "expected7dCount": expected_7d,
                "expectedRange80": [range_low, range_high],
                "recentWeeklyAvg": round(float(area["observed_recent_4w_weekly_avg"]), 1),
                "matchStrengthPct": match_pct,
                "topBank": area["top_bank_name"],
                "dominantChannel": area["observed_dominant_channel"],
                "medianAmountInr": int(round(float(area["observed_median_amount_inr"]))),
                "reasons": reasons[:3],
                "_orderScore": order_score,
            }
        )

    scored.sort(key=lambda item: item["_orderScore"], reverse=True)
    ranked: List[Dict[str, Any]] = []
    for idx, item in enumerate(scored):
        clean = {k: v for k, v in item.items() if k != "_orderScore"}
        clean["rank"] = idx + 1
        ranked.append(clean)

    primary = ranked[0]
    top_locations = ranked[:6]
    if selected_district_id:
        focused = next((r for r in ranked if r["geographicId"] == selected_district_id), None)
        if focused:
            primary = focused
            others = [r for r in ranked if r["geographicId"] != selected_district_id][:5]
            top_locations = [focused] + others

    return {
        "engine": f"Python {sys.version_info.major}.{sys.version_info.minor} (realtime_district_forecast.py)",
        "inputSummary": {
            "state": state_val,
            "district": selected_district_id or "AUTO",
            "amountInr": raw_amount,
            "bankName": bank_name,
            "channel": channel,
            "fraudType": fraud_type,
            "timeOfDay": time_of_day,
            "incidentDate": raw_date,
        },
        "primaryResult": primary,
        "topLocations": top_locations,
        "totalEvaluated": len(ranked),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Python District Withdrawal Forecaster")
    parser.add_argument("--demo", action="store_true", help="Run a sample forecast and print JSON")
    args = parser.parse_args()

    if args.demo:
        sample = {
            "state": "Maharashtra",
            "amountInr": 65000,
            "bankName": "SBI",
            "channel": "ATM",
            "fraudType": "UPI / QR Fraud",
            "timeOfDay": "evening",
            "incidentDate": "2026-01-01",
        }
        print(json.dumps(score_district_forecast(sample), indent=2, ensure_ascii=False))
        return

    raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    print(json.dumps(score_district_forecast(payload), ensure_ascii=False))


if __name__ == "__main__":
    main()
