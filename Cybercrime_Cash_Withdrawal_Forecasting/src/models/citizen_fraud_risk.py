#!/usr/bin/env python3
"""
Real-Time Citizen Scam & Transaction Fraud Risk Classifier (Python 3).

Runs calibrated additive logistic regression scoring over reported scam vectors,
behavioral warning signals, payment channel liquidity, log-INR exposure, and
time-of-day risk, and generates Golden-Hour 1930 bank-lien recovery guidance.

Zero external runtime dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import sys
import time
from typing import Any, Dict, List, Optional


RED_FLAG_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "shared_otp_pin": {
        "label": "Asked for OTP, UPI PIN, or CVV",
        "helper": "No bank, police officer, or merchant ever needs your OTP or PIN to receive money.",
        "weight": 1.75,
    },
    "screen_share_app": {
        "label": "Asked to install AnyDesk, QuickSupport, or APK",
        "helper": "Remote-access apps let scammers mirror banking SMS and approve transfers silently.",
        "weight": 1.65,
    },
    "qr_to_receive": {
        "label": "Asked to scan a QR code or approve a collect request to receive money",
        "helper": "Scanning a UPI QR or entering your UPI PIN only debits money—it never credits.",
        "weight": 1.55,
    },
    "urgent_threat": {
        "label": "Threatened with arrest, SIM block, or account freeze within minutes",
        "helper": "Manufactured panic is the hallmark of Digital Arrest and fake KYC extortion.",
        "weight": 1.35,
    },
    "unverified_high_return": {
        "label": "Promised guaranteed daily returns, Telegram tasks, or VIP trading tips",
        "helper": "Prepaid task and fake stock-app groups siphon funds into layered mule accounts.",
        "weight": 1.15,
    },
    "new_payee_large_amount": {
        "label": "First-time unknown recipient with urgent transfer pressure",
        "helper": "New unverified beneficiaries carry elevated mule-account cash-out exposure.",
        "weight": 0.72,
    },
    "off_platform_link": {
        "label": "Sent shortened payment link via SMS, WhatsApp, or social DM",
        "helper": "Phishing links spoof official bank, electricity bill, or courier portals.",
        "weight": 0.85,
    },
}

SCAM_PATTERN_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "Normal Personal / Merchant Transfer": {
        "delta": -1.15,
        "note": "Routine personal or verified merchant payment carries a low baseline scam prior.",
        "forecast_category": "ANY",
    },
    "Unknown Caller / Impersonation": {
        "delta": 0.65,
        "note": "Unverified inbound calls requesting payment are a primary social-engineering vector.",
        "forecast_category": "Phishing / Credential Theft",
    },
    "Fake KYC / Bank Update": {
        "delta": 1.05,
        "note": "Banks never block accounts via informal links or ask customers to transfer verification funds.",
        "forecast_category": "KYC / Bank Impersonation",
    },
    "UPI Collect / QR Scan to Receive": {
        "delta": 1.25,
        "note": "UPI collect requests and QR scans debit the payer account; scammers exploit reverse-flow confusion.",
        "forecast_category": "UPI / QR Fraud",
    },
    "Part-Time Job / Task Scam": {
        "delta": 1.15,
        "note": "Prepaid rating/review tasks escalate deposits before locking withdrawals.",
        "forecast_category": "Investment / Loan Scam",
    },
    "Stock / Crypto Investment Group": {
        "delta": 1.20,
        "note": "Unregistered trading apps and WhatsApp/Telegram groups show high average loss per complaint.",
        "forecast_category": "Investment / Loan Scam",
    },
    "OTP / Screen-Share Request": {
        "delta": 1.45,
        "note": "Combining screen sharing with OTP capture enables rapid unauthorized account drain.",
        "forecast_category": "KYC / Bank Impersonation",
    },
    "Digital Arrest / Police Threat": {
        "delta": 1.50,
        "note": 'Indian law enforcement never conducts video "digital arrests" or demands verification transfers.',
        "forecast_category": "Phishing / Credential Theft",
    },
}

CHANNEL_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "UPI / QR": {
        "delta": 0.28,
        "note": "Instant UPI settlement enables multi-hop mule transfers within minutes.",
        "forecast_channel": "UPI",
    },
    "IMPS / NEFT": {
        "delta": 0.22,
        "note": "IMPS transfers settle 24x7 and are commonly split across secondary bank accounts.",
        "forecast_channel": "Branch",
    },
    "ATM Cash": {
        "delta": 0.35,
        "note": "Physical ATM cash-out removes funds from banking rails permanently once dispensed.",
        "forecast_channel": "ATM",
    },
    "Debit / Credit Card": {
        "delta": 0.18,
        "note": "Card transactions allow chargeback disputes if reported immediately with card hotlisting.",
        "forecast_channel": "POS",
    },
    "AePS / Biometric": {
        "delta": 0.32,
        "note": "AePS cash-out requires locking Aadhaar biometrics via UIDAI mAadhaar immediately.",
        "forecast_channel": "ATM",
    },
    "Crypto / Wallet": {
        "delta": 0.45,
        "note": "Off-ramp wallets and P2P crypto trades rapidly exit domestic bank freeze visibility.",
        "forecast_channel": "UPI",
    },
}

TIME_WEIGHTS: Dict[str, float] = {
    "morning": -0.06,
    "afternoon": 0.0,
    "evening": 0.14,
    "night": 0.34,
}


def sigmoid(z: float) -> float:
    if z > 30.0:
        return 1.0 - 1e-12
    if z < -30.0:
        return 1e-12
    return 1.0 / (1.0 + math.exp(-z))


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def format_inr(amount: float) -> str:
    """Format integer rupees using Indian grouping (e.g., 1,85,000)."""
    n = int(round(amount))
    s = str(abs(n))
    if len(s) <= 3:
        grouped = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts: List[str] = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        parts.reverse()
        grouped = ",".join(parts) + "," + last3
    return f"-{grouped}" if n < 0 else grouped


def evaluate_citizen_risk(payload: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()

    mode = payload.get("mode", "before_payment")
    if mode not in ("before_payment", "already_sent"):
        mode = "before_payment"

    state = str(payload.get("state") or "Maharashtra").strip()[:60]
    amount = clamp(float(payload.get("amountInr", 10000)), 100.0, 100_000_000.0)
    channel = str(payload.get("channel") or "UPI / QR")
    if channel not in CHANNEL_WEIGHTS:
        channel = "UPI / QR"

    scam_pattern = str(payload.get("scamPattern") or "Unknown Caller / Impersonation")
    if scam_pattern not in SCAM_PATTERN_WEIGHTS:
        scam_pattern = "Unknown Caller / Impersonation"

    time_of_day = str(payload.get("timeOfDay") or "evening")
    if time_of_day not in TIME_WEIGHTS:
        time_of_day = "evening"

    raw_flags = payload.get("redFlags") or []
    red_flags = [f for f in raw_flags if isinstance(f, str) and f in RED_FLAG_WEIGHTS]
    red_flag_set = set(red_flags)

    # Calibrated logistic model (base intercept corresponds to ~14% baseline caution prior)
    log_odds = -1.82
    signals: List[Dict[str, Any]] = []

    # 1. Scam scenario weight
    pat_meta = SCAM_PATTERN_WEIGHTS[scam_pattern]
    pat_delta = float(pat_meta["delta"])
    log_odds += pat_delta
    if pat_delta > 0:
        signals.append(
            {
                "factor": scam_pattern,
                "impact": "High" if pat_delta >= 1.2 else "Medium",
                "logOddsDelta": round(pat_delta, 2),
                "explanation": pat_meta["note"],
            }
        )
    else:
        signals.append(
            {
                "factor": "Standard payment context",
                "impact": "Low",
                "logOddsDelta": round(pat_delta, 2),
                "explanation": pat_meta["note"],
            }
        )

    # 2. Behavioral warning signals
    for flag_id, flag_meta in RED_FLAG_WEIGHTS.items():
        if flag_id in red_flag_set:
            w = float(flag_meta["weight"])
            log_odds += w
            signals.append(
                {
                    "factor": flag_meta["label"],
                    "impact": "High" if w >= 1.3 else ("Medium" if w >= 0.85 else "Low"),
                    "logOddsDelta": round(w, 2),
                    "explanation": flag_meta["helper"],
                }
            )

    # 3. Payment channel liquidity / cash-out velocity
    ch_meta = CHANNEL_WEIGHTS[channel]
    ch_delta = float(ch_meta["delta"])
    log_odds += ch_delta
    if ch_delta >= 0.25:
        signals.append(
            {
                "factor": f"{channel} rapid cash-out risk",
                "impact": "Medium" if ch_delta >= 0.35 else "Low",
                "logOddsDelta": round(ch_delta, 2),
                "explanation": ch_meta["note"],
            }
        )

    # 4. Transaction amount scaling
    if amount >= 200_000:
        amt_delta = 0.58
    elif amount >= 50_000:
        amt_delta = 0.34
    elif amount >= 10_000:
        amt_delta = 0.14
    else:
        amt_delta = 0.0
    log_odds += amt_delta
    if amt_delta > 0:
        signals.append(
            {
                "factor": f"High value transfer (₹{format_inr(amount)})",
                "impact": "High" if amt_delta >= 0.5 else "Medium",
                "logOddsDelta": round(amt_delta, 2),
                "explanation": (
                    "Higher-value transfers are prioritized by mule syndicates for rapid split withdrawals across ATMs and linked accounts."
                    if amount >= 50_000
                    else "Mid-tier transactions are frequently repeated in multiple rapid chunks to evade daily velocity caps."
                ),
            }
        )

    # 5. Off-hours time lift
    t_delta = TIME_WEIGHTS[time_of_day]
    log_odds += t_delta
    if t_delta >= 0.14:
        signals.append(
            {
                "factor": (
                    "Late-night window (12 AM – 6 AM)"
                    if time_of_day == "night"
                    else "Evening window (6 PM – 12 AM)"
                ),
                "impact": "Medium" if time_of_day == "night" else "Low",
                "logOddsDelta": round(t_delta, 2),
                "explanation": "Off-hour transfers delay victim verification and bank branch intervention, raising cash-out probability.",
            }
        )

    risk_prob = round(clamp(sigmoid(log_odds), 0.02, 0.99), 4)

    if risk_prob >= 0.75:
        risk_tier = "Critical Fraud Risk"
        verdict = (
            "Strong cyber-fraud signature. Call 1930 immediately and request an urgent bank lien before funds are withdrawn."
            if mode == "already_sent"
            else "Do NOT send money, share OTP/PIN, or scan any QR code. Disconnect the call and block the sender immediately."
        )
    elif risk_prob >= 0.50:
        risk_tier = "High Risk"
        verdict = (
            "Elevated fraud likelihood. Report on 1930 and cybercrime.gov.in right now with your 12-digit UTR/RRN."
            if mode == "already_sent"
            else "Pause this payment. Independently verify the recipient through an official phone number before proceeding."
        )
    elif risk_prob >= 0.28:
        risk_tier = "Elevated Caution"
        verdict = (
            "If this transfer was unauthorized or deceptive, log it immediately on 1930 to protect recovery options."
            if mode == "already_sent"
            else "Double-check recipient details and avoid approving payment requests sent over unknown messages."
        )
    else:
        risk_tier = "Low Risk"
        verdict = "No strong fraud indicators detected. Still verify the beneficiary name on your banking app before confirming."

    signals.sort(key=lambda item: abs(float(item["logOddsDelta"])), reverse=True)

    golden_hour: Optional[Dict[str, Any]] = None
    if mode == "already_sent":
        mins = max(0, int(round(float(payload.get("minutesSinceTransfer", 15)))))
        national_context = (
            "Official NCRP data through Feb 2025 shows ₹36,448 Cr reported in financial cyber-fraud "
            "with 12.02% placed on lien and 0.17% refunded—speed in the first 60 minutes is decisive."
        )
        if mins <= 30:
            golden_hour = {
                "windowLabel": f"{mins} min elapsed · Golden Hour (0–30 min)",
                "urgencyLevel": "Critical",
                "summary": "Highest chance of placing a bank lien via I4C CFCFRMS before money moves to second-layer mule accounts or ATM cash-out.",
                "nationalContext": national_context,
            }
        elif mins <= 120:
            golden_hour = {
                "windowLabel": f"{mins} min elapsed · Urgent Freeze Window (31–120 min)",
                "urgencyLevel": "Urgent",
                "summary": "Funds may already be splitting across mule accounts. Call 1930 immediately so downstream recipient banks can freeze remaining balances.",
                "nationalContext": national_context,
            }
        elif mins <= 1440:
            golden_hour = {
                "windowLabel": f"{round(mins / 60)} hr elapsed · Same-Day Escalation",
                "urgencyLevel": "Secondary",
                "summary": "Call 1930 and submit full UTR/bank statements on cybercrime.gov.in so investigating officers can trace remaining mule balances and ATM CCTV.",
                "nationalContext": national_context,
            }
        else:
            golden_hour = {
                "windowLabel": f"{round(mins / 1440)} day(s) elapsed · Formal Investigation Track",
                "urgencyLevel": "Investigation",
                "summary": "File on cybercrime.gov.in and visit your nearest Cyber Crime Police Station with bank statements, call logs, and transaction receipts.",
                "nationalContext": national_context,
            }

    if mode == "already_sent":
        step3_title = (
            "Lock Aadhaar Biometrics & notify bank fraud desk"
            if channel == "AePS / Biometric"
            else (
                "Hotlist card immediately & file unauthorized dispute"
                if channel == "Debit / Credit Card"
                else "Send urgent freeze request to your bank nodal fraud desk"
            )
        )
        step3_detail = (
            "Open UIDAI mAadhaar app or myaadhaar.uidai.gov.in to lock biometrics, then email your bank with the 1930 acknowledgement number."
            if channel == "AePS / Biometric"
            else "Use the pre-formatted Bank Freeze Message below and attach your 1930 acknowledgement ID so your bank flags the beneficiary account."
        )
        action_checklist = [
            {
                "stepNumber": 1,
                "title": "Call National Cyber Crime Helpline 1930 immediately",
                "detail": f"Keep your 12-digit UTR/RRN, exact amount (₹{format_inr(amount)}), date/time, and beneficiary UPI/account number ready to trigger a CFCFRMS bank lien.",
                "urgency": "Immediate",
            },
            {
                "stepNumber": 2,
                "title": "File formal complaint at cybercrime.gov.in",
                "detail": "Upload screenshots of the debit SMS, transaction receipt, scammer phone number/chat, and keep your Acknowledgement Number.",
                "urgency": "Immediate",
            },
            {
                "stepNumber": 3,
                "title": step3_title,
                "detail": step3_detail,
                "urgency": "Within 1 Hour",
            },
            {
                "stepNumber": 4,
                "title": (
                    "Disconnect internet & uninstall remote-access apps"
                    if "screen_share_app" in red_flag_set
                    else "Preserve evidence without deleting chats or call logs"
                ),
                "detail": (
                    "Switch on Airplane Mode, remove AnyDesk/QuickSupport/unknown APKs, and change UPI PIN and netbanking passwords from a separate safe device."
                    if "screen_share_app" in red_flag_set
                    else "Keep original SMS alerts, bank PDF statements, caller numbers, and UPI handles intact for police FIR and bank lien release."
                ),
                "urgency": "Follow-up",
            },
        ]
    else:
        action_checklist = [
            {
                "stepNumber": 1,
                "title": (
                    "Stop and cancel the transaction immediately"
                    if risk_prob >= 0.5
                    else "Verify beneficiary identity independently"
                ),
                "detail": (
                    "Do not enter your UPI PIN, OTP, or CVV. Legitimate refunds, KYC checks, and police agencies never ask you to transfer money."
                    if risk_prob >= 0.5
                    else "Confirm the recipient name displayed by your bank/UPI app matches the intended person before entering your PIN."
                ),
                "urgency": "Immediate",
            },
            {
                "stepNumber": 2,
                "title": "Report suspected scam numbers on Chakshu (Sanchar Saathi)",
                "detail": "Even if you did not lose money, report the caller number, SMS, or phishing link at sancharsaathi.gov.in (Chakshu) to help block fraudsters.",
                "urgency": "Within 1 Hour",
            },
            {
                "stepNumber": 3,
                "title": "Secure banking credentials if any detail was shared",
                "detail": "If you already installed an app or shared any code, immediately change your UPI PIN / banking password and disable international or ATM withdrawals temporarily.",
                "urgency": "Follow-up",
            },
        ]

    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    draft_date = now_iso[:10]
    bank_freeze_draft = "\n".join(
        [
            f"Subject: URGENT Cyber Fraud Lien / Freeze Request — ₹{format_inr(amount)} via {channel}",
            "",
            "To: Nodal Cyber Fraud Desk / Branch Manager,",
            "",
            "I am reporting an unauthorized / deceptive financial cyber-fraud transaction and requesting immediate lien marking under RBI / I4C CFCFRMS guidelines:",
            f"- State / Jurisdiction: {state}",
            f"- Incident Date & Time Window: {draft_date} ({time_of_day})",
            f"- Transaction Amount: ₹{format_inr(amount)}",
            f"- Payment Channel: {channel}",
            f"- Suspected Fraud Type: {scam_pattern}",
            "- 12-Digit UTR / RRN / Ref No.: [INSERT UTR/RRN HERE]",
            "- Beneficiary Account / UPI ID: [INSERT BENEFICIARY ID HERE]",
            "- NCRP / 1930 Acknowledgement No.: [INSERT 1930 ACK NO.]",
            "",
            "Please urgently mark a lien on the recipient and downstream mule accounts and confirm complaint registration.",
        ]
    )

    elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))

    return {
        "engine": f"Python {sys.version_info.major}.{sys.version_info.minor} (citizen_fraud_risk.py)",
        "assessedAt": now_iso,
        "scoringLatencyMs": elapsed_ms,
        "mode": mode,
        "riskProbability": risk_prob,
        "riskTier": risk_tier,
        "recommendedVerdict": verdict,
        "signals": signals[:5],
        "goldenHour": golden_hour,
        "actionChecklist": action_checklist,
        "bankFreezeDraft": bank_freeze_draft,
        "mappedForecastChannel": ch_meta["forecast_channel"],
        "mappedForecastFraudType": pat_meta["forecast_category"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Python Citizen Fraud Risk Classifier")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a sample Digital Arrest assessment and print JSON output",
    )
    args = parser.parse_args()

    if args.demo:
        sample = {
            "mode": "already_sent",
            "state": "Maharashtra",
            "amountInr": 125000,
            "channel": "UPI / QR",
            "scamPattern": "Digital Arrest / Police Threat",
            "timeOfDay": "evening",
            "minutesSinceTransfer": 20,
            "redFlags": ["urgent_threat", "new_payee_large_amount"],
        }
        print(json.dumps(evaluate_citizen_risk(sample), indent=2, ensure_ascii=False))
        return

    raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    result = evaluate_citizen_risk(payload)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
