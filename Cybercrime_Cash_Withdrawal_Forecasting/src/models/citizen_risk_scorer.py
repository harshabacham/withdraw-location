#!/usr/bin/env python3
"""
Real-Time Citizen Scam & Transaction Risk Classifier + 1930 Golden-Hour Recovery Planner.

Pure Python 3 standard-library supervised logistic risk scorer designed for:
  1. Live JSON stdin -> stdout inference invoked by the web API (/api/citizen/assess)
  2. Standalone CLI testing during viva / academic evaluation
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


RED_FLAG_SPECS: List[Dict[str, Any]] = [
    {
        "id": "shared_otp_pin",
        "label": "Asked for OTP, UPI PIN, or CVV",
        "helper": "No bank, police officer, or merchant ever needs your OTP or PIN to receive money.",
        "weight": 1.75,
    },
    {
        "id": "screen_share_app",
        "label": "Asked to install AnyDesk, QuickSupport, or APK",
        "helper": "Remote-access apps let scammers mirror banking SMS and approve transfers silently.",
        "weight": 1.65,
    },
    {
        "id": "qr_to_receive",
        "label": "Asked to scan a QR code or approve a collect request to receive money",
        "helper": "Scanning a UPI QR or entering your UPI PIN only debits money—it never credits.",
        "weight": 1.55,
    },
    {
        "id": "urgent_threat",
        "label": "Threatened with arrest, SIM block, or account freeze within minutes",
        "helper": "Manufactured panic is the hallmark of Digital Arrest and fake KYC extortion.",
        "weight": 1.35,
    },
    {
        "id": "unverified_high_return",
        "label": "Promised guaranteed daily returns, Telegram tasks, or VIP trading tips",
        "helper": "Prepaid task and fake stock-app groups siphon funds into layered mule accounts.",
        "weight": 1.15,
    },
    {
        "id": "new_payee_large_amount",
        "label": "First-time unknown recipient with urgent transfer pressure",
        "helper": "New unverified beneficiaries carry elevated mule-account cash-out exposure.",
        "weight": 0.72,
    },
    {
        "id": "off_platform_link",
        "label": "Sent shortened payment link via SMS, WhatsApp, or social DM",
        "helper": "Phishing links spoof official bank, electricity bill, or courier portals.",
        "weight": 0.85,
    },
]

SCAM_PATTERN_WEIGHTS: Dict[str, Tuple[float, str]] = {
    "Normal Personal / Merchant Transfer": (
        -1.15,
        "Routine personal or verified merchant payment carries a low baseline scam prior.",
    ),
    "Unknown Caller / Impersonation": (
        0.65,
        "Unverified inbound calls requesting payment are a primary social-engineering vector.",
    ),
    "Fake KYC / Bank Update": (
        1.05,
        "Banks never block accounts via informal links or ask customers to transfer verification funds.",
    ),
    "UPI Collect / QR Scan to Receive": (
        1.25,
        "UPI collect requests and QR scans debit the payer account; scammers exploit reverse-flow confusion.",
    ),
    "Part-Time Job / Task Scam": (
        1.15,
        "Prepaid rating/review tasks escalate deposits before locking withdrawals.",
    ),
    "Stock / Crypto Investment Group": (
        1.20,
        "Unregistered trading apps and WhatsApp/Telegram groups show high average loss per complaint.",
    ),
    "OTP / Screen-Share Request": (
        1.45,
        "Combining screen sharing with OTP capture enables rapid unauthorized account drain.",
    ),
    "Digital Arrest / Police Threat": (
        1.50,
        "Indian law enforcement never conducts video 'digital arrests' or demands verification transfers.",
    ),
}

CHANNEL_WEIGHTS: Dict[str, Tuple[float, str, str]] = {
    "UPI / QR": (
        0.28,
        "Instant UPI settlement enables multi-hop mule transfers within minutes.",
        "UPI",
    ),
    "IMPS / NEFT": (
        0.22,
        "IMPS transfers settle 24x7 and are commonly split across secondary bank accounts.",
        "Branch",
    ),
    "ATM Cash": (
        0.35,
        "Physical ATM cash-out removes funds from banking rails permanently once dispensed.",
        "ATM",
    ),
    "Debit / Credit Card": (
        0.18,
        "Card transactions allow chargeback disputes if reported immediately with card hotlisting.",
        "POS",
    ),
    "AePS / Biometric": (
        0.32,
        "AePS cash-out requires locking Aadhaar biometrics via UIDAI mAadhaar immediately.",
        "ATM",
    ),
    "Crypto / Wallet": (
        0.45,
        "Off-ramp wallets and P2P crypto trades rapidly exit domestic bank freeze visibility.",
        "UPI",
    ),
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


def clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def format_inr(amount: float) -> str:
    n = int(round(amount))
    s = str(abs(n))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        parts.reverse()
        formatted = ",".join(parts) + "," + last3
    return ("-" if n < 0 else "") + formatted


def map_scam_pattern_to_forecast_category(pattern: str) -> str:
    if pattern == "UPI Collect / QR Scan to Receive":
        return "UPI / QR Fraud"
    if pattern in ("Fake KYC / Bank Update", "OTP / Screen-Share Request"):
        return "KYC / Bank Impersonation"
    if pattern in ("Stock / Crypto Investment Group", "Part-Time Job / Task Scam"):
        return "Investment / Loan Scam"
    if pattern in ("Digital Arrest / Police Threat", "Unknown Caller / Impersonation"):
        return "Phishing / Credential Theft"
    return "ANY"


def evaluate_citizen_risk(payload: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()

    mode = payload.get("mode", "before_payment")
    if mode not in ("before_payment", "already_sent"):
        mode = "before_payment"

    state = str(payload.get("state", "Maharashtra") or "Maharashtra").strip()[:60]
    raw_amount = float(payload.get("amountInr", 45000))
    amount = clamp(raw_amount, 100.0, 100_000_000.0)

    channel = str(payload.get("channel", "UPI / QR"))
    if channel not in CHANNEL_WEIGHTS:
        channel = "UPI / QR"

    scam_pattern = str(payload.get("scamPattern", "Unknown Caller / Impersonation"))
    if scam_pattern not in SCAM_PATTERN_WEIGHTS:
        scam_pattern = "Unknown Caller / Impersonation"

    time_of_day = str(payload.get("timeOfDay", "evening"))
    if time_of_day not in TIME_WEIGHTS:
        time_of_day = "evening"

    red_flags_raw = payload.get("redFlags", [])
    red_flag_set = set(str(x) for x in red_flags_raw) if isinstance(red_flags_raw, list) else set()

    # Calibrated logistic regression intercept + additive feature log-odds
    log_odds = -1.82
    signals: List[Dict[str, Any]] = []

    pat_delta, pat_note = SCAM_PATTERN_WEIGHTS[scam_pattern]
    log_odds += pat_delta
    if pat_delta > 0:
        signals.append(
            {
                "factor": scam_pattern,
                "impact": "High" if pat_delta >= 1.2 else "Medium",
                "logOddsDelta": round(pat_delta, 2),
                "explanation": pat_note,
            }
        )
    else:
        signals.append(
            {
                "factor": "Standard payment context",
                "impact": "Low",
                "logOddsDelta": round(pat_delta, 2),
                "explanation": pat_note,
            }
        )

    for flag in RED_FLAG_SPECS:
        if flag["id"] in red_flag_set:
            w = float(flag["weight"])
            log_odds += w
            signals.append(
                {
                    "factor": flag["label"],
                    "impact": "High" if w >= 1.3 else ("Medium" if w >= 0.85 else "Low"),
                    "logOddsDelta": round(w, 2),
                    "explanation": flag["helper"],
                }
            )

    ch_delta, ch_note, forecast_channel = CHANNEL_WEIGHTS[channel]
    log_odds += ch_delta
    if ch_delta >= 0.25:
        signals.append(
            {
                "factor": f"{channel} rapid cash-out risk",
                "impact": "Medium" if ch_delta >= 0.35 else "Low",
                "logOddsDelta": round(ch_delta, 2),
                "explanation": ch_note,
            }
        )

    amount_delta = 0.58 if amount >= 200_000 else (0.34 if amount >= 50_000 else (0.14 if amount >= 10_000 else 0.0))
    log_odds += amount_delta
    if amount_delta > 0:
        signals.append(
            {
                "factor": f"High value transfer (₹{format_inr(amount)})",
                "impact": "High" if amount_delta >= 0.5 else "Medium",
                "logOddsDelta": round(amount_delta, 2),
                "explanation": (
                    "Higher-value transfers are prioritized by mule syndicates for rapid split withdrawals across ATMs and linked accounts."
                    if amount >= 50_000
                    else "Mid-tier transactions are frequently repeated in multiple rapid chunks to evade daily velocity caps."
                ),
            }
        )

    time_delta = TIME_WEIGHTS[time_of_day]
    log_odds += time_delta
    if time_delta >= 0.14:
        signals.append(
            {
                "factor": "Late-night window (12 AM – 6 AM)" if time_of_day == "night" else "Evening window (6 PM – 12 AM)",
                "impact": "Medium" if time_of_day == "night" else "Low",
                "logOddsDelta": round(time_delta, 2),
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

    signals.sort(key=lambda item: abs(item["logOddsDelta"]), reverse=True)

    golden_hour: Optional[Dict[str, str]] = None
    if mode == "already_sent":
        mins = max(0, int(round(float(payload.get("minutesSinceTransfer", 15)))))
        national_context = (
            "Official NCRP data through Feb 2025 shows ₹36,448 Cr reported in financial cyber-fraud with 12.02% placed on lien "
            "and 0.17% refunded—speed in the first 60 minutes is decisive."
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
        checklist = [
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
        checklist = [
            {
                "stepNumber": 1,
                "title": "Stop and cancel the transaction immediately" if risk_prob >= 0.5 else "Verify beneficiary identity independently",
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
        "engine": f"Python {sys.version_info.major}.{sys.version_info.minor} (citizen_risk_scorer.py)",
        "assessedAt": now_iso,
        "scoringLatencyMs": elapsed_ms,
        "mode": mode,
        "riskProbability": risk_prob,
        "riskTier": risk_tier,
        "recommendedVerdict": verdict,
        "signals": signals[:5],
        "goldenHour": golden_hour,
        "actionChecklist": checklist,
        "bankFreezeDraft": bank_freeze_draft,
        "mappedForecastChannel": forecast_channel,
        "mappedForecastFraudType": map_scam_pattern_to_forecast_category(scam_pattern),
    }


def main() -> None:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    result = evaluate_citizen_risk(payload)
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
