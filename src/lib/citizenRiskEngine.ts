export type CitizenMode = 'before_payment' | 'already_sent';
export type CitizenTimeBucket = 'morning' | 'afternoon' | 'evening' | 'night';

export type RedFlagId =
  | 'shared_otp_pin'
  | 'screen_share_app'
  | 'qr_to_receive'
  | 'urgent_threat'
  | 'unverified_high_return'
  | 'new_payee_large_amount'
  | 'off_platform_link';

export interface RedFlagOption {
  id: RedFlagId;
  label: string;
  helper: string;
  weight: number;
}

export const RED_FLAG_OPTIONS: RedFlagOption[] = [
  {
    id: 'shared_otp_pin',
    label: 'Asked for OTP, UPI PIN, or CVV',
    helper: 'No bank, police officer, or merchant ever needs your OTP or PIN to receive money.',
    weight: 1.75,
  },
  {
    id: 'screen_share_app',
    label: 'Asked to install AnyDesk, QuickSupport, or APK',
    helper: 'Remote-access apps let scammers mirror banking SMS and approve transfers silently.',
    weight: 1.65,
  },
  {
    id: 'qr_to_receive',
    label: 'Asked to scan a QR code or approve a collect request to receive money',
    helper: 'Scanning a UPI QR or entering your UPI PIN only debits money—it never credits.',
    weight: 1.55,
  },
  {
    id: 'urgent_threat',
    label: 'Threatened with arrest, SIM block, or account freeze within minutes',
    helper: 'Manufactured panic is the hallmark of Digital Arrest and fake KYC extortion.',
    weight: 1.35,
  },
  {
    id: 'unverified_high_return',
    label: 'Promised guaranteed daily returns, Telegram tasks, or VIP trading tips',
    helper: 'Prepaid task and fake stock-app groups siphon funds into layered mule accounts.',
    weight: 1.15,
  },
  {
    id: 'new_payee_large_amount',
    label: 'First-time unknown recipient with urgent transfer pressure',
    helper: 'New unverified beneficiaries carry elevated mule-account cash-out exposure.',
    weight: 0.72,
  },
  {
    id: 'off_platform_link',
    label: 'Sent shortened payment link via SMS, WhatsApp, or social DM',
    helper: 'Phishing links spoof official bank, electricity bill, or courier portals.',
    weight: 0.85,
  },
];

export const CITIZEN_CHANNELS = [
  'UPI / QR',
  'IMPS / NEFT',
  'ATM Cash',
  'Debit / Credit Card',
  'AePS / Biometric',
  'Crypto / Wallet',
] as const;

export type CitizenChannel = (typeof CITIZEN_CHANNELS)[number];

export const CITIZEN_SCAM_PATTERNS = [
  'Unknown Caller / Impersonation',
  'Digital Arrest / Police Threat',
  'Fake KYC / Bank Update',
  'UPI Collect / QR Scan to Receive',
  'Part-Time Job / Task Scam',
  'Stock / Crypto Investment Group',
  'OTP / Screen-Share Request',
  'Normal Personal / Merchant Transfer',
] as const;

export type CitizenScamPattern = (typeof CITIZEN_SCAM_PATTERNS)[number];

export const INDIAN_STATES_LIST = [
  'Andhra Pradesh',
  'Assam',
  'Bihar',
  'Chhattisgarh',
  'Delhi',
  'Gujarat',
  'Haryana',
  'Jharkhand',
  'Karnataka',
  'Kerala',
  'Madhya Pradesh',
  'Maharashtra',
  'Odisha',
  'Punjab',
  'Rajasthan',
  'Tamil Nadu',
  'Telangana',
  'Uttar Pradesh',
  'Uttarakhand',
  'West Bengal',
] as const;

export interface CitizenAssessmentInput {
  mode: CitizenMode;
  state: string;
  amountInr: number;
  channel: CitizenChannel;
  scamPattern: CitizenScamPattern;
  timeOfDay: CitizenTimeBucket;
  minutesSinceTransfer?: number;
  redFlags: RedFlagId[];
}

export interface RiskSignalContribution {
  factor: string;
  impact: 'High' | 'Medium' | 'Low';
  logOddsDelta: number;
  explanation: string;
}

export interface ActionStep {
  stepNumber: number;
  title: string;
  detail: string;
  urgency: 'Immediate' | 'Within 1 Hour' | 'Follow-up';
}

export interface GoldenHourGuidance {
  windowLabel: string;
  urgencyLevel: 'Critical' | 'Urgent' | 'Secondary' | 'Investigation';
  summary: string;
  nationalContext: string;
}

export interface CitizenAssessmentResult {
  assessedAt: string;
  scoringLatencyMs: number;
  mode: CitizenMode;
  riskProbability: number;
  riskTier: 'Critical Fraud Risk' | 'High Risk' | 'Elevated Caution' | 'Low Risk';
  recommendedVerdict: string;
  signals: RiskSignalContribution[];
  goldenHour: GoldenHourGuidance | null;
  actionChecklist: ActionStep[];
  bankFreezeDraft: string;
  mappedForecastChannel: string;
  mappedForecastFraudType: string;
}

const SCAM_PATTERN_WEIGHTS: Record<CitizenScamPattern, { delta: number; note: string }> = {
  'Normal Personal / Merchant Transfer': {
    delta: -1.15,
    note: 'Routine personal or verified merchant payment carries a low baseline scam prior.',
  },
  'Unknown Caller / Impersonation': {
    delta: 0.65,
    note: 'Unverified inbound calls requesting payment are a primary social-engineering vector.',
  },
  'Fake KYC / Bank Update': {
    delta: 1.05,
    note: 'Banks never block accounts via informal links or ask customers to transfer verification funds.',
  },
  'UPI Collect / QR Scan to Receive': {
    delta: 1.25,
    note: 'UPI collect requests and QR scans debit the payer account; scammers exploit reverse-flow confusion.',
  },
  'Part-Time Job / Task Scam': {
    delta: 1.15,
    note: 'Prepaid rating/review tasks escalate deposits before locking withdrawals.',
  },
  'Stock / Crypto Investment Group': {
    delta: 1.2,
    note: 'Unregistered trading apps and WhatsApp/Telegram groups show high average loss per complaint.',
  },
  'OTP / Screen-Share Request': {
    delta: 1.45,
    note: 'Combining screen sharing with OTP capture enables rapid unauthorized account drain.',
  },
  'Digital Arrest / Police Threat': {
    delta: 1.5,
    note: 'Indian law enforcement never conducts video "digital arrests" or demands verification transfers.',
  },
};

const CHANNEL_WEIGHTS: Record<CitizenChannel, { delta: number; note: string; forecastChannel: string }> = {
  'UPI / QR': {
    delta: 0.28,
    note: 'Instant UPI settlement enables multi-hop mule transfers within minutes.',
    forecastChannel: 'UPI',
  },
  'IMPS / NEFT': {
    delta: 0.22,
    note: 'IMPS transfers settle 24x7 and are commonly split across secondary bank accounts.',
    forecastChannel: 'Branch',
  },
  'ATM Cash': {
    delta: 0.35,
    note: 'Physical ATM cash-out removes funds from banking rails permanently once dispensed.',
    forecastChannel: 'ATM',
  },
  'Debit / Credit Card': {
    delta: 0.18,
    note: 'Card transactions allow chargeback disputes if reported immediately with card hotlisting.',
    forecastChannel: 'POS',
  },
  'AePS / Biometric': {
    delta: 0.32,
    note: 'AePS cash-out requires locking Aadhaar biometrics via UIDAI mAadhaar immediately.',
    forecastChannel: 'ATM',
  },
  'Crypto / Wallet': {
    delta: 0.45,
    note: 'Off-ramp wallets and P2P crypto trades rapidly exit domestic bank freeze visibility.',
    forecastChannel: 'UPI',
  },
};

const TIME_WEIGHTS: Record<CitizenTimeBucket, number> = {
  morning: -0.06,
  afternoon: 0.0,
  evening: 0.14,
  night: 0.34,
};

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

export function mapScamPatternToForecastCategory(pattern: CitizenScamPattern): string {
  switch (pattern) {
    case 'UPI Collect / QR Scan to Receive':
      return 'UPI / QR Fraud';
    case 'Fake KYC / Bank Update':
    case 'OTP / Screen-Share Request':
      return 'KYC / Bank Impersonation';
    case 'Stock / Crypto Investment Group':
    case 'Part-Time Job / Task Scam':
      return 'Investment / Loan Scam';
    case 'Digital Arrest / Police Threat':
    case 'Unknown Caller / Impersonation':
      return 'Phishing / Credential Theft';
    default:
      return 'ANY';
  }
}

export function evaluateCitizenRisk(input: CitizenAssessmentInput): CitizenAssessmentResult {
  const start = Date.now();
  const amount = clamp(Number(input.amountInr) || 10000, 100, 100_000_000);
  const redFlagSet = new Set<RedFlagId>(input.redFlags ?? []);

  // Calibrated logistic risk model (base intercept corresponds to ~14% baseline caution prior)
  let logOdds = -1.82;
  const signals: RiskSignalContribution[] = [];

  // 1. Scam scenario contribution
  const patternMeta =
    SCAM_PATTERN_WEIGHTS[input.scamPattern] ?? SCAM_PATTERN_WEIGHTS['Unknown Caller / Impersonation'];
  logOdds += patternMeta.delta;
  if (patternMeta.delta > 0) {
    signals.push({
      factor: input.scamPattern,
      impact: patternMeta.delta >= 1.2 ? 'High' : 'Medium',
      logOddsDelta: Number(patternMeta.delta.toFixed(2)),
      explanation: patternMeta.note,
    });
  } else {
    signals.push({
      factor: 'Standard payment context',
      impact: 'Low',
      logOddsDelta: Number(patternMeta.delta.toFixed(2)),
      explanation: patternMeta.note,
    });
  }

  // 2. Explicit behavioral red flags
  for (const flag of RED_FLAG_OPTIONS) {
    if (redFlagSet.has(flag.id)) {
      logOdds += flag.weight;
      signals.push({
        factor: flag.label,
        impact: flag.weight >= 1.3 ? 'High' : flag.weight >= 0.85 ? 'Medium' : 'Low',
        logOddsDelta: Number(flag.weight.toFixed(2)),
        explanation: flag.helper,
      });
    }
  }

  // 3. Payment channel liquidity & cash-out speed
  const channelMeta = CHANNEL_WEIGHTS[input.channel] ?? CHANNEL_WEIGHTS['UPI / QR'];
  logOdds += channelMeta.delta;
  if (channelMeta.delta >= 0.25) {
    signals.push({
      factor: `${input.channel} rapid cash-out risk`,
      impact: channelMeta.delta >= 0.35 ? 'Medium' : 'Low',
      logOddsDelta: Number(channelMeta.delta.toFixed(2)),
      explanation: channelMeta.note,
    });
  }

  // 4. Amount exposure scaling (log-INR)
  const amountDelta =
    amount >= 200_000 ? 0.58 : amount >= 50_000 ? 0.34 : amount >= 10_000 ? 0.14 : 0.0;
  logOdds += amountDelta;
  if (amountDelta > 0) {
    signals.push({
      factor: `High value transfer (₹${Math.round(amount).toLocaleString('en-IN')})`,
      impact: amountDelta >= 0.5 ? 'High' : 'Medium',
      logOddsDelta: Number(amountDelta.toFixed(2)),
      explanation:
        amount >= 50_000
          ? 'Higher-value transfers are prioritized by mule syndicates for rapid split withdrawals across ATMs and linked accounts.'
          : 'Mid-tier transactions are frequently repeated in multiple rapid chunks to evade daily velocity caps.',
    });
  }

  // 5. Off-hours / late-night timing lift
  const timeDelta = TIME_WEIGHTS[input.timeOfDay] ?? 0;
  logOdds += timeDelta;
  if (timeDelta >= 0.14) {
    signals.push({
      factor:
        input.timeOfDay === 'night'
          ? 'Late-night window (12 AM – 6 AM)'
          : 'Evening window (6 PM – 12 AM)',
      impact: input.timeOfDay === 'night' ? 'Medium' : 'Low',
      logOddsDelta: Number(timeDelta.toFixed(2)),
      explanation:
        'Off-hour transfers delay victim verification and bank branch intervention, raising cash-out probability.',
    });
  }

  const riskProbability = Number(clamp(sigmoid(logOdds), 0.02, 0.99).toFixed(4));

  let riskTier: CitizenAssessmentResult['riskTier'] = 'Low Risk';
  let recommendedVerdict =
    'No strong fraud indicators detected. Still verify the beneficiary name on your banking app before confirming.';

  if (riskProbability >= 0.75) {
    riskTier = 'Critical Fraud Risk';
    recommendedVerdict =
      input.mode === 'already_sent'
        ? 'Strong cyber-fraud signature. Call 1930 immediately and request an urgent bank lien before funds are withdrawn.'
        : 'Do NOT send money, share OTP/PIN, or scan any QR code. Disconnect the call and block the sender immediately.';
  } else if (riskProbability >= 0.5) {
    riskTier = 'High Risk';
    recommendedVerdict =
      input.mode === 'already_sent'
        ? 'Elevated fraud likelihood. Report on 1930 and cybercrime.gov.in right now with your 12-digit UTR/RRN.'
        : 'Pause this payment. Independently verify the recipient through an official phone number before proceeding.';
  } else if (riskProbability >= 0.28) {
    riskTier = 'Elevated Caution';
    recommendedVerdict =
      input.mode === 'already_sent'
        ? 'If this transfer was unauthorized or deceptive, log it immediately on 1930 to protect recovery options.'
        : 'Double-check recipient details and avoid approving payment requests sent over unknown messages.';
  }

  // Sort signals by strongest positive impact first
  signals.sort((a, b) => Math.abs(b.logOddsDelta) - Math.abs(a.logOddsDelta));

  // Golden-hour calculation if money was already sent
  let goldenHour: GoldenHourGuidance | null = null;
  if (input.mode === 'already_sent') {
    const mins = Math.max(0, Math.round(Number(input.minutesSinceTransfer ?? 15)));
    const nationalContext =
      'Official NCRP data through Feb 2025 shows ₹36,448 Cr reported in financial cyber-fraud with 12.02% placed on lien and 0.17% refunded—speed in the first 60 minutes is decisive.';

    if (mins <= 30) {
      goldenHour = {
        windowLabel: `${mins} min elapsed · Golden Hour (0–30 min)`,
        urgencyLevel: 'Critical',
        summary:
          'Highest chance of placing a bank lien via I4C CFCFRMS before money moves to second-layer mule accounts or ATM cash-out.',
        nationalContext,
      };
    } else if (mins <= 120) {
      goldenHour = {
        windowLabel: `${mins} min elapsed · Urgent Freeze Window (31–120 min)`,
        urgencyLevel: 'Urgent',
        summary:
          'Funds may already be splitting across mule accounts. Call 1930 immediately so downstream recipient banks can freeze remaining balances.',
        nationalContext,
      };
    } else if (mins <= 1440) {
      goldenHour = {
        windowLabel: `${Math.round(mins / 60)} hr elapsed · Same-Day Escalation`,
        urgencyLevel: 'Secondary',
        summary:
          'Call 1930 and submit full UTR/bank statements on cybercrime.gov.in so investigating officers can trace remaining mule balances and ATM CCTV.',
        nationalContext,
      };
    } else {
      goldenHour = {
        windowLabel: `${Math.round(mins / 1440)} day(s) elapsed · Formal Investigation Track`,
        urgencyLevel: 'Investigation',
        summary:
          'File on cybercrime.gov.in and visit your nearest Cyber Crime Police Station with bank statements, call logs, and transaction receipts.',
        nationalContext,
      };
    }
  }

  // Tailored action checklist
  const actionChecklist: ActionStep[] =
    input.mode === 'already_sent'
      ? [
          {
            stepNumber: 1,
            title: 'Call National Cyber Crime Helpline 1930 immediately',
            detail: `Keep your 12-digit UTR/RRN, exact amount (₹${Math.round(amount).toLocaleString('en-IN')}), date/time, and beneficiary UPI/account number ready to trigger a CFCFRMS bank lien.`,
            urgency: 'Immediate',
          },
          {
            stepNumber: 2,
            title: 'File formal complaint at cybercrime.gov.in',
            detail:
              'Upload screenshots of the debit SMS, transaction receipt, scammer phone number/chat, and keep your Acknowledgement Number.',
            urgency: 'Immediate',
          },
          {
            stepNumber: 3,
            title:
              input.channel === 'AePS / Biometric'
                ? 'Lock Aadhaar Biometrics & notify bank fraud desk'
                : input.channel === 'Debit / Credit Card'
                ? 'Hotlist card immediately & file unauthorized dispute'
                : 'Send urgent freeze request to your bank nodal fraud desk',
            detail:
              input.channel === 'AePS / Biometric'
                ? 'Open UIDAI mAadhaar app or myaadhaar.uidai.gov.in to lock biometrics, then email your bank with the 1930 acknowledgement number.'
                : 'Use the pre-formatted Bank Freeze Message below and attach your 1930 acknowledgement ID so your bank flags the beneficiary account.',
            urgency: 'Within 1 Hour',
          },
          {
            stepNumber: 4,
            title: redFlagSet.has('screen_share_app')
              ? 'Disconnect internet & uninstall remote-access apps'
              : 'Preserve evidence without deleting chats or call logs',
            detail: redFlagSet.has('screen_share_app')
              ? 'Switch on Airplane Mode, remove AnyDesk/QuickSupport/unknown APKs, and change UPI PIN and netbanking passwords from a separate safe device.'
              : 'Keep original SMS alerts, bank PDF statements, caller numbers, and UPI handles intact for police FIR and bank lien release.',
            urgency: 'Follow-up',
          },
        ]
      : [
          {
            stepNumber: 1,
            title:
              riskProbability >= 0.5
                ? 'Stop and cancel the transaction immediately'
                : 'Verify beneficiary identity independently',
            detail:
              riskProbability >= 0.5
                ? 'Do not enter your UPI PIN, OTP, or CVV. Legitimate refunds, KYC checks, and police agencies never ask you to transfer money.'
                : 'Confirm the recipient name displayed by your bank/UPI app matches the intended person before entering your PIN.',
            urgency: 'Immediate',
          },
          {
            stepNumber: 2,
            title: 'Report suspected scam numbers on Chakshu (Sanchar Saathi)',
            detail:
              'Even if you did not lose money, report the caller number, SMS, or phishing link at sancharsaathi.gov.in (Chakshu) to help block fraudsters.',
            urgency: 'Within 1 Hour',
          },
          {
            stepNumber: 3,
            title: 'Secure banking credentials if any detail was shared',
            detail:
              'If you already installed an app or shared any code, immediately change your UPI PIN / banking password and disable international or ATM withdrawals temporarily.',
            urgency: 'Follow-up',
          },
        ];

  const draftDate = new Date().toISOString().slice(0, 10);
  const bankFreezeDraft = [
    `Subject: URGENT Cyber Fraud Lien / Freeze Request — ₹${Math.round(amount).toLocaleString('en-IN')} via ${input.channel}`,
    ``,
    `To: Nodal Cyber Fraud Desk / Branch Manager,`,
    ``,
    `I am reporting an unauthorized / deceptive financial cyber-fraud transaction and requesting immediate lien marking under RBI / I4C CFCFRMS guidelines:`,
    `- State / Jurisdiction: ${input.state}`,
    `- Incident Date & Time Window: ${draftDate} (${input.timeOfDay})`,
    `- Transaction Amount: ₹${Math.round(amount).toLocaleString('en-IN')}`,
    `- Payment Channel: ${input.channel}`,
    `- Suspected Fraud Type: ${input.scamPattern}`,
    `- 12-Digit UTR / RRN / Ref No.: [INSERT UTR/RRN HERE]`,
    `- Beneficiary Account / UPI ID: [INSERT BENEFICIARY ID HERE]`,
    `- NCRP / 1930 Acknowledgement No.: [INSERT 1930 ACK NO.]`,
    ``,
    `Please urgently mark a lien on the recipient and downstream mule accounts and confirm complaint registration.`,
  ].join('\n');

  return {
    assessedAt: new Date().toISOString(),
    scoringLatencyMs: Math.max(1, Date.now() - start),
    mode: input.mode,
    riskProbability,
    riskTier,
    recommendedVerdict,
    signals: signals.slice(0, 5),
    goldenHour,
    actionChecklist,
    bankFreezeDraft,
    mappedForecastChannel: channelMeta.forecastChannel,
    mappedForecastFraudType: mapScamPatternToForecastCategory(input.scamPattern),
  };
}
