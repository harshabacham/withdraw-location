export type AlertRecipient = 'LEA_LOCAL' | 'BANK_NODAL' | 'I4C_OFFICER';
export type DeliveryChannel = 'DASHBOARD' | 'SMS' | 'EMAIL' | 'WEBHOOK';
export type AlertStatus = 'NEW' | 'BANK_NOTIFIED' | 'TEAM_DISPATCHED' | 'RESOLVED';
export type OfficerRole = 'I4C_DESK' | 'STATE_LEA' | 'BANK_NODAL_DESK';
export type EvidenceCategory =
  | 'NCRP_ACK'
  | 'CFCFRMS_LIEN'
  | 'ATM_CLUSTER'
  | 'PATROL_LOG'
  | 'BANK_NODAL';

export interface EvidenceEntry {
  id: string;
  timestampUtc: string;
  officerRole: OfficerRole;
  category: EvidenceCategory;
  referenceCode: string;
  summary: string;
}

export interface SeedAreaInput {
  geographic_id: string;
  geographic_name: string;
  state: string;
  predicted_probability: number;
  decision_threshold: number;
  predicted_event_count: number;
  top_bank_name: string;
  observed_dominant_channel: string;
  observed_median_amount_inr: number;
}

export interface AlertRecord {
  id: string;
  createdAt: string;
  updatedAt: string;
  geographicId: string;
  district: string;
  state: string;
  probability: number;
  expected7dCount: number;
  bankName: string;
  channel: string;
  fraudType: string;
  amountInr: number | null;
  caseReference: string;
  recipients: AlertRecipient[];
  deliveryChannels: DeliveryChannel[];
  status: AlertStatus;
  notes: string;
  smsDraft: string;
  emailSubject: string;
  emailBody: string;
  webhookPayload: Record<string, unknown>;
  evidenceLog: EvidenceEntry[];
}

export interface AlertDraftInput {
  geographicId: string;
  district: string;
  state: string;
  probability: number;
  expected7dCount: number;
  bankName: string;
  channel: string;
  fraudType: string;
  amountInr?: number | null;
  caseReference?: string;
  recipients?: AlertRecipient[];
  deliveryChannels?: DeliveryChannel[];
  notes?: string;
}

export const RECIPIENT_LABELS: Record<AlertRecipient, string> = {
  LEA_LOCAL: 'State / Local LEA',
  BANK_NODAL: 'Bank Nodal (CFCFRMS)',
  I4C_OFFICER: 'I4C Coordination Officer',
};

export const CHANNEL_LABELS: Record<DeliveryChannel, string> = {
  DASHBOARD: 'Dashboard Trigger',
  SMS: 'SMS Alert',
  EMAIL: 'Email Advisory',
  WEBHOOK: 'API Webhook',
};

export const STATUS_LABELS: Record<AlertStatus, string> = {
  NEW: 'New Alert',
  BANK_NOTIFIED: 'Bank Notified',
  TEAM_DISPATCHED: 'Team Dispatched',
  RESOLVED: 'Resolved',
};

export const OFFICER_ROLE_LABELS: Record<OfficerRole, string> = {
  I4C_DESK: 'I4C Central Desk (MHA)',
  STATE_LEA: 'State Cyber Police LEA',
  BANK_NODAL_DESK: 'Bank Nodal Officer (CFCFRMS)',
};

export const EVIDENCE_CATEGORY_LABELS: Record<EvidenceCategory, string> = {
  NCRP_ACK: 'NCRP Acknowledgement',
  CFCFRMS_LIEN: 'CFCFRMS Fund-Hold / Lien',
  ATM_CLUSTER: 'ATM / Branch Watchlist',
  PATROL_LOG: 'Field Patrol Dispatch',
  BANK_NODAL: 'Bank Nodal Confirmation',
};

export function buildAlertRecord(
  input: AlertDraftInput,
  idOverride?: string,
  timestampOverride?: string
): AlertRecord {
  const now = timestampOverride || new Date().toISOString();
  const id = idOverride || `ALT-${now.slice(0, 10).replace(/-/g, '')}-${Math.floor(1000 + Math.random() * 9000)}`;
  const pct = (input.probability * 100).toFixed(1);
  const amountText =
    input.amountInr && Number.isFinite(input.amountInr)
      ? `₹${Math.round(input.amountInr).toLocaleString('en-IN')}`
      : 'Unspecified amount';
  const caseRef = (input.caseReference || '').trim() || `NCRP-${id.slice(-4)}`;
  const recipients: AlertRecipient[] =
    input.recipients && input.recipients.length > 0
      ? input.recipients
      : ['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER'];
  const deliveryChannels: DeliveryChannel[] =
    input.deliveryChannels && input.deliveryChannels.length > 0
      ? input.deliveryChannels
      : ['DASHBOARD', 'EMAIL', 'SMS', 'WEBHOOK'];

  const smsDraft = `[PROACTIVE ALERT ${caseRef}] Elevated cash-withdrawal risk in ${input.district}, ${input.state} (P=${pct}%, Est 7d=${input.expected7dCount.toFixed(1)}). Channel: ${input.channel} | Bank: ${input.bankName} | Amt: ${amountText}. Verify via CFCFRMS/1930.`;

  const emailSubject = `[Actionable Intelligence] Proactive Cash-Withdrawal Alert — ${input.district}, ${input.state} (${caseRef})`;

  const emailBody = [
    `PROACTIVE CYBERCRIME CASH-WITHDRAWAL ADVISORY`,
    `Alert ID: ${id} | Case Ref: ${caseRef}`,
    `Generated UTC: ${now}`,
    ``,
    `1. FORECASTED WITHDRAWAL HOTSPOT`,
    `- District / State: ${input.district}, ${input.state} (${input.geographicId})`,
    `- High-Activity Likelihood: ${pct}% (Alert Threshold >= 42.0%)`,
    `- Expected 7-Day Activity Volume: ${input.expected7dCount.toFixed(1)} reported events`,
    ``,
    `2. COMPLAINT METADATA CONTEXT`,
    `- Primary Channel: ${input.channel}`,
    `- Associated Bank Metadata: ${input.bankName}`,
    `- Fraud Category: ${input.fraudType}`,
    `- Reported Amount: ${amountText}`,
    ``,
    `3. RECOMMENDED PROACTIVE COORDINATION`,
    `- State / Local LEA: Prioritize ATM/AePS hotspot patrol advisories and inter-district verification in ${input.district}.`,
    `- Bank Nodal Officer (CFCFRMS): Expedite lien-marking / fund-hold verification on matching rapid cash-out channels.`,
    `- I4C Desk: Monitor cross-jurisdiction velocity across adjacent districts.`,
    input.notes?.trim() ? `\n4. INVESTIGATOR NOTES\n${input.notes.trim()}` : '',
    ``,
    `NOTE: District-level statistical forecast for decision support only. Contains zero PII and does not accuse any individual or institution.`,
  ]
    .filter(Boolean)
    .join('\n');

  const webhookPayload = {
    event: 'cybercrime.withdrawal_hotspot.alert',
    schema_version: '1.0',
    alert_id: id,
    case_reference: caseRef,
    timestamp_utc: now,
    target_location: {
      geographic_id: input.geographicId,
      district: input.district,
      state: input.state,
      precision: 'district_centroid',
    },
    forecast: {
      high_activity_probability: Number(input.probability.toFixed(4)),
      decision_threshold: 0.42,
      expected_7d_events: Number(input.expected7dCount.toFixed(1)),
    },
    metadata: {
      bank_name: input.bankName,
      withdrawal_channel: input.channel,
      fraud_category: input.fraudType,
      transaction_amount_inr: input.amountInr ?? null,
    },
    routing: {
      recipients,
      channels: deliveryChannels,
    },
    governance: {
      pii_included: false,
      advisory_only: true,
    },
  };

  const initialEvidence: EvidenceEntry[] = [
    {
      id: `EV-${id.slice(-4)}-01`,
      timestampUtc: now,
      officerRole: 'I4C_DESK',
      category: 'NCRP_ACK',
      referenceCode: caseRef,
      summary: `Predictive hotspot advisory logged for ${input.district}, ${input.state} (P=${pct}%, ${input.channel || 'ATM'} / ${input.bankName || 'Any Bank'}).`,
    },
  ];

  return {
    id,
    createdAt: now,
    updatedAt: now,
    geographicId: input.geographicId,
    district: input.district,
    state: input.state,
    probability: Number(input.probability.toFixed(4)),
    expected7dCount: Number(input.expected7dCount.toFixed(1)),
    bankName: input.bankName || 'Any Bank',
    channel: input.channel || 'ATM',
    fraudType: input.fraudType || 'UPI / QR Fraud',
    amountInr: input.amountInr ?? null,
    caseReference: caseRef,
    recipients,
    deliveryChannels,
    status: 'NEW',
    notes: (input.notes || '').trim(),
    smsDraft,
    emailSubject,
    emailBody,
    webhookPayload,
    evidenceLog: initialEvidence,
  };
}

export function getSeededHighRiskAlerts(areas: SeedAreaInput[]): AlertRecord[] {
  const highRiskAreas = [...areas]
    .filter((a) => a.predicted_probability >= a.decision_threshold)
    .sort((a, b) => b.predicted_probability - a.predicted_probability)
    .slice(0, 6);

  return highRiskAreas.map((area, idx) => {
    const baseTime = new Date('2026-01-01T08:00:00Z');
    baseTime.setMinutes(baseTime.getMinutes() - idx * 18);
    const rec = buildAlertRecord(
      {
        geographicId: area.geographic_id,
        district: area.geographic_name,
        state: area.state,
        probability: area.predicted_probability,
        expected7dCount: area.predicted_event_count,
        bankName: area.top_bank_name,
        channel: area.observed_dominant_channel,
        fraudType: idx % 2 === 0 ? 'UPI / QR Fraud' : 'KYC / Bank Impersonation',
        amountInr: area.observed_median_amount_inr,
        caseReference: `AUTO-I4C-${String(idx + 1).padStart(3, '0')}`,
        recipients: ['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER'],
        deliveryChannels: ['DASHBOARD', 'EMAIL', 'WEBHOOK'],
        notes: 'Triggered automatically by high-activity threshold (>= 42%) for upcoming 7-day window.',
      },
      `ALT-20260101-00${idx + 1}`,
      baseTime.toISOString()
    );
    if (idx === 1) {
      rec.status = 'BANK_NOTIFIED';
      rec.evidenceLog.unshift({
        id: `EV-002-02`,
        timestampUtc: new Date(baseTime.getTime() + 6 * 60_000).toISOString(),
        officerRole: 'BANK_NODAL_DESK',
        category: 'CFCFRMS_LIEN',
        referenceCode: `CFCFRMS-HOLD-00${idx + 1}`,
        summary: `Bank nodal desk acknowledged advisory for ${area.top_bank_name} rapid cash-out corridor in ${area.geographic_name}.`,
      });
    }
    if (idx === 2) {
      rec.status = 'TEAM_DISPATCHED';
      rec.evidenceLog.unshift({
        id: `EV-003-02`,
        timestampUtc: new Date(baseTime.getTime() + 11 * 60_000).toISOString(),
        officerRole: 'STATE_LEA',
        category: 'PATROL_LOG',
        referenceCode: `LEA-PATROL-00${idx + 1}`,
        summary: `District cyber cell notified local ATM/branch cluster beat officers across ${area.geographic_name}.`,
      });
    }
    return rec;
  });
}
