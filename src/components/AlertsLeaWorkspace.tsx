import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  Bell,
  Check,
  Copy,
  Download,
  Loader2,
  Send,
  ShieldAlert,
} from 'lucide-react';
import verifiedData from '../data/verifiedPredictionData.json';
import {
  buildAlertRecord,
  CHANNEL_LABELS,
  getSeededHighRiskAlerts,
  RECIPIENT_LABELS,
  STATUS_LABELS,
  type AlertDraftInput,
  type AlertRecipient,
  type AlertRecord,
  type AlertStatus,
  type DeliveryChannel,
} from '../lib/alertsModel';

interface AlertsLeaWorkspaceProps {
  prefillDraft?: AlertDraftInput | null;
  onClearPrefill?: () => void;
  onAlertCountChange?: (newCount: number) => void;
}

const ALL_RECIPIENTS: AlertRecipient[] = ['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER'];
const ALL_CHANNELS: DeliveryChannel[] = ['DASHBOARD', 'SMS', 'EMAIL', 'WEBHOOK'];
const STATUS_FILTERS: Array<{ id: 'ALL' | AlertStatus; label: string }> = [
  { id: 'ALL', label: 'All' },
  { id: 'NEW', label: 'New' },
  { id: 'BANK_NOTIFIED', label: 'Bank Notified' },
  { id: 'TEAM_DISPATCHED', label: 'Dispatched' },
  { id: 'RESOLVED', label: 'Resolved' },
];

type PayloadTab = 'email' | 'sms' | 'webhook';

function statusTextClass(status: AlertStatus): string {
  if (status === 'NEW') return 'text-red-700';
  if (status === 'BANK_NOTIFIED') return 'text-amber-700';
  if (status === 'TEAM_DISPATCHED') return 'text-blue-700';
  return 'text-emerald-700';
}

export function AlertsLeaWorkspace({
  prefillDraft,
  onClearPrefill,
  onAlertCountChange,
}: AlertsLeaWorkspaceProps) {
  const initialSeed = useMemo(() => getSeededHighRiskAlerts(verifiedData.areas), []);
  const sortedAreas = useMemo(
    () => [...verifiedData.areas].sort((a, b) => b.predicted_probability - a.predicted_probability),
    []
  );

  const [alerts, setAlerts] = useState<AlertRecord[]>(initialSeed);
  const [selectedAlertId, setSelectedAlertId] = useState<string>(initialSeed[0]?.id ?? '');
  const [statusFilter, setStatusFilter] = useState<'ALL' | AlertStatus>('ALL');
  const [thresholdPct, setThresholdPct] = useState<number>(42);
  const [payloadTab, setPayloadTab] = useState<PayloadTab>('email');
  const [copiedTab, setCopiedTab] = useState<PayloadTab | null>(null);
  const [dispatching, setDispatching] = useState(false);
  const [updatingStatus, setUpdatingStatus] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState('');

  const defaultArea = sortedAreas[0];
  const [geographicId, setGeographicId] = useState<string>(
    prefillDraft?.geographicId || defaultArea.geographic_id
  );
  const [probability, setProbability] = useState<number>(
    prefillDraft?.probability ?? defaultArea.predicted_probability
  );
  const [expected7dCount, setExpected7dCount] = useState<number>(
    prefillDraft?.expected7dCount ?? defaultArea.predicted_event_count
  );
  const [bankName, setBankName] = useState<string>(
    prefillDraft?.bankName && prefillDraft.bankName !== 'ANY'
      ? prefillDraft.bankName
      : defaultArea.top_bank_name
  );
  const [channel, setChannel] = useState<string>(
    prefillDraft?.channel && prefillDraft.channel !== 'ANY'
      ? prefillDraft.channel
      : defaultArea.observed_dominant_channel
  );
  const [fraudType, setFraudType] = useState<string>(
    prefillDraft?.fraudType && prefillDraft.fraudType !== 'ANY'
      ? prefillDraft.fraudType
      : verifiedData.fraudTypes[0]
  );
  const [amountInr, setAmountInr] = useState<string>(
    prefillDraft?.amountInr ? String(Math.round(prefillDraft.amountInr)) : String(defaultArea.observed_median_amount_inr)
  );
  const [caseReference, setCaseReference] = useState<string>(prefillDraft?.caseReference || '');
  const [notes, setNotes] = useState<string>(prefillDraft?.notes || '');
  const [recipients, setRecipients] = useState<AlertRecipient[]>([
    'LEA_LOCAL',
    'BANK_NODAL',
    'I4C_OFFICER',
  ]);
  const [deliveryChannels, setDeliveryChannels] = useState<DeliveryChannel[]>([
    'DASHBOARD',
    'SMS',
    'EMAIL',
    'WEBHOOK',
  ]);

  const rowButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const filterTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const payloadTabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  // Sync incoming prefill draft from Forecast or Hotspot Map
  useEffect(() => {
    if (!prefillDraft) return;
    setGeographicId(prefillDraft.geographicId);
    setProbability(prefillDraft.probability);
    setExpected7dCount(prefillDraft.expected7dCount);
    setBankName(
      prefillDraft.bankName && prefillDraft.bankName !== 'ANY'
        ? prefillDraft.bankName
        : verifiedData.banks[0]
    );
    setChannel(
      prefillDraft.channel && prefillDraft.channel !== 'ANY'
        ? prefillDraft.channel
        : 'ATM'
    );
    setFraudType(
      prefillDraft.fraudType && prefillDraft.fraudType !== 'ANY'
        ? prefillDraft.fraudType
        : verifiedData.fraudTypes[0]
    );
    if (prefillDraft.amountInr) {
      setAmountInr(String(Math.round(prefillDraft.amountInr)));
    }
    setCaseReference(prefillDraft.caseReference || '');
    setNotes(
      prefillDraft.notes ||
        `Proactive alert initiated from complaint forecast for ${prefillDraft.district}, ${prefillDraft.state}.`
    );
    setAnnouncement(
      `Alert form pre-filled for ${prefillDraft.district}, ${prefillDraft.state} at ${(
        prefillDraft.probability * 100
      ).toFixed(1)}% high-activity likelihood.`
    );
    onClearPrefill?.();
  }, [prefillDraft, onClearPrefill]);

  // Load alerts from backend API on mount (preserving local fallback if proxy unavailable)
  useEffect(() => {
    let cancelled = false;
    async function loadAlerts() {
      try {
        const res = await fetch('/api/alerts', { credentials: 'same-origin' });
        const ct = res.headers.get('content-type') || '';
        if (res.ok && ct.includes('application/json')) {
          const json = (await res.json()) as { alerts?: AlertRecord[] };
          if (!cancelled && Array.isArray(json.alerts) && json.alerts.length > 0) {
            setAlerts(json.alerts);
            setSelectedAlertId((prev) => prev || json.alerts![0].id);
          }
        }
      } catch {
        // Keep seeded verified alerts
      }
    }
    loadAlerts();
    return () => {
      cancelled = true;
    };
  }, []);

  // Notify parent nav bar of unread NEW alert count
  useEffect(() => {
    const newCount = alerts.filter((a) => a.status === 'NEW').length;
    onAlertCountChange?.(newCount);
  }, [alerts, onAlertCountChange]);

  const counts = useMemo(
    () => ({
      NEW: alerts.filter((a) => a.status === 'NEW').length,
      BANK_NOTIFIED: alerts.filter((a) => a.status === 'BANK_NOTIFIED').length,
      TEAM_DISPATCHED: alerts.filter((a) => a.status === 'TEAM_DISPATCHED').length,
      RESOLVED: alerts.filter((a) => a.status === 'RESOLVED').length,
    }),
    [alerts]
  );

  const qualifyingDistrictCount = useMemo(
    () => verifiedData.areas.filter((a) => a.predicted_probability * 100 >= thresholdPct).length,
    [thresholdPct]
  );

  const filteredAlerts = useMemo(() => {
    if (statusFilter === 'ALL') return alerts;
    return alerts.filter((a) => a.status === statusFilter);
  }, [alerts, statusFilter]);

  const activeAlert = useMemo(() => {
    return (
      alerts.find((a) => a.id === selectedAlertId) ??
      filteredAlerts[0] ??
      alerts[0] ??
      null
    );
  }, [alerts, filteredAlerts, selectedAlertId]);

  const handleDistrictChange = (nextId: string) => {
    setGeographicId(nextId);
    const match = verifiedData.areas.find((a) => a.geographic_id === nextId);
    if (match) {
      setProbability(match.predicted_probability);
      setExpected7dCount(match.predicted_event_count);
      setBankName(match.top_bank_name);
      setChannel(match.observed_dominant_channel);
      setAmountInr(String(match.observed_median_amount_inr));
    }
  };

  const toggleRecipient = (r: AlertRecipient) => {
    setRecipients((prev) => (prev.includes(r) ? prev.filter((x) => x !== r) : [...prev, r]));
  };

  const toggleChannel = (c: DeliveryChannel) => {
    setDeliveryChannels((prev) => (prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c]));
  };

  const handleDispatch = async (e: FormEvent) => {
    e.preventDefault();
    if (recipients.length === 0) {
      setFormError('Select at least one recipient group (LEA, Bank Nodal, or I4C).');
      return;
    }
    if (deliveryChannels.length === 0) {
      setFormError('Select at least one notification channel.');
      return;
    }
    const area = verifiedData.areas.find((a) => a.geographic_id === geographicId);
    if (!area) {
      setFormError('Select a valid target district.');
      return;
    }
    const cleanedAmt = amountInr.replace(/[₹,\s]/g, '').trim();
    const parsedAmt = cleanedAmt ? Number(cleanedAmt) : null;
    if (parsedAmt !== null && (!Number.isFinite(parsedAmt) || parsedAmt < 100 || parsedAmt > 100_000_000)) {
      setFormError('Reported amount must be between ₹100 and ₹10,00,00,000.');
      return;
    }

    setFormError(null);
    setDispatching(true);

    const payload: AlertDraftInput = {
      geographicId: area.geographic_id,
      district: area.geographic_name,
      state: area.state,
      probability,
      expected7dCount,
      bankName,
      channel,
      fraudType,
      amountInr: parsedAmt,
      caseReference,
      recipients,
      deliveryChannels,
      notes,
    };

    let created: AlertRecord | null = null;
    try {
      const res = await fetch('/api/alerts/dispatch', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const ct = res.headers.get('content-type') || '';
      if (res.ok && ct.includes('application/json')) {
        const json = (await res.json()) as { alert?: AlertRecord };
        if (json.alert) created = json.alert;
      }
    } catch {
      // Seamless local fallback below
    }

    const finalAlert = created ?? buildAlertRecord(payload);
    setAlerts((prev) => [finalAlert, ...prev]);
    setSelectedAlertId(finalAlert.id);
    setStatusFilter('ALL');
    setCaseReference('');
    setNotes('');
    setDispatching(false);
    setAnnouncement(
      `Proactive alert ${finalAlert.id} dispatched for ${finalAlert.district}, ${finalAlert.state} to ${finalAlert.recipients.length} recipient groups.`
    );
  };

  const handleStatusUpdate = async (alertId: string, nextStatus: AlertStatus) => {
    setUpdatingStatus(true);
    let updated: AlertRecord | null = null;
    try {
      const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/status`, {
        method: 'PATCH',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: nextStatus }),
      });
      const ct = res.headers.get('content-type') || '';
      if (res.ok && ct.includes('application/json')) {
        const json = (await res.json()) as { alert?: AlertRecord };
        if (json.alert) updated = json.alert;
      }
    } catch {
      // Update locally if API unavailable
    }

    setAlerts((prev) =>
      prev.map((item) =>
        item.id === alertId
          ? updated ?? { ...item, status: nextStatus, updatedAt: new Date().toISOString() }
          : item
      )
    );
    setUpdatingStatus(false);
    setAnnouncement(`Alert ${alertId} marked as ${STATUS_LABELS[nextStatus]}.`);
  };

  const getActivePayloadText = (alert: AlertRecord, tab: PayloadTab): string => {
    if (tab === 'sms') return alert.smsDraft;
    if (tab === 'webhook') return JSON.stringify(alert.webhookPayload, null, 2);
    return `Subject: ${alert.emailSubject}\n\n${alert.emailBody}`;
  };

  const handleCopyPayload = async () => {
    if (!activeAlert) return;
    const text = getActivePayloadText(activeAlert, payloadTab);
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTab(payloadTab);
      setAnnouncement(`Copied ${payloadTab} alert payload to clipboard.`);
      window.setTimeout(() => setCopiedTab(null), 2000);
    } catch {
      setAnnouncement('Unable to copy automatically; select and copy the text manually.');
    }
  };

  const handleDownloadActionBrief = (alert: AlertRecord) => {
    const content = [
      `==================================================================`,
      `I4C / LEA PROACTIVE CASH-WITHDRAWAL INTERVENTION BRIEF`,
      `==================================================================`,
      `Alert ID: ${alert.id}`,
      `Case Reference: ${alert.caseReference}`,
      `Current Triage Status: ${STATUS_LABELS[alert.status]}`,
      `Created UTC: ${alert.createdAt}`,
      `Last Updated UTC: ${alert.updatedAt}`,
      ``,
      alert.emailBody,
      ``,
      `--- SMS ADVISORY DRAFT ---`,
      alert.smsDraft,
      ``,
      `--- API WEBHOOK PAYLOAD (JSON) ---`,
      JSON.stringify(alert.webhookPayload, null, 2),
      ``,
    ].join('\n');

    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${alert.id}_${alert.district.toLowerCase().replace(/[^a-z0-9]+/g, '_')}_action_brief.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleHorizontalGroupKey = (
    e: KeyboardEvent<HTMLButtonElement>,
    index: number,
    refs: Array<HTMLButtonElement | null>,
    onSelect: (nextIdx: number) => void
  ) => {
    const len = refs.filter(Boolean).length;
    if (len === 0) return;
    let next: number | null = null;
    if (e.key === 'ArrowRight') next = (index + 1) % len;
    else if (e.key === 'ArrowLeft') next = (index - 1 + len) % len;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = len - 1;
    if (next !== null) {
      e.preventDefault();
      onSelect(next);
      refs[next]?.focus();
    }
  };

  const handleRowKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number, total: number) => {
    let next: number | null = null;
    if (e.key === 'ArrowDown') next = (idx + 1) % total;
    else if (e.key === 'ArrowUp') next = (idx - 1 + total) % total;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = total - 1;
    if (next !== null) {
      e.preventDefault();
      rowButtonRefs.current[next]?.focus();
    }
  };

  return (
    <div className="space-y-6">
      <div role="status" aria-live="polite" aria-atomic="true" className="sr-only">
        {announcement}
      </div>

      {/* Header + Trigger Threshold Rule */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            LEA Triage &amp; Proactive Alert Center
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Dispatch location advisories to local police, bank nodal officers (CFCFRMS), and I4C desks, and track intervention status.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg px-4 py-2.5 flex items-center gap-3 self-start">
          <label htmlFor="alert-threshold-select" className="text-xs font-medium text-slate-700 whitespace-nowrap">
            Alert Trigger Rule
          </label>
          <select
            id="alert-threshold-select"
            value={thresholdPct}
            onChange={(e) => setThresholdPct(Number(e.target.value))}
            className="text-xs font-mono border border-slate-300 rounded-md px-2 py-1 bg-white text-slate-900"
          >
            <option value={35}>P ≥ 35%</option>
            <option value={42}>P ≥ 42% (Default)</option>
            <option value={50}>P ≥ 50%</option>
            <option value={60}>P ≥ 60%</option>
          </select>
          <span className="text-xs text-slate-600 tabular-nums whitespace-nowrap">
            {qualifyingDistrictCount} districts qualify
          </span>
        </div>
      </div>

      {/* Flat Single-Elevation KPI Strip */}
      <dl className="bg-white border border-slate-200 rounded-lg p-5 grid grid-cols-2 sm:grid-cols-4 gap-5">
        <div>
          <dt className="text-xs font-medium text-slate-600">New Alerts</dt>
          <dd className="text-2xl font-bold font-mono tabular-nums text-red-700 mt-1">
            {counts.NEW}
          </dd>
        </div>
        <div className="sm:pl-5 sm:border-l sm:border-slate-200">
          <dt className="text-xs font-medium text-slate-600">Bank Nodal Notified</dt>
          <dd className="text-2xl font-bold font-mono tabular-nums text-amber-700 mt-1">
            {counts.BANK_NOTIFIED}
          </dd>
        </div>
        <div className="sm:pl-5 sm:border-l sm:border-slate-200">
          <dt className="text-xs font-medium text-slate-600">LEA Team Dispatched</dt>
          <dd className="text-2xl font-bold font-mono tabular-nums text-blue-700 mt-1">
            {counts.TEAM_DISPATCHED}
          </dd>
        </div>
        <div className="sm:pl-5 sm:border-l sm:border-slate-200">
          <dt className="text-xs font-medium text-slate-600">Resolved Cases</dt>
          <dd className="text-2xl font-bold font-mono tabular-nums text-emerald-700 mt-1">
            {counts.RESOLVED}
          </dd>
        </div>
      </dl>

      {/* Main 2-Column LEA & Dispatch Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Dispatch New Proactive Alert */}
        <section
          aria-labelledby="dispatch-alert-heading"
          className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6"
        >
          <div className="pb-4 border-b border-slate-200 flex items-center gap-2">
            <Bell className="w-4 h-4 text-red-700 shrink-0" aria-hidden="true" />
            <h2 id="dispatch-alert-heading" className="text-base font-semibold text-slate-900">
              Dispatch Proactive Alert
            </h2>
          </div>

          <form onSubmit={handleDispatch} noValidate className="mt-5 space-y-4">
            <div className="space-y-1.5">
              <label htmlFor="alert-district" className="block text-xs font-medium text-slate-700">
                Target Withdrawal District
              </label>
              <select
                id="alert-district"
                value={geographicId}
                onChange={(e) => handleDistrictChange(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
              >
                {sortedAreas.map((a) => (
                  <option key={a.geographic_id} value={a.geographic_id}>
                    {a.geographic_name}, {a.state} (P={(a.predicted_probability * 100).toFixed(0)}%, Est{' '}
                    {a.predicted_event_count.toFixed(1)}/wk)
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <label htmlFor="alert-case-ref" className="block text-xs font-medium text-slate-700">
                  NCRP Case Ref <span className="text-slate-500 font-normal">(Non-PII)</span>
                </label>
                <input
                  id="alert-case-ref"
                  type="text"
                  maxLength={48}
                  value={caseReference}
                  onChange={(e) => setCaseReference(e.target.value)}
                  placeholder="NCRP-2026-10482"
                  className="w-full text-xs font-mono border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
                />
              </div>

              <div className="space-y-1.5">
                <label htmlFor="alert-amount" className="block text-xs font-medium text-slate-700">
                  Reported Amount (INR)
                </label>
                <input
                  id="alert-amount"
                  type="text"
                  inputMode="numeric"
                  value={amountInr}
                  onChange={(e) => setAmountInr(e.target.value)}
                  placeholder="45000"
                  className="w-full text-xs font-mono tabular-nums border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <label htmlFor="alert-bank" className="block text-xs font-medium text-slate-700">
                  Bank Metadata
                </label>
                <select
                  id="alert-bank"
                  value={bankName}
                  onChange={(e) => setBankName(e.target.value)}
                  className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
                >
                  {verifiedData.banks.map((b) => (
                    <option key={b} value={b}>
                      {b}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1.5">
                <label htmlFor="alert-channel" className="block text-xs font-medium text-slate-700">
                  Withdrawal Channel
                </label>
                <select
                  id="alert-channel"
                  value={channel}
                  onChange={(e) => setChannel(e.target.value)}
                  className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
                >
                  {verifiedData.channels.map((ch) => (
                    <option key={ch} value={ch}>
                      {ch}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="alert-fraud" className="block text-xs font-medium text-slate-700">
                Fraud Category
              </label>
              <select
                id="alert-fraud"
                value={fraudType}
                onChange={(e) => setFraudType(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
              >
                {verifiedData.fraudTypes.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>

            <fieldset className="space-y-2">
              <legend className="text-xs font-medium text-slate-700">Alert Recipients</legend>
              <div className="space-y-1.5">
                {ALL_RECIPIENTS.map((r) => (
                  <label key={r} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={recipients.includes(r)}
                      onChange={() => toggleRecipient(r)}
                      className="rounded border-slate-300 text-blue-700"
                    />
                    <span>{RECIPIENT_LABELS[r]}</span>
                  </label>
                ))}
              </div>
            </fieldset>

            <fieldset className="space-y-2">
              <legend className="text-xs font-medium text-slate-700">Notification Channels</legend>
              <div className="grid grid-cols-2 gap-1.5">
                {ALL_CHANNELS.map((c) => (
                  <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={deliveryChannels.includes(c)}
                      onChange={() => toggleChannel(c)}
                      className="rounded border-slate-300 text-blue-700"
                    />
                    <span>{CHANNEL_LABELS[c]}</span>
                  </label>
                ))}
              </div>
            </fieldset>

            <div className="space-y-1.5">
              <label htmlFor="alert-notes" className="block text-xs font-medium text-slate-700">
                Coordination Notes <span className="text-slate-500 font-normal">(Do not enter personal PII)</span>
              </label>
              <textarea
                id="alert-notes"
                rows={2}
                maxLength={500}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="e.g. Coordinate with ATM cluster nodal desk for rapid cash-out monitoring."
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
              />
            </div>

            {formError && (
              <div role="alert" className="p-3 rounded-md bg-red-50 border border-red-200 text-xs text-red-700">
                {formError}
              </div>
            )}

            <button
              type="submit"
              disabled={dispatching}
              aria-busy={dispatching}
              className="w-full py-2.5 px-4 text-sm font-semibold text-white bg-red-700 hover:bg-red-800 disabled:opacity-60 rounded-md transition-colors inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              {dispatching ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                  <span>Dispatching Alert...</span>
                </>
              ) : (
                <>
                  <Send className="w-4 h-4" aria-hidden="true" />
                  <span>Dispatch Proactive Alert</span>
                </>
              )}
            </button>

            <p className="text-[11px] text-slate-500 leading-relaxed">
              Dashboard triggers are logged immediately. SMS, Email, and Webhook channels generate ready-to-send advisories and JSON payloads for external gateway integration.
            </p>
          </form>
        </section>

        {/* Right: LEA Triage Queue & Selected Alert Evidence/Payload */}
        <div className="lg:col-span-7 space-y-6">
          {/* Triage Queue Table */}
          <section
            aria-labelledby="triage-queue-heading"
            className="bg-white border border-slate-200 rounded-lg overflow-hidden"
          >
            <div className="px-5 py-3.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-slate-700 shrink-0" aria-hidden="true" />
                <h2 id="triage-queue-heading" className="text-sm font-semibold text-slate-900">
                  Active LEA Alert Queue ({filteredAlerts.length})
                </h2>
              </div>

              <div
                role="group"
                aria-label="Filter alerts by triage status"
                className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md self-start"
              >
                {STATUS_FILTERS.map((st, idx) => (
                  <button
                    key={st.id}
                    ref={(el) => {
                      filterTabRefs.current[idx] = el;
                    }}
                    type="button"
                    aria-pressed={statusFilter === st.id}
                    onClick={() => setStatusFilter(st.id)}
                    onKeyDown={(e) =>
                      handleHorizontalGroupKey(e, idx, filterTabRefs.current, (next) =>
                        setStatusFilter(STATUS_FILTERS[next].id)
                      )
                    }
                    className={`px-2.5 py-1 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                      statusFilter === st.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {st.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-[290px]">
              <table className="w-full text-left border-collapse text-xs">
                <caption className="sr-only">
                  Law enforcement alert queue. Select an alert row to update status or copy notification payloads.
                </caption>
                <thead className="sticky top-0 bg-slate-50 z-10">
                  <tr className="border-b border-slate-200 text-slate-600 font-medium">
                    <th scope="col" className="py-2.5 px-4">Hotspot &amp; Case Ref</th>
                    <th scope="col" className="py-2.5 px-4 text-right">Likelihood</th>
                    <th scope="col" className="py-2.5 px-4">Channel &amp; Bank</th>
                    <th scope="col" className="py-2.5 px-4 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filteredAlerts.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="py-6 px-4 text-center text-slate-600">
                        No alerts in this triage status.
                      </td>
                    </tr>
                  ) : (
                    filteredAlerts.map((item, idx, arr) => {
                      const selected = item.id === activeAlert?.id;
                      return (
                        <tr
                          key={item.id}
                          onClick={() => setSelectedAlertId(item.id)}
                          className={`cursor-pointer transition-colors ${
                            selected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                          }`}
                        >
                          <th scope="row" className="py-2.5 px-4 font-normal">
                            <button
                              ref={(el) => {
                                rowButtonRefs.current[idx] = el;
                              }}
                              type="button"
                              aria-pressed={selected}
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelectedAlertId(item.id);
                              }}
                              onKeyDown={(e) => handleRowKeyDown(e, idx, arr.length)}
                              className="text-left w-full rounded-sm cursor-pointer"
                            >
                              <div className="font-semibold text-slate-900">
                                {item.district}, <span className="font-normal text-slate-600">{item.state}</span>
                              </div>
                              <div className="text-[11px] font-mono text-slate-500">
                                {item.caseReference} · {item.id}
                              </div>
                            </button>
                          </th>
                          <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-red-700">
                            {(item.probability * 100).toFixed(1)}%
                          </td>
                          <td className="py-2.5 px-4">
                            <div className="font-medium text-slate-800">{item.channel}</div>
                            <div className="text-[11px] text-slate-600">{item.bankName}</div>
                          </td>
                          <td className={`py-2.5 px-4 text-right font-semibold whitespace-nowrap ${statusTextClass(item.status)}`}>
                            {STATUS_LABELS[item.status]}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* Selected Alert Action Brief & Notification Payloads */}
          {activeAlert && (
            <section
              aria-labelledby="selected-alert-heading"
              className="bg-white border border-slate-200 rounded-lg p-6 space-y-5"
            >
              <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3 pb-4 border-b border-slate-200">
                <div>
                  <p className="text-xs font-mono text-slate-500">
                    {activeAlert.id} · {activeAlert.caseReference}
                  </p>
                  <h3 id="selected-alert-heading" className="text-lg font-bold text-slate-900 mt-0.5">
                    {activeAlert.district}, {activeAlert.state}
                  </h3>
                  <p className="text-xs text-slate-600 mt-1">
                    Recipients: {activeAlert.recipients.map((r) => RECIPIENT_LABELS[r]).join(' · ')}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => handleDownloadActionBrief(activeAlert)}
                  aria-label={`Download LEA action brief for ${activeAlert.district}`}
                  className="px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Action Brief (.txt)</span>
                </button>
              </div>

              {/* LEA Triage Workflow Actions */}
              <div className="space-y-2">
                <span className="block text-xs font-semibold text-slate-800">
                  Investigator Triage Action
                </span>
                <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Update alert workflow status">
                  {(
                    [
                      { status: 'BANK_NOTIFIED', label: 'Mark Bank Notified' },
                      { status: 'TEAM_DISPATCHED', label: 'Dispatch Field Team' },
                      { status: 'RESOLVED', label: 'Mark Resolved' },
                    ] as const
                  ).map((btn) => {
                    const isCurrent = activeAlert.status === btn.status;
                    return (
                      <button
                        key={btn.status}
                        type="button"
                        disabled={updatingStatus || isCurrent}
                        aria-pressed={isCurrent}
                        onClick={() => handleStatusUpdate(activeAlert.id, btn.status)}
                        className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors cursor-pointer disabled:cursor-default ${
                          isCurrent
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                        }`}
                      >
                        {btn.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Notification Payload Tabs (Email / SMS / API Webhook) */}
              <div className="space-y-3 pt-2 border-t border-slate-200">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div
                    role="group"
                    aria-label="Notification channel payload format"
                    className="flex items-center gap-1 p-1 bg-slate-100 rounded-md"
                  >
                    {(
                      [
                        { id: 'email', label: 'Email / Case Brief' },
                        { id: 'sms', label: 'SMS Draft' },
                        { id: 'webhook', label: 'API Webhook JSON' },
                      ] as const
                    ).map((tab, idx, arr) => (
                      <button
                        key={tab.id}
                        ref={(el) => {
                          payloadTabRefs.current[idx] = el;
                        }}
                        type="button"
                        aria-pressed={payloadTab === tab.id}
                        onClick={() => setPayloadTab(tab.id)}
                        onKeyDown={(e) =>
                          handleHorizontalGroupKey(e, idx, payloadTabRefs.current, (next) =>
                            setPayloadTab(arr[next].id)
                          )
                        }
                        className={`px-2.5 py-1 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                          payloadTab === tab.id
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    onClick={handleCopyPayload}
                    aria-label={`Copy ${payloadTab} alert payload`}
                    className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    {copiedTab === payloadTab ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>

                <pre className="p-4 bg-slate-50 border border-slate-200 rounded-md text-xs font-mono text-slate-800 whitespace-pre-wrap break-words max-h-[260px] overflow-auto">
                  {getActivePayloadText(activeAlert, payloadTab)}
                </pre>
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
