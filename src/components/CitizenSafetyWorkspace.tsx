import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bell,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  PhoneCall,
  RotateCcw,
  ShieldCheck,
} from 'lucide-react';
import type { AlertDraftInput } from '../lib/alertsModel';
import {
  CITIZEN_CHANNELS,
  CITIZEN_SCAM_PATTERNS,
  INDIAN_STATES_LIST,
  RED_FLAG_OPTIONS,
  evaluateCitizenRisk,
  type CitizenAssessmentResult,
  type CitizenChannel,
  type CitizenMode,
  type CitizenScamPattern,
  type CitizenTimeBucket,
  type RedFlagId,
} from '../lib/citizenRiskEngine';

interface RegionalHotspotMatch {
  geographicId: string;
  district: string;
  state: string;
  predictedProbability: number;
  expected7dCount: number;
  topBank: string;
  dominantChannel: string;
  stateCovered: boolean;
}

interface CitizenSafetyWorkspaceProps {
  onDispatchAlert?: (draft: AlertDraftInput) => void;
  onOpenForecast?: () => void;
}

interface CitizenFormState {
  mode: CitizenMode;
  state: string;
  amountInr: string;
  channel: CitizenChannel;
  scamPattern: CitizenScamPattern;
  timeOfDay: CitizenTimeBucket;
  minutesSinceTransfer: string;
  redFlags: RedFlagId[];
}

const DEFAULT_FORM: CitizenFormState = {
  mode: 'before_payment',
  state: 'Maharashtra',
  amountInr: '45000',
  channel: 'UPI / QR',
  scamPattern: 'UPI Collect / QR Scan to Receive',
  timeOfDay: 'evening',
  minutesSinceTransfer: '18',
  redFlags: ['qr_to_receive', 'new_payee_large_amount'],
};

const QUICK_SCENARIOS: Array<{ label: string; state: CitizenFormState }> = [
  {
    label: 'UPI QR Refund Scam',
    state: {
      mode: 'before_payment',
      state: 'Maharashtra',
      amountInr: '45000',
      channel: 'UPI / QR',
      scamPattern: 'UPI Collect / QR Scan to Receive',
      timeOfDay: 'evening',
      minutesSinceTransfer: '15',
      redFlags: ['qr_to_receive', 'new_payee_large_amount'],
    },
  },
  {
    label: 'Digital Arrest (Already Paid)',
    state: {
      mode: 'already_sent',
      state: 'Karnataka',
      amountInr: '185000',
      channel: 'IMPS / NEFT',
      scamPattern: 'Digital Arrest / Police Threat',
      timeOfDay: 'afternoon',
      minutesSinceTransfer: '22',
      redFlags: ['urgent_threat', 'new_payee_large_amount'],
    },
  },
  {
    label: 'Routine Personal Transfer',
    state: {
      mode: 'before_payment',
      state: 'Tamil Nadu',
      amountInr: '3500',
      channel: 'UPI / QR',
      scamPattern: 'Normal Personal / Merchant Transfer',
      timeOfDay: 'morning',
      minutesSinceTransfer: '0',
      redFlags: [],
    },
  },
];

const TIME_CHOICES: Array<{ id: CitizenTimeBucket; label: string }> = [
  { id: 'morning', label: 'Morning (6 AM – 12 PM)' },
  { id: 'afternoon', label: 'Afternoon (12 PM – 6 PM)' },
  { id: 'evening', label: 'Evening (6 PM – 12 AM)' },
  { id: 'night', label: 'Night (12 AM – 6 AM)' },
];

function riskColorClass(tier: CitizenAssessmentResult['riskTier']): string {
  if (tier === 'Critical Fraud Risk') return 'text-red-700';
  if (tier === 'High Risk') return 'text-red-600';
  if (tier === 'Elevated Caution') return 'text-amber-700';
  return 'text-emerald-700';
}

function riskBarColor(tier: CitizenAssessmentResult['riskTier']): string {
  if (tier === 'Critical Fraud Risk') return 'bg-red-600';
  if (tier === 'High Risk') return 'bg-red-500';
  if (tier === 'Elevated Caution') return 'bg-amber-500';
  return 'bg-emerald-600';
}

export function CitizenSafetyWorkspace({
  onDispatchAlert,
  onOpenForecast,
}: CitizenSafetyWorkspaceProps) {
  const [form, setForm] = useState<CitizenFormState>(DEFAULT_FORM);
  const initialAssessment = useMemo(
    () =>
      evaluateCitizenRisk({
        mode: DEFAULT_FORM.mode,
        state: DEFAULT_FORM.state,
        amountInr: Number(DEFAULT_FORM.amountInr),
        channel: DEFAULT_FORM.channel,
        scamPattern: DEFAULT_FORM.scamPattern,
        timeOfDay: DEFAULT_FORM.timeOfDay,
        minutesSinceTransfer: Number(DEFAULT_FORM.minutesSinceTransfer),
        redFlags: DEFAULT_FORM.redFlags,
      }),
    []
  );

  const [assessment, setAssessment] = useState<CitizenAssessmentResult>(initialAssessment);
  const [hotspot, setHotspot] = useState<RegionalHotspotMatch | null>(null);
  const [checking, setChecking] = useState(false);
  const [amountError, setAmountError] = useState<string | null>(null);
  const [checkedSteps, setCheckedSteps] = useState<Record<number, boolean>>({});
  const [copiedDraft, setCopiedDraft] = useState(false);
  const reqIdRef = useRef(0);

  const runAssessment = useCallback(async (nextForm: CitizenFormState) => {
    const parsedAmount = Number(nextForm.amountInr.replace(/[₹,\s]/g, ''));
    if (!Number.isFinite(parsedAmount) || parsedAmount < 100 || parsedAmount > 100_000_000) {
      setAmountError('Enter an amount between ₹100 and ₹10,00,00,000.');
      return;
    }
    setAmountError(null);

    const parsedMins = Math.max(0, Math.min(43200, Number(nextForm.minutesSinceTransfer) || 0));
    const payload = {
      mode: nextForm.mode,
      state: nextForm.state,
      amountInr: parsedAmount,
      channel: nextForm.channel,
      scamPattern: nextForm.scamPattern,
      timeOfDay: nextForm.timeOfDay,
      minutesSinceTransfer: parsedMins,
      redFlags: nextForm.redFlags,
    };

    const reqId = ++reqIdRef.current;
    setChecking(true);

    try {
      const res = await fetch('/api/citizen/assess', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = (await res.json()) as {
          assessment?: CitizenAssessmentResult;
          regionalHotspot?: RegionalHotspotMatch | null;
        };
        if (reqId === reqIdRef.current && data.assessment) {
          setAssessment(data.assessment);
          setHotspot(data.regionalHotspot ?? null);
          setChecking(false);
          return;
        }
      }
    } catch {
      // Fallback seamlessly to identical deterministic local scorer
    }

    if (reqId === reqIdRef.current) {
      setAssessment(evaluateCitizenRisk(payload));
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      runAssessment(form);
    }, 140);
    return () => window.clearTimeout(timer);
  }, [form, runAssessment]);

  const toggleRedFlag = (id: RedFlagId) => {
    setForm((prev) => ({
      ...prev,
      redFlags: prev.redFlags.includes(id)
        ? prev.redFlags.filter((f) => f !== id)
        : [...prev.redFlags, id],
    }));
  };

  const handleCopyDraft = async () => {
    try {
      await navigator.clipboard.writeText(assessment.bankFreezeDraft);
      setCopiedDraft(true);
      window.setTimeout(() => setCopiedDraft(false), 2200);
    } catch {
      setCopiedDraft(false);
    }
  };

  const handleEscalateToAlerts = () => {
    if (!onDispatchAlert) return;
    const parsedAmount = Number(form.amountInr.replace(/[₹,\s]/g, '')) || 45000;
    onDispatchAlert({
      geographicId: hotspot?.geographicId ?? 'IND_DIST_013',
      district: hotspot?.district ?? 'Mumbai Suburban',
      state: hotspot?.state ?? form.state,
      probability: Math.max(assessment.riskProbability, hotspot?.predictedProbability ?? 0.52),
      expected7dCount: hotspot?.expected7dCount ?? 12.4,
      bankName: hotspot?.topBank ?? 'SBI',
      channel: assessment.mappedForecastChannel,
      fraudType:
        assessment.mappedForecastFraudType !== 'ANY'
          ? assessment.mappedForecastFraudType
          : form.scamPattern,
      amountInr: parsedAmount,
    });
  };

  return (
    <div className="space-y-6">
      {/* Page Header & Quick Example Scenarios */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Scam Risk Checker &amp; 1930 Emergency Helper
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Check a suspicious UPI, bank, or ATM transaction in real time before sending money—or get an immediate 1930 Golden-Hour freeze plan if money was already transferred.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <span className="text-xs text-slate-500 mr-1">Try scenario:</span>
          {QUICK_SCENARIOS.map((sc) => (
            <button
              key={sc.label}
              type="button"
              onClick={() => {
                setForm(sc.state);
                setCheckedSteps({});
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {sc.label}
            </button>
          ))}
        </div>
      </section>

      {/* Main 2-Column Interactive Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Real-Time Assessment Form */}
        <section
          aria-labelledby="citizen-form-heading"
          className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5"
        >
          <div className="flex items-center justify-between pb-4 border-b border-slate-200">
            <h2 id="citizen-form-heading" className="text-base font-semibold text-slate-900">
              Transaction &amp; Scam Details
            </h2>
            <button
              type="button"
              onClick={() => {
                setForm(DEFAULT_FORM);
                setCheckedSteps({});
              }}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 inline-flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>

          {/* Segmented Situation Switch */}
          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-700">Current Situation</span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md" role="tablist" aria-label="Current situation">
              <button
                type="button"
                role="tab"
                aria-selected={form.mode === 'before_payment'}
                onClick={() => setForm((p) => ({ ...p, mode: 'before_payment' }))}
                className={`py-2 px-3 text-xs font-medium rounded-sm transition-colors whitespace-nowrap cursor-pointer ${
                  form.mode === 'before_payment'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Check Before Paying
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={form.mode === 'already_sent'}
                onClick={() => setForm((p) => ({ ...p, mode: 'already_sent' }))}
                className={`py-2 px-3 text-xs font-medium rounded-sm transition-colors whitespace-nowrap cursor-pointer ${
                  form.mode === 'already_sent'
                    ? 'bg-red-700 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                I Already Sent Money
              </button>
            </div>
          </div>

          {/* State & Amount */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label htmlFor="citizen-state" className="block text-xs font-medium text-slate-700">
                Your State / UT
              </label>
              <select
                id="citizen-state"
                value={form.state}
                onChange={(e) => setForm((p) => ({ ...p, state: e.target.value }))}
                className="w-full text-sm border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
              >
                {INDIAN_STATES_LIST.map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="citizen-amount" className="block text-xs font-medium text-slate-700">
                Amount (INR)
              </label>
              <div className="relative">
                <span
                  aria-hidden="true"
                  className="absolute left-3 top-1/2 -translate-y-1/2 text-sm font-mono text-slate-500"
                >
                  ₹
                </span>
                <input
                  id="citizen-amount"
                  type="text"
                  inputMode="numeric"
                  value={form.amountInr}
                  onChange={(e) => setForm((p) => ({ ...p, amountInr: e.target.value }))}
                  className={`w-full text-sm font-mono tabular-nums border rounded-md pl-7 pr-3 py-2 bg-white text-slate-900 ${
                    amountError ? 'border-red-500' : 'border-slate-300'
                  }`}
                />
              </div>
              {amountError && (
                <p role="alert" className="text-[11px] text-red-700">
                  {amountError}
                </p>
              )}
            </div>
          </div>

          {/* Payment Channel & Time */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label htmlFor="citizen-channel" className="block text-xs font-medium text-slate-700">
                Payment Channel
              </label>
              <select
                id="citizen-channel"
                value={form.channel}
                onChange={(e) =>
                  setForm((p) => ({ ...p, channel: e.target.value as CitizenChannel }))
                }
                className="w-full text-sm border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
              >
                {CITIZEN_CHANNELS.map((ch) => (
                  <option key={ch} value={ch}>
                    {ch}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="citizen-time" className="block text-xs font-medium text-slate-700">
                Time Window
              </label>
              <select
                id="citizen-time"
                value={form.timeOfDay}
                onChange={(e) =>
                  setForm((p) => ({ ...p, timeOfDay: e.target.value as CitizenTimeBucket }))
                }
                className="w-full text-sm border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
              >
                {TIME_CHOICES.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Scam Scenario */}
          <div className="space-y-1.5">
            <label htmlFor="citizen-pattern" className="block text-xs font-medium text-slate-700">
              How did this transaction start?
            </label>
            <select
              id="citizen-pattern"
              value={form.scamPattern}
              onChange={(e) =>
                setForm((p) => ({ ...p, scamPattern: e.target.value as CitizenScamPattern }))
              }
              className="w-full text-sm border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
            >
              {CITIZEN_SCAM_PATTERNS.map((pat) => (
                <option key={pat} value={pat}>
                  {pat}
                </option>
              ))}
            </select>
          </div>

          {/* Minutes Elapsed (only when Already Sent Money) */}
          {form.mode === 'already_sent' && (
            <div className="space-y-1.5 pt-1">
              <label htmlFor="citizen-minutes" className="block text-xs font-medium text-red-800">
                Minutes elapsed since money was debited
              </label>
              <input
                id="citizen-minutes"
                type="number"
                min={0}
                max={43200}
                value={form.minutesSinceTransfer}
                onChange={(e) => setForm((p) => ({ ...p, minutesSinceTransfer: e.target.value }))}
                className="w-full text-sm font-mono tabular-nums border border-red-300 rounded-md px-3 py-2 bg-red-50/40 text-slate-900"
              />
              <p className="text-[11px] text-slate-600">
                Reporting within 60 minutes maximizes bank lien success on National Helpline 1930.
              </p>
            </div>
          )}

          {/* Behavioral Red Flags */}
          <fieldset className="space-y-2.5 pt-2 border-t border-slate-200">
            <legend className="text-xs font-semibold text-slate-800">
              Observed Warning Signals (select any that apply)
            </legend>
            <div className="space-y-2">
              {RED_FLAG_OPTIONS.map((flag) => {
                const checked = form.redFlags.includes(flag.id);
                return (
                  <label
                    key={flag.id}
                    className={`flex items-start gap-2.5 p-2.5 rounded-md border text-xs cursor-pointer transition-colors ${
                      checked
                        ? 'bg-slate-50 border-slate-400 text-slate-900'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleRedFlag(flag.id)}
                      className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                    />
                    <span className="leading-snug">{flag.label}</span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        </section>

        {/* Right Column: Instant Verdict, Golden-Hour Plan & Feature Attribution */}
        <div className="lg:col-span-7 space-y-6" aria-busy={checking}>
          {/* Risk Verdict & Actions */}
          <section
            aria-labelledby="risk-verdict-heading"
            className="bg-white border border-slate-200 rounded-lg p-6 space-y-5"
          >
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-4 border-b border-slate-200">
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-xs text-slate-500">
                  <span>
                    {(assessment as CitizenAssessmentResult & { engine?: string }).engine ||
                      'Python 3 Logistic Risk Classifier'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{assessment.scoringLatencyMs} ms</span>
                  <span aria-hidden="true">·</span>
                  <span>Zero PII Stored</span>
                </div>
                <h2
                  id="risk-verdict-heading"
                  className={`text-2xl font-bold flex items-center gap-2 ${riskColorClass(assessment.riskTier)}`}
                >
                  {assessment.riskProbability >= 0.5 ? (
                    <AlertTriangle className="w-6 h-6 shrink-0" aria-hidden="true" />
                  ) : (
                    <ShieldCheck className="w-6 h-6 shrink-0" aria-hidden="true" />
                  )}
                  <span>{assessment.riskTier}</span>
                </h2>
              </div>

              <div className="sm:text-right shrink-0">
                <p className="text-xs text-slate-500">Estimated Fraud Probability</p>
                <p
                  className={`text-3xl font-bold font-mono tabular-nums ${riskColorClass(assessment.riskTier)}`}
                >
                  {(assessment.riskProbability * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            {/* Calibrated Probability Meter */}
            <div className="space-y-2">
              <div
                className="w-full h-2.5 bg-slate-100 rounded-sm overflow-hidden"
                role="progressbar"
                aria-valuenow={Math.round(assessment.riskProbability * 100)}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Estimated fraud risk probability"
              >
                <div
                  className={`h-full transition-all duration-200 ${riskBarColor(assessment.riskTier)}`}
                  style={{ width: `${Math.round(assessment.riskProbability * 100)}%` }}
                />
              </div>
              <p className="text-sm font-medium text-slate-900 leading-relaxed">
                {assessment.recommendedVerdict}
              </p>
            </div>

            {/* Golden-Hour Emergency Window (Shown when Already Sent Money) */}
            {assessment.goldenHour && (
              <div className="pt-4 border-t border-slate-200 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-red-800 inline-flex items-center gap-1.5">
                    <Clock className="w-4 h-4" aria-hidden="true" />
                    <span>{assessment.goldenHour.windowLabel}</span>
                  </h3>
                  <a
                    href="tel:1930"
                    className="px-3.5 py-1.5 text-xs font-semibold text-white bg-red-700 hover:bg-red-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    <PhoneCall className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Call 1930 Helpline</span>
                  </a>
                </div>
                <p className="text-xs text-slate-700 leading-relaxed">
                  {assessment.goldenHour.summary}
                </p>
                <p className="text-xs text-slate-500 leading-relaxed">
                  {assessment.goldenHour.nationalContext}
                </p>
              </div>
            )}

            {/* Direct Operational Actions */}
            <div className="pt-4 border-t border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-slate-600">
                {hotspot ? (
                  <span>
                    Nearest modeled cash-out hotspot:{' '}
                    <strong className="text-slate-900">
                      {hotspot.district}, {hotspot.state}
                    </strong>{' '}
                    (
                    <span className="font-mono tabular-nums">
                      {(hotspot.predictedProbability * 100).toFixed(1)}%
                    </span>{' '}
                    activity likelihood)
                  </span>
                ) : (
                  <span>Ready to escalate anonymized metadata to the Cyber Police Alerts queue.</span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {onDispatchAlert && (
                  <button
                    type="button"
                    onClick={handleEscalateToAlerts}
                    className="px-3.5 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Bell className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Escalate to Police Alerts</span>
                  </button>
                )}
                {onOpenForecast && (
                  <button
                    type="button"
                    onClick={onOpenForecast}
                    className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md whitespace-nowrap cursor-pointer"
                  >
                    Open District Forecast
                  </button>
                )}
              </div>
            </div>
          </section>

          {/* Transparent ML Risk Signal Breakdown */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Why the Model Gave This Score (Feature Contributions)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Additive log-odds weights from the real-time logistic risk classifier
              </p>
            </div>
            <div className="divide-y divide-slate-200">
              {assessment.signals.map((sig, i) => (
                <div key={i} className="px-6 py-3.5 flex items-start justify-between gap-4">
                  <div className="space-y-0.5">
                    <p className="text-xs font-semibold text-slate-900">{sig.factor}</p>
                    <p className="text-xs text-slate-600 leading-relaxed">{sig.explanation}</p>
                  </div>
                  <div className="text-right shrink-0">
                    <span
                      className={`font-mono text-xs font-semibold tabular-nums ${
                        sig.logOddsDelta > 0 ? 'text-red-700' : 'text-emerald-700'
                      }`}
                    >
                      {sig.logOddsDelta > 0 ? `+${sig.logOddsDelta.toFixed(2)}` : sig.logOddsDelta.toFixed(2)}
                    </span>
                    <p className="text-[11px] text-slate-500">{sig.impact} impact</p>
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Actionable Step-by-Step Checklist + Ready-to-Copy Bank Freeze Draft */}
          <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
            <div className="pb-3 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                {form.mode === 'already_sent'
                  ? 'Immediate 1930 & Bank Lien Action Checklist'
                  : 'Recommended Prevention Steps'}
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Check off each step as you complete it. Official portals: 1930 helpline · cybercrime.gov.in · sancharsaathi.gov.in
              </p>
            </div>

            <ol className="space-y-3">
              {assessment.actionChecklist.map((step) => {
                const done = Boolean(checkedSteps[step.stepNumber]);
                return (
                  <li key={step.stepNumber} className="flex items-start gap-3">
                    <button
                      type="button"
                      onClick={() =>
                        setCheckedSteps((prev) => ({ ...prev, [step.stepNumber]: !prev[step.stepNumber] }))
                      }
                      aria-pressed={done}
                      aria-label={`Mark step ${step.stepNumber} complete`}
                      className={`mt-0.5 w-5 h-5 rounded border flex items-center justify-center shrink-0 cursor-pointer transition-colors ${
                        done
                          ? 'bg-emerald-600 border-emerald-600 text-white'
                          : 'bg-white border-slate-300 text-transparent hover:border-slate-500'
                      }`}
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                    <div className="space-y-0.5 flex-1">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span
                          className={`font-semibold ${
                            done ? 'line-through text-slate-400' : 'text-slate-900'
                          }`}
                        >
                          {step.stepNumber}. {step.title}
                        </span>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span
                          className={`font-medium ${
                            step.urgency === 'Immediate'
                              ? 'text-red-700'
                              : step.urgency === 'Within 1 Hour'
                              ? 'text-amber-700'
                              : 'text-slate-500'
                          }`}
                        >
                          {step.urgency}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600 leading-relaxed">{step.detail}</p>
                    </div>
                  </li>
                );
              })}
            </ol>

            {/* Bank Nodal Freeze Draft */}
            <div className="pt-4 border-t border-slate-200 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h4 className="text-xs font-semibold text-slate-800">
                  Ready-to-Send Bank Fraud Desk / NCRP Summary Draft
                </h4>
                <button
                  type="button"
                  onClick={handleCopyDraft}
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                >
                  {copiedDraft ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                      <span className="text-emerald-700">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Copy Draft</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 bg-slate-50 border border-slate-200 rounded-md text-[11px] font-mono text-slate-700 whitespace-pre-wrap leading-relaxed overflow-x-auto">
                {assessment.bankFreezeDraft}
              </pre>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
