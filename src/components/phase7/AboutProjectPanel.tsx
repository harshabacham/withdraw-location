import { CheckCircle2, Info, ShieldCheck, AlertTriangle, Database, Cpu } from 'lucide-react';
import type { Phase7DashboardBundle } from '../../types/phase7';

interface AboutProjectPanelProps {
  bundle: Phase7DashboardBundle;
}

const PHASE_AUDIT_STATUS = [
  {
    phase: 'Phase 1',
    title: 'Problem Understanding & Research',
    status: 'Completed & Verified',
    summary:
      'Defined supervised classification + regression framing for district-level 7-day cybercrime cash-withdrawal reporting forecasts, anti-leakage rules, and system architecture.',
  },
  {
    phase: 'Phase 2',
    title: 'Dataset Collection & Understanding',
    status: 'Completed & Verified',
    summary:
      'Collected 34,182 real Chicago Deceptive Practice records (stress-test reference) and generated a documented 45,047-row synthetic Indian cybercrime metadata prototype with explicit synthetic provenance.',
  },
  {
    phase: 'Phase 3',
    title: 'Data Preprocessing & EDA',
    status: 'Completed & Verified',
    summary:
      'Removed 179 exact duplicates, enforced withdrawal-event filtering (35,900 events), engineered 58 leakage-free spatiotemporal & banking features across 3,880 district-weeks with 7-day embargoes.',
  },
  {
    phase: 'Phase 4',
    title: 'Supervised ML Model Development',
    status: 'Completed & Verified',
    summary:
      'Trained and saved 4 supervised classifiers + 3 baselines and 5 supervised regressors + 3 baselines using train-only fitted preprocessing pipelines.',
  },
  {
    phase: 'Phase 5',
    title: 'Model Evaluation & Optimization',
    status: 'Completed (Artifacts Partially Preserved)',
    summary:
      'Ran 5-fold embargoed expanding-window CV, validation-only threshold tuning (0.42), SHAP explainability, and one-time locked Test audit. Verified metrics preserved in phase5VerifiedSummary.json.',
  },
  {
    phase: 'Phase 6',
    title: 'Geographic Analysis & Forecasting',
    status: 'Completed & Verified (14/14 Gate)',
    summary:
      'Generated prospective 2026-01-01 to 2026-01-07 district forecasts for all 40 districts with split-conformal 80%/90% intervals, separate rankings, Folium/Plotly maps, and 10 static figures.',
  },
  {
    phase: 'Phase 7',
    title: 'Web Dashboard & Intelligence Reports',
    status: 'Completed & Verified',
    summary:
      'Built full-stack Express + React intelligence dashboard with interactive Leaflet/Folium/Plotly maps, SHAP explainability, model diagnostics, and PDF/CSV/Markdown/JSON report exports.',
  },
  {
    phase: 'Phase 8',
    title: 'Final Testing, Validation & Documentation',
    status: 'Completed & Verified',
    summary:
      'Executed automated dataset, leakage, geographic, API, security, and end-to-end tests; hardened small-count API privacy masking; produced 14 final technical documents and SIH 2026 presentation pack.',
  },
];

export function AboutProjectPanel({ bundle }: AboutProjectPanelProps) {
  const clsTest = bundle.modelMetadata.classification_final.final_test_metrics_selected_th;
  const regTest = bundle.modelMetadata.regression_final.final_test_metrics;

  return (
    <div className="space-y-8">
      {/* Header Summary */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 lg:p-8 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-500">
          <span>SMART INDIA HACKATHON 2026 · PROBLEM ID: SIH26184</span>
          <span>SUPERVISED ML PROTOTYPE · ZERO PII</span>
        </div>
        <h1 className="text-2xl font-bold text-slate-900">
          Cybercrime Cash-Withdrawal Location Forecasting
        </h1>
        <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
          An end-to-end supervised machine learning system designed to estimate likely geographic
          district clusters of elevated cybercrime-related cash-withdrawal reporting activity from
          aggregated complaint metadata — including temporal dynamics, reported transaction amounts,
          banking channel distributions, and district-level spatial context.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <p className="text-xs text-slate-500">Geographic Scope</p>
            <p className="text-lg font-bold font-mono text-slate-900 mt-0.5">40 Districts · 10 States</p>
            <p className="text-xs text-slate-600 mt-1">District administrative centroids</p>
          </div>
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <p className="text-xs text-slate-500">Selected Classifier (Locked Test)</p>
            <p className="text-lg font-bold font-mono text-blue-800 mt-0.5">
              PR-AUC {clsTest.pr_auc.toFixed(4)}
            </p>
            <p className="text-xs text-slate-600 mt-1">
              {bundle.modelMetadata.classification_final.selected_model_name} (th=
              {bundle.modelMetadata.classification_final.selected_threshold})
            </p>
          </div>
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <p className="text-xs text-slate-500">Selected Regressor (Locked Test)</p>
            <p className="text-lg font-bold font-mono text-slate-900 mt-0.5">
              MAE {regTest.mae.toFixed(4)}
            </p>
            <p className="text-xs text-slate-600 mt-1">
              {bundle.modelMetadata.regression_final.selected_model_name} (RMSE {regTest.rmse.toFixed(2)})
            </p>
          </div>
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <p className="text-xs text-slate-500">Phase 6 Validation Gate</p>
            <p className="text-lg font-bold font-mono text-emerald-700 mt-0.5">
              {bundle.validation.checks_passed}/{bundle.validation.checks_total} Passed
            </p>
            <p className="text-xs text-slate-600 mt-1">Leak-free, finite, zero PII verified</p>
          </div>
        </div>
      </section>

      {/* Dataset Provenance & Synthetic Disclosure */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2 text-slate-900">
            <Database className="w-4 h-4 text-blue-700" />
            <h2 className="text-base font-semibold">Dataset Provenance &amp; Explicit Labeling</h2>
          </div>
          <div className="space-y-3 text-xs text-slate-700 leading-relaxed">
            <div className="p-3.5 bg-amber-50 border border-amber-200 rounded-md space-y-1">
              <p className="font-semibold text-amber-950">
                Primary Modeling Dataset — EXPLICITLY SYNTHETIC PROTOTYPE
              </p>
              <p className="text-amber-900">
                <span className="font-mono">synthetic_india_cybercrime_withdrawals_2024_2025.csv</span>{' '}
                (45,047 raw rows → 44,868 deduplicated events → 35,900 withdrawal-related events
                across 40 Indian districts, Jan 2024 – Dec 2025). Generated strictly for reproducible
                pipeline prototyping because NCRP/I4C case-level withdrawal records are restricted.
                Synthetic-data metrics do NOT prove real-world operational effectiveness.
              </p>
            </div>
            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <p className="font-semibold text-slate-900">
                Real-World Reference Dataset — Open Government Stress Test
              </p>
              <p>
                <span className="font-mono">chicago_deceptive_practice_2023_2024.csv</span> (34,182
                real Chicago Police Department open-data records, 2023–2024). Used solely to stress-test
                spatiotemporal sparsity, ATM/bank location context, and reporting lags — never mixed
                into Indian district training splits.
              </p>
            </div>
            <p>
              <strong>Location Distinction:</strong> Complaint filing locations, reported transaction
              locations, and verified cash-withdrawal locations are explicitly distinguished in the
              schema. Only records flagged <span className="font-mono">is_withdrawal_related == True</span>{' '}
              enter the target count; non-withdrawal complaints serve only as a separate lagging
              contextual feature (<span className="font-mono">non_withdrawal_complaint_count_30d</span>).
            </p>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2 text-slate-900">
            <Cpu className="w-4 h-4 text-blue-700" />
            <h2 className="text-base font-semibold">Supervised ML Architecture &amp; Honesty Notes</h2>
          </div>
          <div className="space-y-3 text-xs text-slate-700 leading-relaxed">
            <p>
              <strong>Dual Supervised Framing (Strictly Separate Outputs):</strong>
            </p>
            <ul className="list-disc pl-5 space-y-1.5">
              <li>
                <strong>Classification Task:</strong> Estimates the probability that a district will
                experience elevated withdrawal reporting (<span className="font-mono">&gt;= 13</span>{' '}
                events in the next 7 days; threshold derived exclusively on the training split 80th
                quantile). Selected model: <span className="font-mono">logistic_regression_tuned</span>{' '}
                with validation-tuned decision threshold <span className="font-mono">0.42</span>.
              </li>
              <li>
                <strong>Regression Task:</strong> Estimates the exact non-negative count of reported
                withdrawal events over the next 7 days, paired with validation-calibrated
                split-conformal 80% (±{bundle.uncertainty.regression_uncertainty.conformal_80_halfwidth_q.toFixed(2)})
                and 90% (±{bundle.uncertainty.regression_uncertainty.conformal_90_halfwidth_q.toFixed(2)})
                prediction intervals. Selected ML model:{' '}
                <span className="font-mono">xgboost_regressor_tuned</span>.
              </li>
            </ul>
            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <p className="font-semibold text-slate-900 flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
                <span>Honest Regression Baseline Benchmark</span>
              </p>
              <p>{bundle.modelMetadata.regression_final.baseline_honesty_verdict}</p>
            </div>
          </div>
        </div>
      </section>

      {/* Responsible Use & Privacy Governance */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex items-center gap-2 text-slate-900">
          <ShieldCheck className="w-4 h-4 text-emerald-700" />
          <h2 className="text-base font-semibold">Security, Privacy &amp; Responsible-Use Safeguards</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-xs text-slate-700">
          <div className="p-4 border border-slate-200 rounded-md space-y-1">
            <p className="font-semibold text-slate-900">No Individual Profiling</p>
            <p>
              All features and predictions operate exclusively at the aggregated administrative
              district level. The system never scores, labels, or identifies any individual person as
              a suspect or criminal.
            </p>
          </div>
          <div className="p-4 border border-slate-200 rounded-md space-y-1">
            <p className="font-semibold text-slate-900">Zero PII &amp; Small-Count Masking</p>
            <p>
              No names, phone numbers, account numbers, Aadhaar/PAN IDs, or IP addresses exist in any
              dataset or API response. Observed 7-day district counts below 5 are masked as{' '}
              <span className="font-mono">&lt;5 (suppressed)</span> in public tables, APIs, and exports.
            </p>
          </div>
          <div className="p-4 border border-slate-200 rounded-md space-y-1">
            <p className="font-semibold text-slate-900">Reporting Patterns ≠ Confirmed Crime</p>
            <p>
              Outputs forecast historical complaint-reporting patterns only. All analytical alerts
              require independent human verification against authorized live intake systems prior to
              operational coordination.
            </p>
          </div>
        </div>
      </section>

      {/* Phase 1-8 Verified Lifecycle Audit */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex items-center gap-2">
          <Info className="w-4 h-4 text-blue-700" />
          <h2 className="text-base font-semibold text-slate-900">
            Eight-Phase SIH26184 Project Audit Status
          </h2>
        </div>
        <div className="divide-y divide-slate-200">
          {PHASE_AUDIT_STATUS.map((item) => (
            <div
              key={item.phase}
              className="px-6 py-4 flex flex-col sm:flex-row sm:items-start justify-between gap-3 text-xs"
            >
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <span className="font-mono font-semibold text-slate-500">{item.phase}</span>
                  <span className="font-semibold text-slate-900">{item.title}</span>
                </div>
                <p className="text-slate-600 leading-relaxed max-w-3xl">{item.summary}</p>
              </div>
              <span className="inline-flex items-center gap-1 font-mono font-semibold text-emerald-700 shrink-0">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>{item.status}</span>
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
