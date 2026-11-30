import { ArrowRight } from 'lucide-react';
import { ROADMAP_ITEMS } from '../data/catalog';
import type { Phase3Bundle } from '../types/sih26184';

interface OverviewSectionProps {
  data: Phase3Bundle;
  onNavigate: (tab: 'overview' | 'visualizations' | 'audit' | 'features' | 'validation') => void;
}

export function OverviewSection({ data, onNavigate }: OverviewSectionProps) {
  const { eda, targets, validation, duplicates } = data;
  const { dimensions } = eda;
  const splitEntries = [
    { key: 'Train', s: targets.splits.train, role: 'Model & Preprocessor Fit Only' },
    { key: 'Validation', s: targets.splits.val, role: 'Hyperparameter & Threshold Tuning' },
    { key: 'Locked Test', s: targets.splits.test, role: 'Final Unbiased Holdout Only' },
  ];

  return (
    <div className="space-y-8">
      {/* Editorial Summary Header + Disclosure */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-6">
          <div className="max-w-3xl space-y-2.5">
            <p className="text-xs font-medium text-slate-500">
              SIH 2026 · Problem ID SIH26184 · Supervised ML Prototype · Phases 1–3 Verified
            </p>
            <h1 className="text-2xl lg:text-3xl font-bold tracking-tight text-slate-900">
              Cybercrime Cash-Withdrawal Location Forecasting
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Supervised classification and regression preprocessing workbench estimating elevated district-level
              cash-withdrawal activity from historical complaint metadata (time, reported amount, bank, and district
              geography). Predictive model training begins in Phase 4 after review of these verified Phase 3 artifacts.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('visualizations')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <span>Inspect EDA Charts</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="mt-5 pt-4 border-t border-slate-200 text-xs text-slate-600 flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <span className="font-semibold text-amber-800">Dataset Disclosure:</span>
          <span>
            Documented Synthetic Indian Prototype (2024–2025, 40 canonical districts across 10 states) used while
            restricted real I4C/NCRP 1930 event logs are unavailable publicly.
          </span>
          <span aria-hidden="true">·</span>
          <span>District-level spatial precision only (no ATM-level claims).</span>
        </div>
      </section>

      {/* Pipeline Funnel Strip (Single-Elevation Metric Row) */}
      <section aria-label="Verified Phase 3 Pipeline Metrics">
        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <p className="text-xs font-medium text-slate-500">Raw Prototype Events</p>
            <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {dimensions.raw_rows.toLocaleString()}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {dimensions.raw_cols} cols · Read-only untouched
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <p className="text-xs font-medium text-slate-500">Cleaned Deduplicated</p>
            <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {dimensions.cleaned_all_events_rows.toLocaleString()}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              -{duplicates.rows_removed} exact dups · {dimensions.unique_districts} districts
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <p className="text-xs font-medium text-slate-500">Withdrawal Events</p>
            <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {dimensions.withdrawal_events_rows.toLocaleString()}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {dimensions.withdrawal_events_pct_of_cleaned.toFixed(2)}% of cleaned records
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <p className="text-xs font-medium text-slate-500">District-Week Panel</p>
            <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {dimensions.panel_rows_post_embargo.toLocaleString()}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              58 features · 75 encoded cols
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5 col-span-2 md:col-span-1">
            <p className="text-xs font-medium text-slate-500">Validation Gate</p>
            <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-emerald-700">
              {validation.passed_count} / {validation.total_checks} Passed
            </p>
            <p className="mt-1 text-xs text-slate-500">
              0 NaNs · 7-day embargo verified
            </p>
          </div>
        </div>
      </section>

      {/* Chronological Split & Target Summary Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Chronological Splits &amp; Supervised Target Distributions
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Frozen train-only threshold τ = {targets.classification_target.threshold_tau_train} withdrawals/7d (Q80 on
              Train only) · {targets.embargo_policy.embargo_rows_excluded} embargo rows excluded ({targets.embargo_policy.embargo_1_dates[0]},{' '}
              {targets.embargo_policy.embargo_2_dates[0]})
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('validation')}
            className="text-xs font-medium text-blue-700 hover:text-blue-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            View 12 Leakage Checks →
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-3 px-6">Partition</th>
                <th className="py-3 px-4">Reference Cutoffs</th>
                <th className="py-3 px-4 text-right">Weeks</th>
                <th className="py-3 px-4 text-right">Rows</th>
                <th className="py-3 px-4 text-right">High Activity (%)</th>
                <th className="py-3 px-4 text-right">Mean Count</th>
                <th className="py-3 px-4 text-right">Var / Mean</th>
                <th className="py-3 px-6">Modeling Role</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {splitEntries.map(({ key, s, role }) => (
                <tr key={key} className="hover:bg-slate-50/70 transition-colors">
                  <td className="py-3 px-6 font-medium text-slate-900 whitespace-nowrap">{key}</td>
                  <td className="py-3 px-4 font-mono tabular-nums text-xs text-slate-600 whitespace-nowrap">
                    {s.date_start} → {s.date_end}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                    {s.unique_reference_dates}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900 font-medium">
                    {s.rows.toLocaleString()}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                    {s.high_activity_positive_pct.toFixed(2)}%
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                    {s.regression_target_stats.mean.toFixed(2)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                    {s.regression_target_stats.overdispersion_var_over_mean.toFixed(2)}
                  </td>
                  <td className="py-3 px-6 text-xs text-slate-600">{role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Channel Stratification + Top 10 District Concentration (2-column balanced grid) */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              Reported Amount by Withdrawal Channel
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Verified deduplicated withdrawal events with valid positive amounts
            </p>
          </div>
          <div className="overflow-x-auto flex-1">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-6">Channel</th>
                  <th className="py-2.5 px-4 text-right">Events</th>
                  <th className="py-2.5 px-4 text-right">Median (₹)</th>
                  <th className="py-2.5 px-6 text-right">Mean (₹)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(eda.amount_by_withdrawal_channel).map(([chan, stats]) => (
                  <tr key={chan} className="hover:bg-slate-50/70">
                    <td className="py-3 px-6 font-medium text-slate-900">{chan}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                      {stats.count.toLocaleString()}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900 font-medium">
                      ₹{Math.round(stats.median).toLocaleString('en-IN')}
                    </td>
                    <td className="py-3 px-6 text-right font-mono tabular-nums text-slate-600">
                      ₹{Math.round(stats.mean).toLocaleString('en-IN')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
          <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Top 10 Districts by Withdrawal Volume
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Top 10 capture {eda.district_pareto_concentration_pct.top_10_districts_share_pct}% · Top 20 capture{' '}
                {eda.district_pareto_concentration_pct.top_20_districts_share_pct}%
              </p>
            </div>
          </div>
          <div className="px-6 py-4 space-y-2.5 flex-1">
            {Object.entries(eda.top_10_districts_withdrawal).map(([dist, cnt]) => {
              const maxVal = Math.max(...Object.values(eda.top_10_districts_withdrawal));
              const pct = Math.round((cnt / maxVal) * 100);
              return (
                <div key={dist} className="grid grid-cols-[150px_1fr_64px] items-center gap-3 text-xs">
                  <span className="font-medium text-slate-800 truncate">{dist}</span>
                  <div className="h-2 bg-slate-100 rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-blue-700 rounded-sm"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="text-right font-mono tabular-nums text-slate-700">
                    {cnt.toLocaleString()}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Eight-Phase Engineering Roadmap */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            Eight-Phase SIH26184 Engineering Roadmap
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Strict gated delivery: predictive model training and forecasting UI begin only after Phase 3 approval
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-6">Phase</th>
                <th className="py-2.5 px-4">Milestone</th>
                <th className="py-2.5 px-4">Status</th>
                <th className="py-2.5 px-6">Key Deliverables</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {ROADMAP_ITEMS.map((item) => (
                <tr key={item.phase} className="hover:bg-slate-50/70">
                  <td className="py-3 px-6 font-mono text-xs font-semibold text-slate-900 whitespace-nowrap">
                    {item.phase}
                  </td>
                  <td className="py-3 px-4 font-medium text-slate-900">{item.title}</td>
                  <td className="py-3 px-4 whitespace-nowrap text-xs font-medium">
                    {item.status === 'Completed' && <span className="text-emerald-700">Completed</span>}
                    {item.status === 'Next Phase' && <span className="text-blue-700">Next Phase (Awaiting Approval)</span>}
                    {item.status === 'Planned' && <span className="text-slate-500">Planned</span>}
                  </td>
                  <td className="py-3 px-6 text-xs text-slate-600">{item.deliverables}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
