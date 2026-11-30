import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight, MapPin } from 'lucide-react';
import type { DistrictForecastArea, Phase7DashboardBundle } from '../../types/phase7';

interface ExecutiveOverviewProps {
  bundle: Phase7DashboardBundle;
  onInspectDistrict: (districtId: string) => void;
  onNavigateTab: (tab: 'map' | 'rankings' | 'models' | 'explainability' | 'reports') => void;
}

function formatInrCrores(amount: number): string {
  return `₹${(amount / 1e7).toFixed(2)} Cr`;
}

export function ExecutiveOverview({
  bundle,
  onInspectDistrict,
  onNavigateTab,
}: ExecutiveOverviewProps) {
  const { metadata, historicalSummary, historicalVsPredictedSummary, rankingComparison, validation, modelMetadata } =
    bundle;

  const flaggedAreas = [...bundle.areas]
    .filter((a) => a.predicted_class === 1)
    .sort((a, b) => a.classification_rank - b.classification_rank);

  const top12ChartData = [...bundle.areas]
    .sort((a, b) => a.regression_rank - b.regression_rank)
    .slice(0, 12)
    .map((a) => ({
      id: a.geographic_id,
      name: a.geographic_name.length > 14 ? `${a.geographic_name.slice(0, 13)}…` : a.geographic_name,
      fullName: a.geographic_name,
      state: a.state,
      observedRecent4w: Number(a.observed_recent_4w_weekly_avg.toFixed(2)),
      predicted7d: Number(a.predicted_event_count.toFixed(2)),
      probability: Number((a.predicted_probability * 100).toFixed(1)),
    }));

  const monthlyChartData = bundle.monthlySeries.map((m) => ({
    month: m.month,
    events: m.observedEvents,
    medianInr: Math.round(m.medianAmountInr),
  }));

  const natTotals = historicalVsPredictedSummary.national_7d_totals;
  const clsTest = modelMetadata.classification_final.final_test_metrics_selected_th;
  const regTest = modelMetadata.regression_final.final_test_metrics;

  return (
    <div className="space-y-8">
      {/* Executive Header Block */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 lg:p-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-2.5 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono">
              <span>SIH 2026 · SIH26184</span>
              <span aria-hidden="true">/</span>
              <span>Cutoff {metadata.forecast_cutoff_date}</span>
              <span aria-hidden="true">/</span>
              <span>Forecast Window {metadata.forecast_start_date} to {metadata.forecast_end_date}</span>
            </div>
            <h1 className="text-2xl lg:text-3xl font-bold tracking-tight text-slate-900">
              Cybercrime Cash-Withdrawal Geographic Intelligence
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Supervised classification (<span className="font-mono text-slate-800">{metadata.classification_model.model_name}</span>, threshold{' '}
              <span className="font-mono tabular-nums text-slate-800">{metadata.classification_model.decision_threshold}</span>) and count regression (
              <span className="font-mono text-slate-800">{metadata.regression_model.model_name}</span>) forecasts across{' '}
              <span className="tabular-nums font-medium text-slate-800">{metadata.supported_geographic_areas} Indian districts</span> in 10 states.
              Observed baselines and prospective forecasts remain strictly separated with zero arbitrary composite risk scores.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigateTab('map')}
              className="px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer flex items-center gap-1.5"
            >
              <MapPin className="w-3.5 h-3.5" />
              <span>Open District Map</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigateTab('reports')}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer flex items-center gap-1.5"
            >
              <span>Generate Report</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Mandatory Synthetic & Granularity Disclosure Strip */}
        <div className="mt-6 pt-4 border-t border-slate-200 flex flex-col md:flex-row md:items-center justify-between gap-2 text-xs text-slate-500">
          <p className="leading-relaxed">
            <span className="font-semibold text-slate-700">Data Scope & Responsible Use:</span>{' '}
            Documented Synthetic Indian Prototype Dataset at district administrative centroid granularity only (no ATM, street, or PII records). Analytical decision-support forecasts require human verification.
          </p>
          <span className="font-mono text-slate-600 shrink-0 whitespace-nowrap">
            Run {metadata.forecast_run_id}
          </span>
        </div>
      </section>

      {/* 5-Column Verified KPI Strip */}
      <section aria-label="Headline Forecast Metrics" className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Observed Events (2024–2025)</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
            {historicalSummary.coverage.total_observed_withdrawal_events.toLocaleString('en-IN')}
          </p>
          <p className="text-xs text-slate-500">
            {historicalSummary.coverage.districts_analyzed} districts · {historicalSummary.coverage.states_analyzed} states
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Prospective 7d Sum (Jan 1–7)</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
            {natTotals.predicted_prospective_7d_sum.toFixed(1)}
          </p>
          <p className="text-xs text-slate-500 font-mono tabular-nums">
            vs. {natTotals.observed_recent_4w_weekly_avg_sum.toFixed(1)} recent 4w avg
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Flagged High-Activity Areas</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-red-700">
            {flaggedAreas.length} / {metadata.supported_geographic_areas}
          </p>
          <p className="text-xs text-slate-500">
            Threshold P ≥ 0.42 · {bundle.uncertainty.classification_uncertainty.prospective_borderline_districts_count} borderline watch
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Locked Test Performance</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
            {clsTest.roc_auc.toFixed(3)} <span className="text-xs font-sans font-normal text-slate-500">ROC-AUC</span>
          </p>
          <p className="text-xs text-slate-500 font-mono tabular-nums">
            PR-AUC {clsTest.pr_auc.toFixed(3)} · Reg MAE {regTest.mae.toFixed(2)}
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Rank Agreement & Gate</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-emerald-700">
            {validation.checks_passed}/{validation.checks_total} Pass
          </p>
          <p className="text-xs text-slate-500 font-mono tabular-nums">
            Spearman ρ {rankingComparison.spearman_rank_correlation.toFixed(4)} · {rankingComparison.top_10_overlap_count}/10 overlap
          </p>
        </div>
      </section>

      {/* Primary Two-Column Visual Analytics */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        {/* Chart 1: Observed vs Prospective 7d Top 12 Districts */}
        <div className="bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Top 12 Districts: Observed 4-Week Baseline vs. Jan 1–7 Forecast
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Same-unit 7-day event comparison · Dashed line marks high-activity count threshold (τ = 13)
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('rankings')}
              className="text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              All 40 Districts
            </button>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={top12ChartData} margin={{ top: 10, right: 12, left: -12, bottom: 48 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  angle={-35}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    fontSize: '12px',
                    borderRadius: '6px',
                  }}
                  formatter={(value, name) => [
                    `${Number(value).toFixed(2)} events/7d`,
                    name === 'observedRecent4w' ? 'Observed Recent 4w Avg' : 'Predicted Jan 1–7',
                  ]}
                  labelFormatter={(_, payload) => {
                    const row = payload?.[0]?.payload as { fullName?: string; state?: string } | undefined;
                    return row ? `${row.fullName} (${row.state})` : '';
                  }}
                />
                <ReferenceLine y={13} stroke="#dc2626" strokeDasharray="4 4" strokeWidth={1.5} />
                <Bar dataKey="observedRecent4w" name="observedRecent4w" fill="#94a3b8" radius={[2, 2, 0, 0]} />
                <Bar dataKey="predicted7d" name="predicted7d" fill="#1d4ed8" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-auto pt-3 border-t border-slate-100 flex flex-wrap items-center gap-4 text-xs text-slate-600">
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-3 h-2.5 bg-slate-400 rounded-xs" />
              Observed Recent 4-Week Avg
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-3 h-2.5 bg-blue-700 rounded-xs" />
              Prospective 7d Forecast (XGBoost)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-3 border-t-2 border-dashed border-red-600" />
              High-Activity Cutoff (τ = 13)
            </span>
          </div>
        </div>

        {/* Chart 2: 24-Month Historical National Trend */}
        <div className="bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Historical Monthly Reported Withdrawal Volume (2024–2025)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Strictly observed baseline series with chronological Train / Validation / Locked Test split boundaries
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('models')}
              className="text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Split Audit
            </button>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={monthlyChartData} margin={{ top: 10, right: 12, left: -8, bottom: 18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  interval={2}
                />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} domain={['auto', 'auto']} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    fontSize: '12px',
                    borderRadius: '6px',
                  }}
                  formatter={(value) => [`${Number(value).toLocaleString('en-IN')} events`, 'Observed Monthly Events']}
                />
                <ReferenceLine x="2025-05" stroke="#d97706" strokeDasharray="4 4" label={{ value: 'Val Start', position: 'top', fontSize: 10, fill: '#b45309' }} />
                <ReferenceLine x="2025-09" stroke="#dc2626" strokeDasharray="4 4" label={{ value: 'Test Start', position: 'top', fontSize: 10, fill: '#b91c1c' }} />
                <Area
                  type="monotone"
                  dataKey="events"
                  stroke="#0f172a"
                  strokeWidth={2}
                  fill="#e2e8f0"
                  fillOpacity={0.65}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-auto pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span>
              Top 5 districts account for{' '}
              <strong className="font-mono tabular-nums text-slate-900">
                {historicalSummary.concentration_metrics.top_5_districts_share_pct}%
              </strong>{' '}
              of events; Top 10 account for{' '}
              <strong className="font-mono tabular-nums text-slate-900">
                {historicalSummary.concentration_metrics.top_10_districts_share_pct}%
              </strong>
              .
            </span>
            <span className="font-mono tabular-nums text-slate-500">
              Max/Min Ratio {historicalSummary.concentration_metrics.max_to_min_district_ratio}×
            </span>
          </div>
        </div>
      </section>

      {/* Bottom Split: Priority Watchlist (7 Flagged High-Activity Districts) + State-Level Baseline */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Flagged High-Activity Watchlist */}
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Priority Watchlist: Flagged High-Activity Forecasts ({flaggedAreas.length})
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Districts exceeding frozen decision threshold P ≥ 0.42 for Jan 1–7, 2026 · Click any row to inspect on map
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('rankings')}
              className="text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              View Disagreements
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
                  <th className="py-2.5 pl-6 pr-3">District / State</th>
                  <th className="py-2.5 px-3 text-right">Cls Rank</th>
                  <th className="py-2.5 px-3 text-right">P(High)</th>
                  <th className="py-2.5 px-3 text-right">Reg Rank</th>
                  <th className="py-2.5 px-3 text-right">Pred 7d (80% CI)</th>
                  <th className="py-2.5 pl-3 pr-6 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {flaggedAreas.map((area: DistrictForecastArea) => (
                  <tr
                    key={area.geographic_id}
                    onClick={() => onInspectDistrict(area.geographic_id)}
                    className="hover:bg-slate-50 transition-colors cursor-pointer"
                  >
                    <td className="py-3 pl-6 pr-3">
                      <div className="font-medium text-slate-900">{area.geographic_name}</div>
                      <div className="text-xs text-slate-500">{area.state} · {area.observed_dominant_channel}</div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-800">
                      #{area.classification_rank}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-red-700">
                      {(area.predicted_probability * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-800">
                      #{area.regression_rank}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-900">
                      {area.predicted_event_count.toFixed(1)}{' '}
                      <span className="text-xs text-slate-500">
                        [{area.reg_conformal_80_lower.toFixed(1)}–{area.reg_conformal_80_upper.toFixed(1)}]
                      </span>
                    </td>
                    <td className="py-3 pl-3 pr-6 text-right text-xs">
                      <span
                        className={
                          area.disagreement_flag
                            ? 'font-medium text-amber-700'
                            : 'font-medium text-red-700'
                        }
                      >
                        {area.disagreement_flag ? 'Threshold Gap' : 'Model Consensus'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* State-Level Historical Summary */}
        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              State-Level Observed Distribution (10 States)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              2024–2025 observed baseline share across 4 supported districts per state
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
                  <th className="py-2.5 pl-6 pr-3">State</th>
                  <th className="py-2.5 px-3 text-right">Events</th>
                  <th className="py-2.5 px-3 text-right">Share</th>
                  <th className="py-2.5 pl-3 pr-6 text-right">Total INR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {historicalSummary.state_summary.map((st) => (
                  <tr key={st.state} className="hover:bg-slate-50">
                    <td className="py-2.5 pl-6 pr-3 font-medium text-slate-900">
                      <span className="font-mono text-xs text-slate-400 mr-2 tabular-nums">
                        {String(st.observed_state_rank).padStart(2, '0')}
                      </span>
                      {st.state}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                      {st.observed_total_withdrawal_events.toLocaleString('en-IN')}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {st.observed_share_of_national_events_pct.toFixed(1)}%
                    </td>
                    <td className="py-2.5 pl-3 pr-6 text-right font-mono tabular-nums text-slate-600">
                      {formatInrCrores(st.observed_total_amount_inr)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
