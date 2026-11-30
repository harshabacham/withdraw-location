import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowUpDown, Search } from 'lucide-react';
import type { DistrictForecastArea, Phase7DashboardBundle } from '../../types/phase7';

type FilterPreset = 'all' | 'high' | 'borderline' | 'disagreements';
type SortKey =
  | 'classification_rank'
  | 'regression_rank'
  | 'predicted_probability'
  | 'predicted_event_count'
  | 'observed_recent_4w_weekly_avg'
  | 'forecast_minus_recent_4w_avg';

interface DistrictForecastTableProps {
  bundle: Phase7DashboardBundle;
  onInspectDistrict: (id: string) => void;
}

export function DistrictForecastTable({
  bundle,
  onInspectDistrict,
}: DistrictForecastTableProps) {
  const [search, setSearch] = useState('');
  const [stateFilter, setStateFilter] = useState('ALL');
  const [preset, setPreset] = useState<FilterPreset>('all');
  const [sortKey, setSortKey] = useState<SortKey>('classification_rank');
  const [sortAsc, setSortAsc] = useState(true);
  const [bottomPanel, setBottomPanel] = useState<'disagreements' | 'backtest'>('disagreements');

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === 'classification_rank' || key === 'regression_rank');
    }
  };

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return bundle.areas
      .filter((a) => {
        if (stateFilter !== 'ALL' && a.state !== stateFilter) return false;
        if (preset === 'high' && a.predicted_class !== 1) return false;
        if (preset === 'borderline' && !a.cls_near_threshold_flag) return false;
        if (preset === 'disagreements' && !a.disagreement_flag) return false;
        if (q) {
          return (
            a.geographic_name.toLowerCase().includes(q) ||
            a.state.toLowerCase().includes(q) ||
            a.geographic_id.toLowerCase().includes(q) ||
            a.top_bank_name.toLowerCase().includes(q)
          );
        }
        return true;
      })
      .sort((a, b) => {
        const diff = a[sortKey] - b[sortKey];
        return sortAsc ? diff : -diff;
      });
  }, [bundle.areas, search, stateFilter, preset, sortKey, sortAsc]);

  const disagreementAreas = useMemo(
    () =>
      bundle.areas
        .filter((a) => a.disagreement_flag)
        .sort((a, b) => b.abs_rank_difference - a.abs_rank_difference),
    [bundle.areas]
  );

  const backtestTop15 = useMemo(
    () =>
      [...bundle.backtestComparison]
        .sort((a, b) => b.actual_7d_withdrawal_count - a.actual_7d_withdrawal_count)
        .slice(0, 15)
        .map((row) => ({
          name: row.geographic_name.length > 13 ? `${row.geographic_name.slice(0, 12)}…` : row.geographic_name,
          fullName: row.geographic_name,
          actual: row.actual_7d_withdrawal_count,
          predicted: Number(row.predicted_7d_withdrawal_count.toFixed(2)),
        })),
    [bundle.backtestComparison]
  );

  const backtestSummary = bundle.historicalVsPredictedSummary.latest_completed_test_week_backtest;

  return (
    <div className="space-y-8">
      {/* Header & Filter Bar */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-6 border-b border-slate-200 space-y-4">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div>
              <h1 className="text-xl font-bold text-slate-900">
                Separate District Rankings & Prospective Forecasts (Jan 1–7, 2026)
              </h1>
              <p className="text-xs text-slate-500 mt-0.5">
                Classification Rank and Regression Rank are maintained strictly separate (Spearman ρ ={' '}
                <span className="font-mono tabular-nums text-slate-700">
                  {bundle.rankingComparison.spearman_rank_correlation.toFixed(4)}
                </span>
                , zero arbitrary blended risk score) · Observed counts &lt;5 suppressed in public display
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md self-start">
              {(
                [
                  { id: 'all', label: `All (${bundle.areas.length})` },
                  { id: 'high', label: `High Activity (${bundle.areas.filter((a) => a.predicted_class === 1).length})` },
                  { id: 'borderline', label: `Borderline (${bundle.areas.filter((a) => a.cls_near_threshold_flag).length})` },
                  { id: 'disagreements', label: `Disagreements (${disagreementAreas.length})` },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setPreset(item.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    preset === item.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
            <div className="relative flex-1 max-w-sm">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter district, state, or bank..."
                aria-label="Filter districts"
                className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>

            <select
              aria-label="Filter by state"
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value)}
              className="text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              <option value="ALL">All 10 States</option>
              {bundle.states.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>

            <span className="text-xs text-slate-500 font-mono tabular-nums sm:ml-auto">
              Showing {filteredRows.length} of {bundle.areas.length} districts
            </span>
          </div>
        </div>

        {/* High-Density Sortable Data Grid */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                <th className="py-3 pl-6 pr-3">District / State</th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('classification_rank')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>Cls Rank</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('predicted_probability')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>P(High)</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('regression_rank')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>Reg Rank</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('predicted_event_count')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>Pred 7d</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-2.5 text-right whitespace-nowrap">80% Conformal CI</th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('observed_recent_4w_weekly_avg')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>Obs 4w Avg</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-2.5 text-right whitespace-nowrap">Obs Last 7d</th>
                <th className="py-3 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('forecast_minus_recent_4w_avg')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer whitespace-nowrap"
                  >
                    <span>Δ vs 4w</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 pl-2.5 pr-6 text-left whitespace-nowrap">Model Agreement</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-10 text-center text-slate-500">
                    No districts match your current search or filter criteria.{' '}
                    <button
                      type="button"
                      onClick={() => {
                        setSearch('');
                        setStateFilter('ALL');
                        setPreset('all');
                      }}
                      className="text-blue-700 font-medium hover:underline cursor-pointer"
                    >
                      Reset filters
                    </button>
                  </td>
                </tr>
              ) : (
                filteredRows.map((area: DistrictForecastArea) => (
                  <tr
                    key={area.geographic_id}
                    onClick={() => onInspectDistrict(area.geographic_id)}
                    className="hover:bg-slate-50 transition-colors cursor-pointer"
                  >
                    <td className="py-3 pl-6 pr-3">
                      <div className="font-semibold text-slate-900">{area.geographic_name}</div>
                      <div className="text-slate-500">
                        {area.state} · {area.observed_dominant_channel}
                      </div>
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums text-slate-800">
                      #{area.classification_rank}
                    </td>
                    <td
                      className={`py-3 px-2.5 text-right font-mono tabular-nums font-semibold ${
                        area.predicted_class === 1
                          ? 'text-red-700'
                          : area.cls_near_threshold_flag
                          ? 'text-amber-700'
                          : 'text-slate-700'
                      }`}
                    >
                      {(area.predicted_probability * 100).toFixed(1)}%
                      <div className="text-[11px] font-sans font-normal text-slate-500">
                        {area.predicted_class === 1
                          ? 'High'
                          : area.cls_near_threshold_flag
                          ? 'Borderline'
                          : 'Baseline'}
                      </div>
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums text-slate-800">
                      #{area.regression_rank}
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {area.predicted_event_count.toFixed(2)}
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                      [{area.reg_conformal_80_lower.toFixed(1)}, {area.reg_conformal_80_upper.toFixed(1)}]
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {area.observed_recent_4w_weekly_avg.toFixed(2)}
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {area.observed_last_7d_display}
                    </td>
                    <td
                      className={`py-3 px-2.5 text-right font-mono tabular-nums ${
                        area.forecast_minus_recent_4w_avg >= 2
                          ? 'text-red-700 font-medium'
                          : area.forecast_minus_recent_4w_avg <= -2
                          ? 'text-emerald-700 font-medium'
                          : 'text-slate-600'
                      }`}
                    >
                      {area.forecast_minus_recent_4w_avg >= 0 ? '+' : ''}
                      {area.forecast_minus_recent_4w_avg.toFixed(1)}
                    </td>
                    <td className="py-3 pl-2.5 pr-6">
                      <span
                        className={`font-medium ${
                          area.disagreement_flag
                            ? 'text-amber-700'
                            : area.predicted_class === 1
                            ? 'text-red-700'
                            : 'text-slate-600'
                        }`}
                      >
                        {area.agreement_category}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Secondary Audit Panel: Model Disagreements vs. Latest Completed Test Week Backtest */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              {bottomPanel === 'disagreements'
                ? `Transparent Model Disagreement Analysis (${disagreementAreas.length} Flagged Districts)`
                : `Latest Completed Week Backtest Verification (${backtestSummary.window})`}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {bottomPanel === 'disagreements'
                ? 'Explains every threshold or ordinal rank gap between Logistic Regression classification and XGBoost count regression'
                : `Observed ground truth vs. frozen model predictions · MAE ${backtestSummary.mae.toFixed(2)}, RMSE ${backtestSummary.rmse.toFixed(2)}, Cls Acc ${(backtestSummary.classification_accuracy * 100).toFixed(1)}%, Top-10 Overlap ${backtestSummary.top_10_regression_district_overlap}`}
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md self-start shrink-0">
            <button
              type="button"
              onClick={() => setBottomPanel('disagreements')}
              className={`px-3 py-1.5 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                bottomPanel === 'disagreements' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Model Disagreements ({disagreementAreas.length})
            </button>
            <button
              type="button"
              onClick={() => setBottomPanel('backtest')}
              className={`px-3 py-1.5 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                bottomPanel === 'backtest' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Latest Week Backtest
            </button>
          </div>
        </div>

        {bottomPanel === 'disagreements' ? (
          <div className="divide-y divide-slate-200">
            {disagreementAreas.map((d) => (
              <div
                key={d.geographic_id}
                onClick={() => onInspectDistrict(d.geographic_id)}
                className="px-6 py-4 hover:bg-slate-50 transition-colors cursor-pointer flex flex-col lg:flex-row lg:items-center justify-between gap-3"
              >
                <div className="space-y-1 max-w-3xl">
                  <div className="flex flex-wrap items-center gap-2 text-sm">
                    <span className="font-semibold text-slate-900">{d.geographic_name}</span>
                    <span className="text-slate-400">·</span>
                    <span className="text-xs text-slate-600">{d.state}</span>
                    <span className="text-slate-400">·</span>
                    <span className="text-xs font-medium text-amber-700">{d.agreement_category}</span>
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed">{d.interpretation_note}</p>
                </div>
                <div className="flex items-center gap-5 font-mono tabular-nums text-xs shrink-0">
                  <div>
                    <span className="text-slate-500 block">Cls Rank</span>
                    <span className="font-semibold text-slate-900">
                      #{d.classification_rank} ({(d.predicted_probability * 100).toFixed(1)}%)
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Reg Rank</span>
                    <span className="font-semibold text-slate-900">
                      #{d.regression_rank} ({d.predicted_event_count.toFixed(1)})
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Rank Gap</span>
                    <span className="font-semibold text-amber-700">{d.abs_rank_difference}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="p-6 space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-slate-200 text-xs">
              <div>
                <p className="text-slate-500">Observed National Sum</p>
                <p className="text-lg font-bold font-mono tabular-nums text-slate-900">
                  {backtestSummary.actual_national_sum}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Predicted National Sum</p>
                <p className="text-lg font-bold font-mono tabular-nums text-blue-800">
                  {backtestSummary.predicted_national_sum.toFixed(1)}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Backtest MAE / RMSE</p>
                <p className="text-lg font-bold font-mono tabular-nums text-slate-900">
                  {backtestSummary.mae.toFixed(2)} / {backtestSummary.rmse.toFixed(2)}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Classification Accuracy</p>
                <p className="text-lg font-bold font-mono tabular-nums text-emerald-700">
                  {(backtestSummary.classification_accuracy * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={backtestTop15} margin={{ top: 8, right: 12, left: -12, bottom: 48 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} angle={-35} textAnchor="end" interval={0} />
                  <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                  <Tooltip
                    contentStyle={{ fontSize: '12px', borderRadius: '6px', borderColor: '#cbd5e1' }}
                    labelFormatter={(_, payload) => (payload?.[0]?.payload as { fullName?: string })?.fullName ?? ''}
                  />
                  <Bar dataKey="actual" name="Observed Actual (Dec 22–28)" fill="#0f172a" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="predicted" name="Frozen Model Predicted" fill="#2563eb" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
