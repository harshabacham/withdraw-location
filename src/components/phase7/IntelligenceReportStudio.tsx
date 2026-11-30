import { useEffect, useState } from 'react';
import { Download, FileSpreadsheet, FileText, Printer } from 'lucide-react';
import type { IntelligenceReportPayload, Phase7DashboardBundle } from '../../types/phase7';

interface IntelligenceReportStudioProps {
  bundle: Phase7DashboardBundle;
}

export function IntelligenceReportStudio({ bundle }: IntelligenceReportStudioProps) {
  const [stateFilter, setStateFilter] = useState('ALL');
  const [priorityOnly, setPriorityOnly] = useState(false);
  const [report, setReport] = useState<IntelligenceReportPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [fetchError, setFetchError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function fetchReport() {
      try {
        setLoading(true);
        setFetchError(null);
        const params = new URLSearchParams({
          state: stateFilter,
          priorityOnly: String(priorityOnly),
          includeDisagreements: 'false',
          format: 'json',
        });
        const res = await fetch(`/api/reports/intelligence?${params.toString()}`);
        if (!res.ok) {
          throw new Error(`Report service returned HTTP ${res.status}`);
        }
        const json = (await res.json()) as IntelligenceReportPayload;
        if (!cancelled) {
          setReport(json);
        }
      } catch (err) {
        if (!cancelled) {
          setFetchError(err instanceof Error ? err.message : 'Unable to generate report.');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }
    fetchReport();
    return () => {
      cancelled = true;
    };
  }, [stateFilter, priorityOnly]);

  const buildDownloadUrl = (format: 'pdf' | 'markdown' | 'csv') => {
    const params = new URLSearchParams({
      state: stateFilter,
      priorityOnly: String(priorityOnly),
      includeDisagreements: 'false',
      format,
    });
    return `/api/reports/intelligence?${params.toString()}`;
  };

  return (
    <div className="space-y-6">
      {/* Controls */}
      <section className="no-print bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">Forecast Reports</h1>
            <p className="text-xs text-slate-500 mt-0.5">
              Filter by state or priority watchlist and download as PDF, CSV, or Markdown
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0" role="group" aria-label="Report export options">
            <a
              href={buildDownloadUrl('pdf')}
              download
              aria-label={`Download PDF forecast report for ${stateFilter === 'ALL' ? 'All India' : stateFilter}`}
              className="px-3.5 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download PDF</span>
            </a>
            <a
              href={buildDownloadUrl('csv')}
              download
              aria-label={`Export CSV forecast table for ${stateFilter === 'ALL' ? 'All India' : stateFilter}`}
              className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export CSV</span>
            </a>
            <a
              href={buildDownloadUrl('markdown')}
              download
              aria-label={`Export Markdown forecast report for ${stateFilter === 'ALL' ? 'All India' : stateFilter}`}
              className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <FileText className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Markdown</span>
            </a>
            <button
              type="button"
              onClick={() => window.print()}
              aria-label="Print current forecast summary"
              className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <Printer className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Print</span>
            </button>
          </div>
        </div>

        <div className="pt-4 border-t border-slate-200 flex flex-wrap items-center gap-5 text-xs">
          <div className="flex items-center gap-2">
            <label htmlFor="report-state" className="font-medium text-slate-700">
              State Scope
            </label>
            <select
              id="report-state"
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value)}
              className="border border-slate-300 rounded-md px-2.5 py-1.5 bg-white text-slate-900"
            >
              <option value="ALL">All India (40 Districts)</option>
              {bundle.states.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </div>

          <label className="inline-flex items-center gap-2 text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={priorityOnly}
              onChange={(e) => setPriorityOnly(e.target.checked)}
              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
            <span>High-Activity &amp; Watchlist Districts Only</span>
          </label>
        </div>
      </section>

      {/* Clean Printable Report */}
      <article
        aria-busy={loading}
        aria-labelledby="report-summary-heading"
        className="bg-white border border-slate-200 rounded-lg p-6 lg:p-8 space-y-6"
      >
        {loading ? (
          <div className="space-y-4 animate-pulse" role="status" aria-label="Loading forecast report">
            <span className="sr-only">Loading forecast report...</span>
            <div className="h-7 bg-slate-100 rounded w-1/2" />
            <div className="h-20 bg-slate-100 rounded" />
            <div className="h-48 bg-slate-100 rounded" />
          </div>
        ) : fetchError || !report ? (
          <div role="alert" className="p-4 bg-red-50 border border-red-200 rounded-md text-xs text-red-800">
            {fetchError ?? 'Unable to load report.'}
          </div>
        ) : (
          <>
            <header className="pb-5 border-b border-slate-200 space-y-1.5">
              <h2 id="report-summary-heading" className="text-xl font-bold text-slate-900">
                Cash-Withdrawal Activity Forecast Summary
              </h2>
              <p className="text-xs text-slate-600">
                {report.reportMetadata.scopeLabel} · Forecast Window: {report.reportMetadata.forecastWindow}
              </p>
            </header>

            <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-b border-slate-200 pb-5 text-xs">
              <div>
                <dt className="text-slate-600">Districts Analyzed</dt>
                <dd className="text-lg font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {report.executiveSummary.scopedDistrictCount}
                </dd>
              </div>
              <div>
                <dt className="text-slate-600">High-Activity Alerts</dt>
                <dd className="text-lg font-bold font-mono tabular-nums text-red-700 mt-0.5">
                  {report.executiveSummary.flaggedHighActivityCount}
                </dd>
              </div>
              <div>
                <dt className="text-slate-600">Expected 7-Day Total</dt>
                <dd className="text-lg font-bold font-mono tabular-nums text-blue-700 mt-0.5">
                  {report.executiveSummary.predicted7dEventSum.toFixed(1)}
                </dd>
              </div>
              <div>
                <dt className="text-slate-600">Recent 4-Week Avg</dt>
                <dd className="text-lg font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {report.executiveSummary.recent4wWeeklyAvgSum.toFixed(1)}
                </dd>
              </div>
            </dl>

            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-left border-collapse text-xs">
                <caption className="sr-only">
                  District-level cash-withdrawal activity forecasts for {report.reportMetadata.scopeLabel}
                </caption>
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                    <th scope="col" className="py-2.5 px-3">District / State</th>
                    <th scope="col" className="py-2.5 px-3 text-right">High-Activity Prob.</th>
                    <th scope="col" className="py-2.5 px-3 text-right">Expected 7-Day Count</th>
                    <th scope="col" className="py-2.5 px-3 text-right">Recent 4w Avg</th>
                    <th scope="col" className="py-2.5 px-3 text-right">Last 7d</th>
                    <th scope="col" className="py-2.5 px-3">Primary Channel</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {report.scopedAreas.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-6 px-3 text-center text-slate-600">
                        No districts match the active filter. Uncheck the watchlist filter to show all districts.
                      </td>
                    </tr>
                  ) : (
                    report.scopedAreas.map((a) => (
                      <tr key={a.geographic_id}>
                        <th scope="row" className="py-2.5 px-3 font-medium text-slate-900">
                          {a.geographic_name}{' '}
                          <span className="text-slate-600 font-normal">({a.state})</span>
                        </th>
                        <td
                          className={`py-2.5 px-3 text-right font-mono tabular-nums font-semibold ${
                            a.predicted_class === 1 ? 'text-red-700' : 'text-slate-700'
                          }`}
                        >
                          {(a.predicted_probability * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {a.predicted_event_count.toFixed(1)} ({a.reg_conformal_80_lower.toFixed(1)}–
                          {a.reg_conformal_80_upper.toFixed(1)})
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {a.observed_recent_4w_weekly_avg.toFixed(1)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {a.observed_last_7d_display}
                        </td>
                        <td className="py-2.5 px-3 text-slate-600">{a.observed_dominant_channel}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </>
        )}
      </article>
    </div>
  );
}
