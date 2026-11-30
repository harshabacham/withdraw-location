import { useMemo, useState } from 'react';
import { ArrowUpDown, Search } from 'lucide-react';
import type { FeatureScoreRow, Phase3Bundle } from '../types/sih26184';

type SortKey = 'mi_reg' | 'mi_cls' | 'pearson_reg' | 'pearson_cls' | 'f_score_reg' | 'f_score_cls';

interface FeatureExplorerProps {
  data: Phase3Bundle;
}

export function FeatureExplorer({ data }: FeatureExplorerProps) {
  const { featureSelection } = data;
  const [query, setQuery] = useState('');
  const [sortBy, setSortBy] = useState<SortKey>('mi_reg');
  const [onlyTop20, setOnlyTop20] = useState(false);

  const compactSet = useMemo(
    () => new Set(featureSelection.selected_feature_sets.classification.compact_linear_numeric),
    [featureSelection]
  );
  const prunedSet = useMemo(
    () => new Set(featureSelection.exact_redundant_dropped),
    [featureSelection]
  );

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return featureSelection.full_feature_scores
      .filter((row: FeatureScoreRow) => {
        const matchQ = !q || row.feature.toLowerCase().includes(q);
        const matchTop = !onlyTop20 || row.in_selectkbest_cls_top20 || row.in_selectkbest_reg_top20;
        return matchQ && matchTop;
      })
      .sort((a, b) => Math.abs(b[sortBy]) - Math.abs(a[sortBy]));
  }, [featureSelection.full_feature_scores, query, sortBy, onlyTop20]);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">
              Train-Only Feature Selection &amp; Multicollinearity Explorer
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              Evaluated strictly on Train split ({featureSelection.train_rows_used.toLocaleString()} rows) ·{' '}
              {featureSelection.total_numeric_evaluated} candidate numeric features evaluated · Pruned exact duplicate:{' '}
              <span className="font-mono text-slate-700">{featureSelection.exact_redundant_dropped.join(', ')}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative w-64">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search feature name..."
                aria-label="Search engineered features"
                className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:bg-white"
              />
            </div>

            <button
              type="button"
              onClick={() => setOnlyTop20((v) => !v)}
              className={`px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                onlyTop20
                  ? 'bg-blue-700 text-white border-blue-700'
                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
              }`}
            >
              {onlyTop20 ? 'Showing SelectKBest Top 20' : 'Filter: SelectKBest Top 20'}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
          <span className="font-medium text-slate-700 inline-flex items-center gap-1">
            <ArrowUpDown className="w-3.5 h-3.5" /> Sort by:
          </span>
          {(
            [
              ['mi_reg', 'MI (Regression)'],
              ['mi_cls', 'MI (Classification)'],
              ['pearson_reg', '|Pearson r| (Reg)'],
              ['pearson_cls', '|Pearson r| (Cls)'],
              ['f_score_reg', 'F-Score (Reg)'],
              ['f_score_cls', 'F-Score (Cls)'],
            ] as Array<[SortKey, string]>
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setSortBy(key)}
              className={`px-2.5 py-1 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                sortBy === key
                  ? 'bg-slate-900 text-white font-medium'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Feature Scoring Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 font-medium text-slate-500">
                <th className="py-3 px-6">Feature</th>
                <th className="py-3 px-3 text-right">Pearson (Cls)</th>
                <th className="py-3 px-3 text-right">Pearson (Reg)</th>
                <th className="py-3 px-3 text-right">Spearman (Reg)</th>
                <th className="py-3 px-3 text-right">MI (Cls)</th>
                <th className="py-3 px-3 text-right">MI (Reg)</th>
                <th className="py-3 px-3 text-right">F (Reg)</th>
                <th className="py-3 px-6">Phase 4 Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-500">
                    No features match your current filter.
                  </td>
                </tr>
              ) : (
                rows.map((r) => {
                  const isPruned = prunedSet.has(r.feature);
                  const inCompact = compactSet.has(r.feature);
                  return (
                    <tr key={r.feature} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-6 font-mono font-medium text-slate-900 whitespace-nowrap">
                        {r.feature}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {r.pearson_cls >= 0 ? `+${r.pearson_cls.toFixed(3)}` : r.pearson_cls.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                        {r.pearson_reg >= 0 ? `+${r.pearson_reg.toFixed(3)}` : r.pearson_reg.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {r.spearman_reg >= 0 ? `+${r.spearman_reg.toFixed(3)}` : r.spearman_reg.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-blue-800 font-medium">
                        {r.mi_cls.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-emerald-800 font-medium">
                        {r.mi_reg.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {r.f_score_reg.toFixed(1)}
                      </td>
                      <td className="py-2.5 px-6 whitespace-nowrap">
                        {isPruned ? (
                          <span className="text-red-700 font-medium">Pruned (Exact Duplicate)</span>
                        ) : inCompact ? (
                          <span className="text-emerald-700 font-medium">Full Tree &amp; Compact Linear</span>
                        ) : (
                          <span className="text-amber-800 font-medium">Tree Full Only (Collinear)</span>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Multicollinearity Pairs Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            High Multicollinearity Pairs on Train (|Pearson r| &ge; 0.85)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Guided pruning of exact duplicate lag_1w_count and creation of the 49-feature compact linear subset
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 font-medium text-slate-500">
                <th className="py-2.5 px-6">Feature 1</th>
                <th className="py-2.5 px-4">Feature 2</th>
                <th className="py-2.5 px-6 text-right">|Pearson r| (Train)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {featureSelection.high_multicollinearity_pairs_gt_085.map((p) => (
                <tr key={`${p.feature_1}-${p.feature_2}`} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-6 font-mono text-slate-900">{p.feature_1}</td>
                  <td className="py-2.5 px-4 font-mono text-slate-900">{p.feature_2}</td>
                  <td className="py-2.5 px-6 text-right font-mono tabular-nums font-semibold text-amber-800">
                    {p.abs_pearson_r.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
