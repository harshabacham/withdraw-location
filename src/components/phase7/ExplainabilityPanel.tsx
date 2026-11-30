import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Phase7DashboardBundle, ShapModelExplanation } from '../../types/phase7';

type ShapKey =
  | 'classification_logistic_regression_tuned'
  | 'regression_xgboost_regressor_tuned'
  | 'classification_xgboost_classifier_tuned';

interface ExplainabilityPanelProps {
  bundle: Phase7DashboardBundle;
}

export function ExplainabilityPanel({ bundle }: ExplainabilityPanelProps) {
  const [selectedModel, setSelectedModel] = useState<ShapKey>('classification_logistic_regression_tuned');
  const [selectedCaseIdx, setSelectedCaseIdx] = useState(0);

  const explanation: ShapModelExplanation = bundle.shapReport.explanations[selectedModel];
  const activeCase = explanation.local_case_explanations[selectedCaseIdx] ?? explanation.local_case_explanations[0];

  const globalData = explanation.top_15_global_shap
    .filter((f) => f.mean_abs_shap > 0.0001)
    .slice(0, 12)
    .map((f) => ({
      feature: f.feature,
      meanAbsShap: Number(f.mean_abs_shap.toFixed(4)),
      direction: f.direction_interpretation,
      corr: f.value_shap_corr,
    }))
    .reverse();

  const consensusRows =
    selectedModel === 'regression_xgboost_regressor_tuned'
      ? bundle.featureConsensus.regression
      : bundle.featureConsensus.classification;

  return (
    <div className="space-y-8">
      {/* Header & Model Selector */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">
              Feature Explainability & SHAP Attribution Analysis
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">
              Computed strictly on Validation partition (n={explanation.n_validation_samples_explained}) using{' '}
              <span className="font-mono text-slate-700">{explanation.explainer_type}</span> · Aggregated district-week predictors only
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md self-start shrink-0">
            {(
              [
                { id: 'classification_logistic_regression_tuned', label: 'Frozen Classification (LogReg)' },
                { id: 'regression_xgboost_regressor_tuned', label: 'Frozen Regression (XGBoost)' },
                { id: 'classification_xgboost_classifier_tuned', label: 'Secondary Cls (XGBoost)' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setSelectedModel(opt.id);
                  setSelectedCaseIdx(0);
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedModel === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Ethical & Statistical Caveats */}
        <div className="pt-3 border-t border-slate-200 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-slate-600">
          {bundle.shapReport.ethical_and_statistical_caveats.map((caveat, idx) => (
            <p key={idx} className="leading-relaxed">
              <span className="font-semibold text-slate-800">Caveat {idx + 1}: </span>
              {caveat}
            </p>
          ))}
        </div>
      </section>

      {/* Main Split: Global SHAP Bar Chart + Local Case Inspector */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        {/* Global SHAP Importance */}
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Global Feature Contribution — Mean |SHAP| ({explanation.model_name})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Base value <span className="font-mono text-slate-700">{explanation.shap_base_value.toFixed(4)}</span> · Bar color indicates monotonic direction of higher feature values
            </p>
          </div>

          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalData} layout="vertical" margin={{ top: 4, right: 20, left: 12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 10, fill: '#475569' }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={185}
                  tick={{ fontSize: 10, fill: '#0f172a', fontFamily: 'IBM Plex Mono' }}
                />
                <Tooltip
                  contentStyle={{ fontSize: '11px', borderRadius: '6px', borderColor: '#cbd5e1' }}
                  formatter={(value) => [Number(value).toFixed(4), 'Mean |SHAP|']}
                />
                <Bar dataKey="meanAbsShap" radius={[0, 2, 2, 0]}>
                  {globalData.map((entry, idx) => (
                    <Cell
                      key={`cell-${idx}`}
                      fill={
                        entry.direction.startsWith('negative')
                          ? '#0284c7'
                          : entry.direction.startsWith('positive')
                          ? '#1d4ed8'
                          : '#64748b'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-auto pt-3 border-t border-slate-100 flex flex-wrap items-center gap-4 text-xs text-slate-600">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-2.5 bg-blue-700 inline-block rounded-xs" /> Higher value increases prediction
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-2.5 bg-sky-600 inline-block rounded-xs" /> Higher value decreases prediction
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-2.5 bg-slate-500 inline-block rounded-xs" /> Mixed / neutral effect
            </span>
          </div>
        </div>

        {/* Local Case Explanation Inspector */}
        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col space-y-4">
          <div className="space-y-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Local Case Attribution Walkthrough
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Representative validation-week predictions broken down into top 8 signed SHAP pushes
              </p>
            </div>

            <div className="flex flex-wrap gap-1 p-1 bg-slate-100 rounded-md">
              {explanation.local_case_explanations.map((c, idx) => (
                <button
                  key={c.case_label}
                  type="button"
                  onClick={() => setSelectedCaseIdx(idx)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                    selectedCaseIdx === idx ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {c.case_label}
                </button>
              ))}
            </div>
          </div>

          {activeCase && (
            <div className="space-y-4 flex-1">
              <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md flex flex-wrap items-center justify-between gap-2 text-xs">
                <div>
                  <span className="font-semibold text-slate-900">
                    {activeCase.district}, {activeCase.state}
                  </span>
                  <span className="text-slate-500 block font-mono">
                    Cutoff {activeCase.forecast_cutoff_date}
                  </span>
                </div>
                <div className="text-right font-mono tabular-nums">
                  <div className="text-slate-900 font-semibold">
                    Output: {activeCase.model_output.toFixed(3)}
                  </div>
                  <div className="text-slate-500">Actual Target: {activeCase.actual_target}</div>
                </div>
              </div>

              <div className="divide-y divide-slate-200 text-xs">
                {activeCase.top_8_feature_contributions.map((item) => {
                  const isPos = item.shap_value >= 0;
                  return (
                    <div key={item.feature} className="py-2 flex items-center justify-between gap-3">
                      <span className="font-mono text-slate-800 truncate">{item.feature}</span>
                      <span
                        className={`font-mono tabular-nums font-semibold shrink-0 ${
                          isPos ? 'text-red-700' : 'text-blue-700'
                        }`}
                      >
                        {isPos ? '+' : ''}
                        {item.shap_value.toFixed(4)}{' '}
                        <span className="font-sans font-normal text-slate-500">
                          ({isPos ? 'raises' : 'lowers'})
                        </span>
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Multi-Model Permutation Consensus Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            Cross-Model Permutation Importance Consensus ({selectedModel === 'regression_xgboost_regressor_tuned' ? 'Regression' : 'Classification'})
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Top validation predictors validated across all four tuned supervised algorithm families
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                <th className="py-2.5 pl-6 pr-3">Feature</th>
                <th className="py-2.5 px-3 text-right">Mean Perm Importance</th>
                <th className="py-2.5 pl-3 pr-6 text-right">Models Agreeing (&gt;0)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {consensusRows.slice(0, 10).map((row) => (
                <tr key={row.feature} className="hover:bg-slate-50">
                  <td className="py-2.5 pl-6 pr-3 font-mono font-medium text-slate-900">{row.feature}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                    {row.mean_perm_importance.toFixed(5)}
                  </td>
                  <td className="py-2.5 pl-3 pr-6 text-right font-mono tabular-nums text-slate-700">
                    {row.positive_model_count} / 4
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
