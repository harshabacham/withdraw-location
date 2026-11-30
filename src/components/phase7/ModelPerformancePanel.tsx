import { useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Phase7DashboardBundle } from '../../types/phase7';

type SubView = 'classification' | 'regression' | 'calibration';

interface ModelPerformancePanelProps {
  bundle: Phase7DashboardBundle;
}

export function ModelPerformancePanel({ bundle }: ModelPerformancePanelProps) {
  const [subView, setSubView] = useState<SubView>('classification');

  const clsModels = bundle.classificationComparison.table;
  const regModels = bundle.regressionComparison.table;
  const cm = bundle.testClassificationAudit.confusionMatrix;
  const clsTest = bundle.modelMetadata.classification_final.final_test_metrics_selected_th;
  const regTest = bundle.modelMetadata.regression_final.final_test_metrics;
  const unc = bundle.uncertainty;

  const calibrationChartData = unc.classification_uncertainty.validation_reliability_bins.map(
    (vBin, i) => {
      const tBin = unc.classification_uncertainty.locked_test_reliability_bins[i];
      return {
        bin: `${Math.round(vBin.bin_lower * 100)}–${Math.round(vBin.bin_upper * 100)}%`,
        ideal: Number(((vBin.bin_lower + vBin.bin_upper) / 2).toFixed(3)),
        valPred: Number(vBin.mean_predicted_probability.toFixed(3)),
        valActual: Number(vBin.empirical_positive_rate.toFixed(3)),
        testActual: tBin ? Number(tBin.empirical_positive_rate.toFixed(3)) : null,
      };
    }
  );

  return (
    <div className="space-y-8">
      {/* Header & View Switcher */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">
            Model Performance, Locked Test Audit & Uncertainty Calibration
          </h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Frozen Phase 5 supervised models selected strictly on Validation + Expanding-Window CV · Locked Test Set (n=600, Sep–Dec 2025) evaluated one-shot with zero post-test tuning
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md self-start shrink-0">
          {(
            [
              { id: 'classification', label: 'Classification (8 Models)' },
              { id: 'regression', label: 'Regression (9 Models)' },
              { id: 'calibration', label: 'Calibration & Conformal CI' },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setSubView(item.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                subView === item.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </section>

      {subView === 'classification' && (
        <>
          {/* Frozen Winner & Locked Test KPIs */}
          <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-2 lg:grid-cols-6 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
            <div className="p-5 col-span-2">
              <p className="text-xs text-slate-500">Frozen Classification Model</p>
              <p className="text-base font-bold font-mono text-slate-900 mt-1">
                {bundle.metadata.classification_model.model_name}
              </p>
              <p className="text-xs text-slate-500 mt-0.5">
                Decision threshold <span className="font-mono text-slate-800">0.42</span> · SHA-256{' '}
                <span className="font-mono">{bundle.metadata.classification_model.artifact_sha256.slice(0, 12)}…</span>
              </p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test ROC-AUC</p>
              <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                {clsTest.roc_auc.toFixed(4)}
              </p>
              <p className="text-xs text-slate-500">Locked Test n=600</p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test PR-AUC</p>
              <p className="text-xl font-bold font-mono tabular-nums text-blue-800 mt-1">
                {clsTest.pr_auc.toFixed(4)}
              </p>
              <p className="text-xs text-slate-500">Base rate 25.2%</p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test F1 (th=0.42)</p>
              <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                {clsTest.f1_score.toFixed(4)}
              </p>
              <p className="text-xs text-slate-500 font-mono">
                P {(clsTest.precision * 100).toFixed(1)}% · R {(clsTest.recall * 100).toFixed(1)}%
              </p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test Precision@10</p>
              <p className="text-xl font-bold font-mono tabular-nums text-emerald-700 mt-1">
                {(clsTest.precision_at_10 * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-slate-500 font-mono">
                Recall@10 {(clsTest.recall_at_10 * 100).toFixed(1)}%
              </p>
            </div>
          </section>

          {/* Validation Comparison Leaderboard */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200">
              <h2 className="text-base font-semibold text-slate-900">
                Classification Model Comparison (Validation Partition, n=680)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Strongest non-ML baseline: <span className="font-mono text-slate-700">{bundle.classificationComparison.strongest_baseline.model_name}</span>{' '}
                (Val PR-AUC <span className="font-mono">{bundle.classificationComparison.strongest_baseline.pr_auc.toFixed(4)}</span>) — beaten by tuned Logistic Regression (+0.0881 PR-AUC)
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                    <th className="py-2.5 pl-6 pr-3">Model Name</th>
                    <th className="py-2.5 px-3">Type</th>
                    <th className="py-2.5 px-3 text-right">CV PR-AUC</th>
                    <th className="py-2.5 px-3 text-right">Val PR-AUC</th>
                    <th className="py-2.5 px-3 text-right">Val ROC-AUC</th>
                    <th className="py-2.5 px-3 text-right">F1 (Opt Th)</th>
                    <th className="py-2.5 px-3 text-right">Brier</th>
                    <th className="py-2.5 pl-3 pr-6 text-right">Prec@10</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {clsModels.map((row) => {
                    const isFrozen = row.model_name === 'logistic_regression_tuned';
                    return (
                      <tr key={row.model_name} className={isFrozen ? 'bg-blue-50/50' : 'hover:bg-slate-50'}>
                        <td className="py-2.5 pl-6 pr-3 font-mono font-medium text-slate-900">
                          {row.model_name}
                          {isFrozen && (
                            <span className="ml-2 font-sans text-[11px] font-semibold text-blue-800">
                              Selected Final
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-slate-600">{row.model_type}</td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.cv_mean_pr_auc !== null ? row.cv_mean_pr_auc.toFixed(4) : '—'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {row.pr_auc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.roc_auc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.f1_at_opt_th !== null ? `${row.f1_at_opt_th.toFixed(4)} (${row.opt_threshold})` : row.f1.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.brier_score !== null ? row.brier_score.toFixed(4) : '—'}
                        </td>
                        <td className="py-2.5 pl-3 pr-6 text-right font-mono tabular-nums text-slate-700">
                          {(row.precision_at_10 * 100).toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Locked Test Confusion Matrix + ROC/PR Curves */}
          <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
            {/* Confusion Matrix & Operational Meaning */}
            <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Locked Test Confusion Matrix (th = 0.42, n = 600)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Alert volume {cm.rates.alert_volume_pct.toFixed(1)}% · Specificity {(cm.rates.tnr_specificity * 100).toFixed(1)}% · Recall {(cm.rates.tpr_recall * 100).toFixed(1)}%
                </p>
              </div>

              <div className="grid grid-cols-2 gap-3 text-center">
                <div className="p-4 bg-emerald-50/70 border border-emerald-200 rounded-md">
                  <p className="text-xs font-medium text-emerald-800">True Positive (TP)</p>
                  <p className="text-2xl font-bold font-mono tabular-nums text-emerald-900 mt-1">{cm.counts.tp}</p>
                  <p className="text-[11px] text-emerald-700 mt-0.5">Elevated Correctly Flagged</p>
                </div>
                <div className="p-4 bg-amber-50/70 border border-amber-200 rounded-md">
                  <p className="text-xs font-medium text-amber-800">False Positive (FP)</p>
                  <p className="text-2xl font-bold font-mono tabular-nums text-amber-900 mt-1">{cm.counts.fp}</p>
                  <p className="text-[11px] text-amber-700 mt-0.5">Triage Overhead (Not Crime)</p>
                </div>
                <div className="p-4 bg-red-50/70 border border-red-200 rounded-md">
                  <p className="text-xs font-medium text-red-800">False Negative (FN)</p>
                  <p className="text-2xl font-bold font-mono tabular-nums text-red-900 mt-1">{cm.counts.fn}</p>
                  <p className="text-[11px] text-red-700 mt-0.5">Missed Elevated Week</p>
                </div>
                <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
                  <p className="text-xs font-medium text-slate-700">True Negative (TN)</p>
                  <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">{cm.counts.tn}</p>
                  <p className="text-[11px] text-slate-600 mt-0.5">Baseline Correctly Unflagged</p>
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200 space-y-2 text-xs text-slate-600">
                <p>
                  <strong className="text-slate-800">Frequent FP Districts:</strong>{' '}
                  {Object.entries(cm.top_fp_districts)
                    .map(([d, c]) => `${d} (${c})`)
                    .join(', ')}
                </p>
                <p>
                  <strong className="text-slate-800">Frequent FN Districts:</strong>{' '}
                  {Object.entries(cm.top_fn_districts)
                    .map(([d, c]) => `${d} (${c})`)
                    .join(', ')}
                </p>
              </div>
            </div>

            {/* ROC & PR Curves */}
            <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-6 grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Locked Test ROC Curve</h3>
                <p className="text-xs text-slate-500 mb-3 font-mono">AUC = {clsTest.roc_auc.toFixed(4)}</p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={bundle.testClassificationAudit.rocCurve} margin={{ top: 5, right: 10, left: -16, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'FPR', position: 'bottom', fontSize: 10, offset: 0 }} />
                      <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                      <Tooltip contentStyle={{ fontSize: '11px', borderRadius: '6px' }} />
                      <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="3 3" />
                      <Line type="monotone" dataKey="y" name="TPR" stroke="#1d4ed8" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h3 className="text-sm font-semibold text-slate-900">Locked Test Precision-Recall</h3>
                <p className="text-xs text-slate-500 mb-3 font-mono">PR-AUC = {clsTest.pr_auc.toFixed(4)}</p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={bundle.testClassificationAudit.prCurve} margin={{ top: 5, right: 10, left: -16, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'Recall', position: 'bottom', fontSize: 10, offset: 0 }} />
                      <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                      <Tooltip contentStyle={{ fontSize: '11px', borderRadius: '6px' }} />
                      <ReferenceLine y={0.2517} stroke="#94a3b8" strokeDasharray="3 3" />
                      <Line type="monotone" dataKey="y" name="Precision" stroke="#0f172a" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </section>
        </>
      )}

      {subView === 'regression' && (
        <>
          <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-2 lg:grid-cols-6 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
            <div className="p-5 col-span-2">
              <p className="text-xs text-slate-500">Frozen Count Regression Model</p>
              <p className="text-base font-bold font-mono text-slate-900 mt-1">
                {bundle.metadata.regression_model.model_name}
              </p>
              <p className="text-xs text-slate-500 mt-0.5">
                Target <span className="font-mono text-slate-800">future_7d_withdrawal_count</span> · SHA-256{' '}
                <span className="font-mono">{bundle.metadata.regression_model.artifact_sha256.slice(0, 12)}…</span>
              </p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test MAE</p>
              <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                {regTest.mae.toFixed(4)}
              </p>
              <p className="text-xs text-slate-500">events / 7d</p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Test RMSE</p>
              <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                {regTest.rmse.toFixed(4)}
              </p>
              <p className="text-xs text-slate-500">R² {regTest.r2.toFixed(4)}</p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Top-10 Capture</p>
              <p className="text-xl font-bold font-mono tabular-nums text-blue-800 mt-1">
                {(regTest.top_10_activity_capture_rate * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-slate-500">of national volume</p>
            </div>
            <div className="p-5">
              <p className="text-xs text-slate-500">Negative Predictions</p>
              <p className="text-xl font-bold font-mono tabular-nums text-emerald-700 mt-1">
                {regTest.count_diagnostics.negative_prediction_count}
              </p>
              <p className="text-xs text-slate-500 font-mono">
                [{regTest.count_diagnostics.min_prediction.toFixed(1)}, {regTest.count_diagnostics.max_prediction.toFixed(1)}]
              </p>
            </div>
          </section>

          {/* Scientific Baseline Honesty Note */}
          <section className="bg-amber-50/60 border border-amber-200 rounded-lg p-5 text-xs text-slate-800 leading-relaxed">
            <span className="font-semibold text-amber-900">Scientific Benchmark Disclosure: </span>
            {bundle.modelMetadata.regression_final.baseline_honesty_verdict}
          </section>

          {/* Regression Model Comparison Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200">
              <h2 className="text-base font-semibold text-slate-900">
                Regression Model Comparison (Validation Partition, n=680)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Evaluated on MAE, RMSE, R², Poisson Deviance, Top-10 Activity Capture, and Expanding-Window CV MAE
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                    <th className="py-2.5 pl-6 pr-3">Model Name</th>
                    <th className="py-2.5 px-3">Type</th>
                    <th className="py-2.5 px-3 text-right">CV MAE</th>
                    <th className="py-2.5 px-3 text-right">Val MAE</th>
                    <th className="py-2.5 px-3 text-right">Val RMSE</th>
                    <th className="py-2.5 px-3 text-right">Val R²</th>
                    <th className="py-2.5 px-3 text-right">Poisson Dev</th>
                    <th className="py-2.5 pl-3 pr-6 text-right">Top-10 Cap</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {regModels.map((row) => {
                    const isFrozen = row.model_name === 'xgboost_regressor_tuned';
                    const isBaseline = row.model_type === 'Baseline';
                    return (
                      <tr
                        key={row.model_name}
                        className={
                          isFrozen ? 'bg-blue-50/50' : isBaseline ? 'bg-slate-50/70' : 'hover:bg-slate-50'
                        }
                      >
                        <td className="py-2.5 pl-6 pr-3 font-mono font-medium text-slate-900">
                          {row.model_name}
                          {isFrozen && (
                            <span className="ml-2 font-sans text-[11px] font-semibold text-blue-800">
                              Selected ML
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-slate-600">{row.model_type}</td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.cv_mean_mae !== null ? row.cv_mean_mae.toFixed(4) : '—'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {row.mae.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.rmse.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.r2.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.poisson_deviance !== null && row.poisson_deviance !== undefined
                            ? row.poisson_deviance.toFixed(4)
                            : '—'}
                        </td>
                        <td className="py-2.5 pl-3 pr-6 text-right font-mono tabular-nums text-slate-700">
                          {(row.top_10_capture * 100).toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {subView === 'calibration' && (
        <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
          {/* Reliability Diagram */}
          <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
            <div className="mb-4">
              <h2 className="text-base font-semibold text-slate-900">
                Classification Probability Calibration Reliability Diagram
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Validation Brier <span className="font-mono text-slate-700">{unc.classification_uncertainty.validation_brier_score.toFixed(4)}</span>{' '}
                (ECE {unc.classification_uncertainty.validation_ece_10bin.toFixed(4)}) · Locked Test Brier{' '}
                <span className="font-mono text-slate-700">{unc.classification_uncertainty.locked_test_brier_score.toFixed(4)}</span>{' '}
                (ECE {unc.classification_uncertainty.locked_test_ece_10bin.toFixed(4)})
              </p>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={calibrationChartData} margin={{ top: 10, right: 16, left: -12, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="bin" tick={{ fontSize: 10, fill: '#475569' }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#475569' }} />
                  <Tooltip contentStyle={{ fontSize: '11px', borderRadius: '6px' }} />
                  <Line type="monotone" dataKey="ideal" name="Perfect Calibration" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
                  <Line type="monotone" dataKey="valActual" name="Validation Empirical Rate" stroke="#d97706" strokeWidth={2} />
                  <Line type="monotone" dataKey="testActual" name="Locked Test Empirical Rate" stroke="#1d4ed8" strokeWidth={2.25} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <p className="mt-auto pt-3 border-t border-slate-100 text-xs text-slate-600 leading-relaxed">
              {unc.classification_uncertainty.interpretation_note}
            </p>
          </div>

          {/* Split-Conformal Coverage Summary */}
          <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Split-Conformal Regression Uncertainty Audit
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Calibrated strictly on Validation residuals (n=680), audited on Locked Test (n=600)
                </p>
              </div>

              <div className="divide-y divide-slate-200 text-xs border-y border-slate-200">
                <div className="py-3 flex justify-between gap-2">
                  <span className="text-slate-600">80% Conformal Half-Width</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    ±{unc.regression_uncertainty.conformal_80_halfwidth_q.toFixed(2)} events/7d
                  </span>
                </div>
                <div className="py-3 flex justify-between gap-2">
                  <span className="text-slate-600">90% Conformal Half-Width</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    ±{unc.regression_uncertainty.conformal_90_halfwidth_q.toFixed(2)} events/7d
                  </span>
                </div>
                <div className="py-3 flex justify-between gap-2">
                  <span className="text-slate-600">Validation Empirical Coverage (80% / 90%)</span>
                  <span className="font-mono tabular-nums font-semibold text-emerald-700">
                    {(unc.regression_uncertainty.validation_empirical_coverage_80 * 100).toFixed(1)}% /{' '}
                    {(unc.regression_uncertainty.validation_empirical_coverage_90 * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="py-3 flex justify-between gap-2">
                  <span className="text-slate-600">Locked Test Coverage (80% Global / Stratified)</span>
                  <span className="font-mono tabular-nums font-semibold text-amber-700">
                    {(unc.regression_uncertainty.locked_test_empirical_coverage_80 * 100).toFixed(1)}% /{' '}
                    {(unc.regression_uncertainty.locked_test_stratified_80_coverage * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="py-3 flex justify-between gap-2">
                  <span className="text-slate-600">Locked Test Coverage (90% Global)</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {(unc.regression_uncertainty.locked_test_empirical_coverage_90 * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">
              <strong className="text-slate-800">Seasonal Shift Note: </strong>
              {unc.regression_uncertainty.interpretation_note}
            </p>
          </div>
        </section>
      )}
    </div>
  );
}
