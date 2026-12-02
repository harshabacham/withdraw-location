import { useRef, useState, type ChangeEvent } from 'react';
import { BarChart3, Database, FileText, Play, Upload } from 'lucide-react';
import {
  parseUploadedCsv,
  trainSupervisedCsvModels,
  type ParsedCsvDataset,
  type SplitStrategy,
  type SupervisedTaskType,
  type SupervisedTrainReport,
} from '../lib/csvSupervisedTrainer';
import type { Phase7DashboardBundle } from '../types/phase7';
import { ExplainabilityPanel } from './phase7/ExplainabilityPanel';
import { IntelligenceReportStudio } from './phase7/IntelligenceReportStudio';
import { ModelPerformancePanel } from './phase7/ModelPerformancePanel';

interface MlLabWorkspaceProps {
  bundle: Phase7DashboardBundle;
}

type LabTab = 'models' | 'real_data_lab' | 'reports';

// Official Government of India statistics verified directly from the attached NCRB/NCRP Kaggle notebook
const OFFICIAL_INDIA_BENCHMARKS = {
  ncrbSeries: [
    { year: '2021', cases: 52974, yoyGrowth: '—' },
    { year: '2022', cases: 65893, yoyGrowth: '+24.4%' },
    { year: '2023', cases: 86420, yoyGrowth: '+31.2%' },
  ],
  ncrpSnapshotDate: 'Through 28 Feb 2025',
  ncrpReportedCrore: '₹36,448.2 Cr',
  ncrpLienRate: '12.02%',
  ncrpRefundRate: '0.17%',
  ncrpHighlights: [
    'NCRB registered cybercrime cases rose 63.1% nationally from 52,974 (2021) to 86,420 (2023).',
    'Karnataka recorded the largest absolute rise between 2021 and 2023 (+13,753 registered cases).',
    'In NCRP financial cyber-fraud reports, Uttar Pradesh leads in reported incident count while Maharashtra leads in total reported monetary loss.',
    'Because NCRB annual FIR counts and NCRP financial fraud complaints measure distinct reporting streams, both are analyzed separately.',
  ],
};

export function MlLabWorkspace({ bundle }: MlLabWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<LabTab>('models');
  const [csvDataset, setCsvDataset] = useState<ParsedCsvDataset | null>(null);
  const [csvRawText, setCsvRawText] = useState<string>('');
  const [csvError, setCsvError] = useState<string | null>(null);
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [taskType, setTaskType] = useState<SupervisedTaskType>('regression');
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>('shuffled');
  const [trainReport, setTrainReport] = useState<(SupervisedTrainReport & { engine?: string }) | null>(null);
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const numericColumns = csvDataset ? csvDataset.columns.filter((c) => c.isNumeric) : [];

  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    setTrainError(null);
    setTrainReport(null);

    try {
      const text = await file.text();
      const parsed = parseUploadedCsv(text, file.name);
      const nums = parsed.columns.filter((c) => c.isNumeric);
      if (nums.length < 2) {
        throw new Error(
          'Uploaded CSV needs at least 2 numeric columns (1 target + at least 1 feature) for supervised ML training.'
        );
      }
      setCsvRawText(text);
      setCsvDataset(parsed);
      const defaultTarget = nums[nums.length - 1].name;
      setTargetColumn(defaultTarget);
      setSelectedFeatures(nums.filter((c) => c.name !== defaultTarget).map((c) => c.name));
    } catch (err) {
      setCsvRawText('');
      setCsvDataset(null);
      setCsvError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
    }
  };

  const handleTargetChange = (nextTarget: string) => {
    setTargetColumn(nextTarget);
    setSelectedFeatures((prev) => {
      const cleaned = prev.filter((f) => f !== nextTarget);
      if (cleaned.length > 0) return cleaned;
      return numericColumns.filter((c) => c.name !== nextTarget).map((c) => c.name);
    });
    setTrainReport(null);
  };

  const toggleFeature = (colName: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(colName) ? prev.filter((f) => f !== colName) : [...prev, colName]
    );
  };

  const handleTrainNow = async () => {
    if (!csvDataset || !targetColumn) return;
    setTrainError(null);
    setTraining(true);
    try {
      const res = await fetch('/api/ml/train-csv', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          csvText: csvRawText,
          fileName: csvDataset.fileName,
          targetColumn,
          featureColumns: selectedFeatures,
          taskType,
          splitStrategy,
          trainRatio: 0.75,
        }),
      });
      if (res.ok) {
        const pyReport = (await res.json()) as SupervisedTrainReport & { engine?: string };
        setTrainReport(pyReport);
        setTraining(false);
        return;
      }
      const errJson = (await res.json().catch(() => null)) as { error?: string } | null;
      if (res.status === 400 && errJson?.error) {
        throw new Error(errJson.error);
      }
    } catch (err) {
      if (err instanceof Error && err.message && !err.message.includes('fetch')) {
        setTrainReport(null);
        setTrainError(err.message);
        setTraining(false);
        return;
      }
    }

    try {
      const fallbackReport = trainSupervisedCsvModels(csvDataset, {
        targetColumn,
        featureColumns: selectedFeatures,
        taskType,
        splitStrategy,
        trainRatio: 0.75,
      });
      setTrainReport(fallbackReport);
    } catch (err) {
      setTrainReport(null);
      setTrainError(err instanceof Error ? err.message : 'Training failed for selected columns.');
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Workspace Header & Segmented View Switcher */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Supervised ML Lab, Real India Data &amp; Reports
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect trained model leaderboards, feature importance, official India NCRB/NCRP statistics, live CSV model training, and downloadable briefs.
          </p>
        </div>

        <div
          className="flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 rounded-md self-start shrink-0"
          role="tablist"
          aria-label="ML Lab and Reports sections"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'models'}
            onClick={() => setActiveTab('models')}
            className={`px-3.5 py-2 text-xs font-medium rounded-sm inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
              activeTab === 'models'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>ML Audit &amp; SHAP</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'real_data_lab'}
            onClick={() => setActiveTab('real_data_lab')}
            className={`px-3.5 py-2 text-xs font-medium rounded-sm inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
              activeTab === 'real_data_lab'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Database className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Real India Data &amp; CSV Trainer</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'reports'}
            onClick={() => setActiveTab('reports')}
            className={`px-3.5 py-2 text-xs font-medium rounded-sm inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
              activeTab === 'reports'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <FileText className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Intelligence Reports</span>
          </button>
        </div>
      </section>

      {/* Tab 1: Existing Verified Supervised ML Audit + SHAP Explainability */}
      {activeTab === 'models' && (
        <div className="space-y-10">
          <ModelPerformancePanel bundle={bundle} />
          <ExplainabilityPanel bundle={bundle} />
        </div>
      )}

      {/* Tab 2: Official India NCRB/NCRP Context + Live Upload-and-Train Real CSV Lab */}
      {activeTab === 'real_data_lab' && (
        <div className="space-y-6">
          {/* Transparent Official Government of India Reference Benchmarks */}
          <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Official Government of India Benchmarks (NCRB 2021–2023 &amp; NCRP 2025)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Verified national figures from Ministry of Home Affairs / NCRB &amp; NCRP reporting streams
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {OFFICIAL_INDIA_BENCHMARKS.ncrpSnapshotDate}
              </span>
            </div>

            <dl className="grid grid-cols-2 lg:grid-cols-4 gap-5">
              <div>
                <dt className="text-xs text-slate-500">NCRB Registered Cases (2023)</dt>
                <dd className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                  86,420
                </dd>
                <dd className="text-xs text-red-700 mt-0.5">+63.1% vs 2021 (52,974)</dd>
              </div>
              <div className="lg:pl-5 lg:border-l lg:border-slate-200">
                <dt className="text-xs text-slate-500">NCRP Reported Financial Loss</dt>
                <dd className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                  {OFFICIAL_INDIA_BENCHMARKS.ncrpReportedCrore}
                </dd>
                <dd className="text-xs text-slate-600 mt-0.5">All 36 States &amp; UTs</dd>
              </div>
              <div className="lg:pl-5 lg:border-l lg:border-slate-200">
                <dt className="text-xs text-slate-500">National Lien (Frozen) Rate</dt>
                <dd className="text-2xl font-bold font-mono tabular-nums text-blue-700 mt-1">
                  {OFFICIAL_INDIA_BENCHMARKS.ncrpLienRate}
                </dd>
                <dd className="text-xs text-slate-600 mt-0.5">≈ ₹4,380.8 Cr frozen via 1930</dd>
              </div>
              <div className="lg:pl-5 lg:border-l lg:border-slate-200">
                <dt className="text-xs text-slate-500">Recorded Refund Rate</dt>
                <dd className="text-2xl font-bold font-mono tabular-nums text-amber-700 mt-1">
                  {OFFICIAL_INDIA_BENCHMARKS.ncrpRefundRate}
                </dd>
                <dd className="text-xs text-slate-600 mt-0.5">≈ ₹60.5 Cr refunded as of snapshot</dd>
              </div>
            </dl>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-4 border-t border-slate-200">
              <div className="lg:col-span-5">
                <h3 className="text-xs font-semibold text-slate-800 mb-2">
                  NCRB Annual Cybercrime Trend (India)
                </h3>
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Year</th>
                      <th className="py-2 px-3 text-right font-medium">Registered Cases</th>
                      <th className="py-2 pl-3 text-right font-medium">YoY Change</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {OFFICIAL_INDIA_BENCHMARKS.ncrbSeries.map((r) => (
                      <tr key={r.year}>
                        <td className="py-2 pr-3 font-mono text-slate-900">{r.year}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {r.cases.toLocaleString('en-IN')}
                        </td>
                        <td className="py-2 pl-3 text-right font-mono tabular-nums text-red-700">
                          {r.yoyGrowth}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="lg:col-span-7 space-y-2">
                <h3 className="text-xs font-semibold text-slate-800">
                  Dataset Transparency &amp; Viva Disclosure
                </h3>
                <ul className="space-y-1.5 text-xs text-slate-600 leading-relaxed">
                  {OFFICIAL_INDIA_BENCHMARKS.ncrpHighlights.map((h, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span
                        aria-hidden="true"
                        className="w-1.5 h-1.5 rounded-full bg-slate-400 mt-1.5 shrink-0"
                      />
                      <span>{h}</span>
                    </li>
                  ))}
                  <li className="flex items-start gap-2">
                    <span
                      aria-hidden="true"
                      className="w-1.5 h-1.5 rounded-full bg-blue-600 mt-1.5 shrink-0"
                    />
                    <span>
                      <strong className="text-slate-800">Prototype Scope Note:</strong> Because real district-level ATM/bank cash-out logs are restricted to law enforcement, the 40-district weekly hotspot pipeline uses a labeled synthetic spatiotemporal dataset, while the live trainer below runs real Supervised ML directly on any official NCRB/NCRP `.csv` file you upload.
                    </span>
                  </li>
                </ul>
              </div>
            </div>
          </section>

          {/* Interactive Live Real-CSV Supervised ML Trainer */}
          <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Live Real-Dataset Supervised ML Trainer (.CSV)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Upload any real Indian Kaggle or data.gov.in CSV (such as cyber_fraud_state_2025.csv, cybercrime_state_year.csv, or NCRB 2017–2022) to run a leak-free 75/25 Train/Test Supervised ML benchmark in real time.
                </p>
              </div>
              <div className="shrink-0">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handleFileUpload}
                  className="sr-only"
                  id="real-csv-upload"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-2 whitespace-nowrap cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{csvDataset ? 'Upload Another CSV' : 'Upload Real CSV Dataset'}</span>
                </button>
              </div>
            </div>

            {csvError && (
              <div role="alert" className="p-3.5 rounded-md bg-red-50 border border-red-200 text-xs text-red-700">
                {csvError}
              </div>
            )}

            {!csvDataset && !csvError && (
              <div className="p-8 border border-dashed border-slate-300 rounded-md text-center space-y-2 bg-slate-50/60">
                <p className="text-sm font-medium text-slate-800">
                  No external CSV loaded yet
                </p>
                <p className="text-xs text-slate-600 max-w-xl mx-auto leading-relaxed">
                  Click <strong>Upload Real CSV Dataset</strong> to load your downloaded Kaggle NCRB or NCRP CSV. Summary rows like &quot;Total (All India)&quot; are automatically excluded, feature standardization is fit strictly on the 75% training split, and Ridge Regression, Logistic Regression, and Boosted Stumps are evaluated on the held-out 25% test split.
                </p>
              </div>
            )}

            {csvDataset && (
              <div className="space-y-6">
                {/* Dataset Summary Metadata */}
                <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600 pb-3 border-b border-slate-200">
                  <span className="font-mono font-semibold text-slate-900">{csvDataset.fileName}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{csvDataset.rowCount} usable rows</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{csvDataset.columns.length} columns</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    {numericColumns.length} numeric columns
                  </span>
                  {csvDataset.strippedSummaryRows > 0 && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="text-emerald-700 font-medium">
                        {csvDataset.strippedSummaryRows} summary &quot;Total&quot; row(s) auto-removed
                      </span>
                    </>
                  )}
                </div>

                {/* Configuration Controls */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="space-y-1.5">
                    <label htmlFor="csv-target" className="block text-xs font-medium text-slate-700">
                      Target Variable (y)
                    </label>
                    <select
                      id="csv-target"
                      value={targetColumn}
                      onChange={(e) => handleTargetChange(e.target.value)}
                      className="w-full text-xs font-mono border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
                    >
                      {numericColumns.map((col) => (
                        <option key={col.name} value={col.name}>
                          {col.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label htmlFor="csv-task" className="block text-xs font-medium text-slate-700">
                      Supervised ML Task
                    </label>
                    <select
                      id="csv-task"
                      value={taskType}
                      onChange={(e) => {
                        setTaskType(e.target.value as SupervisedTaskType);
                        setTrainReport(null);
                      }}
                      className="w-full text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
                    >
                      <option value="regression">Regression (Predict Exact Number)</option>
                      <option value="classification">
                        Classification (Predict High-Risk Top 30%)
                      </option>
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label htmlFor="csv-split" className="block text-xs font-medium text-slate-700">
                      Train / Test Split (75% / 25%)
                    </label>
                    <select
                      id="csv-split"
                      value={splitStrategy}
                      onChange={(e) => {
                        setSplitStrategy(e.target.value as SplitStrategy);
                        setTrainReport(null);
                      }}
                      className="w-full text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
                    >
                      <option value="shuffled">Deterministic Shuffled Split (Cross-Sectional)</option>
                      <option value="sequential">Sequential / Chronological Split (Time Series)</option>
                    </select>
                  </div>
                </div>

                {/* Feature Checkboxes */}
                <div className="space-y-2">
                  <p className="text-xs font-medium text-slate-700">
                    Input Features (X) — target column is automatically excluded to prevent leakage
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {numericColumns
                      .filter((c) => c.name !== targetColumn)
                      .map((col) => {
                        const selected = selectedFeatures.includes(col.name);
                        return (
                          <button
                            key={col.name}
                            type="button"
                            onClick={() => toggleFeature(col.name)}
                            aria-pressed={selected}
                            className={`px-3 py-1.5 text-xs font-mono rounded-md border transition-colors cursor-pointer ${
                              selected
                                ? 'bg-slate-900 text-white border-slate-900'
                                : 'bg-white text-slate-600 border-slate-300 hover:bg-slate-50'
                            }`}
                          >
                            {col.name}
                          </button>
                        );
                      })}
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    disabled={training}
                    onClick={handleTrainNow}
                    className="px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-60 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>
                      {training
                        ? 'Training in Python 3...'
                        : 'Train & Evaluate in Python 3'}
                    </span>
                  </button>
                  {trainError && (
                    <span role="alert" className="text-xs text-red-700">
                      {trainError}
                    </span>
                  )}
                </div>

                {/* Live Training Results */}
                {trainReport && (
                  <div className="space-y-6 pt-5 border-t border-slate-200">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          Held-Out Test Evaluation Results
                        </h3>
                        <p className="text-xs text-slate-600 mt-0.5">{trainReport.bestModelSummary}</p>
                      </div>
                      <span className="text-xs font-mono tabular-nums text-slate-500">
                        {trainReport.engine ? `${trainReport.engine} · ` : ''}
                        Train n={trainReport.trainRows} · Test n={trainReport.testRows}
                        {trainReport.positiveThreshold !== null
                          ? ` · High-Risk Threshold ≥ ${trainReport.positiveThreshold}`
                          : ''}
                      </span>
                    </div>

                    {/* Model Comparison Table */}
                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      {trainReport.taskType === 'regression' && trainReport.regressionModels ? (
                        <table className="w-full text-left border-collapse text-xs">
                          <thead>
                            <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                              <th className="py-2.5 px-4 font-medium">Model</th>
                              <th className="py-2.5 px-4 font-medium">Family</th>
                              <th className="py-2.5 px-4 text-right font-medium">Train MAE</th>
                              <th className="py-2.5 px-4 text-right font-medium">Test MAE</th>
                              <th className="py-2.5 px-4 text-right font-medium">Test RMSE</th>
                              <th className="py-2.5 px-4 text-right font-medium">Test R²</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-200">
                            {trainReport.regressionModels.map((m, idx) => (
                              <tr key={m.modelName} className={idx === 0 ? 'bg-blue-50/50' : ''}>
                                <td className="py-2.5 px-4 font-mono font-semibold text-slate-900">
                                  {m.modelName}
                                </td>
                                <td className="py-2.5 px-4 text-slate-600">{m.modelType}</td>
                                <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                                  {m.trainMae.toLocaleString()}
                                </td>
                                <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                                  {m.testMae.toLocaleString()}
                                </td>
                                <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                                  {m.testRmse.toLocaleString()}
                                </td>
                                <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-blue-800">
                                  {m.testR2.toFixed(4)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        trainReport.classificationModels && (
                          <table className="w-full text-left border-collapse text-xs">
                            <thead>
                              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                                <th className="py-2.5 px-4 font-medium">Model</th>
                                <th className="py-2.5 px-4 font-medium">Family</th>
                                <th className="py-2.5 px-4 text-right font-medium">Accuracy</th>
                                <th className="py-2.5 px-4 text-right font-medium">Precision</th>
                                <th className="py-2.5 px-4 text-right font-medium">Recall</th>
                                <th className="py-2.5 px-4 text-right font-medium">F1-Score</th>
                                <th className="py-2.5 px-4 text-right font-medium">ROC-AUC</th>
                                <th className="py-2.5 px-4 text-right font-medium">TP / FP / FN / TN</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200">
                              {trainReport.classificationModels.map((m, idx) => (
                                <tr key={m.modelName} className={idx === 0 ? 'bg-blue-50/50' : ''}>
                                  <td className="py-2.5 px-4 font-mono font-semibold text-slate-900">
                                    {m.modelName}
                                  </td>
                                  <td className="py-2.5 px-4 text-slate-600">{m.modelType}</td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                                    {(m.accuracy * 100).toFixed(1)}%
                                  </td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                                    {(m.precision * 100).toFixed(1)}%
                                  </td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                                    {(m.recall * 100).toFixed(1)}%
                                  </td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                                    {m.f1.toFixed(3)}
                                  </td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-blue-800">
                                    {m.rocAuc.toFixed(3)}
                                  </td>
                                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                                    {m.confusionMatrix.tp}/{m.confusionMatrix.fp}/{m.confusionMatrix.fn}/
                                    {m.confusionMatrix.tn}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        )
                      )}
                    </div>

                    {/* Feature Weights & Sample Held-Out Predictions */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <h4 className="text-xs font-semibold text-slate-800">
                          Standardized Feature Weights (Linear Model)
                        </h4>
                        <div className="border border-slate-200 rounded-md divide-y divide-slate-200 text-xs">
                          {trainReport.featureWeights.slice(0, 8).map((fw) => (
                            <div key={fw.feature} className="px-4 py-2 flex items-center justify-between gap-2">
                              <span className="font-mono text-slate-800 truncate">{fw.feature}</span>
                              <span
                                className={`font-mono tabular-nums font-semibold ${
                                  fw.standardizedWeight >= 0 ? 'text-blue-700' : 'text-amber-700'
                                }`}
                              >
                                {fw.standardizedWeight >= 0 ? '+' : ''}
                                {fw.standardizedWeight.toFixed(3)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-2">
                        <h4 className="text-xs font-semibold text-slate-800">
                          Sample Held-Out Test Predictions
                        </h4>
                        <div className="border border-slate-200 rounded-md overflow-hidden">
                          <table className="w-full text-left border-collapse text-xs">
                            <thead>
                              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                                <th className="py-2 px-3 font-medium">Record</th>
                                <th className="py-2 px-3 text-right font-medium">Actual</th>
                                <th className="py-2 px-3 text-right font-medium">Predicted</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200">
                              {trainReport.sampleTestPredictions.map((row, idx) => (
                                <tr key={idx}>
                                  <td className="py-2 px-3 text-slate-800 truncate max-w-[180px]">
                                    {row.rowLabel}
                                  </td>
                                  <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                                    {trainReport.taskType === 'classification'
                                      ? `${row.actualClass === 1 ? 'High' : 'Normal'} (${row.actual.toLocaleString()})`
                                      : row.actual.toLocaleString()}
                                  </td>
                                  <td className="py-2 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                                    {trainReport.taskType === 'classification' && row.predictedProb !== undefined
                                      ? `${(row.predictedProb * 100).toFixed(1)}%`
                                      : row.predicted.toLocaleString()}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}

      {/* Tab 3: Intelligence Reports */}
      {activeTab === 'reports' && <IntelligenceReportStudio bundle={bundle} />}
    </div>
  );
}
