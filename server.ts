import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { type NextFunction, type Request, type Response } from 'express';
import { generateIntelligenceReportPdf } from './src/server/pdfGenerator.ts';
import {
  buildAlertRecord,
  type AlertRecipient,
  type AlertRecord,
  type AlertStatus,
  type DeliveryChannel,
} from './src/lib/alertsModel.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PROJECT_ROOT = path.resolve(__dirname, 'Cybercrime_Cash_Withdrawal_Forecasting');
const PHASE6_DIR = path.resolve(PROJECT_ROOT, 'outputs', 'phase_6');
const PHASE5_DIR = path.resolve(PROJECT_ROOT, 'outputs', 'phase_5');
const MODELS_DIR = path.resolve(PROJECT_ROOT, 'models', 'final');
const PHASE3_CHARTS_DIR = path.resolve(__dirname, 'public', 'sih26184', 'charts');
const PHASE6_CHARTS_DIR = path.resolve(PHASE6_DIR, 'visualizations');
const PHASE6_MAPS_DIR = path.resolve(PHASE6_DIR, 'maps');
const PROCESSED_WITHDRAWALS_PATH = path.resolve(
  PROJECT_ROOT,
  'data',
  'processed',
  'processed_events_withdrawal.csv'
);

const DISTRICT_ID_RE = /^IND_DIST_\d{3}$/;
const SAFE_PNG_RE = /^[a-zA-Z0-9._-]+\.png$/;
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const ALLOWED_TIME_BUCKETS = new Set(['morning', 'afternoon', 'evening', 'night']);
const ALLOWED_REPORT_FORMATS = new Set(['json', 'markdown', 'md', 'csv', 'pdf']);
const ALLOWED_ALERT_RECIPIENTS = new Set<AlertRecipient>(['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER']);
const ALLOWED_DELIVERY_CHANNELS = new Set<DeliveryChannel>(['DASHBOARD', 'SMS', 'EMAIL', 'WEBHOOK']);
const ALLOWED_ALERT_STATUSES = new Set<AlertStatus>(['NEW', 'BANK_NOTIFIED', 'TEAM_DISPATCHED', 'RESOLVED']);
const ALERT_ID_RE = /^ALT-[A-Z0-9-]{4,32}$/;
const ALLOWED_CLS_SORT_FIELDS = new Set([
  'classification_rank',
  'predicted_probability',
  'predicted_class',
  'geographic_name',
  'state',
]);
const ALLOWED_REG_SORT_FIELDS = new Set([
  'regression_rank',
  'predicted_event_count',
  'observed_weekly_avg_events',
  'observed_recent_4w_weekly_avg',
  'geographic_name',
  'state',
]);

function resolveInside(baseDir: string, relativePath: string): string | null {
  const normalizedBase = path.resolve(baseDir);
  const resolved = path.resolve(normalizedBase, relativePath);
  if (!resolved.startsWith(normalizedBase + path.sep)) {
    return null;
  }
  return resolved;
}

function readJsonFile<T>(filePath: string): T {
  const raw = fs
    .readFileSync(filePath, 'utf8')
    .replace(/:\s*-?Infinity\b/g, ': null')
    .replace(/:\s*NaN\b/g, ': null');
  return JSON.parse(raw) as T;
}

function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current);
  return result;
}

function readCsvFile(filePath: string): Array<Record<string, string>> {
  const raw = fs.readFileSync(filePath, 'utf8').trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/);
  const headers = parseCsvLine(lines[0]);
  const rows: Array<Record<string, string>> = [];
  for (let i = 1; i < lines.length; i += 1) {
    if (!lines[i].trim()) continue;
    const values = parseCsvLine(lines[i]);
    const row: Record<string, string> = {};
    for (let j = 0; j < headers.length; j += 1) {
      row[headers[j]] = values[j] ?? '';
    }
    rows.push(row);
  }
  return rows;
}

function escapeCsvCell(value: unknown): string {
  const raw = value === null || value === undefined ? '' : String(value);
  const safe = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

function sampleCurve(xs: number[], ys: number[], maxPoints = 60): Array<{ x: number; y: number }> {
  if (!xs.length || xs.length !== ys.length) return [];
  if (xs.length <= maxPoints) {
    return xs.map((x, i) => ({ x: Number(x.toFixed(4)), y: Number(ys[i].toFixed(4)) }));
  }
  const sampled: Array<{ x: number; y: number }> = [];
  const step = (xs.length - 1) / (maxPoints - 1);
  for (let i = 0; i < maxPoints; i += 1) {
    const idx = Math.min(xs.length - 1, Math.round(i * step));
    sampled.push({ x: Number(xs[idx].toFixed(4)), y: Number(ys[idx].toFixed(4)) });
  }
  return sampled;
}

interface CombinedAreaRow {
  geographic_id: string;
  geographic_name: string;
  geographic_level: string;
  state: string;
  city: string;
  latitude: number;
  longitude: number;
  coordinate_precision_level: string;
  observed_historical_rank: number;
  observed_total_withdrawal_events: number;
  observed_weekly_avg_events: number;
  observed_recent_4w_weekly_avg: number;
  observed_last_7d_events: number | null;
  observed_last_7d_display: string;
  observed_last_30d_events: number;
  observed_recent_4w_vs_hist_pct_diff: number;
  observed_recent_trend_category: string;
  observed_high_activity_rate: number;
  observed_median_amount_inr: number;
  observed_mean_amount_inr: number;
  top_bank_name: string;
  observed_top_bank_share: number;
  observed_bank_hhi: number;
  observed_dominant_channel: string;
  small_count_flag_last_7d: boolean;
  predicted_class: number;
  predicted_activity_label: string;
  predicted_probability: number;
  decision_threshold: number;
  high_activity_count_threshold_tau: number;
  predicted_event_count: number;
  predicted_event_count_rounded_display: number;
  reg_conformal_80_lower: number;
  reg_conformal_80_upper: number;
  reg_conformal_90_lower: number;
  reg_conformal_90_upper: number;
  reg_regime_band: string;
  reg_stratified_80_lower: number;
  reg_stratified_80_upper: number;
  cls_prob_calibration_band: string;
  cls_band_val_empirical_rate: number;
  cls_band_wilson_95_lower: number;
  cls_band_wilson_95_upper: number;
  cls_near_threshold_flag: boolean;
  cls_uncertainty_note: string;
  classification_rank: number;
  regression_rank: number;
  rank_difference_cls_minus_reg: number;
  abs_rank_difference: number;
  agreement_category: string;
  disagreement_flag: boolean;
  interpretation_note: string;
  forecast_minus_hist_weekly_avg: number;
  forecast_minus_recent_4w_avg: number;
  forecast_pct_vs_hist_weekly_avg: number;
  forecast_pct_vs_recent_4w_avg: number;
}

const PHASE6_CHART_CATALOG = [
  {
    id: '01',
    filename: '01_historical_geographic_distribution.png',
    title: 'Observed Historical Geographic Distribution',
    category: 'Historical Baseline',
    summary: 'District centroid spatial distribution of observed reported withdrawal volumes across 40 districts (2024–2025).',
  },
  {
    id: '02',
    filename: '02_top_areas_historical_counts.png',
    title: 'Top Districts by Observed Withdrawal Volume',
    category: 'Historical Baseline',
    summary: 'Pareto concentration showing top 10 districts representing 41.6% of total observed withdrawal activity.',
  },
  {
    id: '03',
    filename: '03_historical_counts_over_time.png',
    title: 'Monthly Historical Withdrawal Trend (2024–2025)',
    category: 'Temporal Dynamics',
    summary: '24-month observed trajectory highlighting seasonal surge periods and train/validation/test cutoffs.',
  },
  {
    id: '04',
    filename: '04_historical_bank_and_amount_by_area.png',
    title: 'Bank Concentration & Median Amount by District',
    category: 'Financial Metadata',
    summary: 'Observed reporting patterns across bank concentration (HHI) and median transaction amounts (INR).',
  },
  {
    id: '05',
    filename: '05_historical_vs_predicted_counts.png',
    title: 'Observed 7-Day Baselines vs. Prospective Forecast',
    category: 'Forecast Comparison',
    summary: 'Same-unit 7-day comparison contrasting historical weekly averages, recent 4-week averages, and Jan 1–7 forecasts.',
  },
  {
    id: '06',
    filename: '06_top_areas_predicted_count_and_uncertainty.png',
    title: 'Top Predicted Districts with 80% & 90% Conformal Intervals',
    category: 'Regression & Uncertainty',
    summary: 'XGBoost point count forecasts paired with validation-calibrated split-conformal uncertainty bounds.',
  },
  {
    id: '07',
    filename: '07_classification_probability_by_area.png',
    title: 'Classification High-Activity Probability by District',
    category: 'Classification Forecast',
    summary: 'Logistic Regression probabilities relative to frozen decision threshold (0.42), highlighting 6 borderline areas.',
  },
  {
    id: '08',
    filename: '08_classification_vs_regression_agreement.png',
    title: 'Classification vs. Regression Model Agreement',
    category: 'Model Governance',
    summary: 'Separate rank comparison (Spearman rho = 0.9694) surfacing 2 threshold divergences and 5 ordinal rank gaps.',
  },
  {
    id: '09',
    filename: '09_area_wise_change_historical_vs_predicted.png',
    title: 'District-Wise Forecast Shift vs. Recent 4-Week Average',
    category: 'Momentum & Reversion',
    summary: 'Expected mean-reversion and momentum shifts for the 2026-01-01 to 2026-01-07 prospective window.',
  },
  {
    id: '10',
    filename: '10_calibration_and_interval_coverage.png',
    title: 'Probability Calibration & Conformal Coverage Audit',
    category: 'Calibration Audit',
    summary: 'Validation and Locked Test reliability diagrams and empirical split-conformal interval coverage diagnostics.',
  },
];

type TimeBucket = 'morning' | 'afternoon' | 'evening' | 'night';

interface DistrictMetadataProfile {
  totalEvents: number;
  bankCounts: Record<string, number>;
  channelCounts: Record<string, number>;
  fraudTypeCounts: Record<string, number>;
  timeCounts: Record<TimeBucket, number>;
  logAmountMean: number;
  logAmountStd: number;
}

interface PredictionMetadataIndex {
  totalEvents: number;
  banks: string[];
  channels: string[];
  fraudTypes: string[];
  globalBankShares: Record<string, number>;
  globalChannelShares: Record<string, number>;
  globalFraudTypeShares: Record<string, number>;
  globalTimeShares: Record<TimeBucket, number>;
  byDistrictName: Map<string, DistrictMetadataProfile>;
  districtsByState: Record<string, Array<{ id: string; name: string }>>;
}

interface CachedData {
  bundle: Record<string, unknown>;
  areas: CombinedAreaRow[];
  states: string[];
  weeklyByDistrict: Map<string, Array<{ weekStart: string; observedEvents: number }>>;
  predictionIndex: PredictionMetadataIndex;
}

function getTimeBucketFromTimestamp(ts: string): TimeBucket {
  const hourStr = ts.slice(11, 13);
  const hour = Number(hourStr);
  if (!Number.isFinite(hour)) return 'afternoon';
  if (hour >= 6 && hour < 12) return 'morning';
  if (hour >= 12 && hour < 18) return 'afternoon';
  if (hour >= 18 && hour <= 23) return 'evening';
  return 'night';
}

function buildPredictionMetadataIndex(areas: CombinedAreaRow[]): PredictionMetadataIndex {
  const globalBankCounts: Record<string, number> = {};
  const globalChannelCounts: Record<string, number> = {};
  const globalFraudCounts: Record<string, number> = {};
  const globalTimeCounts: Record<TimeBucket, number> = {
    morning: 0,
    afternoon: 0,
    evening: 0,
    night: 0,
  };

  interface Accumulator {
    totalEvents: number;
    bankCounts: Record<string, number>;
    channelCounts: Record<string, number>;
    fraudTypeCounts: Record<string, number>;
    timeCounts: Record<TimeBucket, number>;
    logSum: number;
    logSqSum: number;
    amountCount: number;
  }

  const accByDistrict = new Map<string, Accumulator>();
  let totalEvents = 0;

  if (fs.existsSync(PROCESSED_WITHDRAWALS_PATH)) {
    const raw = fs.readFileSync(PROCESSED_WITHDRAWALS_PATH, 'utf8');
    const lines = raw.split(/\r?\n/);
    if (lines.length > 1) {
      const headers = parseCsvLine(lines[0]);
      const idxTs = headers.indexOf('event_timestamp');
      const idxDistrict = headers.indexOf('district');
      const idxChannel = headers.indexOf('withdrawal_channel');
      const idxFraud = headers.indexOf('fraud_typology');
      const idxBank = headers.indexOf('bank_name');
      const idxAmount = headers.indexOf('transaction_amount');

      for (let i = 1; i < lines.length; i += 1) {
        const line = lines[i];
        if (!line) continue;
        const cols = parseCsvLine(line);
        const district = cols[idxDistrict]?.trim();
        if (!district) continue;

        let acc = accByDistrict.get(district);
        if (!acc) {
          acc = {
            totalEvents: 0,
            bankCounts: {},
            channelCounts: {},
            fraudTypeCounts: {},
            timeCounts: { morning: 0, afternoon: 0, evening: 0, night: 0 },
            logSum: 0,
            logSqSum: 0,
            amountCount: 0,
          };
          accByDistrict.set(district, acc);
        }

        acc.totalEvents += 1;
        totalEvents += 1;

        const bank = cols[idxBank]?.trim() || 'Unknown';
        if (bank && !/^unknown/i.test(bank)) {
          acc.bankCounts[bank] = (acc.bankCounts[bank] ?? 0) + 1;
          globalBankCounts[bank] = (globalBankCounts[bank] ?? 0) + 1;
        }

        const channel = cols[idxChannel]?.trim();
        if (channel && !/^unknown/i.test(channel)) {
          acc.channelCounts[channel] = (acc.channelCounts[channel] ?? 0) + 1;
          globalChannelCounts[channel] = (globalChannelCounts[channel] ?? 0) + 1;
        }

        const fraud = cols[idxFraud]?.trim();
        if (fraud && !/^unknown/i.test(fraud)) {
          acc.fraudTypeCounts[fraud] = (acc.fraudTypeCounts[fraud] ?? 0) + 1;
          globalFraudCounts[fraud] = (globalFraudCounts[fraud] ?? 0) + 1;
        }

        const bucket = getTimeBucketFromTimestamp(cols[idxTs] ?? '');
        acc.timeCounts[bucket] += 1;
        globalTimeCounts[bucket] += 1;

        const amt = Number(cols[idxAmount]);
        if (Number.isFinite(amt) && amt > 0) {
          const logAmt = Math.log1p(amt);
          acc.logSum += logAmt;
          acc.logSqSum += logAmt * logAmt;
          acc.amountCount += 1;
        }
      }
    }
  }

  const denom = Math.max(totalEvents, 1);
  const byDistrictName = new Map<string, DistrictMetadataProfile>();
  for (const [name, acc] of accByDistrict.entries()) {
    const n = Math.max(acc.amountCount, 1);
    const mean = acc.logSum / n;
    const variance = Math.max(0.15, acc.logSqSum / n - mean * mean);
    byDistrictName.set(name, {
      totalEvents: acc.totalEvents,
      bankCounts: acc.bankCounts,
      channelCounts: acc.channelCounts,
      fraudTypeCounts: acc.fraudTypeCounts,
      timeCounts: acc.timeCounts,
      logAmountMean: mean,
      logAmountStd: Math.sqrt(variance),
    });
  }

  const banks = Object.entries(globalBankCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
  const channels = Object.entries(globalChannelCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
  const fraudTypes = Object.entries(globalFraudCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);

  const globalBankShares: Record<string, number> = {};
  for (const [k, v] of Object.entries(globalBankCounts)) globalBankShares[k] = v / denom;

  const globalChannelShares: Record<string, number> = {};
  for (const [k, v] of Object.entries(globalChannelCounts)) globalChannelShares[k] = v / denom;

  const globalFraudTypeShares: Record<string, number> = {};
  for (const [k, v] of Object.entries(globalFraudCounts)) globalFraudTypeShares[k] = v / denom;

  const globalTimeShares: Record<TimeBucket, number> = {
    morning: globalTimeCounts.morning / denom,
    afternoon: globalTimeCounts.afternoon / denom,
    evening: globalTimeCounts.evening / denom,
    night: globalTimeCounts.night / denom,
  };

  const districtsByState: Record<string, Array<{ id: string; name: string }>> = {};
  for (const area of areas) {
    if (!districtsByState[area.state]) districtsByState[area.state] = [];
    districtsByState[area.state].push({ id: area.geographic_id, name: area.geographic_name });
  }
  for (const st of Object.keys(districtsByState)) {
    districtsByState[st].sort((a, b) => a.name.localeCompare(b.name));
  }

  return {
    totalEvents,
    banks,
    channels,
    fraudTypes,
    globalBankShares,
    globalChannelShares,
    globalFraudTypeShares,
    globalTimeShares,
    byDistrictName,
    districtsByState,
  };
}

let cachedData: CachedData | null = null;

function loadDashboardData(): CachedData {
  if (cachedData) return cachedData;

  const manifest = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'phase6_execution_manifest.json')
  );
  const combined = readJsonFile<{
    metadata: Record<string, unknown>;
    schema_notes: Record<string, unknown>;
    areas: CombinedAreaRow[];
  }>(path.join(PHASE6_DIR, 'geographic_rankings', 'combined_geographic_forecasts.json'));

  const historicalSummary = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'historical_analysis', 'historical_geographic_summary.json')
  );
  const historicalVsPredictedSummary = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'historical_analysis', 'historical_vs_predicted_summary.json')
  );
  const rankingComparison = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'geographic_rankings', 'ranking_comparison_and_disagreements.json')
  );
  const uncertainty = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'validation', 'uncertainty_report.json')
  );
  const validation = readJsonFile<Record<string, unknown>>(
    path.join(PHASE6_DIR, 'validation', 'forecast_validation_report.json')
  );
  const phase5Fallback = readJsonFile<{
    modelMetadata: Record<string, unknown>;
    classificationComparison: Record<string, unknown>;
    regressionComparison: Record<string, unknown>;
    featureConsensus: {
      classification: Array<Record<string, unknown>>;
      regression: Array<Record<string, unknown>>;
    };
    shapReport: Record<string, unknown>;
    testClassificationAudit: {
      confusionMatrix: Record<string, unknown>;
      rocCurve: Array<{ x: number; y: number }>;
      prCurve: Array<{ x: number; y: number }>;
    };
  }>(path.resolve(__dirname, 'src', 'data', 'phase5VerifiedSummary.json'));

  const modelMetadataPath = path.join(MODELS_DIR, 'model_metadata.json');
  const modelMetadata = fs.existsSync(modelMetadataPath)
    ? readJsonFile<Record<string, unknown>>(modelMetadataPath)
    : phase5Fallback.modelMetadata;

  const clsCompPath = path.join(PHASE5_DIR, 'comparison', 'classification_all_models_comparison.json');
  const classificationComparison = fs.existsSync(clsCompPath)
    ? readJsonFile<Record<string, unknown>>(clsCompPath)
    : phase5Fallback.classificationComparison;

  const regCompPath = path.join(PHASE5_DIR, 'comparison', 'regression_all_models_comparison.json');
  const regressionComparison = fs.existsSync(regCompPath)
    ? readJsonFile<Record<string, unknown>>(regCompPath)
    : phase5Fallback.regressionComparison;

  const shapPath = path.join(PHASE5_DIR, 'explainability', 'shap_explainability_report.json');
  const shapReport = fs.existsSync(shapPath)
    ? readJsonFile<Record<string, unknown>>(shapPath)
    : phase5Fallback.shapReport;

  const finalTestPath = path.join(PHASE5_DIR, 'comparison', 'final_test_summary.json');
  let testClassificationAudit: Record<string, unknown> = phase5Fallback.testClassificationAudit;
  if (fs.existsSync(finalTestPath)) {
    const finalTestSummary = readJsonFile<{
      classification_test: {
        confusion_matrix_analysis: Record<string, unknown>;
        final_model_test_metrics_selected_threshold: Record<string, unknown>;
        test_curves: {
          roc: { fpr: number[]; tpr: number[] };
          pr: { precision: number[]; recall: number[] };
        };
      };
    }>(finalTestPath);
    testClassificationAudit = {
      confusionMatrix: finalTestSummary.classification_test.confusion_matrix_analysis,
      metrics: finalTestSummary.classification_test.final_model_test_metrics_selected_threshold,
      rocCurve: sampleCurve(
        finalTestSummary.classification_test.test_curves.roc.fpr,
        finalTestSummary.classification_test.test_curves.roc.tpr,
        55
      ),
      prCurve: sampleCurve(
        finalTestSummary.classification_test.test_curves.pr.recall,
        finalTestSummary.classification_test.test_curves.pr.precision,
        55
      ),
    };
  }

  const monthlySeries = readCsvFile(
    path.join(PHASE6_DIR, 'historical_analysis', 'historical_monthly_series.csv')
  ).map((row) => ({
    month: row.event_month,
    observedEvents: Number(row.observed_withdrawal_events),
    totalAmountInr: Number(row.observed_total_amount_inr),
    medianAmountInr: Number(row.observed_median_amount_inr),
    activeDistricts: Number(row.active_districts),
  }));

  const backtestComparison = readCsvFile(
    path.join(PHASE6_DIR, 'historical_analysis', 'latest_completed_week_backtest_comparison.csv')
  ).map((row) => ({
    geographic_id: row.geographic_id,
    geographic_name: row.geographic_name,
    state: row.state,
    backtest_cutoff_date: row.backtest_cutoff_date,
    backtest_window_start: row.backtest_window_start,
    backtest_window_end: row.backtest_window_end,
    actual_7d_withdrawal_count: Number(row.actual_7d_withdrawal_count),
    predicted_7d_withdrawal_count: Number(row.predicted_7d_withdrawal_count),
    prediction_error_pred_minus_actual: Number(row.prediction_error_pred_minus_actual),
    abs_error: Number(row.abs_error),
    actual_high_activity: Number(row.actual_high_activity),
    predicted_high_activity: Number(row.predicted_high_activity),
    predicted_probability: Number(row.predicted_probability),
  }));

  const clsConsensusPath = path.join(PHASE5_DIR, 'explainability', 'classification_feature_consensus.csv');
  const classificationConsensus = fs.existsSync(clsConsensusPath)
    ? readCsvFile(clsConsensusPath)
        .slice(0, 15)
        .map((row) => ({
          feature: row.feature,
          logistic_regression_tuned: Number(row.logistic_regression_tuned),
          decision_tree_classifier_tuned: Number(row.decision_tree_classifier_tuned),
          random_forest_classifier_tuned: Number(row.random_forest_classifier_tuned),
          xgboost_classifier_tuned: Number(row.xgboost_classifier_tuned),
          mean_perm_importance: Number(row.mean_perm_importance),
          positive_model_count: Number(row.positive_model_count),
        }))
    : phase5Fallback.featureConsensus.classification;

  const regConsensusPath = path.join(PHASE5_DIR, 'explainability', 'regression_feature_consensus.csv');
  const regressionConsensus = fs.existsSync(regConsensusPath)
    ? readCsvFile(regConsensusPath)
        .slice(0, 15)
        .map((row) => ({
          feature: row.feature,
          poisson_regressor_tuned: Number(row.poisson_regressor_tuned),
          decision_tree_regressor_tuned: Number(row.decision_tree_regressor_tuned),
          random_forest_regressor_tuned: Number(row.random_forest_regressor_tuned),
          xgboost_regressor_tuned: Number(row.xgboost_regressor_tuned),
          mean_perm_importance: Number(row.mean_perm_importance),
          positive_model_count: Number(row.positive_model_count),
        }))
    : phase5Fallback.featureConsensus.regression;

  const weeklyRows = readCsvFile(
    path.join(PHASE6_DIR, 'historical_analysis', 'historical_weekly_district_series.csv')
  );
  const weeklyByDistrict = new Map<string, Array<{ weekStart: string; observedEvents: number }>>();
  for (const row of weeklyRows) {
    const district = row.district;
    if (!weeklyByDistrict.has(district)) {
      weeklyByDistrict.set(district, []);
    }
    weeklyByDistrict.get(district)!.push({
      weekStart: row.event_week_start,
      observedEvents: Number(row.observed_withdrawal_events),
    });
  }

  const sanitizedAreas: CombinedAreaRow[] = combined.areas.map((area) => ({
    ...area,
    observed_last_7d_events: area.small_count_flag_last_7d ? null : area.observed_last_7d_events,
  }));

  const states = Array.from(new Set(sanitizedAreas.map((a) => a.state))).sort();

  const bundle = {
    manifest,
    metadata: combined.metadata,
    schemaNotes: combined.schema_notes,
    states,
    areas: sanitizedAreas,
    historicalSummary,
    monthlySeries,
    historicalVsPredictedSummary,
    backtestComparison,
    rankingComparison,
    uncertainty,
    validation,
    modelMetadata,
    classificationComparison,
    regressionComparison,
    featureConsensus: {
      classification: classificationConsensus,
      regression: regressionConsensus,
    },
    shapReport,
    testClassificationAudit,
    phase6Charts: PHASE6_CHART_CATALOG,
  };

  const predictionIndex = buildPredictionMetadataIndex(sanitizedAreas);

  cachedData = {
    bundle,
    areas: sanitizedAreas,
    states,
    weeklyByDistrict,
    predictionIndex,
  };
  return cachedData;
}

interface IntelligenceReportOptions {
  stateFilter: string;
  priorityOnly: boolean;
  includeDisagreements: boolean;
}

function buildIntelligenceReport(data: CachedData, opts: IntelligenceReportOptions) {
  const bundle = data.bundle as {
    metadata: {
      project: string;
      forecast_run_id: string;
      forecast_cutoff_date: string;
      forecast_start_date: string;
      forecast_end_date: string;
      dataset_disclosure: string;
      geography_distinction_note: string;
      classification_model: { model_name: string; decision_threshold: number; high_activity_count_threshold_tau: number; artifact_sha256: string };
      regression_model: { model_name: string; artifact_sha256: string };
      privacy_and_governance: { responsible_use_statement: string; small_count_suppression_threshold: number };
    };
    historicalVsPredictedSummary: {
      national_7d_totals: Record<string, number>;
      latest_completed_test_week_backtest: Record<string, unknown>;
    };
    rankingComparison: {
      spearman_rank_correlation: number;
      top_10_overlap_count: number;
      disagreement_areas_count: number;
    };
    uncertainty: {
      regression_uncertainty: {
        conformal_80_halfwidth_q: number;
        conformal_90_halfwidth_q: number;
        locked_test_empirical_coverage_80: number;
        locked_test_empirical_coverage_90: number;
      };
      classification_uncertainty: {
        validation_brier_score: number;
        locked_test_brier_score: number;
        locked_test_ece_10bin: number;
      };
    };
    validation: { checks_passed: number; checks_total: number; overall_status: string };
  };

  let scoped = [...data.areas];
  if (opts.stateFilter !== 'ALL') {
    scoped = scoped.filter((a) => a.state === opts.stateFilter);
  }
  if (opts.priorityOnly) {
    scoped = scoped.filter(
      (a) => a.predicted_class === 1 || a.cls_near_threshold_flag || a.predicted_event_count >= 11.5
    );
  }

  const highActivityAreas = [...scoped]
    .filter((a) => a.predicted_class === 1)
    .sort((a, b) => a.classification_rank - b.classification_rank);

  const borderlineAreas = [...scoped]
    .filter((a) => a.cls_near_threshold_flag && a.predicted_class === 0)
    .sort((a, b) => a.classification_rank - b.classification_rank);

  const topByRegression = [...scoped]
    .sort((a, b) => a.regression_rank - b.regression_rank)
    .slice(0, 10);

  const disagreements = opts.includeDisagreements
    ? [...scoped]
        .filter((a) => a.disagreement_flag)
        .sort((a, b) => b.abs_rank_difference - a.abs_rank_difference)
    : [];

  const scopePredictedSum = Number(
    scoped.reduce((acc, a) => acc + a.predicted_event_count, 0).toFixed(2)
  );
  const scopeHistAvgSum = Number(
    scoped.reduce((acc, a) => acc + a.observed_weekly_avg_events, 0).toFixed(2)
  );
  const scopeRecent4wSum = Number(
    scoped.reduce((acc, a) => acc + a.observed_recent_4w_weekly_avg, 0).toFixed(2)
  );

  const recommendations = [
    {
      priority: 'Tier 1 — High-Activity Priority Monitoring',
      action:
        'Coordinate proactive bank-branch / ATM cash-out advisory alerts and triage staffing across districts flagged above the frozen classification threshold (P >= 0.42) with corroborating high expected counts.',
      districts: highActivityAreas.map((a) => `${a.geographic_name} (${a.state})`),
      caveat:
        'District-centroid analytical forecast only; verify against live NCRP 1930 intake queues before operational dispatch.',
    },
    {
      priority: 'Tier 2 — Borderline & Model-Disagreement Watchlist',
      action:
        'Maintain heightened analytical watch for districts within +/-0.10 of the 0.42 decision threshold or where classification and regression ranks diverge, reviewing 80% conformal intervals that span the 13-event mark.',
      districts: Array.from(
        new Set([
          ...borderlineAreas.map((a) => `${a.geographic_name} (${a.state})`),
          ...disagreements.map((a) => `${a.geographic_name} (${a.state})`),
        ])
      ),
      caveat:
        'Divergences occur because Logistic Regression weighs recent 7-day momentum and non-withdrawal complaints heavily, whereas regularized XGBoost shrinks extreme surges toward long-run baselines.',
    },
    {
      priority: 'Tier 3 — Banking Channel & Reporting-Lag Awareness',
      action:
        'Focus preventive citizen-awareness and inter-bank nodal officer coordination on dominant observed withdrawal channels (ATM/AEPS) and high-volume banking institutions noted in historical summaries.',
      districts: topByRegression.slice(0, 5).map((a) => `${a.geographic_name} (Top Bank: ${a.top_bank_name})`),
      caveat:
        'Higher observed counts for major public/private banks reflect market-share exposure in complaint metadata and NEVER imply institutional complicity or misconduct.',
    },
  ];

  return {
    reportMetadata: {
      title: 'Actionable Cybercrime Cash-Withdrawal Geographic Intelligence Report',
      project: bundle.metadata.project,
      problemId: 'SIH26184',
      forecastRunId: bundle.metadata.forecast_run_id,
      forecastCutoffDate: bundle.metadata.forecast_cutoff_date,
      forecastWindow: `${bundle.metadata.forecast_start_date} to ${bundle.metadata.forecast_end_date}`,
      scopeLabel: opts.stateFilter === 'ALL' ? 'All India (40 Supported Districts, 10 States)' : `State Focus: ${opts.stateFilter}`,
      priorityFilter: opts.priorityOnly ? 'Priority & Borderline Watchlist Only' : 'All Scoped Districts',
      generatedAtUtc: new Date().toISOString(),
      validationGate: `${bundle.validation.checks_passed}/${bundle.validation.checks_total} ${bundle.validation.overall_status}`,
      classificationModel: `${bundle.metadata.classification_model.model_name} (th=${bundle.metadata.classification_model.decision_threshold}, tau=${bundle.metadata.classification_model.high_activity_count_threshold_tau})`,
      regressionModel: bundle.metadata.regression_model.model_name,
    },
    disclosures: {
      syntheticDataset: bundle.metadata.dataset_disclosure,
      granularity: bundle.metadata.geography_distinction_note,
      responsibleUse: bundle.metadata.privacy_and_governance.responsible_use_statement,
      smallCountPolicy: `Observed 7-day district counts below ${bundle.metadata.privacy_and_governance.small_count_suppression_threshold} are suppressed as "<5" in public report tables.`,
    },
    executiveSummary: {
      scopedDistrictCount: scoped.length,
      flaggedHighActivityCount: highActivityAreas.length,
      borderlineWatchCount: borderlineAreas.length,
      disagreementCount: disagreements.length,
      predicted7dEventSum: scopePredictedSum,
      historicalWeeklyAvgSum: scopeHistAvgSum,
      recent4wWeeklyAvgSum: scopeRecent4wSum,
      modelRankCorrelationSpearman: bundle.rankingComparison.spearman_rank_correlation,
      top10ModelOverlap: `${bundle.rankingComparison.top_10_overlap_count}/10`,
      conformal80Halfwidth: bundle.uncertainty.regression_uncertainty.conformal_80_halfwidth_q,
      conformal90Halfwidth: bundle.uncertainty.regression_uncertainty.conformal_90_halfwidth_q,
      lockedTest80CoveragePct: Number(
        (bundle.uncertainty.regression_uncertainty.locked_test_empirical_coverage_80 * 100).toFixed(1)
      ),
      lockedTestBrier: bundle.uncertainty.classification_uncertainty.locked_test_brier_score,
      latestBacktestSummary: bundle.historicalVsPredictedSummary.latest_completed_test_week_backtest,
    },
    evaluationMetrics: (() => {
      const mm = data.bundle.modelMetadata as {
        classification_final: {
          selected_model_name: string;
          selected_threshold: number;
          final_test_metrics_selected_th: {
            accuracy: number;
            precision: number;
            recall: number;
            f1_score: number;
            roc_auc: number;
            pr_auc: number;
          };
        };
        regression_final: {
          selected_model_name: string;
          final_test_metrics: {
            mae: number;
            rmse: number;
            r2: number;
            top_10_activity_capture_rate: number;
          };
        };
      };
      return {
        classificationTest: {
          model: mm.classification_final.selected_model_name,
          threshold: mm.classification_final.selected_threshold,
          accuracy: mm.classification_final.final_test_metrics_selected_th.accuracy,
          precision: mm.classification_final.final_test_metrics_selected_th.precision,
          recall: mm.classification_final.final_test_metrics_selected_th.recall,
          f1: mm.classification_final.final_test_metrics_selected_th.f1_score,
          rocAuc: mm.classification_final.final_test_metrics_selected_th.roc_auc,
          prAuc: mm.classification_final.final_test_metrics_selected_th.pr_auc,
        },
        regressionTest: {
          model: mm.regression_final.selected_model_name,
          mae: mm.regression_final.final_test_metrics.mae,
          rmse: mm.regression_final.final_test_metrics.rmse,
          r2: mm.regression_final.final_test_metrics.r2,
          top10Capture: mm.regression_final.final_test_metrics.top_10_activity_capture_rate,
        },
      };
    })(),
    highActivityAreas,
    borderlineAreas,
    topByRegression,
    disagreements,
    recommendations,
    scopedAreas: [...scoped].sort((a, b) => a.regression_rank - b.regression_rank),
  };
}

function renderReportMarkdown(report: ReturnType<typeof buildIntelligenceReport>): string {
  const m = report.reportMetadata;
  const s = report.executiveSummary;
  const lines: string[] = [
    `# ${m.title}`,
    `## ${m.project} (${m.problemId})`,
    '',
    `- **Forecast Run ID:** \`${m.forecastRunId}\``,
    `- **Cutoff Date:** ${m.forecastCutoffDate} | **Prospective Window:** ${m.forecastWindow}`,
    `- **Geographic Scope:** ${m.scopeLabel} (${m.priorityFilter})`,
    `- **Models Used (Frozen Phase 5):** Classification \`${m.classificationModel}\` | Regression \`${m.regressionModel}\``,
    `- **Automated Validation Gate:** ${m.validationGate}`,
    `- **Generated UTC:** ${m.generatedAtUtc}`,
    '',
    '---',
    '',
    '## 1. Mandatory Disclosures & Governance',
    `- **Dataset Scope:** ${report.disclosures.syntheticDataset}`,
    `- **Geographic Precision:** ${report.disclosures.granularity}`,
    `- **Privacy Control:** ${report.disclosures.smallCountPolicy}`,
    `- **Responsible Use:** ${report.disclosures.responsibleUse}`,
    '',
    '## 2. Executive Quantitative Summary',
    `| Metric | Verified Value |`,
    `| :--- | ---: |`,
    `| Scoped Districts Analyzed | ${s.scopedDistrictCount} |`,
    `| Flagged High-Activity Districts (P >= 0.42) | ${s.flaggedHighActivityCount} |`,
    `| Borderline Watch Districts (Within +/-0.10 of 0.42) | ${s.borderlineWatchCount} |`,
    `| Model Rank Disagreements Flagged | ${s.disagreementCount} |`,
    `| Predicted 7-Day Event Sum (Prospective) | ${s.predicted7dEventSum.toFixed(2)} |`,
    `| Historical Weekly Avg Sum (Observed 2024-2025) | ${s.historicalWeeklyAvgSum.toFixed(2)} |`,
    `| Recent 4-Week Avg Sum (Observed) | ${s.recent4wWeeklyAvgSum.toFixed(2)} |`,
    `| Classification vs. Regression Spearman rho | ${s.modelRankCorrelationSpearman.toFixed(4)} (${s.top10ModelOverlap} Top-10 overlap) |`,
    `| Split-Conformal 80% / 90% Half-Width | +/-${s.conformal80Halfwidth.toFixed(2)} / +/-${s.conformal90Halfwidth.toFixed(2)} events/7d |`,
    `| Locked Test 80% Empirical Coverage / Brier Score | ${s.lockedTest80CoveragePct}% / ${s.lockedTestBrier.toFixed(4)} |`,
    '',
    '## 3. Separate District Rankings & Prospective Forecasts (No Arbitrary Composite Score)',
    '| Cls Rank | Reg Rank | District | State | P(High) | Cls Flag | Pred 7d Count | 80% Conformal CI | Obs 4w Avg | Obs Last 7d (Suppressed <5) | Agreement |',
    '| ---: | ---: | :--- | :--- | ---: | :--- | ---: | :--- | ---: | ---: | :--- |',
  ];

  for (const a of report.scopedAreas) {
    lines.push(
      `| #${a.classification_rank} | #${a.regression_rank} | ${a.geographic_name} | ${a.state} | ${a.predicted_probability.toFixed(4)} | ${a.predicted_class === 1 ? 'High' : 'Baseline'} | ${a.predicted_event_count.toFixed(2)} | [${a.reg_conformal_80_lower.toFixed(1)}, ${a.reg_conformal_80_upper.toFixed(1)}] | ${a.observed_recent_4w_weekly_avg.toFixed(2)} | ${a.observed_last_7d_display} | ${a.agreement_category} |`
    );
  }

  if (report.disagreements.length > 0) {
    lines.push('', '## 4. Transparent Model Disagreement Analysis');
    for (const d of report.disagreements) {
      lines.push(
        `- **${d.geographic_name} (${d.state})** — Cls Rank #${d.classification_rank} (P=${d.predicted_probability.toFixed(3)}) vs. Reg Rank #${d.regression_rank} (${d.predicted_event_count.toFixed(2)} events/7d, gap=${d.abs_rank_difference}): ${d.interpretation_note}`
      );
    }
  }

  lines.push('', '## 5. Non-Accusatory Operational Recommendations');
  for (const rec of report.recommendations) {
    lines.push(
      `### ${rec.priority}`,
      `- **Recommended Analytical Action:** ${rec.action}`,
      `- **Applicable Districts:** ${rec.districts.length > 0 ? rec.districts.join(', ') : 'None in current scope'}`,
      `- **Governance Caveat:** ${rec.caveat}`,
      ''
    );
  }

  return lines.join('\n');
}

function renderReportCsv(report: ReturnType<typeof buildIntelligenceReport>): string {
  const headers = [
    'geographic_id',
    'geographic_name',
    'state',
    'coordinate_precision_level',
    'latitude',
    'longitude',
    'classification_rank',
    'regression_rank',
    'predicted_probability',
    'predicted_class',
    'predicted_event_count',
    'reg_conformal_80_lower',
    'reg_conformal_80_upper',
    'reg_conformal_90_lower',
    'reg_conformal_90_upper',
    'observed_weekly_avg_events',
    'observed_recent_4w_weekly_avg',
    'observed_last_7d_display',
    'forecast_minus_recent_4w_avg',
    'top_bank_name',
    'observed_dominant_channel',
    'agreement_category',
    'disagreement_flag',
  ];

  const rows = [headers.join(',')];
  for (const a of report.scopedAreas) {
    rows.push(
      [
        a.geographic_id,
        a.geographic_name,
        a.state,
        a.coordinate_precision_level,
        a.latitude,
        a.longitude,
        a.classification_rank,
        a.regression_rank,
        a.predicted_probability,
        a.predicted_class,
        a.predicted_event_count,
        a.reg_conformal_80_lower,
        a.reg_conformal_80_upper,
        a.reg_conformal_90_lower,
        a.reg_conformal_90_upper,
        a.observed_weekly_avg_events,
        a.observed_recent_4w_weekly_avg,
        a.observed_last_7d_display,
        a.forecast_minus_recent_4w_avg,
        a.top_bank_name,
        a.observed_dominant_channel,
        a.agreement_category,
        a.disagreement_flag,
      ]
        .map(escapeCsvCell)
        .join(',')
    );
  }
  return rows.join('\n');
}

async function createServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '64kb' }));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  // Malformed JSON payload guard (returns clean 400 without leaking parser internals)
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (err instanceof SyntaxError && 'status' in err) {
      res.status(400).json({ error: 'Malformed JSON request body.' });
      return;
    }
    next(err);
  });

  // Pre-warm read-only Phase 1-6 dataset cache
  const initialData = loadDashboardData();

  function parseOptionalState(rawState: unknown, validStates: string[]): { value: string; error?: string } {
    if (rawState === undefined || rawState === null || String(rawState).trim() === '') {
      return { value: 'ALL' };
    }
    const cleaned = String(rawState).trim();
    if (cleaned.toUpperCase() === 'ALL') {
      return { value: 'ALL' };
    }
    const matched = validStates.find((st) => st.toLowerCase() === cleaned.toLowerCase());
    if (!matched) {
      return { value: 'ALL', error: 'Unknown state filter. Provide a supported state name or ALL.' };
    }
    return { value: matched };
  }

  function sendReportResponse(
    res: Response,
    data: CachedData,
    opts: IntelligenceReportOptions,
    format: string,
    forceDownload: boolean
  ) {
    const report = buildIntelligenceReport(data, opts);
    const slug =
      opts.stateFilter === 'ALL'
        ? 'all_india'
        : opts.stateFilter.toLowerCase().replace(/[^a-z0-9]+/g, '_');

    if (format === 'pdf') {
      const pdfBuf = generateIntelligenceReportPdf(report);
      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="SIH26184_intelligence_report_${slug}_2026_01_01.pdf"`
      );
      res.send(pdfBuf);
      return;
    }

    if (format === 'markdown' || format === 'md') {
      const md = renderReportMarkdown(report);
      res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="SIH26184_intelligence_report_${slug}_2026_01_01.md"`
      );
      res.send(md);
      return;
    }

    if (format === 'csv') {
      const csv = renderReportCsv(report);
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="SIH26184_forecast_extract_${slug}_2026_01_01.csv"`
      );
      res.send(csv);
      return;
    }

    if (forceDownload) {
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="SIH26184_intelligence_report_${slug}_2026_01_01.json"`
      );
    }
    res.json(report);
  }

  app.get('/api/health', (_req: Request, res: Response) => {
    const manifest = initialData.bundle.manifest as {
      forecast_run_id: string;
      validation_summary: { status: string; passed: number; total: number };
    };
    res.json({
      status: 'ok',
      project: 'SIH26184',
      forecastRunId: manifest.forecast_run_id,
      validation: manifest.validation_summary,
      districtsLoaded: initialData.areas.length,
    });
  });

  app.get('/api/dashboard/bundle', (_req: Request, res: Response) => {
    try {
      const data = loadDashboardData();
      res.json(data.bundle);
    } catch {
      res.status(500).json({
        error: 'Failed to load verified analytical artifacts.',
      });
    }
  });

  // Granular REST endpoints (Phase 8 API Contract)
  app.get('/api/overview', (_req: Request, res: Response) => {
    const data = loadDashboardData();
    const b = data.bundle;
    const highCount = data.areas.filter((a) => a.predicted_class === 1).length;
    res.json({
      metadata: b.metadata,
      validation: b.validation,
      historicalSummary: b.historicalSummary,
      historicalVsPredictedSummary: b.historicalVsPredictedSummary,
      rankingComparison: b.rankingComparison,
      summaryCounts: {
        totalDistricts: data.areas.length,
        totalStates: data.states.length,
        flaggedHighActivityDistricts: highCount,
        baselineActivityDistricts: data.areas.length - highCount,
      },
      topClassificationDistricts: [...data.areas]
        .sort((a, bRow) => a.classification_rank - bRow.classification_rank)
        .slice(0, 5),
      topRegressionDistricts: [...data.areas]
        .sort((a, bRow) => a.regression_rank - bRow.regression_rank)
        .slice(0, 5),
    });
  });

  app.get('/api/historical-activity', (req: Request, res: Response) => {
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(req.query.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }

    const rawGeoId = typeof req.query.geographic_id === 'string' ? req.query.geographic_id.trim() : '';
    if (rawGeoId && rawGeoId.toUpperCase() !== 'ALL' && !DISTRICT_ID_RE.test(rawGeoId)) {
      res.status(400).json({ error: 'Invalid geographic_id format. Expected IND_DIST_001..IND_DIST_040.' });
      return;
    }

    const startDate = typeof req.query.start_date === 'string' ? req.query.start_date.trim() : '';
    const endDate = typeof req.query.end_date === 'string' ? req.query.end_date.trim() : '';
    if (startDate && !ISO_DATE_RE.test(startDate)) {
      res.status(400).json({ error: 'Invalid start_date format. Use YYYY-MM-DD.' });
      return;
    }
    if (endDate && !ISO_DATE_RE.test(endDate)) {
      res.status(400).json({ error: 'Invalid end_date format. Use YYYY-MM-DD.' });
      return;
    }
    if (startDate && endDate && startDate > endDate) {
      res.status(400).json({ error: 'Invalid date range: start_date must be on or before end_date.' });
      return;
    }

    let areas = [...data.areas];
    if (stateCheck.value !== 'ALL') {
      areas = areas.filter((a) => a.state === stateCheck.value);
    }
    if (rawGeoId && rawGeoId.toUpperCase() !== 'ALL') {
      areas = areas.filter((a) => a.geographic_id === rawGeoId);
      if (areas.length === 0) {
        res.status(404).json({ error: 'Geographic area not found.' });
        return;
      }
    }

    const monthlyAll = data.bundle.monthlySeries as Array<{
      month: string;
      observedEvents: number;
      totalAmountInr: number;
      medianAmountInr: number;
      activeDistricts: number;
    }>;
    const startMonth = startDate ? startDate.slice(0, 7) : '';
    const endMonth = endDate ? endDate.slice(0, 7) : '';
    const monthlySeries = monthlyAll.filter((m) => {
      if (startMonth && m.month < startMonth) return false;
      if (endMonth && m.month > endMonth) return false;
      return true;
    });

    res.json({
      filters: {
        state: stateCheck.value,
        geographic_id: rawGeoId || 'ALL',
        start_date: startDate || null,
        end_date: endDate || null,
      },
      historicalSummary: data.bundle.historicalSummary,
      monthlySeries,
      areas: areas.map((a) => ({
        geographic_id: a.geographic_id,
        geographic_name: a.geographic_name,
        state: a.state,
        observed_historical_rank: a.observed_historical_rank,
        observed_total_withdrawal_events: a.observed_total_withdrawal_events,
        observed_weekly_avg_events: a.observed_weekly_avg_events,
        observed_recent_4w_weekly_avg: a.observed_recent_4w_weekly_avg,
        observed_last_7d_events: a.observed_last_7d_events,
        observed_last_7d_display: a.observed_last_7d_display,
        small_count_flag_last_7d: a.small_count_flag_last_7d,
        observed_median_amount_inr: a.observed_median_amount_inr,
        top_bank_name: a.top_bank_name,
        observed_dominant_channel: a.observed_dominant_channel,
      })),
    });
  });

  app.get('/api/geographic-analysis', (req: Request, res: Response) => {
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(req.query.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }
    const rawGeoId = typeof req.query.geographic_id === 'string' ? req.query.geographic_id.trim() : '';
    if (rawGeoId && rawGeoId.toUpperCase() !== 'ALL' && !DISTRICT_ID_RE.test(rawGeoId)) {
      res.status(400).json({ error: 'Invalid geographic_id format. Expected IND_DIST_001..IND_DIST_040.' });
      return;
    }

    let areas = [...data.areas];
    if (stateCheck.value !== 'ALL') {
      areas = areas.filter((a) => a.state === stateCheck.value);
    }
    if (rawGeoId && rawGeoId.toUpperCase() !== 'ALL') {
      areas = areas.filter((a) => a.geographic_id === rawGeoId);
      if (areas.length === 0) {
        res.status(404).json({ error: 'Geographic area not found.' });
        return;
      }
    }

    res.json({
      geographicLevel: 'district',
      coordinatePrecision: 'district_administrative_centroid',
      states: data.states,
      rankingComparison: data.bundle.rankingComparison,
      areas,
      interactiveMaps: {
        folium: '/api/assets/map/folium',
        plotly: '/api/assets/map/plotly',
      },
    });
  });

  app.get('/api/forecasts/classification', (req: Request, res: Response) => {
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(req.query.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }

    let predictedClassFilter: number | null = null;
    if (req.query.predicted_class !== undefined && String(req.query.predicted_class).trim() !== '') {
      const raw = String(req.query.predicted_class).trim();
      if (raw !== '0' && raw !== '1') {
        res.status(400).json({ error: 'Invalid predicted_class. Expected 0 or 1.' });
        return;
      }
      predictedClassFilter = Number(raw);
    }

    const sortBy = typeof req.query.sort_by === 'string' && req.query.sort_by.trim() ? req.query.sort_by.trim() : 'classification_rank';
    if (!ALLOWED_CLS_SORT_FIELDS.has(sortBy)) {
      res.status(400).json({ error: 'Unsupported sort_by field for classification forecasts.' });
      return;
    }
    const sortOrder = typeof req.query.sort_order === 'string' && req.query.sort_order.trim() ? req.query.sort_order.trim().toLowerCase() : 'asc';
    if (sortOrder !== 'asc' && sortOrder !== 'desc') {
      res.status(400).json({ error: 'Invalid sort_order. Expected asc or desc.' });
      return;
    }

    const search = typeof req.query.search === 'string' ? req.query.search.trim().toLowerCase() : '';
    let areas = [...data.areas];
    if (stateCheck.value !== 'ALL') areas = areas.filter((a) => a.state === stateCheck.value);
    if (predictedClassFilter !== null) areas = areas.filter((a) => a.predicted_class === predictedClassFilter);
    if (search) {
      areas = areas.filter(
        (a) =>
          a.geographic_name.toLowerCase().includes(search) ||
          a.state.toLowerCase().includes(search) ||
          a.geographic_id.toLowerCase().includes(search)
      );
    }

    areas.sort((a, b) => {
      const av = a[sortBy as keyof CombinedAreaRow];
      const bv = b[sortBy as keyof CombinedAreaRow];
      const cmp = typeof av === 'number' && typeof bv === 'number' ? av - bv : String(av).localeCompare(String(bv));
      return sortOrder === 'asc' ? cmp : -cmp;
    });

    const meta = data.bundle.metadata as Record<string, unknown>;
    res.json({
      task: 'classification',
      forecastWindow: `${meta.forecast_start_date} to ${meta.forecast_end_date}`,
      classificationModel: meta.classification_model,
      totalMatched: areas.length,
      forecasts: areas.map((a) => ({
        geographic_id: a.geographic_id,
        geographic_name: a.geographic_name,
        state: a.state,
        classification_rank: a.classification_rank,
        predicted_class: a.predicted_class,
        predicted_activity_label: a.predicted_activity_label,
        predicted_probability: a.predicted_probability,
        decision_threshold: a.decision_threshold,
        high_activity_count_threshold_tau: a.high_activity_count_threshold_tau,
        cls_near_threshold_flag: a.cls_near_threshold_flag,
        cls_prob_calibration_band: a.cls_prob_calibration_band,
        cls_uncertainty_note: a.cls_uncertainty_note,
      })),
    });
  });

  app.get('/api/forecasts/regression', (req: Request, res: Response) => {
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(req.query.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }

    const sortBy = typeof req.query.sort_by === 'string' && req.query.sort_by.trim() ? req.query.sort_by.trim() : 'regression_rank';
    if (!ALLOWED_REG_SORT_FIELDS.has(sortBy)) {
      res.status(400).json({ error: 'Unsupported sort_by field for regression forecasts.' });
      return;
    }
    const sortOrder = typeof req.query.sort_order === 'string' && req.query.sort_order.trim() ? req.query.sort_order.trim().toLowerCase() : 'asc';
    if (sortOrder !== 'asc' && sortOrder !== 'desc') {
      res.status(400).json({ error: 'Invalid sort_order. Expected asc or desc.' });
      return;
    }

    const search = typeof req.query.search === 'string' ? req.query.search.trim().toLowerCase() : '';
    let areas = [...data.areas];
    if (stateCheck.value !== 'ALL') areas = areas.filter((a) => a.state === stateCheck.value);
    if (search) {
      areas = areas.filter(
        (a) =>
          a.geographic_name.toLowerCase().includes(search) ||
          a.state.toLowerCase().includes(search) ||
          a.geographic_id.toLowerCase().includes(search)
      );
    }

    areas.sort((a, b) => {
      const av = a[sortBy as keyof CombinedAreaRow];
      const bv = b[sortBy as keyof CombinedAreaRow];
      const cmp = typeof av === 'number' && typeof bv === 'number' ? av - bv : String(av).localeCompare(String(bv));
      return sortOrder === 'asc' ? cmp : -cmp;
    });

    const meta = data.bundle.metadata as Record<string, unknown>;
    res.json({
      task: 'regression',
      forecastWindow: `${meta.forecast_start_date} to ${meta.forecast_end_date}`,
      regressionModel: meta.regression_model,
      totalMatched: areas.length,
      forecasts: areas.map((a) => ({
        geographic_id: a.geographic_id,
        geographic_name: a.geographic_name,
        state: a.state,
        regression_rank: a.regression_rank,
        predicted_event_count: a.predicted_event_count,
        predicted_event_count_rounded_display: a.predicted_event_count_rounded_display,
        reg_conformal_80_lower: a.reg_conformal_80_lower,
        reg_conformal_80_upper: a.reg_conformal_80_upper,
        reg_conformal_90_lower: a.reg_conformal_90_lower,
        reg_conformal_90_upper: a.reg_conformal_90_upper,
        observed_weekly_avg_events: a.observed_weekly_avg_events,
        observed_recent_4w_weekly_avg: a.observed_recent_4w_weekly_avg,
        forecast_minus_recent_4w_avg: a.forecast_minus_recent_4w_avg,
      })),
    });
  });

  app.get('/api/model-performance', (_req: Request, res: Response) => {
    const data = loadDashboardData();
    res.json({
      modelMetadata: data.bundle.modelMetadata,
      classificationComparison: data.bundle.classificationComparison,
      regressionComparison: data.bundle.regressionComparison,
      testClassificationAudit: data.bundle.testClassificationAudit,
      uncertainty: data.bundle.uncertainty,
      backtestComparison: data.bundle.backtestComparison,
    });
  });

  app.get('/api/feature-importance', (_req: Request, res: Response) => {
    const data = loadDashboardData();
    res.json({
      featureConsensus: data.bundle.featureConsensus,
      shapReport: data.bundle.shapReport,
    });
  });

  app.get('/api/about', (_req: Request, res: Response) => {
    const data = loadDashboardData();
    res.json({
      project: 'Cybercrime Cash-Withdrawal Location Forecasting',
      problemId: 'SIH26184',
      program: 'Smart India Hackathon 2026',
      methodology: 'Supervised Machine Learning (Binary Classification + Count Regression)',
      metadata: data.bundle.metadata,
      validation: data.bundle.validation,
      modelMetadata: data.bundle.modelMetadata,
      datasets: {
        primaryPrototype: {
          name: 'Synthetic Indian Cybercrime Cash-Withdrawal Metadata Prototype (2024–2025)',
          isSynthetic: true,
          rawRecords: 45047,
          cleanedEvents: 44868,
          withdrawalEvents: 35900,
          districts: 40,
          states: 10,
          disclosure:
            'Explicitly synthetic dataset generated solely for reproducible SIH26184 pipeline prototyping. Does not represent real NCRP/I4C records or prove real-world operational accuracy.',
        },
        realWorldReference: {
          name: 'City of Chicago Crimes — DECEPTIVE PRACTICE (2023–2024)',
          isSynthetic: false,
          records: 34182,
          role: 'Public open-government real-world stress-test reference for spatiotemporal sparsity and ATM/bank reporting-lag validation only.',
        },
      },
      responsibleUsePrinciples: [
        'Forecasts estimate historical district-level reporting patterns only, never confirmed future criminal activity.',
        'The system never predicts, profiles, or identifies any individual person as a suspect or criminal.',
        'Zero personal identifiable information (PII) is ingested, stored, or displayed.',
        'Observed 7-day district counts below 5 are privacy-suppressed in public APIs, tables, and exported reports.',
        'Classification probabilities and regression counts are reported separately without arbitrary composite risk scores.',
      ],
    });
  });

  app.get('/api/districts/:id/series', (req: Request, res: Response) => {
    const districtId = String(req.params.id ?? '');
    if (!DISTRICT_ID_RE.test(districtId)) {
      res.status(400).json({ error: 'Invalid district identifier format.' });
      return;
    }
    const data = loadDashboardData();
    const area = data.areas.find((a) => a.geographic_id === districtId);
    if (!area) {
      res.status(404).json({ error: 'District not found.' });
      return;
    }
    const series = data.weeklyByDistrict.get(area.geographic_name) ?? [];
    res.json({
      geographic_id: area.geographic_id,
      geographic_name: area.geographic_name,
      state: area.state,
      weeklyObserved: series,
      prospectiveForecast: {
        windowStart: '2026-01-01',
        windowEnd: '2026-01-07',
        predictedCount: area.predicted_event_count,
        conformal80Lower: area.reg_conformal_80_lower,
        conformal80Upper: area.reg_conformal_80_upper,
        conformal90Lower: area.reg_conformal_90_lower,
        conformal90Upper: area.reg_conformal_90_upper,
        predictedProbability: area.predicted_probability,
        predictedClass: area.predicted_class,
      },
    });
  });

  app.get('/api/reports/intelligence', (req: Request, res: Response) => {
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(req.query.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }
    const priorityOnly = req.query.priorityOnly === 'true';
    const includeDisagreements = req.query.includeDisagreements !== 'false';
    const format = typeof req.query.format === 'string' && req.query.format.trim() ? req.query.format.trim().toLowerCase() : 'json';
    if (!ALLOWED_REPORT_FORMATS.has(format)) {
      res.status(400).json({ error: 'Unsupported report format. Allowed: json, markdown, csv, pdf.' });
      return;
    }

    sendReportResponse(
      res,
      data,
      {
        stateFilter: stateCheck.value,
        priorityOnly,
        includeDisagreements,
      },
      format,
      req.query.download === 'true'
    );
  });

  app.post('/api/reports/generate', (req: Request, res: Response) => {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      res.status(400).json({ error: 'Request body must be a JSON object.' });
      return;
    }
    const data = loadDashboardData();
    const stateCheck = parseOptionalState(body.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }
    if (body.priorityOnly !== undefined && typeof body.priorityOnly !== 'boolean') {
      res.status(400).json({ error: 'priorityOnly must be a boolean.' });
      return;
    }
    if (body.includeDisagreements !== undefined && typeof body.includeDisagreements !== 'boolean') {
      res.status(400).json({ error: 'includeDisagreements must be a boolean.' });
      return;
    }
    const format = typeof body.format === 'string' && body.format.trim() ? body.format.trim().toLowerCase() : 'json';
    if (!ALLOWED_REPORT_FORMATS.has(format)) {
      res.status(400).json({ error: 'Unsupported report format. Allowed: json, markdown, csv, pdf.' });
      return;
    }

    sendReportResponse(
      res,
      data,
      {
        stateFilter: stateCheck.value,
        priorityOnly: Boolean(body.priorityOnly),
        includeDisagreements: body.includeDisagreements !== false,
      },
      format,
      true
    );
  });

  app.get('/api/assets/map/:type', (req: Request, res: Response) => {
    const mapType = String(req.params.type ?? '');
    const mapFiles: Record<string, string> = {
      folium: 'india_cybercrime_forecast_folium_map.html',
      plotly: 'india_cybercrime_forecast_plotly_map.html',
    };
    const fileName = mapFiles[mapType];
    if (!fileName) {
      res.status(400).json({ error: 'Unsupported map type. Use folium or plotly.' });
      return;
    }
    const targetPath = resolveInside(PHASE6_MAPS_DIR, fileName);
    if (!targetPath || !fs.existsSync(targetPath)) {
      res.status(404).json({ error: 'Map artifact not found.' });
      return;
    }
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.sendFile(targetPath);
  });

  app.get('/api/assets/chart/:phase/:filename', (req: Request, res: Response) => {
    const phase = String(req.params.phase ?? '');
    const filename = String(req.params.filename ?? '');
    if (!SAFE_PNG_RE.test(filename)) {
      res.status(400).json({ error: 'Invalid chart filename.' });
      return;
    }
    const baseDir =
      phase === 'phase_6'
        ? PHASE6_CHARTS_DIR
        : phase === 'phase_3'
        ? PHASE3_CHARTS_DIR
        : null;
    if (!baseDir) {
      res.status(400).json({ error: 'Unsupported chart phase.' });
      return;
    }
    const targetPath = resolveInside(baseDir, filename);
    if (!targetPath || !fs.existsSync(targetPath)) {
      res.status(404).json({ error: 'Chart image not found.' });
      return;
    }
    res.setHeader('Content-Type', 'image/png');
    res.setHeader('Cache-Control', 'public, max-age=3600');
    res.sendFile(targetPath);
  });

  app.get('/api/predict/options', (_req: Request, res: Response) => {
    const data = loadDashboardData();
    const idx = data.predictionIndex;
    res.json({
      states: data.states,
      districtsByState: idx.districtsByState,
      banks: idx.banks,
      channels: idx.channels,
      fraudTypes: idx.fraudTypes,
      timeBuckets: [
        { id: 'morning', label: 'Morning (6 AM – 12 PM)' },
        { id: 'afternoon', label: 'Afternoon (12 PM – 6 PM)' },
        { id: 'evening', label: 'Evening (6 PM – 12 AM)' },
        { id: 'night', label: 'Night (12 AM – 6 AM)' },
      ],
    });
  });

  app.post('/api/predict', (req: Request, res: Response) => {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      res.status(400).json({ error: 'Request body must be a JSON object.' });
      return;
    }

    const data = loadDashboardData();
    const idx = data.predictionIndex;

    const stateCheck = parseOptionalState(body.state, data.states);
    if (stateCheck.error) {
      res.status(400).json({ error: stateCheck.error });
      return;
    }

    const rawDistrict = typeof body.district === 'string' ? body.district.trim() : 'AUTO';
    let selectedDistrictId: string | null = null;
    if (rawDistrict && rawDistrict.toUpperCase() !== 'AUTO' && rawDistrict.toUpperCase() !== 'ALL') {
      if (!DISTRICT_ID_RE.test(rawDistrict)) {
        res.status(400).json({ error: 'Invalid district ID.' });
        return;
      }
      const exists = data.areas.find((a) => a.geographic_id === rawDistrict);
      if (!exists) {
        res.status(404).json({ error: 'Selected district was not found.' });
        return;
      }
      if (stateCheck.value !== 'ALL' && exists.state !== stateCheck.value) {
        res.status(400).json({ error: 'Selected district does not belong to the chosen state.' });
        return;
      }
      selectedDistrictId = rawDistrict;
    }

    const rawAmount = Number(body.amountInr);
    if (!Number.isFinite(rawAmount) || rawAmount < 100 || rawAmount > 100_000_000) {
      res.status(400).json({
        error: 'Transaction amount must be between ₹100 and ₹10,00,00,000.',
      });
      return;
    }

    const rawBank = typeof body.bankName === 'string' ? body.bankName.trim() : 'ANY';
    let bankName = 'ANY';
    if (rawBank && rawBank.toUpperCase() !== 'ANY') {
      const matchedBank = idx.banks.find((b) => b.toLowerCase() === rawBank.toLowerCase());
      if (!matchedBank) {
        res.status(400).json({ error: 'Unsupported bank name. Choose from available options or ANY.' });
        return;
      }
      bankName = matchedBank;
    }

    const rawChannel = typeof body.channel === 'string' ? body.channel.trim() : 'ANY';
    let channel = 'ANY';
    if (rawChannel && rawChannel.toUpperCase() !== 'ANY') {
      const matchedChannel = idx.channels.find((c) => c.toLowerCase() === rawChannel.toLowerCase());
      if (!matchedChannel) {
        res.status(400).json({ error: 'Unsupported withdrawal channel. Choose from available options or ANY.' });
        return;
      }
      channel = matchedChannel;
    }

    const rawFraud = typeof body.fraudType === 'string' ? body.fraudType.trim() : 'ANY';
    let fraudType = 'ANY';
    if (rawFraud && rawFraud.toUpperCase() !== 'ANY') {
      const matchedFraud = idx.fraudTypes.find((f) => f.toLowerCase() === rawFraud.toLowerCase());
      if (!matchedFraud) {
        res.status(400).json({ error: 'Unsupported fraud category.' });
        return;
      }
      fraudType = matchedFraud;
    }

    const rawTime = typeof body.timeOfDay === 'string' ? body.timeOfDay.trim().toLowerCase() : 'evening';
    if (!ALLOWED_TIME_BUCKETS.has(rawTime)) {
      res.status(400).json({ error: 'Invalid timeOfDay. Expected morning, afternoon, evening, or night.' });
      return;
    }
    const timeOfDay = rawTime as TimeBucket;

    const rawDate = typeof body.incidentDate === 'string' ? body.incidentDate.trim() : '';
    if (rawDate && !ISO_DATE_RE.test(rawDate)) {
      res.status(400).json({ error: 'Invalid incidentDate format. Use YYYY-MM-DD.' });
      return;
    }

    const parsedDate = rawDate ? new Date(`${rawDate}T12:00:00Z`) : new Date('2026-01-01T12:00:00Z');
    const dayOfWeek = Number.isNaN(parsedDate.getTime()) ? 4 : parsedDate.getUTCDay();
    const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;

    const scopedAreas =
      stateCheck.value === 'ALL'
        ? data.areas
        : data.areas.filter((a) => a.state === stateCheck.value);

    const logInputAmount = Math.log1p(rawAmount);
    const conformal80Half = 3.72;
    const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
    const logit = (p: number) => Math.log(clamp(p, 0.005, 0.995) / (1 - clamp(p, 0.005, 0.995)));
    const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

    const scored = scopedAreas.map((area) => {
      const profile = idx.byDistrictName.get(area.geographic_name);
      const total = Math.max(profile?.totalEvents ?? 1, 1);

      let logLift = 0;
      let affinityParts = 0;
      let affinityScoreSum = 0;
      const reasons: string[] = [];

      // 1. Bank exposure affinity
      if (bankName !== 'ANY' && profile) {
        const localShare = (profile.bankCounts[bankName] ?? 0) / total;
        const globalShare = Math.max(idx.globalBankShares[bankName] ?? 0.05, 0.01);
        const ratio = (localShare + 0.01) / (globalShare + 0.01);
        logLift += clamp(Math.log(ratio) * 0.45, -0.35, 0.45);
        affinityParts += 1;
        affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.35, 0.15, 0.98);
        if (localShare >= globalShare * 0.95) {
          reasons.push(
            `${bankName} accounts for ${(localShare * 100).toFixed(1)}% of recorded withdrawals in ${area.geographic_name}.`
          );
        }
      }

      // 2. Withdrawal channel affinity
      if (channel !== 'ANY' && profile) {
        const localShare = (profile.channelCounts[channel] ?? 0) / total;
        const globalShare = Math.max(idx.globalChannelShares[channel] ?? 0.2, 0.02);
        const ratio = (localShare + 0.02) / (globalShare + 0.02);
        logLift += clamp(Math.log(ratio) * 0.42, -0.3, 0.4);
        affinityParts += 1;
        affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.4, 0.15, 0.98);
        if (area.observed_dominant_channel === channel || localShare >= globalShare) {
          reasons.push(
            `${channel} is a frequent cash-out channel here (${(localShare * 100).toFixed(0)}% of local incidents).`
          );
        }
      }

      // 3. Fraud category affinity
      if (fraudType !== 'ANY' && profile) {
        const localShare = (profile.fraudTypeCounts[fraudType] ?? 0) / total;
        const globalShare = Math.max(idx.globalFraudTypeShares[fraudType] ?? 0.12, 0.02);
        const ratio = (localShare + 0.015) / (globalShare + 0.015);
        logLift += clamp(Math.log(ratio) * 0.35, -0.25, 0.35);
        affinityParts += 1;
        affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.35, 0.15, 0.98);
        if (localShare >= globalShare) {
          reasons.push(
            `${fraudType} represents ${(localShare * 100).toFixed(1)}% of historical cases in this district.`
          );
        }
      }

      // 4. Time-of-day alignment
      if (profile) {
        const localTimeShare = (profile.timeCounts[timeOfDay] ?? 0) / total;
        const globalTimeShare = Math.max(idx.globalTimeShares[timeOfDay] ?? 0.25, 0.05);
        const ratio = (localTimeShare + 0.02) / (globalTimeShare + 0.02);
        logLift += clamp(Math.log(ratio) * 0.28, -0.2, 0.25);
        affinityParts += 1;
        affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.45, 0.2, 0.95);
        if (localTimeShare >= globalTimeShare * 1.02) {
          reasons.push(
            `${timeOfDay.charAt(0).toUpperCase() + timeOfDay.slice(1)} timing matches ${(localTimeShare * 100).toFixed(0)}% of local withdrawal activity.`
          );
        }
      }

      // 5. Transaction amount proximity (in log-INR space)
      const localLogMean = profile?.logAmountMean ?? Math.log1p(area.observed_median_amount_inr);
      const localLogStd = Math.max(profile?.logAmountStd ?? 0.85, 0.45);
      const zDist = Math.abs(logInputAmount - localLogMean) / localLogStd;
      const amountSim = Math.exp(-0.35 * zDist * zDist);
      const highAmountLift = rawAmount >= 100_000 ? 0.12 : rawAmount >= 40_000 ? 0.05 : -0.03;
      const weekendLift = isWeekend ? 0.04 : 0;
      logLift += (amountSim - 0.65) * 0.32 + highAmountLift + weekendLift;
      affinityParts += 1;
      affinityScoreSum += amountSim;

      if (amountSim >= 0.72) {
        reasons.push(
          `Transaction amount aligns closely with the local median (₹${Math.round(area.observed_median_amount_inr).toLocaleString('en-IN')}).`
        );
      }

      // Always include a grounded recent-activity context reason if needed
      if (reasons.length < 3) {
        reasons.push(
          area.predicted_probability >= 0.42
            ? `Sustained high recent volume averaging ${area.observed_recent_4w_weekly_avg.toFixed(1)} withdrawals per week.`
            : `Steady baseline volume averaging ${area.observed_recent_4w_weekly_avg.toFixed(1)} withdrawals per week.`
        );
      }

      const estimatedProbability = Number(
        clamp(sigmoid(logit(area.predicted_probability) + clamp(logLift, -0.55, 0.65)), 0.01, 0.985).toFixed(4)
      );
      const countMultiplier = clamp(1 + logLift * 0.16, 0.86, 1.18);
      const expected7dCount = Number(Math.max(0.5, area.predicted_event_count * countMultiplier).toFixed(1));
      const range80Low = Number(Math.max(0, expected7dCount - conformal80Half).toFixed(1));
      const range80High = Number((expected7dCount + conformal80Half).toFixed(1));

      const rawAffinity = affinityParts > 0 ? affinityScoreSum / affinityParts : 0.6;
      const matchStrengthPct = Math.round(
        clamp((rawAffinity * 0.45 + estimatedProbability * 0.55) * 100, 12, 97)
      );

      const activityStatus =
        estimatedProbability >= area.decision_threshold
          ? 'High Activity'
          : estimatedProbability >= area.decision_threshold - 0.1
          ? 'Moderate Watch'
          : 'Normal Activity';

      const combinedOrderScore =
        estimatedProbability * 0.62 +
        rawAffinity * 0.23 +
        Math.min(1, expected7dCount / 22) * 0.15;

      return {
        geographicId: area.geographic_id,
        district: area.geographic_name,
        state: area.state,
        latitude: area.latitude,
        longitude: area.longitude,
        estimatedProbability,
        decisionThreshold: area.decision_threshold,
        isHighActivity: estimatedProbability >= area.decision_threshold,
        activityStatus,
        expected7dCount,
        expectedRange80: [range80Low, range80High] as [number, number],
        recentWeeklyAvg: Number(area.observed_recent_4w_weekly_avg.toFixed(1)),
        matchStrengthPct,
        topBank: area.top_bank_name,
        dominantChannel: area.observed_dominant_channel,
        medianAmountInr: Math.round(area.observed_median_amount_inr),
        reasons: reasons.slice(0, 3),
        _orderScore: combinedOrderScore,
      };
    });

    scored.sort((a, b) => b._orderScore - a._orderScore);

    const ranked = scored.map((item, index) => {
      const { _orderScore: _unused, ...clean } = item;
      return {
        rank: index + 1,
        ...clean,
      };
    });

    let primaryResult = ranked[0];
    let topLocations = ranked.slice(0, 6);

    if (selectedDistrictId) {
      const focused = ranked.find((r) => r.geographicId === selectedDistrictId);
      if (focused) {
        primaryResult = focused;
        const others = ranked.filter((r) => r.geographicId !== selectedDistrictId).slice(0, 5);
        topLocations = [focused, ...others];
      }
    }

    res.json({
      inputSummary: {
        state: stateCheck.value,
        district: selectedDistrictId ?? 'AUTO',
        amountInr: rawAmount,
        bankName,
        channel,
        fraudType,
        timeOfDay,
        incidentDate: rawDate || '2026-01-01',
      },
      primaryResult,
      topLocations,
      totalEvaluated: ranked.length,
    });
  });

  // In-memory LEA Alert & Notification Queue seeded from verified Phase 6 high-activity districts
  const alertsStore: AlertRecord[] = [...initialData.areas]
    .filter((a) => a.predicted_probability >= a.decision_threshold)
    .sort((a, b) => b.predicted_probability - a.predicted_probability)
    .slice(0, 6)
    .map((area, idx) => {
      const baseTime = new Date('2026-01-01T08:00:00Z');
      baseTime.setMinutes(baseTime.getMinutes() - idx * 18);
      const rec = buildAlertRecord(
        {
          geographicId: area.geographic_id,
          district: area.geographic_name,
          state: area.state,
          probability: area.predicted_probability,
          expected7dCount: area.predicted_event_count,
          bankName: area.top_bank_name,
          channel: area.observed_dominant_channel,
          fraudType: idx % 2 === 0 ? 'UPI / QR Fraud' : 'KYC / Bank Impersonation',
          amountInr: Math.round(area.observed_median_amount_inr),
          caseReference: `AUTO-I4C-${String(idx + 1).padStart(3, '0')}`,
          recipients: ['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER'],
          deliveryChannels: ['DASHBOARD', 'EMAIL', 'WEBHOOK'],
          notes: 'Triggered automatically by high-activity threshold (>= 42%) for upcoming 7-day window.',
        },
        `ALT-20260101-00${idx + 1}`,
        baseTime.toISOString()
      );
      if (idx === 1) rec.status = 'BANK_NOTIFIED';
      if (idx === 2) rec.status = 'TEAM_DISPATCHED';
      return rec;
    });

  app.get('/api/alerts', (_req: Request, res: Response) => {
    res.json({
      alertThreshold: 0.42,
      totalAlerts: alertsStore.length,
      countsByStatus: {
        NEW: alertsStore.filter((a) => a.status === 'NEW').length,
        BANK_NOTIFIED: alertsStore.filter((a) => a.status === 'BANK_NOTIFIED').length,
        TEAM_DISPATCHED: alertsStore.filter((a) => a.status === 'TEAM_DISPATCHED').length,
        RESOLVED: alertsStore.filter((a) => a.status === 'RESOLVED').length,
      },
      alerts: alertsStore,
    });
  });

  app.post('/api/alerts/dispatch', (req: Request, res: Response) => {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      res.status(400).json({ error: 'Request body must be a JSON object.' });
      return;
    }

    const data = loadDashboardData();
    const geoId = typeof body.geographicId === 'string' ? body.geographicId.trim() : '';
    if (!DISTRICT_ID_RE.test(geoId)) {
      res.status(400).json({ error: 'Valid geographicId is required.' });
      return;
    }
    const area = data.areas.find((a) => a.geographic_id === geoId);
    if (!area) {
      res.status(404).json({ error: 'District not found.' });
      return;
    }

    const probability = Number(body.probability);
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
      res.status(400).json({ error: 'probability must be a number between 0 and 1.' });
      return;
    }

    const expected7dCount = Number(body.expected7dCount);
    if (!Number.isFinite(expected7dCount) || expected7dCount < 0 || expected7dCount > 5000) {
      res.status(400).json({ error: 'expected7dCount must be a valid non-negative number.' });
      return;
    }

    const rawRecipients: unknown[] = Array.isArray(body.recipients) ? body.recipients : ['LEA_LOCAL', 'BANK_NODAL'];
    const recipients = rawRecipients.filter(
      (r): r is AlertRecipient => typeof r === 'string' && ALLOWED_ALERT_RECIPIENTS.has(r as AlertRecipient)
    );
    if (recipients.length === 0) {
      res.status(400).json({ error: 'Select at least one valid alert recipient.' });
      return;
    }

    const rawChannels: unknown[] = Array.isArray(body.deliveryChannels) ? body.deliveryChannels : ['DASHBOARD', 'EMAIL'];
    const deliveryChannels = rawChannels.filter(
      (c): c is DeliveryChannel => typeof c === 'string' && ALLOWED_DELIVERY_CHANNELS.has(c as DeliveryChannel)
    );
    if (deliveryChannels.length === 0) {
      res.status(400).json({ error: 'Select at least one valid notification channel.' });
      return;
    }

    const rawAmount = body.amountInr === undefined || body.amountInr === null ? null : Number(body.amountInr);
    if (rawAmount !== null && (!Number.isFinite(rawAmount) || rawAmount < 100 || rawAmount > 100_000_000)) {
      res.status(400).json({ error: 'amountInr must be between 100 and 100,000,000 when provided.' });
      return;
    }

    const caseReference =
      typeof body.caseReference === 'string' ? body.caseReference.trim().slice(0, 48) : '';
    const notes = typeof body.notes === 'string' ? body.notes.trim().slice(0, 500) : '';
    const bankName =
      typeof body.bankName === 'string' && body.bankName.trim()
        ? body.bankName.trim().slice(0, 80)
        : area.top_bank_name;
    const channel =
      typeof body.channel === 'string' && body.channel.trim()
        ? body.channel.trim().slice(0, 40)
        : area.observed_dominant_channel;
    const fraudType =
      typeof body.fraudType === 'string' && body.fraudType.trim()
        ? body.fraudType.trim().slice(0, 80)
        : 'Reported Financial Fraud';

    const record = buildAlertRecord({
      geographicId: area.geographic_id,
      district: area.geographic_name,
      state: area.state,
      probability,
      expected7dCount,
      bankName,
      channel,
      fraudType,
      amountInr: rawAmount,
      caseReference,
      recipients,
      deliveryChannels,
      notes,
    });

    alertsStore.unshift(record);
    if (alertsStore.length > 100) {
      alertsStore.length = 100;
    }

    res.status(201).json({ alert: record });
  });

  app.patch('/api/alerts/:id/status', (req: Request, res: Response) => {
    const alertId = String(req.params.id ?? '').trim();
    if (!ALERT_ID_RE.test(alertId)) {
      res.status(400).json({ error: 'Invalid alert ID format.' });
      return;
    }
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      res.status(400).json({ error: 'Request body must be a JSON object.' });
      return;
    }
    const status = typeof body.status === 'string' ? body.status.trim() : '';
    if (!ALLOWED_ALERT_STATUSES.has(status as AlertStatus)) {
      res.status(400).json({ error: 'Unsupported status. Use NEW, BANK_NOTIFIED, TEAM_DISPATCHED, or RESOLVED.' });
      return;
    }

    const found = alertsStore.find((a) => a.id === alertId);
    if (!found) {
      res.status(404).json({ error: 'Alert record not found.' });
      return;
    }

    found.status = status as AlertStatus;
    found.updatedAt = new Date().toISOString();
    if (typeof body.notes === 'string') {
      found.notes = body.notes.trim().slice(0, 500);
    }

    res.json({ alert: found });
  });

  // Catch-all for unknown /api/* routes so they return JSON 404 instead of SPA HTML
  app.use('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`SIH26184 Phase 7 Intelligence Dashboard running at http://0.0.0.0:${port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start SIH26184 server:', err);
  process.exit(1);
});
