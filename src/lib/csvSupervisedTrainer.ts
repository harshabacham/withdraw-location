export interface ParsedCsvColumn {
  name: string;
  isNumeric: boolean;
  numericRatio: number;
  missingCount: number;
  mean: number | null;
  min: number | null;
  max: number | null;
  sampleValues: string[];
}

export interface ParsedCsvDataset {
  fileName: string;
  rowCount: number;
  strippedSummaryRows: number;
  columns: ParsedCsvColumn[];
  rows: Array<Record<string, string>>;
}

export type SupervisedTaskType = 'regression' | 'classification';
export type SplitStrategy = 'sequential' | 'shuffled';

export interface SupervisedTrainConfig {
  targetColumn: string;
  featureColumns: string[];
  taskType: SupervisedTaskType;
  splitStrategy: SplitStrategy;
  trainRatio?: number;
}

export interface RegressionModelResult {
  modelName: string;
  modelType: 'Baseline' | 'Linear ML' | 'Tree Ensemble';
  trainMae: number;
  testMae: number;
  testRmse: number;
  testR2: number;
}

export interface ClassificationModelResult {
  modelName: string;
  modelType: 'Baseline' | 'Linear ML' | 'Tree Ensemble';
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  confusionMatrix: { tp: number; fp: number; fn: number; tn: number };
}

export interface FeatureWeightItem {
  feature: string;
  standardizedWeight: number;
  direction: 'Increases Target' | 'Decreases Target';
}

export interface SamplePredictionRow {
  rowLabel: string;
  actual: number;
  predicted: number;
  actualClass?: number;
  predictedProb?: number;
}

export interface SupervisedTrainReport {
  taskType: SupervisedTaskType;
  targetColumn: string;
  featureColumns: string[];
  splitStrategy: SplitStrategy;
  totalValidRows: number;
  trainRows: number;
  testRows: number;
  positiveThreshold: number | null;
  regressionModels?: RegressionModelResult[];
  classificationModels?: ClassificationModelResult[];
  featureWeights: FeatureWeightItem[];
  sampleTestPredictions: SamplePredictionRow[];
  bestModelSummary: string;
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
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

function parseNumericCell(raw: string | undefined): number {
  if (!raw) return Number.NaN;
  const cleaned = raw.replace(/[₹,%$\s]/g, '').replace(/,/g, '').trim();
  if (!cleaned || cleaned === '-' || cleaned.toLowerCase() === 'na' || cleaned.toLowerCase() === 'null') {
    return Number.NaN;
  }
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : Number.NaN;
}

function isSummaryRow(row: Record<string, string>, headers: string[]): boolean {
  for (const h of headers.slice(0, 3)) {
    const val = (row[h] ?? '').trim().toLowerCase();
    if (
      val.startsWith('total') ||
      val === 'all india' ||
      val === 'grand total' ||
      val.includes('total (states)') ||
      val.includes('total (uts)') ||
      val.includes('total (all india)')
    ) {
      return true;
    }
  }
  return false;
}

export function parseUploadedCsv(rawText: string, fileName: string): ParsedCsvDataset {
  const lines = rawText
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  if (lines.length < 3) {
    throw new Error('CSV must include a header row and at least 2 data rows.');
  }

  const headers = parseCsvLine(lines[0]).map((h, i) => (h ? h : `column_${i + 1}`));
  const allRows: Array<Record<string, string>> = [];
  let strippedSummaryRows = 0;

  for (let i = 1; i < lines.length; i += 1) {
    const values = parseCsvLine(lines[i]);
    const row: Record<string, string> = {};
    for (let j = 0; j < headers.length; j += 1) {
      row[headers[j]] = values[j] ?? '';
    }
    if (isSummaryRow(row, headers)) {
      strippedSummaryRows += 1;
      continue;
    }
    allRows.push(row);
  }

  if (allRows.length < 8) {
    throw new Error('Need at least 8 non-summary data rows to run a train/test split.');
  }

  const columns: ParsedCsvColumn[] = headers.map((name) => {
    let validNum = 0;
    let missing = 0;
    let sum = 0;
    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;
    const sampleValues: string[] = [];

    for (const r of allRows) {
      const raw = (r[name] ?? '').trim();
      if (!raw) {
        missing += 1;
        continue;
      }
      if (sampleValues.length < 3) sampleValues.push(raw);
      const parsed = parseNumericCell(raw);
      if (Number.isFinite(parsed)) {
        validNum += 1;
        sum += parsed;
        if (parsed < minVal) minVal = parsed;
        if (parsed > maxVal) maxVal = parsed;
      }
    }

    const nonMissing = Math.max(allRows.length - missing, 1);
    const numericRatio = validNum / nonMissing;
    const isNumeric = numericRatio >= 0.85 && validNum >= 8;

    return {
      name,
      isNumeric,
      numericRatio,
      missingCount: missing,
      mean: isNumeric ? Number((sum / validNum).toFixed(3)) : null,
      min: isNumeric && Number.isFinite(minVal) ? Number(minVal.toFixed(3)) : null,
      max: isNumeric && Number.isFinite(maxVal) ? Number(maxVal.toFixed(3)) : null,
      sampleValues,
    };
  });

  return {
    fileName,
    rowCount: allRows.length,
    strippedSummaryRows,
    columns,
    rows: allRows,
  };
}

// Deterministic Fisher-Yates shuffle (fixed seed 42 for reproducible academic results)
function deterministicShuffle<T>(arr: T[], seed = 42): T[] {
  const out = [...arr];
  let s = seed;
  const rand = () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Solve linear system A * x = b via Gaussian elimination with partial pivoting
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(M[r][col]) > maxVal) {
        maxVal = Math.abs(M[r][col]);
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    }
    const pivot = Math.abs(M[col][col]) < 1e-10 ? 1e-10 : M[col][col];
    for (let r = col + 1; r < n; r += 1) {
      const factor = M[r][col] / pivot;
      for (let c = col; c <= n; c += 1) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j += 1) {
      sum -= M[i][j] * x[j];
    }
    const diag = Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i];
    x[i] = sum / diag;
  }
  return x;
}

function fitRidgeRegression(X: number[][], y: number[], lambda = 1.0): number[] {
  const n = X.length;
  const d = X[0].length;
  // Augment with bias term at index 0
  const dim = d + 1;
  const XtX: number[][] = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
  const Xty: number[] = new Array<number>(dim).fill(0);

  for (let i = 0; i < n; i += 1) {
    const row = [1, ...X[i]];
    for (let a = 0; a < dim; a += 1) {
      Xty[a] += row[a] * y[i];
      for (let b = 0; b < dim; b += 1) {
        XtX[a][b] += row[a] * row[b];
      }
    }
  }

  // L2 regularization on weights only (not intercept)
  for (let a = 1; a < dim; a += 1) {
    XtX[a][a] += lambda;
  }

  return solveLinearSystem(XtX, Xty);
}

function predictLinear(weights: number[], X: number[][]): number[] {
  return X.map((row) => {
    let sum = weights[0];
    for (let j = 0; j < row.length; j += 1) {
      sum += weights[j + 1] * row[j];
    }
    return sum;
  });
}

interface RegressionStump {
  featureIdx: number;
  threshold: number;
  leftVal: number;
  rightVal: number;
}

function fitBoostedStumpsRegression(
  X: number[][],
  y: number[],
  rounds = 24,
  learningRate = 0.2
): { basePred: number; stumps: RegressionStump[]; learningRate: number } {
  const n = y.length;
  const d = X[0].length;
  const basePred = y.reduce((a, b) => a + b, 0) / n;
  const preds = new Array<number>(n).fill(basePred);
  const stumps: RegressionStump[] = [];

  for (let r = 0; r < rounds; r += 1) {
    const residuals = y.map((yi, i) => yi - preds[i]);
    let bestStump: RegressionStump = { featureIdx: 0, threshold: 0, leftVal: 0, rightVal: 0 };
    let bestSse = Number.POSITIVE_INFINITY;

    for (let f = 0; f < d; f += 1) {
      const vals = Array.from(new Set(X.map((row) => row[f]))).sort((a, b) => a - b);
      const step = Math.max(1, Math.floor(vals.length / 12));
      for (let idx = 0; idx < vals.length - 1; idx += step) {
        const th = (vals[idx] + vals[idx + 1]) / 2;
        let leftSum = 0;
        let leftCnt = 0;
        let rightSum = 0;
        let rightCnt = 0;
        for (let i = 0; i < n; i += 1) {
          if (X[i][f] <= th) {
            leftSum += residuals[i];
            leftCnt += 1;
          } else {
            rightSum += residuals[i];
            rightCnt += 1;
          }
        }
        if (leftCnt === 0 || rightCnt === 0) continue;
        const lVal = leftSum / leftCnt;
        const rVal = rightSum / rightCnt;
        let sse = 0;
        for (let i = 0; i < n; i += 1) {
          const err = residuals[i] - (X[i][f] <= th ? lVal : rVal);
          sse += err * err;
        }
        if (sse < bestSse) {
          bestSse = sse;
          bestStump = { featureIdx: f, threshold: th, leftVal: lVal, rightVal: rVal };
        }
      }
    }

    stumps.push(bestStump);
    for (let i = 0; i < n; i += 1) {
      const delta =
        X[i][bestStump.featureIdx] <= bestStump.threshold
          ? bestStump.leftVal
          : bestStump.rightVal;
      preds[i] += learningRate * delta;
    }
  }

  return { basePred, stumps, learningRate };
}

function predictBoostedStumps(
  model: { basePred: number; stumps: RegressionStump[]; learningRate: number },
  X: number[][]
): number[] {
  return X.map((row) => {
    let val = model.basePred;
    for (const s of model.stumps) {
      val += model.learningRate * (row[s.featureIdx] <= s.threshold ? s.leftVal : s.rightVal);
    }
    return val;
  });
}

function sigmoid(z: number): number {
  if (z > 30) return 1 - 1e-12;
  if (z < -30) return 1e-12;
  return 1 / (1 + Math.exp(-z));
}

function fitLogisticRegression(
  X: number[][],
  y: number[],
  epochs = 450,
  lr = 0.15,
  l2 = 0.05
): number[] {
  const n = X.length;
  const d = X[0].length;
  const w = new Array<number>(d + 1).fill(0);

  for (let e = 0; e < epochs; e += 1) {
    const grad = new Array<number>(d + 1).fill(0);
    for (let i = 0; i < n; i += 1) {
      let z = w[0];
      for (let j = 0; j < d; j += 1) z += w[j + 1] * X[i][j];
      const p = sigmoid(z);
      const diff = p - y[i];
      grad[0] += diff;
      for (let j = 0; j < d; j += 1) {
        grad[j + 1] += diff * X[i][j];
      }
    }
    w[0] -= (lr * grad[0]) / n;
    for (let j = 1; j <= d; j += 1) {
      w[j] -= lr * (grad[j] / n + l2 * w[j]);
    }
  }
  return w;
}

function predictLogistic(w: number[], X: number[][]): number[] {
  return X.map((row) => {
    let z = w[0];
    for (let j = 0; j < row.length; j += 1) z += w[j + 1] * row[j];
    return sigmoid(z);
  });
}

function computeRocAuc(yTrue: number[], yProb: number[]): number {
  const pos: number[] = [];
  const neg: number[] = [];
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i] === 1) pos.push(yProb[i]);
    else neg.push(yProb[i]);
  }
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const p of pos) {
    for (const n of neg) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return wins / (pos.length * neg.length);
}

function evaluateRegression(yTrue: number[], yPred: number[]) {
  const n = yTrue.length;
  let absErr = 0;
  let sqErr = 0;
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let ssTot = 0;
  for (let i = 0; i < n; i += 1) {
    const err = yTrue[i] - yPred[i];
    absErr += Math.abs(err);
    sqErr += err * err;
    ssTot += (yTrue[i] - meanY) * (yTrue[i] - meanY);
  }
  const mae = absErr / n;
  const rmse = Math.sqrt(sqErr / n);
  const r2 = ssTot > 1e-12 ? 1 - sqErr / ssTot : 0;
  return {
    mae: Number(mae.toFixed(4)),
    rmse: Number(rmse.toFixed(4)),
    r2: Number(r2.toFixed(4)),
  };
}

function evaluateClassification(yTrue: number[], yProb: number[], threshold = 0.5) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const pred = yProb[i] >= threshold ? 1 : 0;
    if (yTrue[i] === 1 && pred === 1) tp += 1;
    else if (yTrue[i] === 0 && pred === 1) fp += 1;
    else if (yTrue[i] === 1 && pred === 0) fn += 1;
    else tn += 1;
  }
  const accuracy = (tp + tn) / Math.max(yTrue.length, 1);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(yTrue, yProb);

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    rocAuc: Number(rocAuc.toFixed(4)),
    confusionMatrix: { tp, fp, fn, tn },
  };
}

export function trainSupervisedCsvModels(
  dataset: ParsedCsvDataset,
  config: SupervisedTrainConfig
): SupervisedTrainReport {
  const { targetColumn, taskType, splitStrategy } = config;
  const features = config.featureColumns.filter((f) => f !== targetColumn);
  if (features.length === 0) {
    throw new Error('Select at least one numeric feature column (different from target).');
  }

  const labelColumn = dataset.columns.find((c) => !c.isNumeric)?.name ?? dataset.columns[0].name;

  // Build clean numeric matrix (drop rows with NaN in target or selected features)
  const samples: Array<{ label: string; x: number[]; y: number }> = [];
  for (let i = 0; i < dataset.rows.length; i += 1) {
    const row = dataset.rows[i];
    const yVal = parseNumericCell(row[targetColumn]);
    if (!Number.isFinite(yVal)) continue;
    const xVals: number[] = [];
    let valid = true;
    for (const f of features) {
      const v = parseNumericCell(row[f]);
      if (!Number.isFinite(v)) {
        valid = false;
        break;
      }
      xVals.push(v);
    }
    if (!valid) continue;
    samples.push({
      label: row[labelColumn] ? String(row[labelColumn]) : `Row #${i + 1}`,
      x: xVals,
      y: yVal,
    });
  }

  if (samples.length < 8) {
    throw new Error('Fewer than 8 complete numeric rows remain after filtering missing values.');
  }

  const ordered =
    splitStrategy === 'shuffled' ? deterministicShuffle(samples, 42) : samples;
  const trainRatio = config.trainRatio ?? 0.75;
  const splitIdx = Math.max(4, Math.min(ordered.length - 2, Math.floor(ordered.length * trainRatio)));
  const trainSet = ordered.slice(0, splitIdx);
  const testSet = ordered.slice(splitIdx);

  // Fit z-score scaler strictly on TRAIN partition (zero data leakage)
  const d = features.length;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);
  for (let j = 0; j < d; j += 1) {
    means[j] = trainSet.reduce((s, r) => s + r.x[j], 0) / trainSet.length;
    const variance =
      trainSet.reduce((s, r) => s + (r.x[j] - means[j]) ** 2, 0) / trainSet.length;
    stds[j] = Math.sqrt(variance) > 1e-9 ? Math.sqrt(variance) : 1;
  }

  const scale = (x: number[]) => x.map((v, j) => (v - means[j]) / stds[j]);
  const XTrain = trainSet.map((r) => scale(r.x));
  const XTest = testSet.map((r) => scale(r.x));
  const yTrainRaw = trainSet.map((r) => r.y);
  const yTestRaw = testSet.map((r) => r.y);

  if (taskType === 'regression') {
    const trainMean = yTrainRaw.reduce((a, b) => a + b, 0) / yTrainRaw.length;
    const baseTrainMetrics = evaluateRegression(
      yTrainRaw,
      yTrainRaw.map(() => trainMean)
    );
    const baseTestMetrics = evaluateRegression(
      yTestRaw,
      yTestRaw.map(() => trainMean)
    );

    const ridgeWeights = fitRidgeRegression(XTrain, yTrainRaw, 1.5);
    const ridgeTrainPred = predictLinear(ridgeWeights, XTrain);
    const ridgeTestPred = predictLinear(ridgeWeights, XTest);
    const ridgeTrainMetrics = evaluateRegression(yTrainRaw, ridgeTrainPred);
    const ridgeTestMetrics = evaluateRegression(yTestRaw, ridgeTestPred);

    const gbm = fitBoostedStumpsRegression(XTrain, yTrainRaw, 24, 0.22);
    const gbmTrainPred = predictBoostedStumps(gbm, XTrain);
    const gbmTestPred = predictBoostedStumps(gbm, XTest);
    const gbmTrainMetrics = evaluateRegression(yTrainRaw, gbmTrainPred);
    const gbmTestMetrics = evaluateRegression(yTestRaw, gbmTestPred);

    const regressionModels: RegressionModelResult[] = (
      [
        {
          modelName: 'Ridge Regression (L2)',
          modelType: 'Linear ML',
          trainMae: ridgeTrainMetrics.mae,
          testMae: ridgeTestMetrics.mae,
          testRmse: ridgeTestMetrics.rmse,
          testR2: ridgeTestMetrics.r2,
        },
        {
          modelName: 'Gradient Boosted Stumps',
          modelType: 'Tree Ensemble',
          trainMae: gbmTrainMetrics.mae,
          testMae: gbmTestMetrics.mae,
          testRmse: gbmTestMetrics.rmse,
          testR2: gbmTestMetrics.r2,
        },
        {
          modelName: 'Train Mean Baseline',
          modelType: 'Baseline',
          trainMae: baseTrainMetrics.mae,
          testMae: baseTestMetrics.mae,
          testRmse: baseTestMetrics.rmse,
          testR2: baseTestMetrics.r2,
        },
      ] satisfies RegressionModelResult[]
    ).sort((a, b) => a.testMae - b.testMae);

    const bestTestPreds =
      regressionModels[0].modelName === 'Gradient Boosted Stumps'
        ? gbmTestPred
        : ridgeTestPred;

    const featureWeights: FeatureWeightItem[] = features
      .map((feature, idx) => ({
        feature,
        standardizedWeight: Number(ridgeWeights[idx + 1].toFixed(4)),
        direction: (ridgeWeights[idx + 1] >= 0 ? 'Increases Target' : 'Decreases Target') as
          | 'Increases Target'
          | 'Decreases Target',
      }))
      .sort((a, b) => Math.abs(b.standardizedWeight) - Math.abs(a.standardizedWeight));

    const sampleTestPredictions: SamplePredictionRow[] = testSet.slice(0, 8).map((row, idx) => ({
      rowLabel: row.label,
      actual: Number(row.y.toFixed(2)),
      predicted: Number(bestTestPreds[idx].toFixed(2)),
    }));

    return {
      taskType,
      targetColumn,
      featureColumns: features,
      splitStrategy,
      totalValidRows: samples.length,
      trainRows: trainSet.length,
      testRows: testSet.length,
      positiveThreshold: null,
      regressionModels,
      featureWeights,
      sampleTestPredictions,
      bestModelSummary: `${regressionModels[0].modelName} achieved lowest held-out Test MAE (${regressionModels[0].testMae.toLocaleString()}) with R² = ${regressionModels[0].testR2.toFixed(3)} vs Baseline MAE (${baseTestMetrics.mae.toLocaleString()}).`,
    };
  }

  // Binary Classification: Top Quartile (>= 75th percentile of TRAIN target, strictly leak-free!)
  // If target is already binary (only 0 and 1), use threshold 0.5.
  const uniqueY = Array.from(new Set(yTrainRaw));
  const isAlreadyBinary = uniqueY.every((v) => v === 0 || v === 1);
  let posThreshold = 0.5;
  if (!isAlreadyBinary) {
    const sortedTrainY = [...yTrainRaw].sort((a, b) => a - b);
    const qIdx = Math.min(sortedTrainY.length - 1, Math.floor(sortedTrainY.length * 0.7));
    posThreshold = sortedTrainY[qIdx];
  }

  const yTrainBin: number[] = yTrainRaw.map((v) => (v >= posThreshold ? 1 : 0));
  const yTestBin: number[] = yTestRaw.map((v) => (v >= posThreshold ? 1 : 0));

  const posRate = yTrainBin.reduce((a, b) => a + b, 0) / yTrainBin.length;
  const baseProbs = yTestBin.map(() => posRate);
  const baseEval = evaluateClassification(yTestBin, baseProbs, 0.5);

  const logWeights = fitLogisticRegression(XTrain, yTrainBin, 450, 0.18, 0.08);
  const logTestProbs = predictLogistic(logWeights, XTest);
  const logEval = evaluateClassification(yTestBin, logTestProbs, 0.5);

  const gbmCls = fitBoostedStumpsRegression(XTrain, yTrainBin, 22, 0.18);
  const gbmClsTestProbs = predictBoostedStumps(gbmCls, XTest).map((v) =>
    Math.min(0.99, Math.max(0.01, v))
  );
  const gbmClsEval = evaluateClassification(yTestBin, gbmClsTestProbs, 0.5);

  const classificationModels: ClassificationModelResult[] = (
    [
      {
        modelName: 'Logistic Regression (L2)',
        modelType: 'Linear ML',
        ...logEval,
      },
      {
        modelName: 'Gradient Boosted Classifier',
        modelType: 'Tree Ensemble',
        ...gbmClsEval,
      },
      {
        modelName: 'Majority / Prior Baseline',
        modelType: 'Baseline',
        ...baseEval,
      },
    ] satisfies ClassificationModelResult[]
  ).sort((a, b) => b.rocAuc - a.rocAuc || b.f1 - a.f1);

  const bestTestProbs =
    classificationModels[0].modelName === 'Gradient Boosted Classifier'
      ? gbmClsTestProbs
      : logTestProbs;

  const featureWeights: FeatureWeightItem[] = features
    .map((feature, idx) => ({
      feature,
      standardizedWeight: Number(logWeights[idx + 1].toFixed(4)),
      direction: (logWeights[idx + 1] >= 0 ? 'Increases Target' : 'Decreases Target') as
        | 'Increases Target'
        | 'Decreases Target',
    }))
    .sort((a, b) => Math.abs(b.standardizedWeight) - Math.abs(a.standardizedWeight));

  const sampleTestPredictions: SamplePredictionRow[] = testSet.slice(0, 8).map((row, idx) => ({
    rowLabel: row.label,
    actual: Number(row.y.toFixed(2)),
    predicted: bestTestProbs[idx] >= 0.5 ? 1 : 0,
    actualClass: yTestBin[idx],
    predictedProb: Number(bestTestProbs[idx].toFixed(4)),
  }));

  return {
    taskType,
    targetColumn,
    featureColumns: features,
    splitStrategy,
    totalValidRows: samples.length,
    trainRows: trainSet.length,
    testRows: testSet.length,
    positiveThreshold: Number(posThreshold.toFixed(3)),
    classificationModels,
    featureWeights,
    sampleTestPredictions,
    bestModelSummary: `${classificationModels[0].modelName} reached ${(classificationModels[0].accuracy * 100).toFixed(1)}% Test Accuracy, F1 = ${classificationModels[0].f1.toFixed(3)}, ROC-AUC = ${classificationModels[0].rocAuc.toFixed(3)} on held-out rows.`,
  };
}
