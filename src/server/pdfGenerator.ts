/**
 * pdfGenerator.ts — Zero-dependency, standards-compliant PDF 1.4 generator
 * for SIH26184 Actionable Cybercrime Cash-Withdrawal Intelligence Reports.
 *
 * Uses built-in Helvetica / Helvetica-Bold PDF Base-14 fonts so generated reports
 * open cleanly in all PDF viewers without external binaries or runtime font fetches.
 */

export interface PdfReportInput {
  reportMetadata: {
    title: string;
    project: string;
    problemId: string;
    forecastRunId: string;
    forecastCutoffDate: string;
    forecastWindow: string;
    scopeLabel: string;
    priorityFilter: string;
    generatedAtUtc: string;
    validationGate: string;
    classificationModel: string;
    regressionModel: string;
  };
  disclosures: {
    syntheticDataset: string;
    granularity: string;
    responsibleUse: string;
    smallCountPolicy: string;
  };
  executiveSummary: {
    scopedDistrictCount: number;
    flaggedHighActivityCount: number;
    borderlineWatchCount: number;
    disagreementCount: number;
    predicted7dEventSum: number;
    historicalWeeklyAvgSum: number;
    recent4wWeeklyAvgSum: number;
    modelRankCorrelationSpearman: number;
    top10ModelOverlap: string;
    conformal80Halfwidth: number;
    conformal90Halfwidth: number;
    lockedTest80CoveragePct: number;
    lockedTestBrier: number;
  };
  evaluationMetrics: {
    classificationTest: {
      model: string;
      threshold: number;
      accuracy: number;
      precision: number;
      recall: number;
      f1: number;
      rocAuc: number;
      prAuc: number;
    };
    regressionTest: {
      model: string;
      mae: number;
      rmse: number;
      r2: number;
      top10Capture: number;
    };
  };
  scopedAreas: Array<{
    geographic_id: string;
    geographic_name: string;
    state: string;
    classification_rank: number;
    regression_rank: number;
    predicted_probability: number;
    predicted_class: number;
    predicted_event_count: number;
    reg_conformal_80_lower: number;
    reg_conformal_80_upper: number;
    observed_recent_4w_weekly_avg: number;
    observed_last_7d_display: string;
    agreement_category: string;
  }>;
  recommendations: Array<{
    priority: string;
    action: string;
    districts: string[];
    caveat: string;
  }>;
}

interface TextLine {
  text: string;
  font: 'F1' | 'F2';
  size: number;
  leading: number;
  indent?: number;
}

function sanitizeAscii(input: string): string {
  return input
    .replace(/[\u2014\u2013]/g, '-')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/\u00B1/g, '+/-')
    .replace(/\u03C1/g, 'rho')
    .replace(/\u03C4/g, 'tau')
    .replace(/\u2265/g, '>=')
    .replace(/\u2264/g, '<=')
    .replace(/\u00B7/g, '|')
    .replace(/[^\x20-\x7E]/g, ' ');
}

function escapePdfString(text: string): string {
  return sanitizeAscii(text)
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapText(text: string, maxChars: number): string[] {
  const clean = sanitizeAscii(text).replace(/\s+/g, ' ').trim();
  if (!clean) return [''];
  const words = clean.split(' ');
  const lines: string[] = [];
  let current = '';
  for (const word of words) {
    if (!current) {
      current = word;
    } else if (current.length + 1 + word.length <= maxChars) {
      current += ` ${word}`;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines;
}

export function generateIntelligenceReportPdf(report: PdfReportInput): Buffer {
  const m = report.reportMetadata;
  const s = report.executiveSummary;
  const ev = report.evaluationMetrics;
  const lines: TextLine[] = [];

  const pushWrapped = (
    text: string,
    font: 'F1' | 'F2' = 'F1',
    size = 9.5,
    leading = 13,
    maxChars = 94,
    indent = 0
  ) => {
    for (const ln of wrapText(text, maxChars)) {
      lines.push({ text: ln, font, size, leading, indent });
    }
  };

  const pushBlank = (leading = 8) => {
    lines.push({ text: '', font: 'F1', size: 8, leading });
  };

  // Title Block
  pushWrapped('SMART INDIA HACKATHON 2026 | PROBLEM ID: SIH26184', 'F2', 9, 13, 95);
  pushWrapped(m.title, 'F2', 15, 20, 62);
  pushWrapped(m.project, 'F1', 10.5, 15, 88);
  pushBlank(6);
  pushWrapped(`Forecast Run ID: ${m.forecastRunId}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Generated (UTC): ${m.generatedAtUtc}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Geographic Scope: ${m.scopeLabel} | Filter: ${m.priorityFilter}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Data Cutoff: ${m.forecastCutoffDate} | Prospective Forecast Period: ${m.forecastWindow}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Validation Gate: ${m.validationGate}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Classification Model: ${m.classificationModel}`, 'F1', 9, 12.5, 95);
  pushWrapped(`Regression Model: ${m.regressionModel}`, 'F1', 9, 12.5, 95);

  // Section 1: Disclosures
  pushBlank(10);
  pushWrapped('1. DATA SOURCE, LIMITATIONS & RESPONSIBLE-USE DISCLOSURES', 'F2', 11, 16, 85);
  pushWrapped(`Dataset Provenance: ${report.disclosures.syntheticDataset}`, 'F1', 9, 12.5, 96, 8);
  pushWrapped(`Geographic Precision: ${report.disclosures.granularity}`, 'F1', 9, 12.5, 96, 8);
  pushWrapped(`Privacy & Small-Count Policy: ${report.disclosures.smallCountPolicy} Zero personal information (PII) is stored or included in this report.`, 'F1', 9, 12.5, 96, 8);
  pushWrapped(`Responsible Use Disclaimer: ${report.disclosures.responsibleUse} Predictions estimate historical reporting patterns only and do not identify individuals or confirm future criminal activity.`, 'F1', 9, 12.5, 96, 8);

  // Section 2: Executive Summary & Model Evaluation
  pushBlank(10);
  pushWrapped('2. EXECUTIVE FORECAST SUMMARY & LOCKED TEST EVALUATION METRICS', 'F2', 11, 16, 85);
  pushWrapped(
    `- Scoped Districts: ${s.scopedDistrictCount} | Flagged High-Activity (P >= 0.42): ${s.flaggedHighActivityCount} | Borderline Watch: ${s.borderlineWatchCount} | Disagreements: ${s.disagreementCount}`,
    'F1',
    9,
    13,
    96,
    6
  );
  pushWrapped(
    `- Prospective 7-Day Count Sum: ${s.predicted7dEventSum.toFixed(2)} events (vs Historical Weekly Avg ${s.historicalWeeklyAvgSum.toFixed(2)} and Recent 4-Week Avg ${s.recent4wWeeklyAvgSum.toFixed(2)})`,
    'F1',
    9,
    13,
    96,
    6
  );
  pushWrapped(
    `- Model Rank Agreement: Spearman rho = ${s.modelRankCorrelationSpearman.toFixed(4)} (${s.top10ModelOverlap} Top-10 overlap). Classification and regression outputs are reported separately with no composite risk score.`,
    'F1',
    9,
    13,
    96,
    6
  );
  pushWrapped(
    `- Split-Conformal Uncertainty: 80% CI +/-${s.conformal80Halfwidth.toFixed(2)} events/7d (Locked Test empirical coverage ${s.lockedTest80CoveragePct}%), 90% CI +/-${s.conformal90Halfwidth.toFixed(2)} events/7d; Locked Test Brier Score = ${s.lockedTestBrier.toFixed(4)}.`,
    'F1',
    9,
    13,
    96,
    6
  );
  pushWrapped(
    `- Locked Test Classification (${ev.classificationTest.model}, th=${ev.classificationTest.threshold}): Accuracy=${ev.classificationTest.accuracy.toFixed(4)}, Precision=${ev.classificationTest.precision.toFixed(4)}, Recall=${ev.classificationTest.recall.toFixed(4)}, F1=${ev.classificationTest.f1.toFixed(4)}, ROC-AUC=${ev.classificationTest.rocAuc.toFixed(4)}, PR-AUC=${ev.classificationTest.prAuc.toFixed(4)}.`,
    'F1',
    9,
    13,
    96,
    6
  );
  pushWrapped(
    `- Locked Test Regression (${ev.regressionTest.model}): MAE=${ev.regressionTest.mae.toFixed(4)}, RMSE=${ev.regressionTest.rmse.toFixed(4)}, R2=${ev.regressionTest.r2.toFixed(4)}, Top-10 Activity Capture=${(ev.regressionTest.top10Capture * 100).toFixed(1)}%.`,
    'F1',
    9,
    13,
    96,
    6
  );

  // Section 3: District Forecasts (Separate Classification & Regression)
  pushBlank(10);
  pushWrapped(`3. SEPARATE DISTRICT FORECAST TABLE (${report.scopedAreas.length} DISTRICTS, SORTED BY REGRESSION RANK)`, 'F2', 11, 16, 85);
  pushWrapped('Cls# | Reg# | District (State) | P(High) | Cls Flag | Pred 7d [80% CI] | 4w Avg | Last 7d', 'F2', 8.5, 13, 105);

  for (const a of report.scopedAreas) {
    const clsFlag = a.predicted_class === 1 ? 'HIGH' : 'BASE';
    const rowLine = `#${String(a.classification_rank).padStart(2, '0')}  | #${String(a.regression_rank).padStart(2, '0')}  | ${a.geographic_name} (${a.state}) | ${(a.predicted_probability * 100).toFixed(1)}% | ${clsFlag} | ${a.predicted_event_count.toFixed(2)} [${a.reg_conformal_80_lower.toFixed(1)}-${a.reg_conformal_80_upper.toFixed(1)}] | ${a.observed_recent_4w_weekly_avg.toFixed(1)} | ${a.observed_last_7d_display}`;
    pushWrapped(rowLine, 'F1', 8.2, 11.8, 108, 2);
  }

  // Section 4: Operational Recommendations
  pushBlank(10);
  pushWrapped('4. NON-ACCUSATORY OPERATIONAL & COORDINATION RECOMMENDATIONS', 'F2', 11, 16, 85);
  for (const rec of report.recommendations) {
    pushWrapped(rec.priority, 'F2', 9.5, 13.5, 92, 4);
    pushWrapped(`Action: ${rec.action}`, 'F1', 8.8, 12.2, 96, 10);
    pushWrapped(
      `Scoped Areas: ${rec.districts.length > 0 ? rec.districts.join(', ') : 'None in selected scope.'}`,
      'F1',
      8.5,
      11.8,
      96,
      10
    );
    pushWrapped(`Caveat: ${rec.caveat}`, 'F1', 8.5, 11.8, 96, 10);
    pushBlank(4);
  }

  // Paginate onto Letter (612 x 792 pt)
  const PAGE_W = 612;
  const PAGE_H = 792;
  const MARGIN_X = 42;
  const START_Y = 746;
  const BOTTOM_Y = 52;

  const pages: TextLine[][] = [];
  let currentPage: TextLine[] = [];
  let cursorY = START_Y;

  for (const line of lines) {
    if (cursorY - line.leading < BOTTOM_Y) {
      pages.push(currentPage);
      currentPage = [];
      cursorY = START_Y;
    }
    currentPage.push(line);
    cursorY -= line.leading;
  }
  if (currentPage.length > 0) {
    pages.push(currentPage);
  }

  // Build PDF 1.4 objects
  // Obj 1: Catalog, Obj 2: Pages, Obj 3: Helvetica (F1), Obj 4: Helvetica-Bold (F2)
  // Per page: Page Obj (5 + 2*i) and Content Stream Obj (6 + 2*i)
  const objects: string[] = [];
  const totalPages = pages.length;
  const pageObjIds = Array.from({ length: totalPages }, (_, i) => 5 + i * 2);

  objects.push(`1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n`);
  objects.push(
    `2 0 obj\n<< /Type /Pages /Kids [${pageObjIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${totalPages} >>\nendobj\n`
  );
  objects.push(`3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n`);
  objects.push(`4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n`);

  pages.forEach((pageLines, pageIdx) => {
    const pageObjId = 5 + pageIdx * 2;
    const contentObjId = 6 + pageIdx * 2;

    const ops: string[] = [];
    // Top rule
    ops.push('0.82 0.85 0.89 RG 0.75 w 42 760 m 570 760 l S');
    // Bottom rule & footer
    ops.push('0.82 0.85 0.89 RG 0.5 w 42 40 m 570 40 l S');
    ops.push(
      `BT /F1 8 Tf 42 26 Td (${escapePdfString(`SIH26184 Intelligence Report | Synthetic Prototype | Zero PII | Page ${pageIdx + 1} of ${totalPages}`)}) Tj ET`
    );

    let y = START_Y;
    for (const ln of pageLines) {
      if (ln.text.length > 0) {
        const x = MARGIN_X + (ln.indent ?? 0);
        ops.push(`BT /${ln.font} ${ln.size} Tf ${x} ${y.toFixed(1)} Td (${escapePdfString(ln.text)}) Tj ET`);
      }
      y -= ln.leading;
    }

    const stream = ops.join('\n') + '\n';
    const streamBytes = Buffer.byteLength(stream, 'utf8');

    objects.push(
      `${pageObjId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PAGE_W} ${PAGE_H}] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents ${contentObjId} 0 R >>\nendobj\n`
    );
    objects.push(
      `${contentObjId} 0 obj\n<< /Length ${streamBytes} >>\nstream\n${stream}endstream\nendobj\n`
    );
  });

  // Assemble PDF with exact byte-offset xref table
  const chunks: Buffer[] = [Buffer.from('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n', 'binary')];
  const offsets: number[] = [0];
  let byteOffset = chunks[0].length;

  for (const obj of objects) {
    offsets.push(byteOffset);
    const buf = Buffer.from(obj, 'utf8');
    chunks.push(buf);
    byteOffset += buf.length;
  }

  const xrefOffset = byteOffset;
  const xrefLines = [`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`];
  for (let i = 1; i < offsets.length; i += 1) {
    xrefLines.push(`${String(offsets[i]).padStart(10, '0')} 00000 n \n`);
  }
  const trailer = `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  chunks.push(Buffer.from(xrefLines.join('') + trailer, 'utf8'));

  return Buffer.concat(chunks);
}
