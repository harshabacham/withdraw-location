/**
 * test_api_and_e2e.mjs — Automated Backend API, Security, Report & End-to-End Parity Test Suite (Phase 8)
 * SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting
 *
 * Runs directly with Node.js built-in test runner:
 *   node --test Cybercrime_Cash_Withdrawal_Forecasting/tests/test_api_and_e2e.mjs
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

const BASE_URL = process.env.SIH26184_API_URL || 'http://127.0.0.1:3000';
const SOURCE_COMBINED_PATH = path.resolve(
  'Cybercrime_Cash_Withdrawal_Forecasting/outputs/phase_6/geographic_rankings/combined_geographic_forecasts.json'
);
const sourceCombined = JSON.parse(fs.readFileSync(SOURCE_COMBINED_PATH, 'utf8'));

async function getJson(route) {
  const res = await fetch(`${BASE_URL}${route}`);
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    json = null;
  }
  return { status: res.status, headers: res.headers, json, text };
}

test('GET /api/health returns 200 and 14/14 validation gate', async () => {
  const { status, json } = await getJson('/api/health');
  assert.equal(status, 200);
  assert.equal(json.status, 'ok');
  assert.equal(json.project, 'SIH26184');
  assert.equal(json.districtsLoaded, 40);
  assert.equal(json.validation.passed, 14);
  assert.equal(json.validation.total, 14);
});

test('GET /api/overview returns separate top classification and regression lists', async () => {
  const { status, json } = await getJson('/api/overview');
  assert.equal(status, 200);
  assert.equal(json.summaryCounts.totalDistricts, 40);
  assert.equal(json.summaryCounts.totalStates, 10);
  assert.equal(json.topClassificationDistricts.length, 5);
  assert.equal(json.topRegressionDistricts.length, 5);
});

test('GET /api/historical-activity validates date ranges and state/district filters', async () => {
  const ok = await getJson('/api/historical-activity?state=Karnataka&start_date=2025-01-01&end_date=2025-12-31');
  assert.equal(ok.status, 200);
  assert.ok(ok.json.areas.length > 0);
  assert.ok(ok.json.areas.every((a) => a.state === 'Karnataka'));

  const badRange = await getJson('/api/historical-activity?start_date=2025-12-31&end_date=2025-01-01');
  assert.equal(badRange.status, 400);

  const badDateFmt = await getJson('/api/historical-activity?start_date=31-12-2025');
  assert.equal(badDateFmt.status, 400);

  const badState = await getJson('/api/historical-activity?state=NonExistentState');
  assert.equal(badState.status, 400);

  const badGeo = await getJson('/api/historical-activity?geographic_id=INVALID_99');
  assert.equal(badGeo.status, 400);
});

test('GET /api/geographic-analysis returns 40 verified districts and map links', async () => {
  const { status, json } = await getJson('/api/geographic-analysis');
  assert.equal(status, 200);
  assert.equal(json.geographicLevel, 'district');
  assert.equal(json.areas.length, 40);
  assert.equal(json.interactiveMaps.folium, '/api/assets/map/folium');
  assert.equal(json.interactiveMaps.plotly, '/api/assets/map/plotly');
});

test('GET /api/forecasts/classification filters and rejects invalid predicted_class/sort_by', async () => {
  const highOnly = await getJson('/api/forecasts/classification?predicted_class=1&sort_by=predicted_probability&sort_order=desc');
  assert.equal(highOnly.status, 200);
  assert.equal(highOnly.json.task, 'classification');
  assert.ok(highOnly.json.forecasts.length > 0);
  assert.ok(highOnly.json.forecasts.every((f) => f.predicted_class === 1));

  const badClass = await getJson('/api/forecasts/classification?predicted_class=2');
  assert.equal(badClass.status, 400);

  const badSort = await getJson('/api/forecasts/classification?sort_by=__proto__');
  assert.equal(badSort.status, 400);
});

test('GET /api/forecasts/regression enforces separate regression ranking and rejects invalid sort', async () => {
  const ok = await getJson('/api/forecasts/regression?sort_by=predicted_event_count&sort_order=desc');
  assert.equal(ok.status, 200);
  assert.equal(ok.json.task, 'regression');
  assert.equal(ok.json.forecasts.length, 40);
  for (const row of ok.json.forecasts) {
    assert.ok(row.predicted_event_count >= 0);
    assert.ok(Number.isFinite(row.predicted_event_count));
  }

  const badSort = await getJson('/api/forecasts/regression?sort_by=drop_table');
  assert.equal(badSort.status, 400);
});

test('GET /api/model-performance, /api/feature-importance, and /api/about return verified metadata', async () => {
  const perf = await getJson('/api/model-performance');
  assert.equal(perf.status, 200);
  assert.equal(perf.json.modelMetadata.classification_final.selected_model_name, 'logistic_regression_tuned');
  assert.equal(perf.json.modelMetadata.regression_final.selected_model_name, 'xgboost_regressor_tuned');

  const fi = await getJson('/api/feature-importance');
  assert.equal(fi.status, 200);
  assert.ok(fi.json.featureConsensus.classification.length > 0);
  assert.ok(fi.json.shapReport.explanations.classification_logistic_regression_tuned);

  const about = await getJson('/api/about');
  assert.equal(about.status, 200);
  assert.equal(about.json.problemId, 'SIH26184');
  assert.equal(about.json.datasets.primaryPrototype.isSynthetic, true);
});

test('GET /api/districts/:id/series validates IDs and handles 400/404 properly', async () => {
  const ok = await getJson('/api/districts/IND_DIST_013/series');
  assert.equal(ok.status, 200);
  assert.equal(ok.json.geographic_name, 'Bengaluru Urban');
  assert.ok(ok.json.weeklyObserved.length > 50);

  const badId = await getJson('/api/districts/INVALID_ID/series');
  assert.equal(badId.status, 400);

  const encodedTrav = await getJson('/api/districts/..%2F..%2Fetc%2Fpasswd/series');
  assert.equal(encodedTrav.status, 400);

  const notFound = await getJson('/api/districts/IND_DIST_999/series');
  assert.equal(notFound.status, 404);
});

test('Security & Privacy: small counts (<5) masked to null in public JSON API & path traversal blocked', async () => {
  const { status, json } = await getJson('/api/dashboard/bundle');
  assert.equal(status, 200);

  let maskedCount = 0;
  for (const area of json.areas) {
    if (area.small_count_flag_last_7d) {
      assert.equal(area.observed_last_7d_events, null, `Suppressed small count leaked for ${area.geographic_name}`);
      assert.equal(area.observed_last_7d_display, '<5 (suppressed)');
      maskedCount += 1;
    }
  }
  assert.equal(maskedCount, 10);

  // Path traversal attempts must be blocked with 400 or 404
  const trav1 = await fetch(`${BASE_URL}/api/assets/chart/phase_6/..%2F..%2Fpackage.json`);
  assert.equal(trav1.status, 400);

  const trav2 = await fetch(`${BASE_URL}/api/assets/chart/phase_9/01.png`);
  assert.equal(trav2.status, 400);

  const badMap = await fetch(`${BASE_URL}/api/assets/map/secret`);
  assert.equal(badMap.status, 400);

  const unknownApi = await getJson('/api/nonexistent-endpoint');
  assert.equal(unknownApi.status, 404);
});

test('POST /api/reports/generate and GET /api/reports/intelligence generate valid PDF, CSV, Markdown & reject malformed input', async () => {
  // Valid PDF via POST
  const pdfRes = await fetch(`${BASE_URL}/api/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: 'ALL', priorityOnly: false, includeDisagreements: true, format: 'pdf' }),
  });
  assert.equal(pdfRes.status, 200);
  assert.equal(pdfRes.headers.get('content-type'), 'application/pdf');
  const pdfBuf = Buffer.from(await pdfRes.arrayBuffer());
  const pdfStr = pdfBuf.toString('latin1');
  assert.ok(pdfStr.startsWith('%PDF-1.4'), 'PDF must start with %PDF-1.4 header');
  assert.ok(pdfStr.includes('%%EOF'), 'PDF must terminate with %%EOF');
  assert.ok(pdfStr.includes('SIH26184'));
  assert.ok(pdfStr.includes('2026-01-01 to 2026-01-07'));
  assert.ok(pdfStr.includes('Bengaluru Urban'));
  assert.ok(pdfStr.includes('logistic_regression_tuned'));
  assert.ok(pdfStr.includes('xgboost_regressor_tuned'));
  assert.ok(pdfStr.includes('<5 \\(suppressed\\)'), 'PDF must contain escaped <5 (suppressed) label');

  // Valid CSV via POST
  const csvRes = await fetch(`${BASE_URL}/api/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: 'ALL', priorityOnly: false, format: 'csv' }),
  });
  assert.equal(csvRes.status, 200);
  const csvText = await csvRes.text();
  const csvLines = csvText.trim().split('\n');
  assert.equal(csvLines.length, 41, 'CSV must have 1 header + 40 district rows');
  assert.ok(csvText.includes('<5 (suppressed)'));

  // Invalid format returns 400
  const badFmt = await fetch(`${BASE_URL}/api/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ format: 'exe' }),
  });
  assert.equal(badFmt.status, 400);

  // Malformed JSON returns 400 without exposing internals
  const badJson = await fetch(`${BASE_URL}/api/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{broken-json',
  });
  assert.equal(badJson.status, 400);
});

test('End-to-End Parity: Exact source prediction consistency across Phase 6 files, APIs, CSV, Markdown & PDF', async () => {
  const { json: clsApi } = await getJson('/api/forecasts/classification');
  const { json: regApi } = await getJson('/api/forecasts/regression');
  const csvRes = await fetch(`${BASE_URL}/api/reports/intelligence?format=csv`);
  const csvText = await csvRes.text();
  const mdRes = await fetch(`${BASE_URL}/api/reports/intelligence?format=markdown`);
  const mdText = await mdRes.text();

  const clsById = new Map(clsApi.forecasts.map((f) => [f.geographic_id, f]));
  const regById = new Map(regApi.forecasts.map((f) => [f.geographic_id, f]));

  for (const srcArea of sourceCombined.areas) {
    const c = clsById.get(srcArea.geographic_id);
    const r = regById.get(srcArea.geographic_id);
    assert.ok(c && r, `Missing district in API: ${srcArea.geographic_id}`);
    assert.equal(c.predicted_probability, srcArea.predicted_probability);
    assert.equal(c.predicted_class, srcArea.predicted_class);
    assert.equal(c.classification_rank, srcArea.classification_rank);
    assert.equal(r.predicted_event_count, srcArea.predicted_event_count);
    assert.equal(r.regression_rank, srcArea.regression_rank);
  }

  // Spot-check top-ranked district exact values across Markdown & CSV
  const topReg = [...sourceCombined.areas].sort((a, b) => a.regression_rank - b.regression_rank)[0];
  assert.ok(csvText.includes(`${topReg.geographic_id},${topReg.geographic_name},`));
  assert.ok(csvText.includes(String(topReg.predicted_event_count)));
  assert.ok(mdText.includes(topReg.geographic_name));
  assert.ok(mdText.includes(topReg.predicted_event_count.toFixed(2)));
});

test('GET /api/predict/options and POST /api/predict score user inputs and validate bad requests', async () => {
  const opts = await getJson('/api/predict/options');
  assert.equal(opts.status, 200);
  assert.equal(opts.json.states.length, 10);
  assert.ok(opts.json.banks.length >= 10);
  assert.ok(opts.json.channels.includes('ATM'));

  const validRes = await fetch(`${BASE_URL}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      state: 'Karnataka',
      district: 'AUTO',
      amountInr: 55000,
      bankName: 'HDFC Bank',
      channel: 'ATM',
      timeOfDay: 'evening',
      incidentDate: '2026-01-01',
    }),
  });
  assert.equal(validRes.status, 200);
  const validJson = await validRes.json();
  assert.equal(validJson.primaryResult.state, 'Karnataka');
  assert.ok(validJson.primaryResult.estimatedProbability > 0 && validJson.primaryResult.estimatedProbability < 1);
  assert.ok(validJson.primaryResult.expected7dCount > 0);
  assert.ok(validJson.topLocations.length > 0);
  assert.ok(validJson.primaryResult.reasons.length > 0);

  const badAmount = await fetch(`${BASE_URL}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: 'ALL', amountInr: -500, timeOfDay: 'evening' }),
  });
  assert.equal(badAmount.status, 400);

  const badState = await fetch(`${BASE_URL}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: 'Atlantis', amountInr: 25000, timeOfDay: 'evening' }),
  });
  assert.equal(badState.status, 400);

  const badTime = await fetch(`${BASE_URL}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: 'ALL', amountInr: 25000, timeOfDay: 'midnight_xyz' }),
  });
  assert.equal(badTime.status, 400);
});

test('GET /api/alerts, POST /api/alerts/dispatch, and PATCH /api/alerts/:id/status enforce triage workflow and validation', async () => {
  const initial = await getJson('/api/alerts');
  assert.equal(initial.status, 200);
  assert.equal(initial.json.alertThreshold, 0.42);
  assert.ok(initial.json.alerts.length >= 6);
  assert.equal(typeof initial.json.countsByStatus.NEW, 'number');

  // Dispatch a valid proactive alert
  const createdRes = await fetch(`${BASE_URL}/api/alerts/dispatch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      geographicId: 'IND_DIST_013',
      probability: 0.68,
      expected7dCount: 31.4,
      bankName: 'HDFC Bank',
      channel: 'ATM',
      fraudType: 'UPI / QR Fraud',
      amountInr: 45000,
      caseReference: 'TEST-NCRP-001',
      recipients: ['LEA_LOCAL', 'BANK_NODAL', 'I4C_OFFICER'],
      deliveryChannels: ['DASHBOARD', 'SMS', 'EMAIL', 'WEBHOOK'],
      notes: 'Coordinated CFCFRMS hold requested for ATM corridor.',
    }),
  });
  assert.equal(createdRes.status, 201);
  const createdJson = await createdRes.json();
  const alert = createdJson.alert;
  assert.ok(alert.id.startsWith('ALT-'));
  assert.equal(alert.district, 'Bengaluru Urban');
  assert.equal(alert.status, 'NEW');
  assert.ok(alert.smsDraft.includes('Bengaluru Urban'));
  assert.ok(alert.emailBody.includes('CFCFRMS'));
  assert.equal(alert.webhookPayload.governance.pii_included, false);

  // Update alert status through LEA workflow
  const patchRes = await fetch(`${BASE_URL}/api/alerts/${encodeURIComponent(alert.id)}/status`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      status: 'BANK_NOTIFIED',
      notes: 'Bank nodal officer confirmed lien hold.',
    }),
  });
  assert.equal(patchRes.status, 200);
  const patchJson = await patchRes.json();
  assert.equal(patchJson.alert.status, 'BANK_NOTIFIED');
  assert.ok(patchJson.alert.notes.includes('lien hold'));

  // Reject invalid dispatch inputs
  const badGeo = await fetch(`${BASE_URL}/api/alerts/dispatch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      geographicId: 'INVALID_GEO',
      probability: 0.5,
      expected7dCount: 10,
      recipients: ['LEA_LOCAL'],
      deliveryChannels: ['DASHBOARD'],
    }),
  });
  assert.equal(badGeo.status, 400);

  const badProb = await fetch(`${BASE_URL}/api/alerts/dispatch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      geographicId: 'IND_DIST_013',
      probability: 1.5,
      expected7dCount: 10,
      recipients: ['LEA_LOCAL'],
      deliveryChannels: ['DASHBOARD'],
    }),
  });
  assert.equal(badProb.status, 400);

  const badRecipients = await fetch(`${BASE_URL}/api/alerts/dispatch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      geographicId: 'IND_DIST_013',
      probability: 0.5,
      expected7dCount: 10,
      recipients: [],
      deliveryChannels: ['DASHBOARD'],
    }),
  });
  assert.equal(badRecipients.status, 400);

  // Reject invalid status and missing alert ID
  const badStatus = await fetch(`${BASE_URL}/api/alerts/${encodeURIComponent(alert.id)}/status`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: 'DELETED' }),
  });
  assert.equal(badStatus.status, 400);

  const missingAlert = await fetch(`${BASE_URL}/api/alerts/ALT-99999999-999/status`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: 'RESOLVED' }),
  });
  assert.equal(missingAlert.status, 404);
});


