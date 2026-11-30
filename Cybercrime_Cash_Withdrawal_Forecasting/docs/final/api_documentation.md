# REST API Documentation — SIH26184

**Base URL (Local Dev / Production):** `http://127.0.0.1:3000`  
**Implementation:** `/server.ts` (Express 4 TypeScript) + `/src/server/pdfGenerator.ts`  
*(Companion Python FastAPI reference also available in `Cybercrime_Cash_Withdrawal_Forecasting/backend/main.py`.)*

---

## 1. Endpoint Catalog

| Method | Endpoint | Query / Body Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | — | Service status, active `forecastRunId`, `districtsLoaded` (`40`), and `14/14` Phase 6 validation summary. |
| `GET` | `/api/overview` | — | Executive summary KPIs, national totals, model rank agreement, and separate Top-5 Classification & Regression lists. |
| `GET` | `/api/historical-activity` | `state`, `geographic_id`, `start_date` (`YYYY-MM-DD`), `end_date` (`YYYY-MM-DD`) | Filtered monthly historical series and district observed summaries (with `<5` small counts masked to `null`). |
| `GET` | `/api/geographic-analysis` | `state`, `geographic_id` | District centroid coordinates, combined forecast fields, rank comparison metrics, and interactive map URLs. |
| `GET` | `/api/forecasts/classification` | `state`, `predicted_class` (`0`\|`1`), `search`, `sort_by`, `sort_order` (`asc`\|`desc`) | Dedicated classification forecasts (`logistic_regression_tuned`, `th=0.42`, `tau=13`) strictly separated from regression counts. |
| `GET` | `/api/forecasts/regression` | `state`, `search`, `sort_by`, `sort_order` (`asc`\|`desc`) | Dedicated regression forecasts (`xgboost_regressor_tuned`) with 80% and 90% split-conformal intervals. |
| `GET` | `/api/model-performance` | — | Phase 4 & 5 classification/regression comparison tables, Locked Test ROC/PR curves, confusion matrix, uncertainty & backtest audit. |
| `GET` | `/api/feature-importance` | — | Multi-model permutation consensus and LinearExplainer/TreeExplainer SHAP global & local explanations. |
| `GET` | `/api/about` | — | Project provenance, explicit synthetic disclosure, Chicago stress-test info, and responsible-use principles. |
| `GET` | `/api/dashboard/bundle` | — | Full read-only SPA hydration bundle (with small-count JSON privacy masking applied). |
| `GET` | `/api/districts/:id/series` | Path `:id` matching `^IND_DIST_\d{3}$` | 104-week historical weekly series + prospective 7-day forecast & conformal intervals for one district. |
| `GET` | `/api/reports/intelligence` | `state`, `priorityOnly`, `includeDisagreements`, `format` (`json`\|`markdown`\|`csv`\|`pdf`), `download` | Generates live structured intelligence reports or downloadable binary PDF 1.4, CSV, Markdown, or JSON files. |
| `POST` | `/api/reports/generate` | JSON body `{ state?, priorityOnly?, includeDisagreements?, format? }` | Programmatic report generation endpoint returning downloadable PDF, CSV, Markdown, or JSON intelligence packages. |
| `GET` | `/api/assets/map/:type` | `:type` in `{folium, plotly}` | Serves verified Phase 6 interactive HTML maps with strict allowlist & `path.resolve` confinement. |
| `GET` | `/api/assets/chart/:phase/:filename` | `:phase` in `{phase_3, phase_6}`, `:filename` matching `^[a-zA-Z0-9._-]+\.png$` | Serves verified static PNG figures with strict filename regex & base-directory boundary checks. |

---

## 2. Error Handling, Validation & Security Contract

- **`400 Bad Request`:** Returned for invalid `geographic_id`, unknown `state`, invalid ISO dates or `start_date > end_date`, invalid `predicted_class`, unsupported `sort_by` / `sort_order` / `format`, malformed JSON bodies, invalid map/chart types, or path-traversal attempts.
- **`404 Not Found`:** Returned for unknown valid-format district IDs (`IND_DIST_999`), missing chart files, and unknown `/api/*` paths (JSON 404 rather than SPA HTML).
- **`500 Internal Server Error`:** Returns a generic safe message (`Failed to load verified analytical artifacts.`) without leaking server filesystem paths or stack traces.
- **Privacy & Export Safety:**
  - `observed_last_7d_events` is masked to `null` in all JSON responses when `small_count_flag_last_7d === true` (`observed_last_7d_display = "<5 (suppressed)"`).
  - CSV exports neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r` prefixed with `'`).
  - PDF 1.4 exports escape PDF string delimiters (`\`, `(`, `)`) and include mandatory dataset & responsible-use disclaimers.
