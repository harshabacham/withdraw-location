"""
main.py — FastAPI Backend for SIH26184 Web Dashboard & Intelligence Reports (Phase 7)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Endpoints:
  GET  /api/health
  GET  /api/overview
  GET  /api/historical-activity
  GET  /api/geographic-analysis
  GET  /api/forecasts/classification
  GET  /api/forecasts/regression
  GET  /api/model-performance
  GET  /api/feature-importance
  GET  /api/reports
  POST /api/reports/generate
  GET  /api/reports/download/{report_id}
  GET  /api/exports/csv/{dataset_type}
  GET  /api/about
"""

from __future__ import annotations

import io
from datetime import date
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from backend.data_loader import ArtifactStore
from backend.report_generator import IntelligenceReportService
from backend.schemas import GEO_ID_PATTERN, REPORT_ID_PATTERN, ReportGenerateRequest


def create_app(store: Optional[ArtifactStore] = None) -> FastAPI:
    app = FastAPI(
        title="SIH26184 Cybercrime Cash-Withdrawal Forecasting API",
        description=(
            "Read-only analytical forecasting and intelligence report API serving verified "
            "Phase 5 supervised evaluation metrics and Phase 6 district-level forecasts."
        ),
        version="1.0.0",
    )

    # Local-only CORS for standalone dev workflows (same-origin proxy used in port-3000 runtime)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    artifact_store = store or ArtifactStore()
    report_service = IntelligenceReportService(artifact_store)

    def _validate_geo_id_param(geographic_id: Optional[str]) -> Optional[str]:
        if geographic_id is None or geographic_id.strip() == "":
            return None
        cleaned = geographic_id.strip().upper()
        if not GEO_ID_PATTERN.match(cleaned):
            raise HTTPException(
                status_code=400,
                detail="Invalid geographic_id format. Expected 'ALL' or 'IND_DIST_001'..'IND_DIST_040'.",
            )
        return cleaned

    def _validate_date_range(start_date: Optional[date], end_date: Optional[date]) -> None:
        if start_date and end_date and start_date > end_date:
            raise HTTPException(
                status_code=400,
                detail="Invalid date range: start_date must be on or before end_date.",
            )

    @app.get("/api/health")
    def api_health() -> Dict[str, Any]:
        return artifact_store.health_summary()

    @app.get("/api/overview")
    def api_overview() -> Dict[str, Any]:
        return artifact_store.get_overview_payload()

    @app.get("/api/historical-activity")
    def api_historical_activity(
        state: Optional[str] = Query(default=None, max_length=64),
        geographic_id: Optional[str] = Query(default=None, max_length=32),
        start_date: Optional[date] = Query(default=None),
        end_date: Optional[date] = Query(default=None),
    ) -> Dict[str, Any]:
        gid = _validate_geo_id_param(geographic_id)
        _validate_date_range(start_date, end_date)
        return artifact_store.get_historical_activity(
            state=state,
            geographic_id=gid,
            start_date=start_date,
            end_date=end_date,
        )

    @app.get("/api/geographic-analysis")
    def api_geographic_analysis(
        state: Optional[str] = Query(default=None, max_length=64),
        geographic_id: Optional[str] = Query(default=None, max_length=32),
    ) -> Dict[str, Any]:
        gid = _validate_geo_id_param(geographic_id)
        return artifact_store.get_geographic_analysis(state=state, geographic_id=gid)

    @app.get("/api/forecasts/classification")
    def api_classification_forecasts(
        state: Optional[str] = Query(default=None, max_length=64),
        predicted_class: Optional[int] = Query(default=None, ge=0, le=1),
        search: Optional[str] = Query(default=None, max_length=80),
        sort_by: str = Query(default="predicted_probability", max_length=40),
        sort_order: Literal["asc", "desc"] = Query(default="desc"),
    ) -> Dict[str, Any]:
        return artifact_store.get_classification_forecasts(
            state=state,
            predicted_class=predicted_class,
            search=search,
            sort_by=sort_by,
            sort_order=sort_order,
        )

    @app.get("/api/forecasts/regression")
    def api_regression_forecasts(
        state: Optional[str] = Query(default=None, max_length=64),
        search: Optional[str] = Query(default=None, max_length=80),
        sort_by: str = Query(default="predicted_event_count", max_length=40),
        sort_order: Literal["asc", "desc"] = Query(default="desc"),
    ) -> Dict[str, Any]:
        return artifact_store.get_regression_forecasts(
            state=state,
            search=search,
            sort_by=sort_by,
            sort_order=sort_order,
        )

    @app.get("/api/model-performance")
    def api_model_performance() -> Dict[str, Any]:
        return artifact_store.get_model_performance()

    @app.get("/api/feature-importance")
    def api_feature_importance() -> Dict[str, Any]:
        return artifact_store.get_feature_importance()

    @app.get("/api/about")
    def api_about() -> Dict[str, Any]:
        return artifact_store.get_about_payload()

    @app.get("/api/reports")
    def api_list_reports() -> Dict[str, Any]:
        combined, _ = artifact_store.load_combined_forecasts()
        areas = []
        if combined is not None and not combined.empty:
            for _, r in combined.sort_values(["state", "geographic_name"]).iterrows():
                areas.append({
                    "geographic_id": str(r["geographic_id"]),
                    "geographic_name": str(r["geographic_name"]),
                    "state": str(r["state"]),
                })
        return {
            "available": combined is not None and not combined.empty,
            "reports": report_service.list_reports(),
            "supported_areas": areas,
            "available_csv_exports": [
                {"id": "classification", "label": "Classification Forecasts (CSV)", "url": "/api/exports/csv/classification"},
                {"id": "regression", "label": "Regression Count Forecasts (CSV)", "url": "/api/exports/csv/regression"},
                {"id": "combined", "label": "Combined District Forecasts & Uncertainty (CSV)", "url": "/api/exports/csv/combined"},
                {"id": "historical", "label": "Historical District Activity Summary (CSV)", "url": "/api/exports/csv/historical"},
            ],
        }

    @app.post("/api/reports/generate", status_code=201)
    def api_generate_report(payload: ReportGenerateRequest) -> Dict[str, Any]:
        try:
            meta = report_service.generate_pdf_report(payload)
            return {"status": "generated", "report": meta}
        except KeyError:
            raise HTTPException(status_code=404, detail="Selected geographic area was not found.")
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Required Phase 6 forecast artifacts are not available.")
        except Exception:
            raise HTTPException(status_code=500, detail="Unable to generate intelligence report.")

    @app.get("/api/reports/download/{report_id}")
    def api_download_report(report_id: str) -> FileResponse:
        if not REPORT_ID_PATTERN.match(report_id):
            raise HTTPException(status_code=400, detail="Invalid report identifier.")
        pdf_path = report_service.resolve_report_pdf(report_id)
        if pdf_path is None:
            raise HTTPException(status_code=404, detail="Requested report was not found.")
        return FileResponse(
            path=str(pdf_path),
            media_type="application/pdf",
            filename=pdf_path.name,
        )

    @app.get("/api/exports/csv/{dataset_type}")
    def api_export_csv(
        dataset_type: Literal["classification", "regression", "combined", "historical"],
        state: Optional[str] = Query(default=None, max_length=64),
        geographic_id: Optional[str] = Query(default=None, max_length=32),
    ) -> StreamingResponse:
        gid = _validate_geo_id_param(geographic_id)

        if dataset_type == "classification":
            df, err = artifact_store.load_classification_forecasts()
            fname = "sih26184_classification_forecasts.csv"
        elif dataset_type == "regression":
            df, err = artifact_store.load_regression_forecasts()
            fname = "sih26184_regression_forecasts.csv"
        elif dataset_type == "combined":
            df, err = artifact_store.load_combined_forecasts()
            fname = "sih26184_combined_geographic_forecasts.csv"
        else:
            df, err = artifact_store.load_historical_district()
            fname = "sih26184_historical_district_summary.csv"

        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=err or "Requested export dataset is unavailable.")

        filtered = df.copy()
        if state and state.upper() != "ALL" and "state" in filtered.columns:
            filtered = filtered[filtered["state"].str.lower() == state.strip().lower()]
        if gid and gid != "ALL" and "geographic_id" in filtered.columns:
            filtered = filtered[filtered["geographic_id"].str.upper() == gid]

        buf = io.StringIO()
        filtered.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    return app


app = create_app()
