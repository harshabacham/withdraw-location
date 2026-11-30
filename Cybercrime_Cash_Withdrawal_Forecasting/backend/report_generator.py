"""
report_generator.py — ReportLab PDF Actionable-Intelligence Report Generator (Phase 7)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Generates structured, multi-section government/intelligence PDF reports containing all
12 required sections grounded strictly in verified Phase 5 & Phase 6 artifacts:
  1. Project title
  2. Report generation date (UTC)
  3. Selected geographic area & date range
  4. Dataset information and source
  5. Historical activity summary
  6. Classification forecast
  7. Regression forecast
  8. Model evaluation summary
  9. Important features (SHAP / permutation)
 10. Geographic visualizations (embedded verified Phase 6 PNGs when available)
 11. Limitations and uncertainty
 12. Exact verbatim responsible-use disclaimer
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.data_loader import (
    DATASET_DISCLOSURE,
    RESPONSIBLE_USE_DISCLAIMER,
    ArtifactStore,
)
from backend.schemas import ReportGenerateRequest


def _styled_table(data: List[List[str]], col_widths: Optional[List[float]] = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.2),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    return tbl


class IntelligenceReportService:
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        self.reports_dir = store.reports_dir
        self.index_path = self.reports_dir / "reports_index.json"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> List[Dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_index(self, entries: List[Dict[str, Any]]) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

    def list_reports(self) -> List[Dict[str, Any]]:
        entries = self._load_index()
        valid: List[Dict[str, Any]] = []
        for entry in entries:
            fname = entry.get("filename", "")
            if fname and (self.reports_dir / fname).exists():
                valid.append(entry)
        return sorted(valid, key=lambda x: x.get("generated_at_utc", ""), reverse=True)

    def resolve_report_pdf(self, report_id: str) -> Optional[Path]:
        """Safely resolve a report PDF strictly confined inside reports_dir."""
        entries = self._load_index()
        match = next((e for e in entries if e.get("report_id") == report_id), None)
        if not match:
            return None
        fname = Path(match["filename"]).name
        candidate = (self.reports_dir / fname).resolve()
        base = self.reports_dir.resolve()
        if not candidate.is_relative_to(base):
            return None
        if not candidate.exists():
            return None
        return candidate

    def generate_pdf_report(self, req: ReportGenerateRequest) -> Dict[str, Any]:
        combined, err = self.store.load_combined_forecasts()
        if combined is None or combined.empty:
            raise FileNotFoundError(err or "Phase 6 combined forecast artifact is missing.")

        if req.geographic_id != "ALL":
            area_df = combined[combined["geographic_id"].str.upper() == req.geographic_id]
            if area_df.empty:
                raise KeyError(f"Unknown geographic_id: {req.geographic_id}")
            area_name = f"{area_df.iloc[0]['geographic_name']}, {area_df.iloc[0]['state']}"
            scope_label = f"{area_name} ({req.geographic_id})"
        else:
            area_df = combined
            area_name = "All Supported Districts (40 Districts, 10 States)"
            scope_label = "National Prototype Scope — 40 Indian Districts across 10 States"

        hist_data = self.store.get_historical_activity(
            geographic_id=None if req.geographic_id == "ALL" else req.geographic_id,
            start_date=req.start_date,
            end_date=req.end_date,
        )
        perf_data = self.store.get_model_performance()
        fi_data = self.store.get_feature_importance()
        unc_json, _ = self.store._read_json(self.store.p6 / "validation" / "uncertainty_report.json")

        now_utc = datetime.now(timezone.utc)
        ts_compact = now_utc.strftime("%Y%m%dT%H%M%SZ")
        suffix = secrets.token_hex(3).upper()
        report_id = f"RPT-SIH26184-{ts_compact}-{suffix}"
        filename = f"{report_id}.pdf"
        out_path = (self.reports_dir / filename).resolve()
        assert out_path.is_relative_to(self.reports_dir.resolve())

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "TitleCustom",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#0F172A"),
            alignment=0,
            spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "SubCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
        )
        h2_style = ParagraphStyle(
            "H2Custom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=11,
            spaceAfter=5,
        )
        body_style = ParagraphStyle(
            "BodyCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=12.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        )
        disclaimer_style = ParagraphStyle(
            "DisclaimerCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.6,
            leading=12.5,
            textColor=colors.HexColor("#7F1D1D"),
            backColor=colors.HexColor("#FEF2F2"),
            borderColor=colors.HexColor("#FCA5A5"),
            borderWidth=0.75,
            borderPadding=7,
            spaceBefore=6,
            spaceAfter=6,
        )

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=1.8 * cm,
            rightMargin=1.8 * cm,
            topMargin=1.8 * cm,
            bottomMargin=1.8 * cm,
            title=f"SIH26184 Intelligence Report - {report_id}",
            author="SIH26184 Cybercrime Cash-Withdrawal Location Forecasting Prototype",
        )

        story: List[Any] = []

        # 1 & 2 & 3. Title, Date, Geographic Scope
        story.append(Paragraph("Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)", title_style))
        story.append(
            Paragraph(
                f"Analytical Intelligence Brief ({req.report_type.title()} Mode)  |  Report ID: {report_id}<br/>"
                f"Generated (UTC): {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
                f"Selected Geographic Scope: {scope_label}<br/>"
                f"Historical Filter Window: {req.start_date.isoformat()} to {req.end_date.isoformat()}  |  "
                f"Prospective Forecast Window: {combined['forecast_start_date'].iloc[0]} to {combined['forecast_end_date'].iloc[0]} (7 Days)",
                subtitle_style,
            )
        )

        # 4. Dataset Information & Source
        story.append(Paragraph("1. Dataset Information & Provenance", h2_style))
        story.append(Paragraph(DATASET_DISCLOSURE, body_style))
        story.append(
            Paragraph(
                "Geographic Granularity: Administrative District Centroids (NOT ATM terminals, bank branches, or streets). "
                "Records distinguish reported withdrawal/transaction geography from field-verified physical cash-withdrawal locations "
                "(verified locations are NOT present in this prototype dataset).",
                body_style,
            )
        )

        # 5. Historical Activity Summary
        if req.report_type in ("historical", "comprehensive"):
            story.append(Paragraph("2. Historical Reported Activity Summary", h2_style))
            total_ev = hist_data.get("total_observed_events_in_scope", 0)
            n_weeks_win = len(hist_data.get("weekly_series", []))
            story.append(
                Paragraph(
                    f"Within the selected window ({req.start_date.isoformat()} to {req.end_date.isoformat()}), "
                    f"the dataset records <b>{total_ev:,}</b> reported withdrawal-related events across "
                    f"<b>{hist_data.get('total_filtered_districts', len(area_df))}</b> district(s) spanning "
                    f"<b>{n_weeks_win}</b> observed week(s).",
                    body_style,
                )
            )
            hist_rows = [["District (State)", "Total Observed (2024-25)", "Weekly Avg", "Recent 4w Avg", "Last 7d (Display)", "Top Bank"]]
            for _, r in area_df.sort_values("observed_historical_rank").head(10).iterrows():
                hist_rows.append([
                    f"{r['geographic_name']} ({r['state']})",
                    f"{int(r['observed_total_withdrawal_events']):,}",
                    f"{float(r['observed_weekly_avg_events']):.2f}",
                    f"{float(r['observed_recent_4w_weekly_avg']):.2f}",
                    str(r.get("observed_last_7d_display", r.get("observed_last_7d_events", "N/A"))),
                    str(r.get("top_bank_name", "N/A")),
                ])
            story.append(_styled_table(hist_rows, col_widths=[4.6 * cm, 2.7 * cm, 2.0 * cm, 2.3 * cm, 2.4 * cm, 3.4 * cm]))
            story.append(Spacer(1, 6))

        # 6 & 7. Classification & Regression Forecasts (Strictly Separate!)
        if req.report_type in ("forecast", "comprehensive"):
            story.append(Paragraph("3. Supervised Classification Forecast (High vs. Low Activity)", h2_style))
            story.append(
                Paragraph(
                    f"Frozen Model: <b>{combined['classification_model_name'].iloc[0]}</b> | "
                    f"Frozen Validation Threshold: <b>{float(combined['decision_threshold'].iloc[0]):.2f}</b> | "
                    f"High-Activity Target Definition: >= {int(combined['high_activity_count_threshold_tau'].iloc[0])} reported events/7d. "
                    f"Flagged High Activity in scope: <b>{int((area_df['predicted_class'] == 1).sum())} / {len(area_df)}</b> district(s). "
                    "Probabilities represent model scores, NOT guaranteed calibrated certainty or proof of criminal activity.",
                    body_style,
                )
            )
            cls_rows = [["Cls Rank", "Geo ID", "District (State)", "Forecast Window", "Class", "Predicted Prob", "Threshold"]]
            for _, r in area_df.sort_values("classification_rank").head(10).iterrows():
                cls_rows.append([
                    f"#{int(r['classification_rank'])}",
                    str(r["geographic_id"]),
                    f"{r['geographic_name']} ({r['state']})",
                    f"{r['forecast_start_date']}..{r['forecast_end_date']}",
                    "High (1)" if int(r["predicted_class"]) == 1 else "Low (0)",
                    f"{float(r['predicted_probability']):.4f}",
                    f"{float(r['decision_threshold']):.2f}",
                ])
            story.append(_styled_table(cls_rows, col_widths=[1.6 * cm, 2.4 * cm, 4.4 * cm, 3.6 * cm, 1.8 * cm, 2.1 * cm, 1.5 * cm]))
            story.append(Spacer(1, 6))

            story.append(Paragraph("4. Supervised Regression Forecast (Expected 7-Day Event Count)", h2_style))
            story.append(
                Paragraph(
                    f"Frozen Model: <b>{combined['regression_model_name'].iloc[0]}</b> | "
                    f"Predicted 7-Day Total in Scope: <b>{float(area_df['predicted_event_count'].sum()):.2f}</b> estimated reported events. "
                    "Values below preserve raw continuous model estimates alongside Validation-calibrated split-conformal prediction intervals. "
                    "Regression outputs remain strictly separate from classification scores (no arbitrary composite risk index).",
                    body_style,
                )
            )
            reg_rows = [["Reg Rank", "Geo ID", "District (State)", "Predicted 7d Count", "80% Conformal CI", "90% Conformal CI"]]
            for _, r in area_df.sort_values("regression_rank").head(10).iterrows():
                reg_rows.append([
                    f"#{int(r['regression_rank'])}",
                    str(r["geographic_id"]),
                    f"{r['geographic_name']} ({r['state']})",
                    f"{float(r['predicted_event_count']):.4f}",
                    f"[{float(r['reg_conformal_80_lower']):.2f}, {float(r['reg_conformal_80_upper']):.2f}]",
                    f"[{float(r['reg_conformal_90_lower']):.2f}, {float(r['reg_conformal_90_upper']):.2f}]",
                ])
            story.append(_styled_table(reg_rows, col_widths=[1.7 * cm, 2.5 * cm, 4.9 * cm, 2.9 * cm, 2.7 * cm, 2.7 * cm]))
            story.append(Spacer(1, 6))

        # 8. Model Evaluation Summary
        story.append(Paragraph("5. Phase 5 Frozen Model Evaluation Summary (Locked Test, n = 600)", h2_style))
        if perf_data.get("available"):
            cm_test = perf_data["selected_models"]["classification"]["test_metrics"]
            rm_test = perf_data["selected_models"]["regression"]["test_metrics"]
            eval_rows = [
                ["Task", "Selected Final Model", "Primary Metrics (Locked Test: 2025-09-14 to 2025-12-21)"],
                [
                    "Classification",
                    str(perf_data["selected_models"]["classification"]["model_name"]),
                    f"PR-AUC={cm_test['pr_auc']:.4f} | ROC-AUC={cm_test['roc_auc']:.4f} | F1={cm_test['f1_score']:.4f} | "
                    f"Precision={cm_test['precision']:.4f} | Recall={cm_test['recall']:.4f} | Acc={cm_test['accuracy']:.4f} (th=0.42)",
                ],
                [
                    "Regression",
                    str(perf_data["selected_models"]["regression"]["model_name"]),
                    f"MAE={rm_test['mae']:.4f} | RMSE={rm_test['rmse']:.4f} | MSE={rm_test['mse']:.4f} | "
                    f"R2={rm_test['r2']:.4f} | Top-10 Capture={rm_test['top_10_activity_capture_rate']*100:.2f}% | Negatives=0",
                ],
            ]
            story.append(_styled_table(eval_rows, col_widths=[2.6 * cm, 4.4 * cm, 10.4 * cm]))
        else:
            story.append(Paragraph("Model evaluation metrics artifact is unavailable in this environment.", body_style))

        # 9. Important Features
        story.append(Paragraph("6. Key Influential Model Features (Non-Causal Predictive Signals)", h2_style))
        if fi_data.get("available"):
            top_cls_f = fi_data["classification"]["shap_global_top15"][:5]
            top_reg_f = fi_data["regression"]["shap_global_top15"][:5]
            fi_rows = [["Rank", "Classification Top SHAP Feature (mean |SHAP|)", "Regression Top SHAP Feature (mean |SHAP|)"]]
            for i in range(max(len(top_cls_f), len(top_reg_f))):
                c_txt = f"{top_cls_f[i]['feature']} ({top_cls_f[i]['mean_abs_shap']:.4f})" if i < len(top_cls_f) else "—"
                r_txt = f"{top_reg_f[i]['feature']} ({top_reg_f[i]['mean_abs_shap']:.4f})" if i < len(top_reg_f) else "—"
                fi_rows.append([f"#{i + 1}", c_txt, r_txt])
            story.append(_styled_table(fi_rows, col_widths=[1.4 * cm, 8.0 * cm, 8.0 * cm]))
            story.append(
                Paragraph(
                    "Note: Feature importance quantifies statistical predictive contribution among correlated historical lag features; "
                    "it does NOT establish causal relationships.",
                    body_style,
                )
            )
        else:
            story.append(Paragraph("Feature importance explainability artifacts are unavailable.", body_style))

        # 10. Embedded Phase 6 Visualizations (when available)
        included_charts = False
        if req.include_visualizations:
            chart_candidates = [
                ("Figure A: Observed 7-Day Baselines vs. Prospective Forecast Counts", self.store.p6 / "visualizations" / "05_historical_vs_predicted_counts.png"),
                ("Figure B: Top Predicted Districts with 80% & 90% Conformal Uncertainty Intervals", self.store.p6 / "visualizations" / "06_top_areas_predicted_count_and_uncertainty.png"),
            ]
            existing_charts = [(cap, p) for cap, p in chart_candidates if p.exists()]
            if existing_charts:
                story.append(Paragraph("7. Geographic & Forecast Visualizations (Phase 6 Verified Artifacts)", h2_style))
                for cap, cpath in existing_charts:
                    story.append(Paragraph(cap, body_style))
                    img = RLImage(str(cpath), width=16.6 * cm, height=9.2 * cm, kind="proportional")
                    story.append(img)
                    story.append(Spacer(1, 6))
                included_charts = True

        # 11. Limitations & Uncertainty
        story.append(Paragraph("8. Uncertainty Quantification & Known Limitations", h2_style))
        if unc_json:
            ru = unc_json["regression_uncertainty"]
            cu = unc_json["classification_uncertainty"]
            story.append(
                Paragraph(
                    f"<b>Regression Intervals:</b> Split-conformal half-widths calibrated on Validation (n=680) are "
                    f"+/-{ru['conformal_80_halfwidth_q']:.2f} (80% nominal) and +/-{ru['conformal_90_halfwidth_q']:.2f} (90% nominal). "
                    f"Audited on Locked Test (n=600), empirical coverage is {ru['locked_test_empirical_coverage_80']*100:.1f}% (80% global), "
                    f"{ru['locked_test_stratified_80_coverage']*100:.1f}% (80% regime-stratified), and "
                    f"{ru['locked_test_empirical_coverage_90']*100:.1f}% (90% global), reflecting slight seasonal variance growth.<br/>"
                    f"<b>Classification Calibration:</b> Validation Brier={cu['validation_brier_score']:.4f} (ECE={cu['validation_ece_10bin']:.4f}); "
                    f"Locked Test Brier={cu['locked_test_brier_score']:.4f} (ECE={cu['locked_test_ece_10bin']:.4f}).<br/>"
                    "<b>Key Limitations:</b> (1) Synthetic Indian Prototype Dataset — not real NCRP operational data; "
                    "(2) District administrative centroid precision only (no ATM/branch/street precision, no official district polygon shapefiles); "
                    "(3) Counts reflect reported activity subject to reporting bias; (4) Regularized tree models exhibit conservative shrinkage on extreme surges.",
                    body_style,
                )
            )

        # 12. Mandatory Verbatim Responsible-Use Disclaimer
        story.append(Paragraph("9. Responsible-Use & Governance Disclaimer", h2_style))
        story.append(Paragraph(RESPONSIBLE_USE_DISCLAIMER, disclaimer_style))

        doc.build(story)

        meta = {
            "report_id": report_id,
            "filename": filename,
            "generated_at_utc": now_utc.isoformat(),
            "geographic_id": req.geographic_id,
            "geographic_name": area_name,
            "report_type": req.report_type,
            "start_date": req.start_date.isoformat(),
            "end_date": req.end_date.isoformat(),
            "size_bytes": int(out_path.stat().st_size),
            "download_url": f"/api/reports/download/{report_id}",
            "includes_charts": included_charts,
        }

        entries = self._load_index()
        entries.insert(0, meta)
        self._save_index(entries[:50])
        return meta
