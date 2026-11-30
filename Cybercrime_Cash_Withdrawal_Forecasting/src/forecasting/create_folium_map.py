"""
create_folium_map.py — Interactive Multi-Layer Geographic Forecast Map (Folium HTML)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Generates outputs/phase_6/maps/india_cybercrime_forecast_folium_map.html with:
- 4 toggleable FeatureGroup layers clearly separating OBSERVED vs PREDICTED data:
  1. [PREDICTED] Regression 7-Day Withdrawal Count Forecast (Orange-Red Proportional Circles)
  2. [PREDICTED] Classification High-Activity Probability (Teal-Purple Probability Rings)
  3. [PREDICTED] Top-10 Priority Districts (Regression & Classification Highlight Markers)
  4. [OBSERVED] Historical Weekly Average Activity 2024–2025 (Steel-Blue Square/Circle Markers)
- Rich, structured popups showing all 10 required analytical & governance fields.
- Persistent Legend + Data Source / Anti-Overclaiming Disclosure Banner.
- Zero PII, zero fabricated district polygons, district-centroid granularity explicitly stated.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict

import folium
import numpy as np
import pandas as pd

from src.forecasting.forecast_metadata import (
    FORECAST_CUTOFF_DATE,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    OUTPUTS_P6_DIR,
)


def _color_regression(val: float) -> str:
    if val >= 15.0:
        return "#991b1b"  # Deep crimson
    if val >= 13.0:
        return "#dc2626"  # Alert red (>= tau=13)
    if val >= 10.0:
        return "#ea580c"  # Vivid orange
    if val >= 7.0:
        return "#f59e0b"  # Amber
    return "#fde047"      # Soft yellow


def _color_probability(prob: float) -> str:
    if prob >= 0.70:
        return "#581c87"  # Deep violet
    if prob >= 0.42:
        return "#9333ea"  # Purple (>= decision threshold 0.42)
    if prob >= 0.25:
        return "#0d9488"  # Teal
    return "#5eead4"      # Light aqua


def _color_observed(weekly_avg: float) -> str:
    if weekly_avg >= 14.0:
        return "#1e3a8a"  # Navy
    if weekly_avg >= 10.0:
        return "#2563eb"  # Royal blue
    if weekly_avg >= 7.0:
        return "#60a5fa"  # Sky blue
    return "#bae6fd"      # Pale blue


def _build_popup_html(r: pd.Series) -> str:
    cls_badge = (
        '<span style="background:#dc2626;color:#fff;padding:2px 6px;border-radius:4px;font-weight:700;">HIGH ACTIVITY (1)</span>'
        if int(r["predicted_class"]) == 1
        else '<span style="background:#0f766e;color:#fff;padding:2px 6px;border-radius:4px;font-weight:700;">LOW/NORMAL (0)</span>'
    )
    disagree_note = (
        f'<div style="margin-top:6px;padding:5px;background:#fef3c7;border-left:3px solid #d97706;font-size:11px;">'
        f'<b>Model Comparison Note:</b> {html.escape(str(r["agreement_category"]))} '
        f'(Cls Rank #{int(r["classification_rank"])} vs Reg Rank #{int(r["regression_rank"])})</div>'
        if bool(r["disagreement_flag"])
        else f'<div style="margin-top:6px;font-size:11px;color:#334155;"><b>Model Alignment:</b> {html.escape(str(r["agreement_category"]))}</div>'
    )

    return f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; width: 320px; font-size: 12px; line-height: 1.4; color: #0f172a;">
      <div style="border-bottom: 2px solid #0f172a; padding-bottom: 6px; margin-bottom: 8px;">
        <div style="font-size: 15px; font-weight: 700;">{html.escape(str(r['geographic_name']))}, {html.escape(str(r['state']))}</div>
        <div style="font-size: 11px; color: #475569;">ID: {html.escape(str(r['geographic_id']))} | Unit: District Centroid (NOT ATM/Street)</div>
      </div>

      <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:7px;margin-bottom:8px;">
        <div style="font-size:11px;font-weight:700;color:#b91c1c;text-transform:uppercase;margin-bottom:4px;">
          Predicted Forecast ({FORECAST_START_DATE} to {FORECAST_END_DATE})
        </div>
        <div><b>Classification:</b> {cls_badge}</div>
        <div><b>Predicted Probability:</b> <b>{float(r['predicted_probability']):.4f}</b> (Threshold: {float(r['decision_threshold']):.2f} | Cls Rank: <b>#{int(r['classification_rank'])}/40</b>)</div>
        <div><b>Predicted 7d Count:</b> <b>{float(r['predicted_event_count']):.2f}</b> events (Display: ~{int(r['predicted_event_count_rounded_display'])} | Reg Rank: <b>#{int(r['regression_rank'])}/40</b>)</div>
        <div><b>80% Conformal Interval:</b> [{float(r['reg_conformal_80_lower']):.2f}, {float(r['reg_conformal_80_upper']):.2f}] events</div>
        <div><b>90% Conformal Interval:</b> [{float(r['reg_conformal_90_lower']):.2f}, {float(r['reg_conformal_90_upper']):.2f}] events</div>
      </div>

      <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:6px;padding:7px;margin-bottom:6px;">
        <div style="font-size:11px;font-weight:700;color:#1d4ed8;text-transform:uppercase;margin-bottom:4px;">
          Observed Historical Baseline (2024–2025)
        </div>
        <div><b>Total Observed Withdrawals:</b> {int(r['observed_total_withdrawal_events']):,} (Hist Rank #{int(r['observed_historical_rank'])}/40)</div>
        <div><b>Historical Weekly Avg:</b> {float(r['observed_weekly_avg_events']):.2f}/7d | <b>Recent 4w Avg:</b> {float(r['observed_recent_4w_weekly_avg']):.2f}/7d</div>
        <div><b>Last Observed 7d:</b> {html.escape(str(r['observed_last_7d_display']))} | <b>Trend:</b> {html.escape(str(r['observed_recent_trend_category']))}</div>
        <div><b>Top Reported Bank:</b> {html.escape(str(r['top_bank_name']))} ({float(r['observed_top_bank_share'])*100:.1f}%) | <b>Median Amt:</b> &#8377;{float(r['observed_median_amount_inr']):,.0f}</div>
      </div>

      {disagree_note}

      <div style="margin-top:6px;padding-top:5px;border-top:1px solid #e2e8f0;font-size:10.5px;color:#475569;">
        <b>Models:</b> {html.escape(str(r['classification_model_name']))} &amp; {html.escape(str(r['regression_model_name']))}<br/>
        <b>Uncertainty Note:</b> {html.escape(str(r['cls_uncertainty_note']))}<br/>
        <b>Disclaimer:</b> Synthetic Indian Prototype Dataset (district-level reported activity). Analytical forecast only — NOT verified withdrawal locations or proof of crime.
      </div>
    </div>
    """


def build_folium_forecast_map(combined_df: pd.DataFrame) -> Path:
    out_dir = OUTPUTS_P6_DIR / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "india_cybercrime_forecast_folium_map.html"

    # Center on India using free OpenStreetMap tiles (no API key required)
    m = folium.Map(
        location=[22.9734, 78.6569],
        zoom_start=5,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Layer 1: [PREDICTED] Regression 7-Day Withdrawal Count Forecast (default ON)
    fg_reg = folium.FeatureGroup(
        name="PREDICTED: 7-Day Expected Withdrawal Count (XGBoost Regressor)",
        show=True,
    )
    # Layer 2: [PREDICTED] Classification High-Activity Probability (toggleable)
    fg_cls = folium.FeatureGroup(
        name="PREDICTED: High-Activity Probability (Logistic Regression, th=0.42)",
        show=False,
    )
    # Layer 3: [PREDICTED] Top-10 Priority Districts Highlight (default ON)
    fg_top10 = folium.FeatureGroup(
        name="PREDICTED: Top-10 Ranked Districts (Reg & Cls Priority Markers)",
        show=True,
    )
    # Layer 4: [OBSERVED] Historical Weekly Average Activity (toggleable, distinct blue style)
    fg_obs = folium.FeatureGroup(
        name="OBSERVED (2024-2025): Historical Weekly Average Activity",
        show=False,
    )

    for _, r in combined_df.iterrows():
        lat, lon = float(r["latitude"]), float(r["longitude"])
        popup_obj = folium.Popup(_build_popup_html(r), max_width=360)

        pred_cnt = float(r["predicted_event_count"])
        pred_prob = float(r["predicted_probability"])
        obs_wk = float(r["observed_weekly_avg_events"])
        reg_rk = int(r["regression_rank"])
        cls_rk = int(r["classification_rank"])

        # Layer 1: Regression proportional circle (warm crimson-orange-amber palette)
        reg_radius = float(np.clip(5.0 + pred_cnt * 0.95, 6.0, 26.0))
        folium.CircleMarker(
            location=[lat, lon],
            radius=reg_radius,
            color="#450a0a" if pred_cnt >= 13.0 else "#7c2d12",
            weight=2.0 if pred_cnt >= 13.0 else 1.2,
            fill=True,
            fill_color=_color_regression(pred_cnt),
            fill_opacity=0.78,
            popup=popup_obj,
            tooltip=(
                f"[PREDICTED REG #{reg_rk}] {r['geographic_name']} ({r['state']}): "
                f"{pred_cnt:.2f} events/7d (80% CI: {r['reg_conformal_80_lower']:.1f}-{r['reg_conformal_80_upper']:.1f})"
            ),
        ).add_to(fg_reg)

        # Layer 2: Classification probability circle (violet-teal palette, dashed ring style)
        cls_radius = float(np.clip(6.0 + pred_prob * 18.0, 6.0, 24.0))
        folium.CircleMarker(
            location=[lat, lon],
            radius=cls_radius,
            color="#3b0764" if int(r["predicted_class"]) == 1 else "#115e59",
            weight=2.4 if int(r["predicted_class"]) == 1 else 1.2,
            fill=True,
            fill_color=_color_probability(pred_prob),
            fill_opacity=0.75,
            popup=folium.Popup(_build_popup_html(r), max_width=360),
            tooltip=(
                f"[PREDICTED CLS #{cls_rk}] {r['geographic_name']} ({r['state']}): "
                f"P(High)={pred_prob:.3f} -> {'HIGH (1)' if int(r['predicted_class']) == 1 else 'LOW (0)'}"
            ),
        ).add_to(fg_cls)

        # Layer 3: Top-10 Priority Rank Numbered Badges (either Reg Top-10 or Cls Top-10)
        if reg_rk <= 10 or cls_rk <= 10:
            if reg_rk <= 10 and cls_rk <= 10:
                badge_bg = "#991b1b"
                badge_txt = f"R{reg_rk}/C{cls_rk}"
            elif reg_rk <= 10:
                badge_bg = "#d97706"
                badge_txt = f"R{reg_rk}"
            else:
                badge_bg = "#7e22ce"
                badge_txt = f"C{cls_rk}"

            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(_build_popup_html(r), max_width=360),
                tooltip=f"Priority District: {r['geographic_name']} (Reg #{reg_rk}, Cls #{cls_rk})",
                icon=folium.DivIcon(
                    html=(
                        f'<div style="font-family:sans-serif;font-size:9px;font-weight:700;'
                        f'color:#ffffff;background:{badge_bg};border:1.5px solid #ffffff;'
                        f'border-radius:10px;padding:1px 5px;white-space:nowrap;'
                        f'box-shadow:0 1px 4px rgba(0,0,0,0.45);transform:translate(-50%,-115%);">'
                        f'{badge_txt}</div>'
                    )
                ),
            ).add_to(fg_top10)

        # Layer 4: Observed Historical Weekly Avg (cool steel-blue palette, distinct from warm forecast layers)
        obs_radius = float(np.clip(5.0 + obs_wk * 0.95, 6.0, 26.0))
        folium.CircleMarker(
            location=[lat, lon],
            radius=obs_radius,
            color="#1e3a8a",
            weight=1.5,
            fill=True,
            fill_color=_color_observed(obs_wk),
            fill_opacity=0.72,
            popup=folium.Popup(_build_popup_html(r), max_width=360),
            tooltip=(
                f"[OBSERVED HIST #{int(r['observed_historical_rank'])}] {r['geographic_name']} ({r['state']}): "
                f"{obs_wk:.2f} avg/wk ({int(r['observed_total_withdrawal_events']):,} total 2024-2025)"
            ),
        ).add_to(fg_obs)

    fg_reg.add_to(m)
    fg_cls.add_to(m)
    fg_top10.add_to(m)
    fg_obs.add_to(m)

    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    # Persistent Title Banner & Legend / Governance Disclosure Overlay
    header_html = f"""
    <div style="position:fixed;top:10px;left:50px;z-index:9999;background:rgba(15,23,42,0.93);
                color:#f8fafc;padding:10px 14px;border-radius:8px;max-width:470px;
                font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                box-shadow:0 4px 12px rgba(0,0,0,0.3);">
      <div style="font-size:14px;font-weight:700;letter-spacing:0.2px;">
        SIH26184 — Cybercrime Reported Cash-Withdrawal Geographic Forecast
      </div>
      <div style="font-size:11px;color:#cbd5e1;margin-top:3px;">
        <b>Granularity:</b> District Centroids (40 Districts, 10 States) | <b>Cutoff:</b> {FORECAST_CUTOFF_DATE} |
        <b>Forecast Window:</b> {FORECAST_START_DATE} to {FORECAST_END_DATE} (7d)
      </div>
      <div style="font-size:10px;color:#fde68a;margin-top:4px;">
        Synthetic Indian Prototype Dataset. Analytical model forecasts of reported activity ONLY —
        NOT ATM/street precision, NOT verified locations, NOT proof of criminal activity.
      </div>
    </div>
    """

    legend_html = """
    <div style="position:fixed;bottom:22px;left:14px;z-index:9999;background:rgba(255,255,255,0.95);
                border:1px solid #cbd5e1;border-radius:8px;padding:10px 12px;width:275px;
                font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;font-size:11px;
                box-shadow:0 3px 10px rgba(0,0,0,0.2);color:#0f172a;">
      <div style="font-weight:700;font-size:12px;margin-bottom:6px;border-bottom:1px solid #e2e8f0;padding-bottom:3px;">
        Map Legend (Observed vs. Predicted)
      </div>
      <div style="font-weight:700;color:#991b1b;margin-bottom:2px;">PREDICTED: 7d Withdrawal Count (Reg)</div>
      <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#991b1b;margin-right:6px;"></span>&ge; 15.0 events/7d &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#dc2626;margin-right:6px;"></span>13.0–14.9 (&ge;&tau;)</div>
      <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ea580c;margin-right:6px;"></span>10.0–12.9 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#f59e0b;margin-right:6px;"></span>7.0–9.9 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#fde047;border:1px solid #999;margin-right:4px;"></span>&lt;7.0</div>

      <div style="font-weight:700;color:#581c87;margin-top:6px;margin-bottom:2px;">PREDICTED: High-Activity Prob (Cls, th=0.42)</div>
      <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#581c87;margin-right:5px;"></span>&ge;0.70 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#9333ea;margin-right:5px;"></span>0.42–0.69 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#0d9488;margin-right:5px;"></span>&lt;0.42</div>

      <div style="font-weight:700;color:#1e3a8a;margin-top:6px;margin-bottom:2px;">OBSERVED: Historical Weekly Avg (2024–25)</div>
      <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#1e3a8a;margin-right:5px;"></span>&ge;14 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#2563eb;margin-right:5px;"></span>10–13.9 &nbsp;
           <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#60a5fa;margin-right:5px;"></span>&lt;10</div>

      <div style="margin-top:6px;font-size:10px;color:#475569;">
        Badges: <b>R#</b> = Regression Rank, <b>C#</b> = Classification Rank. Click any circle for full uncertainty &amp; historical context.
      </div>
    </div>
    """

    m.get_root().html.add_child(folium.Element(header_html))
    m.get_root().html.add_child(folium.Element(legend_html))
    m.save(str(out_path))
    return out_path
