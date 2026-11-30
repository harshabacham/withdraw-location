"""
create_plotly_map.py — Interactive Multi-Layer Geographic Forecast Map (Plotly HTML)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Builds outputs/phase_6/maps/india_cybercrime_forecast_plotly_map.html using Plotly Scattergeo
scoped cleanly to India (renders offline with zero external map tile token dependencies)
with an interactive layer-switcher dropdown distinguishing OBSERVED vs PREDICTED views.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.forecasting.forecast_metadata import (
    FORECAST_CUTOFF_DATE,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    OUTPUTS_P6_DIR,
)


def _hover_text(df: pd.DataFrame) -> list[str]:
    texts = []
    for _, r in df.iterrows():
        cls_txt = "HIGH ACTIVITY (1)" if int(r["predicted_class"]) == 1 else "LOW/NORMAL (0)"
        texts.append(
            f"<b>{r['geographic_name']}, {r['state']}</b> ({r['geographic_id']})<br>"
            f"Unit: District Centroid (NOT ATM/Street)<br>"
            f"──────────────────────────<br>"
            f"<b>PREDICTED ({FORECAST_START_DATE} to {FORECAST_END_DATE})</b><br>"
            f"• Classification: <b>{cls_txt}</b> | P={float(r['predicted_probability']):.4f} (th=0.42, Rank #{int(r['classification_rank'])})<br>"
            f"• Regression Count: <b>{float(r['predicted_event_count']):.2f}</b> events/7d (Rank #{int(r['regression_rank'])})<br>"
            f"• 80% Conformal CI: [{float(r['reg_conformal_80_lower']):.2f}, {float(r['reg_conformal_80_upper']):.2f}]<br>"
            f"• 90% Conformal CI: [{float(r['reg_conformal_90_lower']):.2f}, {float(r['reg_conformal_90_upper']):.2f}]<br>"
            f"──────────────────────────<br>"
            f"<b>OBSERVED (2024–2025 Historical)</b><br>"
            f"• Hist Weekly Avg: {float(r['observed_weekly_avg_events']):.2f}/7d | Recent 4w Avg: {float(r['observed_recent_4w_weekly_avg']):.2f}/7d<br>"
            f"• Total Observed: {int(r['observed_total_withdrawal_events']):,} (Hist Rank #{int(r['observed_historical_rank'])})<br>"
            f"• Trend: {r['observed_recent_trend_category']}<br>"
            f"• Alignment: {r['agreement_category']}<br>"
            f"<i>Models: {r['classification_model_name']} & {r['regression_model_name']}</i>"
        )
    return texts


def build_plotly_forecast_map(combined_df: pd.DataFrame) -> Path:
    out_dir = OUTPUTS_P6_DIR / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "india_cybercrime_forecast_plotly_map.html"

    hovers = _hover_text(combined_df)
    lats = combined_df["latitude"].values
    lons = combined_df["longitude"].values
    labels = combined_df["geographic_name"].values

    # Trace 0: PREDICTED Regression 7-Day Count
    t_reg = go.Scattergeo(
        lat=lats,
        lon=lons,
        text=labels,
        hovertext=hovers,
        hoverinfo="text",
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=9, color="#1e293b"),
        name="PREDICTED: 7d Withdrawal Count",
        visible=True,
        marker=dict(
            size=np.clip(combined_df["predicted_event_count"].values * 1.9, 9, 34),
            color=combined_df["predicted_event_count"].values,
            colorscale="YlOrRd",
            cmin=3.0,
            cmax=max(18.0, float(combined_df["predicted_event_count"].max())),
            colorbar=dict(title="Predicted<br>7d Count", thickness=14, x=1.01),
            line=dict(width=1.2, color="#450a0a"),
            opacity=0.88,
        ),
    )

    # Trace 1: PREDICTED Classification Probability
    t_cls = go.Scattergeo(
        lat=lats,
        lon=lons,
        text=labels,
        hovertext=hovers,
        hoverinfo="text",
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=9, color="#1e293b"),
        name="PREDICTED: High-Activity Probability",
        visible=False,
        marker=dict(
            size=np.clip(10 + combined_df["predicted_probability"].values * 24, 10, 34),
            color=combined_df["predicted_probability"].values,
            colorscale="Viridis",
            cmin=0.0,
            cmax=1.0,
            colorbar=dict(title="Predicted<br>P(High)", thickness=14, x=1.01),
            line=dict(width=1.2, color="#1e1b4b"),
            opacity=0.88,
        ),
    )

    # Trace 2: OBSERVED Historical Weekly Average
    t_obs = go.Scattergeo(
        lat=lats,
        lon=lons,
        text=labels,
        hovertext=hovers,
        hoverinfo="text",
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=9, color="#1e293b"),
        name="OBSERVED: Historical Weekly Avg (2024–25)",
        visible=False,
        marker=dict(
            size=np.clip(combined_df["observed_weekly_avg_events"].values * 1.9, 9, 34),
            color=combined_df["observed_weekly_avg_events"].values,
            colorscale="Blues",
            cmin=3.0,
            cmax=max(20.0, float(combined_df["observed_weekly_avg_events"].max())),
            colorbar=dict(title="Observed<br>Avg/7d", thickness=14, x=1.01),
            line=dict(width=1.2, color="#172554"),
            opacity=0.86,
        ),
    )

    # Trace 3: Forecast vs Recent 4-Week Average Delta (Analytical Shift)
    deltas = combined_df["forecast_minus_recent_4w_avg"].values
    max_abs_d = max(5.0, float(np.max(np.abs(deltas))))
    t_delta = go.Scattergeo(
        lat=lats,
        lon=lons,
        text=labels,
        hovertext=hovers,
        hoverinfo="text",
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=9, color="#1e293b"),
        name="COMPARISON: Forecast Minus Recent 4w Avg",
        visible=False,
        marker=dict(
            size=np.clip(10 + np.abs(deltas) * 2.2, 10, 32),
            color=deltas,
            colorscale="RdBu_r",
            cmin=-max_abs_d,
            cmax=max_abs_d,
            colorbar=dict(title="Forecast -<br>Recent 4w", thickness=14, x=1.01),
            line=dict(width=1.2, color="#0f172a"),
            opacity=0.88,
        ),
    )

    fig = go.Figure(data=[t_reg, t_cls, t_obs, t_delta])

    fig.update_geos(
        scope="asia",
        center=dict(lat=22.5, lon=79.0),
        lataxis_range=[6.5, 35.5],
        lonaxis_range=[67.5, 97.5],
        showcountries=True,
        countrycolor="#64748b",
        showland=True,
        landcolor="#f1f5f9",
        showocean=True,
        oceancolor="#e0f2fe",
        showlakes=True,
        lakecolor="#bae6fd",
        showcoastlines=True,
        coastlinecolor="#475569",
        resolution=50,
    )

    fig.update_layout(
        title=dict(
            text=(
                "<b>SIH26184 — India District-Level Reported Cybercrime Cash-Withdrawal Forecast</b><br>"
                f"<span style='font-size:12px;color:#475569;'>Cutoff: {FORECAST_CUTOFF_DATE} | "
                f"Prospective Window: {FORECAST_START_DATE} to {FORECAST_END_DATE} (7 Days) | "
                "District Centroids Only (Synthetic Indian Prototype Dataset)</span>"
            ),
            x=0.02,
            y=0.97,
        ),
        updatemenus=[
            dict(
                active=0,
                x=0.02,
                y=0.90,
                xanchor="left",
                yanchor="top",
                bgcolor="#ffffff",
                bordercolor="#94a3b8",
                buttons=[
                    dict(
                        label="PREDICTED: 7-Day Withdrawal Count (XGBoost Regressor)",
                        method="update",
                        args=[{"visible": [True, False, False, False]}],
                    ),
                    dict(
                        label="PREDICTED: High-Activity Probability (Logistic Regression, th=0.42)",
                        method="update",
                        args=[{"visible": [False, True, False, False]}],
                    ),
                    dict(
                        label="OBSERVED: Historical Weekly Average (2024–2025)",
                        method="update",
                        args=[{"visible": [False, False, True, False]}],
                    ),
                    dict(
                        label="COMPARISON: Forecast Minus Recent 4-Week Average (7d Delta)",
                        method="update",
                        args=[{"visible": [False, False, False, True]}],
                    ),
                ],
            )
        ],
        annotations=[
            dict(
                text=(
                    "<b>Responsible-Use Notice:</b> Analytical forecasts of district-level reported withdrawal activity based on Synthetic Indian Prototype Dataset. "
                    "Not ATM/street-level predictions, not verified withdrawal locations, and not proof of criminal activity."
                ),
                x=0.5,
                y=-0.04,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=11, color="#7f1d1d"),
                bgcolor="#fef2f2",
                bordercolor="#fecaca",
                borderpad=5,
            )
        ],
        margin=dict(l=20, r=40, t=100, b=55),
        height=760,
        paper_bgcolor="#ffffff",
        showlegend=False,
    )

    fig.write_html(str(out_path), include_plotlyjs="cdn", full_html=True)
    return out_path
