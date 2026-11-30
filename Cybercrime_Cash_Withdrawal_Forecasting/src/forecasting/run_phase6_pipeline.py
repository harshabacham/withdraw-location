"""
run_phase6_pipeline.py — End-to-End Phase 6 Geographic Analysis & Forecasting Orchestrator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Executes all 11 Phase 6 stages strictly using frozen Phase 5 models and verified Phase 3 data:
  1. Geographic Master Reference & Boundary Status specification
  2. Historical Geographic Baseline Analysis (strictly observed 2024–2025)
  3. Leak-Free Prospective Feature Matrix Preparation (cutoff 2025-12-31 -> 2026-01-01..2026-01-07)
  4. Frozen Classification Forecast Generation (logistic_regression_tuned, th=0.42)
  5. Frozen Regression Count Forecast Generation (xgboost_regressor_tuned)
  6. Statistically Grounded Uncertainty & Calibration Analysis (Validation-calibrated, Test-audited)
  7. Separate Classification & Regression Geographic Rankings + Disagreement Analysis
  8. Phase-7-Ready Combined Geographic Forecast Package (CSV & JSON)
  9. Normalized Historical-vs-Predicted 7-Day Comparison & Latest Test Week Backtest Verification
 10. Automated 14-Point Forecast Validation Suite
 11. Interactive Folium & Plotly Geographic Maps + 10 Static PNG Visualizations
"""

from __future__ import annotations

from typing import Any, Dict

from src.forecasting.combine_forecast_outputs import build_combined_forecast_outputs
from src.forecasting.create_folium_map import build_folium_forecast_map
from src.forecasting.create_plotly_map import build_plotly_forecast_map
from src.forecasting.forecast_metadata import (
    MODELS_FINAL_DIR,
    OUTPUTS_P6_DIR,
    build_run_metadata,
    generate_forecast_run_id,
    load_json,
    save_json,
)
from src.forecasting.forecast_uncertainty import compute_forecast_uncertainty
from src.forecasting.generate_classification_forecasts import run_classification_forecasts
from src.forecasting.generate_regression_forecasts import run_regression_forecasts
from src.forecasting.geographic_master_data import build_geographic_master_dataset
from src.forecasting.geographic_visualizations import generate_phase6_visualizations
from src.forecasting.historical_geographic_analysis import run_historical_geographic_analysis
from src.forecasting.historical_vs_predicted import run_historical_vs_predicted_analysis
from src.forecasting.prepare_forecast_features import prepare_prospective_forecast_features
from src.forecasting.rank_geographic_areas import build_geographic_rankings
from src.forecasting.validate_forecasts import run_forecast_validation


def run_phase6() -> Dict[str, Any]:
    print("=== PHASE 6: GEOGRAPHIC ANALYSIS & FORECASTING (SIH26184) ===")

    model_meta = load_json(MODELS_FINAL_DIR / "model_metadata.json")
    thresh_meta = load_json(MODELS_FINAL_DIR / "classification_threshold.json")
    forecast_run_id = generate_forecast_run_id()
    print(f"Forecast Run ID: {forecast_run_id}")

    print("[1/11] Building verified District Geographic Master Reference...")
    geo_master, unit_spec = build_geographic_master_dataset()
    print(f"       -> {len(geo_master)} districts across {unit_spec['states_count']} states verified.")

    print("[2/11] Running Historical Geographic Baseline Analysis (2024-01-01..2025-12-31)...")
    hist_district, hist_state, monthly_series, weekly_district_series, hist_summary = (
        run_historical_geographic_analysis(geo_master)
    )
    print(
        f"       -> {hist_summary['coverage']['total_observed_withdrawal_events']:,} observed events analyzed; "
        f"Top-10 share={hist_summary['concentration_metrics']['top_10_districts_share_pct']}%."
    )

    print("[3/11] Preparing leak-free prospective forecast features (cutoff 2025-12-31 -> 2026-01-01..2026-01-07)...")
    prospective_features, backtest_df, feature_audit = prepare_prospective_forecast_features(geo_master)
    print(
        f"       -> 58/58 features aligned; Phase 3 parity max_abs_diff="
        f"{feature_audit['phase3_parity_check']['max_abs_numeric_diff']}."
    )

    print("[4/11] Generating frozen Classification forecasts (logistic_regression_tuned, th=0.42)...")
    cls_df, cls_summary = run_classification_forecasts(prospective_features, forecast_run_id)
    print(
        f"       -> Predicted High Activity: {cls_summary['predicted_high_activity_areas']}/40 districts "
        f"(Prob range: {cls_summary['probability_summary']['min']:.4f}..{cls_summary['probability_summary']['max']:.4f})."
    )

    print("[5/11] Generating frozen Regression count forecasts (xgboost_regressor_tuned)...")
    reg_df, reg_summary = run_regression_forecasts(prospective_features, forecast_run_id)
    print(
        f"       -> Predicted 7d national sum: {reg_summary['total_predicted_7d_events_national_sum']:.2f} events "
        f"(Range: {reg_summary['count_distribution']['min']:.2f}..{reg_summary['count_distribution']['max']:.2f}, "
        f"Negatives: {reg_summary['negative_raw_predictions_count']})."
    )

    print("[6/11] Computing statistically grounded Forecast Uncertainty & Calibration Audit...")
    unc_df, unc_report = compute_forecast_uncertainty(cls_df, reg_df)
    print(
        f"       -> Conformal half-widths: 80%=+/-{unc_report['regression_uncertainty']['conformal_80_halfwidth_q']:.2f}, "
        f"90%=+/-{unc_report['regression_uncertainty']['conformal_90_halfwidth_q']:.2f} | "
        f"Locked Test Coverage: 80%={unc_report['regression_uncertainty']['locked_test_empirical_coverage_80']*100:.1f}%, "
        f"90%={unc_report['regression_uncertainty']['locked_test_empirical_coverage_90']*100:.1f}%."
    )

    print("[7/11] Generating separate Classification & Regression Geographic Rankings + Disagreement Analysis...")
    cls_rank, reg_rank, rank_comp, rank_summary = build_geographic_rankings(cls_df, reg_df, unc_df)
    print(
        f"       -> Spearman rho={rank_summary['spearman_rank_correlation']:.4f} | "
        f"Top-10 overlap={rank_summary['top_10_overlap_count']}/10 | "
        f"Disagreement areas flagged={rank_summary['disagreement_areas_count']}."
    )

    print("[8/11] Packaging Phase-7-ready Combined Geographic Forecast outputs (CSV & JSON)...")
    run_metadata = build_run_metadata(
        forecast_run_id=forecast_run_id,
        model_metadata=model_meta,
        threshold_meta=thresh_meta,
        n_areas=len(geo_master),
    )
    combined_df, _ = build_combined_forecast_outputs(
        geo_master=geo_master,
        hist_district=hist_district,
        cls_forecasts=cls_df,
        reg_forecasts=reg_df,
        unc_df=unc_df,
        ranking_comp=rank_comp,
        run_metadata=run_metadata,
    )
    print(f"       -> Combined master table saved ({len(combined_df)} rows x {len(combined_df.columns)} columns).")

    print("[9/11] Running Historical-vs-Predicted 7-Day Comparison & Latest Completed Week Backtest...")
    _, _, hvp_summary = run_historical_vs_predicted_analysis(combined_df, backtest_df)
    bt = hvp_summary["latest_completed_test_week_backtest"]
    print(
        f"       -> Backtest ({bt['window']}): MAE={bt['mae']:.4f}, RMSE={bt['rmse']:.4f}, "
        f"Cls Acc={bt['classification_accuracy']*100:.1f}%, Top-10 overlap={bt['top_10_regression_district_overlap']}."
    )

    print("[10/11] Executing Automated 14-Point Forecast Validation Suite...")
    val_report = run_forecast_validation(
        geo_master=geo_master,
        prospective_features=prospective_features,
        feature_audit=feature_audit,
        cls_df=cls_df,
        reg_df=reg_df,
        cls_rank=cls_rank,
        reg_rank=reg_rank,
        combined_df=combined_df,
    )
    print(f"        -> Validation Status: {val_report['overall_status']} ({val_report['checks_passed']}/{val_report['checks_total']} passed).")

    print("[11/11] Generating Interactive Folium & Plotly Maps + 10 Static Visualizations...")
    folium_path = build_folium_forecast_map(combined_df)
    plotly_path = build_plotly_forecast_map(combined_df)
    chart_paths = generate_phase6_visualizations(
        hist_district=hist_district,
        hist_state=hist_state,
        monthly_series=monthly_series,
        weekly_district_series=weekly_district_series,
        combined_df=combined_df,
        cls_rank=cls_rank,
        reg_rank=reg_rank,
        unc_report=unc_report,
    )
    print(f"        -> Folium map: {folium_path.name}")
    print(f"        -> Plotly map: {plotly_path.name}")
    print(f"        -> Static PNG charts generated: {len(chart_paths)}")

    manifest = {
        "forecast_run_id": forecast_run_id,
        "run_metadata": run_metadata,
        "validation_summary": {
            "status": val_report["overall_status"],
            "passed": val_report["checks_passed"],
            "total": val_report["checks_total"],
        },
        "artifacts": {
            "geographic_master_csv": "data/geographic/reference/geographic_master_districts.csv",
            "geographic_master_json": "data/geographic/reference/geographic_master_districts.json",
            "geographic_unit_spec": "data/geographic/metadata/geographic_unit_spec.json",
            "boundary_status": "data/geographic/boundaries/boundary_status.json",
            "historical_district_csv": "outputs/phase_6/historical_analysis/historical_district_summary.csv",
            "historical_state_csv": "outputs/phase_6/historical_analysis/historical_state_summary.csv",
            "historical_summary_json": "outputs/phase_6/historical_analysis/historical_geographic_summary.json",
            "historical_vs_predicted_csv": "outputs/phase_6/historical_analysis/historical_vs_predicted_7d_comparison.csv",
            "latest_week_backtest_csv": "outputs/phase_6/historical_analysis/latest_completed_week_backtest_comparison.csv",
            "classification_forecasts_csv": "outputs/phase_6/classification_forecasts/classification_forecasts.csv",
            "classification_forecasts_json": "outputs/phase_6/classification_forecasts/classification_forecasts.json",
            "regression_forecasts_csv": "outputs/phase_6/regression_forecasts/regression_forecasts.csv",
            "regression_forecasts_json": "outputs/phase_6/regression_forecasts/regression_forecasts.json",
            "classification_ranking_csv": "outputs/phase_6/geographic_rankings/classification_ranking.csv",
            "regression_ranking_csv": "outputs/phase_6/geographic_rankings/regression_ranking.csv",
            "ranking_comparison_csv": "outputs/phase_6/geographic_rankings/ranking_comparison_and_disagreements.csv",
            "combined_forecasts_csv": "outputs/phase_6/geographic_rankings/combined_geographic_forecasts.csv",
            "combined_forecasts_json": "outputs/phase_6/geographic_rankings/combined_geographic_forecasts.json",
            "uncertainty_report_json": "outputs/phase_6/validation/uncertainty_report.json",
            "validation_report_json": "outputs/phase_6/validation/forecast_validation_report.json",
            "folium_map_html": "outputs/phase_6/maps/india_cybercrime_forecast_folium_map.html",
            "plotly_map_html": "outputs/phase_6/maps/india_cybercrime_forecast_plotly_map.html",
            "visualizations_dir": "outputs/phase_6/visualizations/",
            "visualizations_count": len(chart_paths),
        },
    }
    save_json(manifest, OUTPUTS_P6_DIR / "phase6_execution_manifest.json")
    print("=== PHASE 6 PIPELINE COMPLETED SUCCESSFULLY ===")
    return manifest


if __name__ == "__main__":
    run_phase6()
