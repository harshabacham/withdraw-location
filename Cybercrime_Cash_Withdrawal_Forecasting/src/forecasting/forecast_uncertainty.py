"""
forecast_uncertainty.py — Statistically Grounded Forecast Uncertainty & Calibration Audit
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

METHODS (Strictly calibrated on Phase 3 Validation Set [680 rows], audited on Locked Test [600 rows]):
1. Regression Split-Conformal Prediction Intervals (80% & 90% nominal coverage):
   - Exact finite-sample split-conformal quantile q_alpha of |y_val - y_hat_val|
   - Lower bound clipped at 0.0 (non-negative count domain); raw point estimate kept untouched.
2. Regression Regime-Stratified Empirical Residual Intervals (80% nominal, heteroscedasticity-aware):
   - Because count variance grows with expected count (Phase 5 finding: MAE=2.61 in medium vs 6.19 in high),
     computes asymmetric signed residual quantiles [q10, q90] within Validation predicted-count tertiles.
3. Classification Calibration & Probability Uncertainty Audit:
   - Computes Validation & Test Brier Score, Expected Calibration Error (ECE, 10 bins),
     and Reliability Curve table with Wilson 95% binomial CIs for empirical hit rates.
   - Maps each district's predicted probability to its Validation calibration band empirical rate
     and reports uncertainty width — explicitly stating predicted probability is NOT proof of crime.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.forecasting.forecast_metadata import (
    DATA_DIR,
    MODELS_FINAL_DIR,
    OUTPUTS_P6_DIR,
    load_json,
    save_json,
)


def _conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    n = len(abs_residuals)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(abs_residuals, level, method="higher"))


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _calibration_table(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Tuple[List[Dict[str, Any]], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, Any]] = []
    ece = 0.0
    total = len(y_true)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(probs[mask].mean())
            emp_rate = float(y_true[mask].mean())
            k = int(y_true[mask].sum())
            ci_lo, ci_hi = _wilson_ci(k, cnt)
            ece += (cnt / total) * abs(emp_rate - mean_p)
            rows.append({
                "bin_index": i,
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "n_samples": cnt,
                "positive_count": k,
                "mean_predicted_probability": round(mean_p, 4),
                "empirical_positive_rate": round(emp_rate, 4),
                "wilson_95_ci_lower": round(ci_lo, 4),
                "wilson_95_ci_upper": round(ci_hi, 4),
                "abs_calibration_gap": round(abs(emp_rate - mean_p), 4),
            })
        else:
            rows.append({
                "bin_index": i,
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "n_samples": 0,
                "positive_count": 0,
                "mean_predicted_probability": None,
                "empirical_positive_rate": None,
                "wilson_95_ci_lower": None,
                "wilson_95_ci_upper": None,
                "abs_calibration_gap": None,
            })
    return rows, round(float(ece), 4)


def compute_forecast_uncertainty(
    cls_forecasts: pd.DataFrame,
    reg_forecasts: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    model_meta = load_json(MODELS_FINAL_DIR / "model_metadata.json")
    features = model_meta["classification_final"]["input_features"]

    cls_model = joblib.load(MODELS_FINAL_DIR / "classification_model.joblib")
    reg_model = joblib.load(MODELS_FINAL_DIR / "regression_model.joblib")

    cls_val = pd.read_csv(DATA_DIR / "processed" / "classification_val.csv")
    cls_test = pd.read_csv(DATA_DIR / "processed" / "classification_test.csv")
    reg_val = pd.read_csv(DATA_DIR / "processed" / "regression_val.csv")
    reg_test = pd.read_csv(DATA_DIR / "processed" / "regression_test.csv")

    # --- 1. Regression Split-Conformal & Regime-Stratified Residual Calibration (Validation ONLY) ---
    y_val_reg = reg_val["future_7d_withdrawal_count"].astype(float).values
    yhat_val_reg = np.maximum(reg_model.predict(reg_val[features]).astype(float), 0.0)
    val_signed_res = y_val_reg - yhat_val_reg
    val_abs_res = np.abs(val_signed_res)

    q80_global = _conformal_quantile(val_abs_res, alpha=0.20)
    q90_global = _conformal_quantile(val_abs_res, alpha=0.10)

    # Regime-stratified asymmetric residual quantiles calibrated on Validation predicted-count tertiles
    t1, t2 = float(np.quantile(yhat_val_reg, 1.0 / 3.0)), float(np.quantile(yhat_val_reg, 2.0 / 3.0))

    def _assign_regime(vals: np.ndarray) -> np.ndarray:
        return np.where(vals <= t1, "low_pred_band", np.where(vals <= t2, "mid_pred_band", "high_pred_band"))

    val_regimes = _assign_regime(yhat_val_reg)
    regime_quantiles: Dict[str, Dict[str, float]] = {}
    for band in ["low_pred_band", "mid_pred_band", "high_pred_band"]:
        mask = val_regimes == band
        res_b = val_signed_res[mask]
        regime_quantiles[band] = {
            "n_val": int(mask.sum()),
            "pred_range_note": (
                f"<= {t1:.2f}" if band == "low_pred_band"
                else (f"({t1:.2f}, {t2:.2f}]" if band == "mid_pred_band" else f"> {t2:.2f}")
            ),
            "residual_q10": round(float(np.quantile(res_b, 0.10)), 4),
            "residual_q50": round(float(np.quantile(res_b, 0.50)), 4),
            "residual_q90": round(float(np.quantile(res_b, 0.90)), 4),
            "abs_residual_q80": round(_conformal_quantile(np.abs(res_b), alpha=0.20), 4),
        }

    # Audit achieved empirical coverage on Locked Test (600 rows) — strictly read-only evaluation
    y_test_reg = reg_test["future_7d_withdrawal_count"].astype(float).values
    yhat_test_reg = np.maximum(reg_model.predict(reg_test[features]).astype(float), 0.0)
    test_lo_80 = np.maximum(yhat_test_reg - q80_global, 0.0)
    test_hi_80 = yhat_test_reg + q80_global
    test_lo_90 = np.maximum(yhat_test_reg - q90_global, 0.0)
    test_hi_90 = yhat_test_reg + q90_global

    test_cov_80 = float(np.mean((y_test_reg >= test_lo_80) & (y_test_reg <= test_hi_80)))
    test_cov_90 = float(np.mean((y_test_reg >= test_lo_90) & (y_test_reg <= test_hi_90)))

    # Audit regime-stratified 80% coverage on Test
    test_regimes = _assign_regime(yhat_test_reg)
    test_strat_lo = np.array([max(0.0, yh + regime_quantiles[b]["residual_q10"]) for yh, b in zip(yhat_test_reg, test_regimes)])
    test_strat_hi = np.array([max(0.0, yh + regime_quantiles[b]["residual_q90"]) for yh, b in zip(yhat_test_reg, test_regimes)])
    test_strat_cov_80 = float(np.mean((y_test_reg >= test_strat_lo) & (y_test_reg <= test_strat_hi)))

    # Validation in-calibration coverage (sanity check)
    val_cov_80 = float(np.mean((y_val_reg >= np.maximum(yhat_val_reg - q80_global, 0.0)) & (y_val_reg <= yhat_val_reg + q80_global)))
    val_cov_90 = float(np.mean((y_val_reg >= np.maximum(yhat_val_reg - q90_global, 0.0)) & (y_val_reg <= yhat_val_reg + q90_global)))

    # --- 2. Classification Probability Calibration & Uncertainty (Validation & Locked Test) ---
    y_val_cls = cls_val["high_activity"].astype(int).values
    p_val_cls = cls_model.predict_proba(cls_val[features])[:, 1]
    y_test_cls = cls_test["high_activity"].astype(int).values
    p_test_cls = cls_model.predict_proba(cls_test[features])[:, 1]

    val_brier = float(brier_score_loss(y_val_cls, p_val_cls))
    test_brier = float(brier_score_loss(y_test_cls, p_test_cls))
    val_cal_bins, val_ece = _calibration_table(y_val_cls, p_val_cls, n_bins=10)
    test_cal_bins, test_ece = _calibration_table(y_test_cls, p_test_cls, n_bins=10)

    # Coarser 5-band calibration lookup on Validation for reliable district-level empirical probability CI
    coarse_edges = [0.0, 0.15, 0.30, 0.45, 0.65, 1.01]
    coarse_labels = ["0.00-0.15", "0.15-0.30", "0.30-0.45", "0.45-0.65", "0.65-1.00"]
    coarse_lookup: Dict[str, Dict[str, Any]] = {}
    for lo, hi, lbl in zip(coarse_edges[:-1], coarse_edges[1:], coarse_labels):
        mask = (p_val_cls >= lo) & (p_val_cls < hi)
        cnt = int(mask.sum())
        k = int(y_val_cls[mask].sum())
        ci_lo, ci_hi = _wilson_ci(k, cnt)
        coarse_lookup[lbl] = {
            "n_val": cnt,
            "empirical_rate": round(float(k / cnt), 4) if cnt > 0 else None,
            "wilson_95_ci_lower": round(ci_lo, 4),
            "wilson_95_ci_upper": round(ci_hi, 4),
        }

    def _prob_band(p: float) -> str:
        for lo, hi, lbl in zip(coarse_edges[:-1], coarse_edges[1:], coarse_labels):
            if lo <= p < hi:
                return lbl
        return coarse_labels[-1]

    # --- 3. Assemble District-Level Prospective Uncertainty Table ---
    merged = cls_forecasts[["geographic_id", "geographic_name", "predicted_probability", "predicted_class"]].merge(
        reg_forecasts[["geographic_id", "predicted_event_count"]],
        on="geographic_id",
        how="inner",
    )

    unc_rows = []
    for _, r in merged.iterrows():
        yhat = float(r["predicted_event_count"])
        prob = float(r["predicted_probability"])
        band = str(_assign_regime(np.array([yhat]))[0])
        rq = regime_quantiles[band]

        # Global split-conformal intervals
        ci80_lo = max(0.0, round(yhat - q80_global, 4))
        ci80_hi = round(yhat + q80_global, 4)
        ci90_lo = max(0.0, round(yhat - q90_global, 4))
        ci90_hi = round(yhat + q90_global, 4)

        # Regime-stratified asymmetric 80% interval
        strat80_lo = max(0.0, round(yhat + rq["residual_q10"], 4))
        strat80_hi = max(strat80_lo, round(yhat + rq["residual_q90"], 4))

        p_band = _prob_band(prob)
        p_info = coarse_lookup[p_band]

        # Uncertainty tier indicator based on distance to threshold 0.42 & relative interval width
        near_decision_boundary = abs(prob - 0.42) <= 0.10
        rel_width_80 = (ci80_hi - ci80_lo) / max(yhat, 1.0)
        if near_decision_boundary:
            prob_uncertainty_note = "Borderline (within +/-0.10 of threshold 0.42)"
        elif prob >= 0.65 or prob <= 0.15:
            prob_uncertainty_note = "Clearer separation from threshold (still subject to regime shifts)"
        else:
            prob_uncertainty_note = "Moderate distance from decision threshold"

        unc_rows.append({
            "geographic_id": r["geographic_id"],
            "geographic_name": r["geographic_name"],
            "reg_conformal_80_lower": ci80_lo,
            "reg_conformal_80_upper": ci80_hi,
            "reg_conformal_80_halfwidth": round(q80_global, 4),
            "reg_conformal_90_lower": ci90_lo,
            "reg_conformal_90_upper": ci90_hi,
            "reg_conformal_90_halfwidth": round(q90_global, 4),
            "reg_regime_band": band,
            "reg_stratified_80_lower": strat80_lo,
            "reg_stratified_80_upper": strat80_hi,
            "reg_relative_80_width": round(rel_width_80, 4),
            "cls_prob_calibration_band": p_band,
            "cls_band_val_empirical_rate": p_info["empirical_rate"],
            "cls_band_wilson_95_lower": p_info["wilson_95_ci_lower"],
            "cls_band_wilson_95_upper": p_info["wilson_95_ci_upper"],
            "cls_near_threshold_flag": bool(near_decision_boundary),
            "cls_uncertainty_note": prob_uncertainty_note,
        })

    unc_df = pd.DataFrame(unc_rows)

    out_dir = OUTPUTS_P6_DIR / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    unc_df.to_csv(out_dir / "district_uncertainty_estimates.csv", index=False)

    report: Dict[str, Any] = {
        "calibration_split": "Phase 3 Validation Set (2025-05-11 to 2025-08-31, n=680)",
        "audit_split": "Phase 3 Locked Test Set (2025-09-14 to 2025-12-21, n=600)",
        "regression_uncertainty": {
            "method_primary": "Split-Conformal Prediction Intervals (finite-sample quantile of |y_val - y_hat_val|)",
            "method_secondary": "Regime-Stratified Asymmetric Residual Quantiles [q10, q90] across Validation predicted-count tertiles",
            "conformal_80_halfwidth_q": round(q80_global, 4),
            "conformal_90_halfwidth_q": round(q90_global, 4),
            "validation_empirical_coverage_80": round(val_cov_80, 4),
            "validation_empirical_coverage_90": round(val_cov_90, 4),
            "locked_test_empirical_coverage_80": round(test_cov_80, 4),
            "locked_test_empirical_coverage_90": round(test_cov_90, 4),
            "locked_test_stratified_80_coverage": round(test_strat_cov_80, 4),
            "locked_test_mean_80_interval_width": round(float(np.mean(test_hi_80 - test_lo_80)), 4),
            "locked_test_mean_90_interval_width": round(float(np.mean(test_hi_90 - test_lo_90)), 4),
            "regime_tertile_cutoffs": {"tertile_1": round(t1, 4), "tertile_2": round(t2, 4)},
            "regime_quantiles": regime_quantiles,
            "interpretation_note": (
                "Under seasonal shift (summer Validation -> autumn/winter Test), conformal intervals calibrated "
                "on Validation slightly under-cover nominal levels on Test if variance rises during festive peaks; "
                "both empirical Test coverage and regime-stratified widths are reported transparently."
            ),
        },
        "classification_uncertainty": {
            "validation_brier_score": round(val_brier, 4),
            "validation_ece_10bin": val_ece,
            "locked_test_brier_score": round(test_brier, 4),
            "locked_test_ece_10bin": test_ece,
            "validation_reliability_bins": val_cal_bins,
            "locked_test_reliability_bins": test_cal_bins,
            "validation_coarse_band_lookup": coarse_lookup,
            "prospective_borderline_districts_count": int(unc_df["cls_near_threshold_flag"].sum()),
            "interpretation_note": (
                "Predicted probabilities reflect model-estimated likelihoods based on historical patterns, "
                "NOT guaranteed calibrated certainty or proof of criminal activity."
            ),
        },
    }
    save_json(report, out_dir / "uncertainty_report.json")
    return unc_df, report
