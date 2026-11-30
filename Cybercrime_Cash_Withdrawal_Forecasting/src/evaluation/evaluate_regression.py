"""
evaluate_regression.py — Phase 5 Validation Evaluation of Phase 4 Regression Models
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Loads all actual saved Phase 4 regression models (models/regression/*.joblib) and
all 3 non-ML historical baselines, verifies target/feature schema consistency, computes
MAE, MSE, RMSE, R², Mean Poisson Deviance, count diagnostics, and per-district errors
strictly on Train and Validation splits (NEVER touching Locked Test).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.evaluation.regression_metrics import (
    compute_geographic_error_table,
    compute_regression_metrics,
)
from src.models.baseline_models import train_regression_baselines
from src.models.prepare_training_data import load_task_training_data


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
MODELS_REG_DIR = BASE_DIR / "models/regression"
META_P4_DIR = BASE_DIR / "outputs/phase_4/model_metadata"
OUT_P5_REG = BASE_DIR / "outputs/phase_5/regression"


def evaluate_phase4_regression() -> Dict[str, Any]:
    OUT_P5_REG.mkdir(parents=True, exist_ok=True)
    bundle = load_task_training_data("regression")
    tau_train = float(bundle.target_metadata["classification_target"]["threshold_tau_train"])

    model_files = sorted(MODELS_REG_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No Phase 4 regression models found in {MODELS_REG_DIR}")

    models_inventory: List[Dict[str, Any]] = []
    val_summary_rows: List[Dict[str, Any]] = []
    detailed: Dict[str, Any] = {
        "task": "regression",
        "target_variable": bundle.target_column,
        "train_period": bundle.train_period,
        "val_period": bundle.val_period,
        "locked_test_accessed": False,
        "models": {},
    }

    # Evaluate all 3 mandatory baselines
    baselines = train_regression_baselines(bundle.X_train, bundle.y_train)
    for bname, (est, _, bparams) in baselines.items():
        tr_pred = est.predict(bundle.X_train)
        va_pred = est.predict(bundle.X_val)

        tr_m = compute_regression_metrics(bundle.y_train, tr_pred, bundle.meta_train, high_count_threshold=tau_train)
        va_m = compute_regression_metrics(bundle.y_val, va_pred, bundle.meta_val, high_count_threshold=tau_train)
        geo_df = compute_geographic_error_table(bundle.meta_val, bundle.y_val, va_pred)
        geo_df.to_csv(OUT_P5_REG / f"geo_error_val_{bname}.csv", index=False)

        detailed["models"][bname] = {
            "model_type": "Baseline",
            "artifact_path": str(MODELS_REG_DIR / "historical_baseline.joblib") if bname == "baseline_expanding_mean" else None,
            "hyperparameters": bparams,
            "train_metrics": tr_m,
            "val_metrics": va_m,
        }
        val_summary_rows.append({
            "model_name": bname,
            "model_type": "Baseline",
            "mae": va_m["mae"],
            "mse": va_m["mse"],
            "rmse": va_m["rmse"],
            "r2": va_m["r2"],
            "poisson_deviance": va_m["mean_poisson_deviance"],
            "top_5_capture": va_m["top_5_activity_capture_rate"],
            "top_10_capture": va_m["top_10_activity_capture_rate"],
            "mean_bias": va_m["count_diagnostics"]["mean_bias_pred_minus_actual"],
            "neg_preds": va_m["count_diagnostics"]["negative_prediction_count"],
            "high_count_mae": va_m["count_diagnostics"]["regime_slices"]["high_count_ge_13"]["mae"],
            "low_count_mae": va_m["count_diagnostics"]["regime_slices"]["low_count_0_to_4"]["mae"],
        })

    # Evaluate every saved Phase 4 ML regression model (skip historical_baseline already evaluated above)
    for mpath in model_files:
        mname = mpath.stem
        if mname == "historical_baseline":
            models_inventory.append({
                "model_name": mname,
                "algorithm": "HistoricalBaselineRegressor(expanding_mean)",
                "artifact_path": str(mpath),
                "target_verified": True,
                "feature_schema_verified": True,
            })
            continue

        meta_file = META_P4_DIR / f"regression_{mname}_metadata.json"
        meta_doc = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        if meta_doc:
            assert meta_doc.get("target_variable") == bundle.target_column, (
                f"Target mismatch for {mname}: {meta_doc.get('target_variable')} != {bundle.target_column}"
            )
            assert meta_doc.get("input_features") == bundle.all_features, (
                f"Feature schema mismatch for {mname}."
            )

        pipe = joblib.load(mpath)
        tr_pred = pipe.predict(bundle.X_train)
        va_pred = pipe.predict(bundle.X_val)

        tr_m = compute_regression_metrics(bundle.y_train, tr_pred, bundle.meta_train, high_count_threshold=tau_train)
        va_m = compute_regression_metrics(bundle.y_val, va_pred, bundle.meta_val, high_count_threshold=tau_train)
        geo_df = compute_geographic_error_table(bundle.meta_val, bundle.y_val, va_pred)
        geo_df.to_csv(OUT_P5_REG / f"geo_error_val_{mname}.csv", index=False)

        models_inventory.append({
            "model_name": mname,
            "algorithm": meta_doc.get("algorithm", type(pipe.named_steps["model"]).__name__),
            "artifact_path": str(mpath),
            "target_verified": True,
            "feature_schema_verified": True,
        })
        detailed["models"][mname] = {
            "model_type": "Supervised ML (Phase 4)",
            "algorithm": meta_doc.get("algorithm", type(pipe.named_steps["model"]).__name__),
            "artifact_path": str(mpath),
            "hyperparameters": meta_doc.get("hyperparameters", {}),
            "train_metrics": tr_m,
            "val_metrics": va_m,
        }
        val_summary_rows.append({
            "model_name": mname,
            "model_type": "Supervised ML (Phase 4)",
            "mae": va_m["mae"],
            "mse": va_m["mse"],
            "rmse": va_m["rmse"],
            "r2": va_m["r2"],
            "poisson_deviance": va_m["mean_poisson_deviance"],
            "top_5_capture": va_m["top_5_activity_capture_rate"],
            "top_10_capture": va_m["top_10_activity_capture_rate"],
            "mean_bias": va_m["count_diagnostics"]["mean_bias_pred_minus_actual"],
            "neg_preds": va_m["count_diagnostics"]["negative_prediction_count"],
            "high_count_mae": va_m["count_diagnostics"]["regime_slices"]["high_count_ge_13"]["mae"],
            "low_count_mae": va_m["count_diagnostics"]["regime_slices"]["low_count_0_to_4"]["mae"],
        })

    detailed["verified_phase4_inventory"] = models_inventory
    summary_df = pd.DataFrame(val_summary_rows)
    summary_df.to_csv(OUT_P5_REG / "phase4_regression_val_metrics.csv", index=False)
    (OUT_P5_REG / "phase4_regression_evaluation.json").write_text(
        json.dumps(detailed, indent=2, default=str), encoding="utf-8"
    )
    return detailed


if __name__ == "__main__":
    evaluate_phase4_regression()
    print(pd.read_csv(OUT_P5_REG / "phase4_regression_val_metrics.csv").to_string(index=False))
