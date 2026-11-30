"""
train_regression.py — End-to-End Phase 4 Regression Orchestrator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Trains and evaluates (strictly on Train -> Validation; NEVER touching Locked Test):
- 3 Historical Baselines: Prev7d Persistence, Expanding Historical Mean (saved as historical_baseline.joblib), 4-Week MA
- LinearRegression (unclipped raw predictions openly audited for negatives)
- DecisionTreeRegressor (complexity-controlled depth & leaf audit)
- RandomForestRegressor
- PoissonRegressor (with count overdispersion & alpha audit)
- XGBRegressor (optional; count:poisson vs reg:squarederror comparison)

Saves:
- Trained pipelines -> models/regression/*.joblib
- Validation predictions -> outputs/phase_4/predictions/regression_val_*.csv
- Feature & permutation importances -> outputs/phase_4/regression/feature_importance_*.csv
- Model metadata -> outputs/phase_4/model_metadata/regression_*_metadata.json
- Preliminary comparison -> outputs/phase_4/comparisons/regression_comparison.{csv,json}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.models.baseline_models import train_regression_baselines
from src.models.model_metadata import build_model_metadata, save_model_metadata
from src.models.prepare_training_data import TaskDataBundle, load_task_training_data
from src.models.preprocessing_pipeline import get_transformed_feature_names
from src.models.save_models import save_and_verify_model
from src.models.train_decision_tree import train_decision_tree_regressor
from src.models.train_poisson_regression import (
    train_linear_regression_model,
    train_poisson_regression_model,
)
from src.models.train_random_forest import train_random_forest_regressor
from src.models.train_xgboost import train_xgboost_regressor


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
CONFIG_PATH = BASE_DIR / "config/model_config.json"
MODELS_REG_DIR = BASE_DIR / "models/regression"
OUT_REG_DIR = BASE_DIR / "outputs/phase_4/regression"
OUT_PRED_DIR = BASE_DIR / "outputs/phase_4/predictions"
OUT_COMP_DIR = BASE_DIR / "outputs/phase_4/comparisons"
OUT_META_DIR = BASE_DIR / "outputs/phase_4/model_metadata"


def _top_k_activity_capture(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int = 10,
) -> float:
    """Mean weekly share of actual withdrawal events captured inside top-K predicted districts."""
    tmp = pd.DataFrame({
        "date": meta_df["forecast_cutoff_date"].values,
        "y": y_true,
        "yhat": y_pred,
    })
    shares: List[float] = []
    for _, grp in tmp.groupby("date"):
        total = float(grp["y"].sum())
        if total <= 0:
            continue
        top = grp.sort_values("yhat", ascending=False).head(k)
        shares.append(float(top["y"].sum()) / total)
    return round(float(np.mean(shares)) if shares else 0.0, 4)


def _evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame,
) -> Dict[str, Any]:
    mae = round(float(mean_absolute_error(y_true, y_pred)), 4)
    mse = round(float(mean_squared_error(y_true, y_pred)), 4)
    rmse = round(float(root_mean_squared_error(y_true, y_pred)), 4)
    r2 = round(float(r2_score(y_true, y_pred)), 4)
    neg_cnt = int(np.sum(y_pred < 0))
    min_pred = round(float(np.min(y_pred)), 4)
    max_pred = round(float(np.max(y_pred)), 4)
    top10_capture = _top_k_activity_capture(meta_df, y_true, y_pred, k=10)

    # Mean Poisson Deviance is strictly defined only for strictly positive predictions (> 0)
    if np.all(y_pred > 0):
        poisson_dev = round(float(mean_poisson_deviance(y_true, y_pred)), 4)
    else:
        poisson_dev = None

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mean_poisson_deviance": poisson_dev,
        "top_10_activity_capture_rate": top10_capture,
        "negative_prediction_count": neg_cnt,
        "min_prediction": min_pred,
        "max_prediction": max_pred,
    }


def _extract_regression_importances(
    model_name: str,
    pipe: Pipeline,
    bundle: TaskDataBundle,
    random_seed: int,
) -> Dict[str, Any]:
    """
    Extract native feature importance (trees/linear/Poisson coefs) AND validation permutation importance.
    Strictly uses Validation split only (NEVER locked Test!). Note: importance != causation.
    """
    pre = pipe.named_steps["preprocessor"]
    est = pipe.named_steps["model"]
    trans_names = get_transformed_feature_names(pre)

    native_df = None
    if hasattr(est, "feature_importances_"):
        native_df = pd.DataFrame({
            "feature": trans_names,
            "importance": est.feature_importances_,
            "importance_type": "tree_impurity_or_gain",
        }).sort_values("importance", ascending=False)
    elif hasattr(est, "coef_"):
        coefs = np.ravel(est.coef_)
        native_df = pd.DataFrame({
            "feature": trans_names,
            "coefficient": coefs,
            "importance": np.abs(coefs),
            "importance_type": "abs_standardized_coef",
        }).sort_values("importance", ascending=False)

    native_path = None
    if native_df is not None:
        native_path = OUT_REG_DIR / f"feature_importance_native_{model_name}.csv"
        native_df.to_csv(native_path, index=False)

    perm = permutation_importance(
        pipe,
        bundle.X_val,
        bundle.y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=random_seed,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": bundle.X_val.columns,
        "perm_importance_mean_mae_drop": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean_mae_drop", ascending=False)
    perm_path = OUT_REG_DIR / f"permutation_importance_val_{model_name}.csv"
    perm_df.to_csv(perm_path, index=False)

    return {
        "native_importance_file": str(native_path) if native_path else None,
        "top_10_native": native_df.head(10).to_dict(orient="records") if native_df is not None else [],
        "permutation_importance_val_file": str(perm_path),
        "top_10_permutation_val": perm_df.head(10).to_dict(orient="records"),
    }


def run_regression_training() -> Dict[str, Any]:
    for d in (MODELS_REG_DIR, OUT_REG_DIR, OUT_PRED_DIR, OUT_COMP_DIR, OUT_META_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg.get("random_seed", 42))
    reg_cfg = cfg["regression"]

    bundle = load_task_training_data("regression")
    print(
        f"[Regression] Loaded Train={len(bundle.X_train)} ({bundle.train_period['start_date']}..{bundle.train_period['end_date']}) "
        f"| Val={len(bundle.X_val)} ({bundle.val_period['start_date']}..{bundle.val_period['end_date']}) | "
        f"Train mean={bundle.y_train.mean():.2f}, Val mean={bundle.y_val.mean():.2f}"
    )

    comparison_rows: List[Dict[str, Any]] = []
    detailed_report: Dict[str, Any] = {
        "task": "regression",
        "target_column": bundle.target_column,
        "train_period": bundle.train_period,
        "val_period": bundle.val_period,
        "leakage_audit": bundle.leakage_audit,
        "models": {},
    }

    # 1. Historical Baselines (evaluate all 3; save expanding historical mean as historical_baseline.joblib)
    baselines = train_regression_baselines(bundle.X_train, bundle.y_train)
    for bname, (b_est, b_dur, b_params) in baselines.items():
        tr_pred = b_est.predict(bundle.X_train)
        va_pred = b_est.predict(bundle.X_val)

        tr_m = _evaluate_regression(bundle.y_train, tr_pred, bundle.meta_train)
        va_m = _evaluate_regression(bundle.y_val, va_pred, bundle.meta_val)

        pred_df = bundle.meta_val.copy()
        pred_df["actual_7d_withdrawal_count"] = bundle.y_val.astype(int)
        pred_df["predicted_7d_withdrawal_count"] = np.round(va_pred, 4)
        pred_path = OUT_PRED_DIR / f"regression_val_{bname}.csv"
        pred_df.to_csv(pred_path, index=False)

        artifact_info = None
        meta_path = None
        if bname == "baseline_expanding_mean":
            artifact_path = MODELS_REG_DIR / "historical_baseline.joblib"
            artifact_info = save_and_verify_model(
                model=b_est,
                output_path=artifact_path,
                sample_X=bundle.X_val.head(20),
                expected_preds=va_pred[:20],
            )
            meta_doc = build_model_metadata(
                model_name="historical_baseline",
                algorithm="HistoricalBaselineRegressor(expanding_mean)",
                task="regression",
                target_variable=bundle.target_column,
                input_features=[b_params["feature_col"]],
                transformed_feature_count=1,
                preprocessing_mode="direct_single_feature_non_ml",
                train_period=bundle.train_period,
                val_period=bundle.val_period,
                hyperparameters=b_params,
                training_duration_sec=b_dur,
                train_metrics=tr_m,
                val_metrics=va_m,
                random_seed=seed,
                dataset_fingerprints=bundle.dataset_fingerprints,
                model_artifact_path=artifact_info["artifact_path"],
            )
            meta_path = save_model_metadata(meta_doc, OUT_META_DIR)

        comparison_rows.append({
            "model_name": bname,
            "model_type": "Baseline",
            "training_duration_sec": round(b_dur, 4),
            "train_mae": tr_m["mae"],
            "val_mae": va_m["mae"],
            "val_mse": va_m["mse"],
            "val_rmse": va_m["rmse"],
            "val_r2": va_m["r2"],
            "val_poisson_deviance": va_m["mean_poisson_deviance"],
            "val_top10_capture": va_m["top_10_activity_capture_rate"],
            "val_neg_preds": va_m["negative_prediction_count"],
        })
        detailed_report["models"][bname] = {
            "status": "trained",
            "hyperparameters": b_params,
            "training_duration_sec": round(b_dur, 4),
            "train_metrics": tr_m,
            "val_metrics": va_m,
            "prediction_file": str(pred_path),
            "metadata_file": str(meta_path) if meta_path else None,
            "artifact_info": artifact_info,
        }

    # 2. Supervised ML Regression Models
    trainers = [
        ("linear_regression", lambda: train_linear_regression_model(bundle, reg_cfg["linear_regression"])),
        ("decision_tree_regressor", lambda: train_decision_tree_regressor(bundle, reg_cfg["decision_tree"], seed)),
        ("random_forest_regressor", lambda: train_random_forest_regressor(bundle, reg_cfg["random_forest"], seed)),
        ("poisson_regressor", lambda: train_poisson_regression_model(bundle, reg_cfg["poisson_regression"])),
        ("xgboost_regressor", lambda: train_xgboost_regressor(bundle, reg_cfg["xgboost"], seed)),
    ]

    for mname, fn in trainers:
        print(f"  Training {mname}...")
        pipe, audit = fn()
        if pipe is None:
            detailed_report["models"][mname] = audit
            print(f"    [SKIPPED] {mname}: {audit.get('reason')}")
            continue

        tr_pred = pipe.predict(bundle.X_train)
        va_pred = pipe.predict(bundle.X_val)

        tr_m = _evaluate_regression(bundle.y_train, tr_pred, bundle.meta_train)
        va_m = _evaluate_regression(bundle.y_val, va_pred, bundle.meta_val)

        pred_df = bundle.meta_val.copy()
        pred_df["actual_7d_withdrawal_count"] = bundle.y_val.astype(int)
        pred_df["predicted_7d_withdrawal_count"] = np.round(va_pred, 4)
        pred_path = OUT_PRED_DIR / f"regression_val_{mname}.csv"
        pred_df.to_csv(pred_path, index=False)

        artifact_path = MODELS_REG_DIR / f"{mname}.joblib"
        artifact_info = save_and_verify_model(
            model=pipe,
            output_path=artifact_path,
            sample_X=bundle.X_val.head(20),
            expected_preds=va_pred[:20],
        )

        imp_info = _extract_regression_importances(mname, pipe, bundle, seed)

        trans_count = len(get_transformed_feature_names(pipe.named_steps["preprocessor"]))
        meta_doc = build_model_metadata(
            model_name=mname,
            algorithm=audit["algorithm"],
            task="regression",
            target_variable=bundle.target_column,
            input_features=bundle.all_features,
            transformed_feature_count=trans_count,
            preprocessing_mode=audit["preprocessing_mode"],
            train_period=bundle.train_period,
            val_period=bundle.val_period,
            hyperparameters=audit["hyperparameters"],
            training_duration_sec=audit["training_duration_sec"],
            train_metrics=tr_m,
            val_metrics=va_m,
            random_seed=seed,
            dataset_fingerprints=bundle.dataset_fingerprints,
            model_artifact_path=artifact_info["artifact_path"],
            warnings_logged=audit.get("warnings_logged", []),
            extra_notes={
                k: v for k, v in audit.items()
                if k not in ("model_name", "algorithm", "preprocessing_mode", "numeric_features_used", "hyperparameters", "training_duration_sec", "warnings_logged")
            },
        )
        meta_path = save_model_metadata(meta_doc, OUT_META_DIR)

        comparison_rows.append({
            "model_name": mname,
            "model_type": "Supervised ML",
            "training_duration_sec": round(audit["training_duration_sec"], 4),
            "train_mae": tr_m["mae"],
            "val_mae": va_m["mae"],
            "val_mse": va_m["mse"],
            "val_rmse": va_m["rmse"],
            "val_r2": va_m["r2"],
            "val_poisson_deviance": va_m["mean_poisson_deviance"],
            "val_top10_capture": va_m["top_10_activity_capture_rate"],
            "val_neg_preds": va_m["negative_prediction_count"],
        })
        detailed_report["models"][mname] = {
            "status": "trained",
            "audit": audit,
            "train_metrics": tr_m,
            "val_metrics": va_m,
            "prediction_file": str(pred_path),
            "metadata_file": str(meta_path),
            "artifact_info": artifact_info,
            "feature_importance": imp_info,
        }
        print(
            f"    -> Val MAE={va_m['mae']:.4f} | RMSE={va_m['rmse']:.4f} | R2={va_m['r2']:.4f} | "
            f"PDev={va_m['mean_poisson_deviance']} | NegPreds={va_m['negative_prediction_count']} | "
            f"dur={audit['training_duration_sec']:.2f}s"
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUT_COMP_DIR / "regression_comparison.csv", index=False)
    (OUT_COMP_DIR / "regression_comparison.json").write_text(
        json.dumps(comparison_rows, indent=2, default=str), encoding="utf-8"
    )
    (OUT_REG_DIR / "regression_training_summary.json").write_text(
        json.dumps(detailed_report, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== Regression Preliminary Validation Comparison ===")
    print(comp_df.to_string(index=False))
    return detailed_report


if __name__ == "__main__":
    run_regression_training()
