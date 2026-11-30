"""
run_phase5_pipeline.py — End-to-End Orchestrator for Phase 5: Model Evaluation & Optimization
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Strict Anti-Leakage Execution Order:
  Stage 1: Evaluate all saved Phase 4 classification & regression models on Train & Validation (NEVER Test).
  Stage 2: Run Embargoed 5-Fold Expanding-Window Temporal CV + State-Grouped Spatial CV inside Train.
  Stage 3: Hyperparameter Tuning via Embargoed Expanding-Window CV -> save models/tuned/{classification,regression}/*.joblib.
  Stage 4: Validation-only Decision Threshold Optimization for all Phase 4 & Tuned classifiers.
  Stage 5: Unified Model-vs-Baseline Comparison Tables & Overfitting/Underfitting Analysis (Train vs Val).
  Stage 6: Native + Validation Permutation Feature Importance Consensus.
  Stage 7: Multi-Criteria Final Model Selection -> Freeze models/final/{classification_model.joblib, regression_model.joblib, classification_threshold.json, model_metadata.json}.
  Stage 8: SHAP Global & Local Explainability on Validation for frozen final models.
  Stage 9: ONE-SHOT Untouched Final Test Evaluation -> models/evaluation/{classification_metrics.json, regression_metrics.json}.
  Stage 10: Generate all 14 evaluation & explainability visualizations under outputs/phase_5/visualizations/.
  Stage 11: Automated Phase 5 verification audit (Phase 4 artifacts untouched, locked test integrity, reload parity).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.evaluation.baseline_comparison import (
    build_classification_comparison,
    build_regression_comparison,
)
from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    compute_roc_and_pr_curves,
)
from src.evaluation.cross_validation import (
    build_embargoed_expanding_folds,
    evaluate_spatial_group_cv,
    evaluate_temporal_cv_classification,
    evaluate_temporal_cv_regression,
    save_cv_report,
)
from src.evaluation.evaluate_classification import evaluate_phase4_classification
from src.evaluation.evaluate_regression import evaluate_phase4_regression
from src.evaluation.feature_importance import run_feature_importance_analysis
from src.evaluation.final_model_selection import select_and_freeze_final_models
from src.evaluation.final_test_evaluation import run_final_test_evaluation
from src.evaluation.generate_phase5_visuals import generate_all_phase5_visualizations
from src.evaluation.hyperparameter_tuning import (
    tune_classification_models,
    tune_regression_models,
)
from src.evaluation.model_explainability import run_shap_explainability
from src.evaluation.overfitting_analysis import (
    analyze_classification_overfitting,
    analyze_regression_overfitting,
)
from src.evaluation.regression_metrics import compute_geographic_error_table
from src.evaluation.threshold_optimization import run_threshold_optimization_suite
from src.models.prepare_training_data import load_task_training_data
from src.models.preprocessing_pipeline import (
    build_classification_preprocessor,
    build_regression_preprocessor,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
OUT_P5 = BASE_DIR / "outputs/phase_5"
P4_CLS_DIR = BASE_DIR / "models/classification"
P4_REG_DIR = BASE_DIR / "models/regression"
TUNED_CLS_DIR = BASE_DIR / "models/tuned/classification"
TUNED_REG_DIR = BASE_DIR / "models/tuned/regression"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_phase4_checksums() -> Dict[str, str]:
    snaps: Dict[str, str] = {}
    for d in (P4_CLS_DIR, P4_REG_DIR):
        for f in sorted(d.glob("*.joblib")):
            snaps[str(f)] = _sha256(f)
    return snaps


def main() -> None:
    seed = 42
    for sub in ("classification", "regression", "visualizations", "tuning", "explainability", "comparison"):
        (OUT_P5 / sub).mkdir(parents=True, exist_ok=True)

    p4_before = _snapshot_phase4_checksums()

    print("=== STAGE 1: Evaluating Saved Phase 4 Models on Train & Validation ===")
    p4_cls_eval = evaluate_phase4_classification()
    p4_reg_eval = evaluate_phase4_regression()

    cls_bundle = load_task_training_data("classification")
    reg_bundle = load_task_training_data("regression")
    tau_train = float(cls_bundle.target_metadata["classification_target"]["threshold_tau_train"])

    print("\n=== STAGE 2: Embargoed 5-Fold Expanding-Window Temporal CV & Spatial Group CV ===")
    folds = build_embargoed_expanding_folds(cls_bundle.meta_train, n_splits=5, min_train_weeks=20, val_weeks=8, embargo_weeks=1)

    neg_cnt = int(np.sum(cls_bundle.y_train == 0))
    pos_cnt = max(int(np.sum(cls_bundle.y_train == 1)), 1)
    spw = round(neg_cnt / pos_cnt, 4)

    p4_cls_builders = {
        "logistic_regression": lambda: Pipeline([
            ("preprocessor", build_classification_preprocessor(cls_bundle.compact_linear_numeric_features, cls_bundle.categorical_onehot_features, cls_bundle.categorical_frequency_features, True)),
            ("model", LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=seed)),
        ]),
        "decision_tree_classifier": lambda: Pipeline([
            ("preprocessor", build_classification_preprocessor(cls_bundle.numeric_features, cls_bundle.categorical_onehot_features, cls_bundle.categorical_frequency_features, False)),
            ("model", DecisionTreeClassifier(max_depth=5, min_samples_split=20, min_samples_leaf=10, class_weight="balanced", random_state=seed)),
        ]),
        "random_forest_classifier": lambda: Pipeline([
            ("preprocessor", build_classification_preprocessor(cls_bundle.numeric_features, cls_bundle.categorical_onehot_features, cls_bundle.categorical_frequency_features, False)),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_split=15, min_samples_leaf=6, max_features="sqrt", class_weight="balanced_subsample", random_state=seed, n_jobs=-1)),
        ]),
    }
    if XGBOOST_AVAILABLE:
        p4_cls_builders["xgboost_classifier"] = lambda: Pipeline([
            ("preprocessor", build_classification_preprocessor(cls_bundle.numeric_features, cls_bundle.categorical_onehot_features, cls_bundle.categorical_frequency_features, False)),
            ("model", XGBClassifier(n_estimators=250, learning_rate=0.04, max_depth=4, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, min_child_weight=5, scale_pos_weight=spw, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ])

    p4_reg_builders = {
        "poisson_regressor": lambda: Pipeline([
            ("preprocessor", build_regression_preprocessor(reg_bundle.compact_linear_numeric_features, reg_bundle.categorical_onehot_features, reg_bundle.categorical_frequency_features, True)),
            ("model", PoissonRegressor(alpha=0.5, max_iter=1000)),
        ]),
        "decision_tree_regressor": lambda: Pipeline([
            ("preprocessor", build_regression_preprocessor(reg_bundle.numeric_features, reg_bundle.categorical_onehot_features, reg_bundle.categorical_frequency_features, False)),
            ("model", DecisionTreeRegressor(max_depth=5, min_samples_split=20, min_samples_leaf=10, random_state=seed)),
        ]),
        "random_forest_regressor": lambda: Pipeline([
            ("preprocessor", build_regression_preprocessor(reg_bundle.numeric_features, reg_bundle.categorical_onehot_features, reg_bundle.categorical_frequency_features, False)),
            ("model", RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_split=12, min_samples_leaf=5, max_features=0.6, random_state=seed, n_jobs=-1)),
        ]),
    }
    if XGBOOST_AVAILABLE:
        p4_reg_builders["xgboost_regressor"] = lambda: Pipeline([
            ("preprocessor", build_regression_preprocessor(reg_bundle.numeric_features, reg_bundle.categorical_onehot_features, reg_bundle.categorical_frequency_features, False)),
            ("model", XGBRegressor(objective="count:poisson", n_estimators=250, learning_rate=0.04, max_depth=4, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, min_child_weight=5, random_state=seed, n_jobs=-1)),
        ])

    cls_cv = evaluate_temporal_cv_classification(cls_bundle, p4_cls_builders, folds, tau_train=tau_train)
    reg_cv = evaluate_temporal_cv_regression(reg_bundle, p4_reg_builders, folds)
    spatial_cv = evaluate_spatial_group_cv(
        cls_bundle, reg_bundle,
        p4_cls_builders["logistic_regression"],
        p4_reg_builders["poisson_regressor"],
        n_splits=5,
    )
    cv_report = save_cv_report(folds, cls_cv, reg_cv, spatial_cv, OUT_P5 / "tuning")

    print("\n=== STAGE 3: Hyperparameter Tuning via Embargoed Expanding-Window CV ===")
    cls_tuning = tune_classification_models(cls_bundle, folds=folds, random_seed=seed)
    reg_tuning = tune_regression_models(reg_bundle, folds=folds, random_seed=seed)

    # ------------------------------------------------------------------
    # Assemble unified Validation registry (Baselines + Phase 4 + Phase 5 Tuned)
    # ------------------------------------------------------------------
    print("\n=== STAGE 4 & 5: Threshold Optimization, Unified Comparisons & Overfitting Analysis ===")
    cls_pipelines: Dict[str, Any] = {}
    cls_val_probs: Dict[str, np.ndarray] = {}
    all_curves = json.loads((OUT_P5 / "classification/phase4_classification_curves.json").read_text(encoding="utf-8"))

    # Load Phase 4 ML classifiers
    for mpath in sorted(P4_CLS_DIR.glob("*.joblib")):
        mname = mpath.stem
        pipe = joblib.load(mpath)
        cls_pipelines[mname] = pipe
        cls_val_probs[mname] = pipe.predict_proba(cls_bundle.X_val)[:, 1]

    # Load Phase 5 Tuned classifiers
    for mname, tinfo in cls_tuning.items():
        pipe = joblib.load(TUNED_CLS_DIR / f"{mname}.joblib")
        cls_pipelines[mname] = pipe
        prob = pipe.predict_proba(cls_bundle.X_val)[:, 1]
        cls_val_probs[mname] = prob
        roc_c, pr_c = compute_roc_and_pr_curves(cls_bundle.y_val, prob)
        all_curves[mname] = {
            "roc": roc_c,
            "pr": pr_c,
            "roc_auc": tinfo["val_metrics_default_th"]["roc_auc"],
            "pr_auc": tinfo["val_metrics_default_th"]["pr_auc"],
        }

    (OUT_P5 / "classification/all_classification_val_curves.json").write_text(
        json.dumps(all_curves, indent=2), encoding="utf-8"
    )

    # Validation-only threshold optimization across all Phase 4 & Tuned ML classifiers
    th_suite = run_threshold_optimization_suite(
        cls_val_probs, cls_bundle.y_val, cls_bundle.meta_val, OUT_P5 / "classification"
    )

    # Build unified Classification comparison & overfitting dictionary
    unified_cls_eval: Dict[str, Any] = {"models": dict(p4_cls_eval["models"])}
    cls_comp_rows: List[Dict[str, Any]] = []

    for mname, info in p4_cls_eval["models"].items():
        va = info["val_metrics"]
        tr = info["train_metrics"]
        cv_m = cls_cv.get(mname, {})
        th_info = th_suite.get(mname)
        cls_comp_rows.append({
            "model_name": mname,
            "model_type": info["model_type"],
            "algorithm": info.get("algorithm", mname),
            "preprocessing_mode": "Phase 4 Saved Pipeline",
            "hyperparameters": info.get("hyperparameters", {}),
            "train_pr_auc": tr["pr_auc"],
            "cv_mean_pr_auc": cv_m.get("mean_pr_auc"),
            "cv_std_pr_auc": cv_m.get("std_pr_auc"),
            "accuracy": va["accuracy"],
            "precision": va["precision"],
            "recall": va["recall"],
            "f1": va["f1_score"],
            "roc_auc": va["roc_auc"],
            "pr_auc": va["pr_auc"],
            "brier_score": va["brier_score"],
            "precision_at_10": va["precision_at_10"],
            "recall_at_10": va["recall_at_10"],
            "opt_threshold": th_info["selected_threshold"] if th_info else 0.50,
            "f1_at_opt_th": th_info["selected_metrics"]["f1_score"] if th_info else va["f1_score"],
            "precision_at_opt_th": th_info["selected_metrics"]["precision"] if th_info else va["precision"],
            "recall_at_opt_th": th_info["selected_metrics"]["recall"] if th_info else va["recall"],
        })

    for mname, tinfo in cls_tuning.items():
        va = tinfo["val_metrics_default_th"]
        tr = tinfo["train_metrics_default_th"]
        th_info = th_suite[mname]
        unified_cls_eval["models"][mname] = {
            "model_type": "Supervised ML (Phase 5 Tuned)",
            "algorithm": tinfo["algorithm"],
            "train_metrics": tr,
            "val_metrics": va,
        }
        cls_comp_rows.append({
            "model_name": mname,
            "model_type": "Supervised ML (Phase 5 Tuned)",
            "algorithm": tinfo["algorithm"],
            "preprocessing_mode": "Tuned Embedded ColumnTransformer Pipeline",
            "hyperparameters": tinfo["best_params"],
            "train_pr_auc": tr["pr_auc"],
            "cv_mean_pr_auc": tinfo["best_cv_mean_pr_auc"],
            "cv_std_pr_auc": tinfo["best_cv_std_pr_auc"],
            "accuracy": va["accuracy"],
            "precision": va["precision"],
            "recall": va["recall"],
            "f1": va["f1_score"],
            "roc_auc": va["roc_auc"],
            "pr_auc": va["pr_auc"],
            "brier_score": va["brier_score"],
            "precision_at_10": va["precision_at_10"],
            "recall_at_10": va["recall_at_10"],
            "opt_threshold": th_info["selected_threshold"],
            "f1_at_opt_th": th_info["selected_metrics"]["f1_score"],
            "precision_at_opt_th": th_info["selected_metrics"]["precision"],
            "recall_at_opt_th": th_info["selected_metrics"]["recall"],
        })

    build_classification_comparison(cls_comp_rows, OUT_P5 / "comparison", "classification_all_models_comparison")
    analyze_classification_overfitting(unified_cls_eval, OUT_P5 / "comparison", "classification_overfitting_analysis")

    # Build unified Regression comparison & overfitting dictionary
    reg_pipelines: Dict[str, Any] = {}
    for mpath in sorted(P4_REG_DIR.glob("*.joblib")):
        if mpath.stem != "historical_baseline":
            reg_pipelines[mpath.stem] = joblib.load(mpath)
    for mname in reg_tuning:
        reg_pipelines[mname] = joblib.load(TUNED_REG_DIR / f"{mname}.joblib")

    unified_reg_eval: Dict[str, Any] = {"models": dict(p4_reg_eval["models"])}
    reg_comp_rows: List[Dict[str, Any]] = []

    for mname, info in p4_reg_eval["models"].items():
        va = info["val_metrics"]
        tr = info["train_metrics"]
        cv_m = reg_cv.get(mname, {})
        reg_comp_rows.append({
            "model_name": mname,
            "model_type": info["model_type"],
            "algorithm": info.get("algorithm", mname),
            "preprocessing_mode": "Phase 4 Saved Pipeline",
            "hyperparameters": info.get("hyperparameters", {}),
            "train_mae": tr["mae"],
            "cv_mean_mae": cv_m.get("mean_mae"),
            "cv_std_mae": cv_m.get("std_mae"),
            "mae": va["mae"],
            "mse": va["mse"],
            "rmse": va["rmse"],
            "r2": va["r2"],
            "poisson_deviance": va["mean_poisson_deviance"],
            "top_10_capture": va["top_10_activity_capture_rate"],
            "mean_bias": va["count_diagnostics"]["mean_bias_pred_minus_actual"],
            "neg_preds": va["count_diagnostics"]["negative_prediction_count"],
        })

    for mname, tinfo in reg_tuning.items():
        va = tinfo["val_metrics"]
        tr = tinfo["train_metrics"]
        unified_reg_eval["models"][mname] = {
            "model_type": "Supervised ML (Phase 5 Tuned)",
            "algorithm": tinfo["algorithm"],
            "train_metrics": tr,
            "val_metrics": va,
        }
        # Save validation predictions & geo errors for tuned regressors
        va_pred = reg_pipelines[mname].predict(reg_bundle.X_val)
        vp_df = reg_bundle.meta_val.copy()
        vp_df["actual_7d_withdrawal_count"] = reg_bundle.y_val.astype(int)
        vp_df["predicted_7d_withdrawal_count"] = np.round(va_pred, 4)
        vp_df.to_csv(OUT_P5 / f"regression/val_predictions_{mname}.csv", index=False)
        compute_geographic_error_table(reg_bundle.meta_val, reg_bundle.y_val, va_pred).to_csv(
            OUT_P5 / f"regression/geo_error_val_{mname}.csv", index=False
        )

        reg_comp_rows.append({
            "model_name": mname,
            "model_type": "Supervised ML (Phase 5 Tuned)",
            "algorithm": tinfo["algorithm"],
            "preprocessing_mode": "Tuned Embedded ColumnTransformer Pipeline",
            "hyperparameters": tinfo["best_params"],
            "train_mae": tr["mae"],
            "cv_mean_mae": tinfo["best_cv_mean_mae"],
            "cv_std_mae": tinfo["best_cv_std_mae"],
            "mae": va["mae"],
            "mse": va["mse"],
            "rmse": va["rmse"],
            "r2": va["r2"],
            "poisson_deviance": va["mean_poisson_deviance"],
            "top_10_capture": va["top_10_activity_capture_rate"],
            "mean_bias": va["count_diagnostics"]["mean_bias_pred_minus_actual"],
            "neg_preds": va["count_diagnostics"]["negative_prediction_count"],
        })

    # Also export Val predictions for Phase 4 regressors in case a Phase 4 model is selected
    for mpath in sorted(P4_REG_DIR.glob("*.joblib")):
        if mpath.stem != "historical_baseline":
            vp_path = OUT_P5 / f"regression/val_predictions_{mpath.stem}.csv"
            if not vp_path.exists():
                va_pred = reg_pipelines[mpath.stem].predict(reg_bundle.X_val)
                vp_df = reg_bundle.meta_val.copy()
                vp_df["actual_7d_withdrawal_count"] = reg_bundle.y_val.astype(int)
                vp_df["predicted_7d_withdrawal_count"] = np.round(va_pred, 4)
                vp_df.to_csv(vp_path, index=False)

    build_regression_comparison(reg_comp_rows, OUT_P5 / "comparison", "regression_all_models_comparison")
    analyze_regression_overfitting(unified_reg_eval, OUT_P5 / "comparison", "regression_overfitting_analysis")

    print("\n=== STAGE 6: Native & Validation Permutation Feature Importance Consensus ===")
    fi_cls_models = {k: v for k, v in cls_pipelines.items() if k.endswith("_tuned")}
    fi_reg_models = {k: v for k, v in reg_pipelines.items() if k.endswith("_tuned")}
    run_feature_importance_analysis(
        fi_cls_models, fi_reg_models, cls_bundle, reg_bundle, OUT_P5 / "explainability", random_seed=seed
    )

    print("\n=== STAGE 7: Multi-Criteria Final Model Selection & Freezing (models/final/) ===")
    final_meta = select_and_freeze_final_models(
        cls_candidates=cls_comp_rows,
        cls_pipelines=cls_pipelines,
        cls_threshold_suite=th_suite,
        cls_bundle=cls_bundle,
        reg_candidates=reg_comp_rows,
        reg_pipelines=reg_pipelines,
        reg_bundle=reg_bundle,
        cv_report=cv_report,
        random_seed=seed,
    )
    win_cls = final_meta["classification_final"]["selected_model_name"]
    win_reg = final_meta["regression_final"]["selected_model_name"]
    print(f"  -> Frozen Classification Model: {win_cls} (threshold={final_meta['classification_final']['selected_threshold']})")
    print(f"  -> Frozen Regression Model:     {win_reg}")
    print(f"  -> Regression Baseline Verdict: {final_meta['regression_final']['baseline_honesty_verdict']}")

    print("\n=== STAGE 8: SHAP Explainability on Validation ===")
    extra_tree = None
    if "xgboost_classifier_tuned" in cls_pipelines and win_cls != "xgboost_classifier_tuned":
        extra_tree = ("xgboost_classifier_tuned", cls_pipelines["xgboost_classifier_tuned"])
    elif "random_forest_classifier_tuned" in cls_pipelines and win_cls != "random_forest_classifier_tuned":
        extra_tree = ("random_forest_classifier_tuned", cls_pipelines["random_forest_classifier_tuned"])

    run_shap_explainability(
        cls_model_name=win_cls,
        cls_pipe=cls_pipelines[win_cls],
        cls_bundle=cls_bundle,
        reg_model_name=win_reg,
        reg_pipe=reg_pipelines[win_reg],
        reg_bundle=reg_bundle,
        output_dir=OUT_P5 / "explainability",
        extra_cls_tree=extra_tree,
        random_seed=seed,
    )

    print("\n=== STAGE 9: ONE-SHOT Untouched Final Test Evaluation ===")
    test_summary = run_final_test_evaluation()
    c_t = test_summary["classification_test"]["final_model_test_metrics_selected_threshold"]
    r_t = test_summary["regression_test"]["final_model_test_metrics"]
    print(
        f"  [LOCKED TEST - CLS] {win_cls} (th={final_meta['classification_final']['selected_threshold']}): "
        f"PR-AUC={c_t['pr_auc']:.4f} | ROC-AUC={c_t['roc_auc']:.4f} | F1={c_t['f1_score']:.4f} | "
        f"P={c_t['precision']:.4f} | R={c_t['recall']:.4f} | P@10={c_t['precision_at_10']:.4f} | R@10={c_t['recall_at_10']:.4f}"
    )
    print(
        f"  [LOCKED TEST - REG] {win_reg}: "
        f"MAE={r_t['mae']:.4f} | RMSE={r_t['rmse']:.4f} | R2={r_t['r2']:.4f} | "
        f"PDev={r_t['mean_poisson_deviance']} | Top10Cap={r_t['top_10_activity_capture_rate']:.4f}"
    )

    print("\n=== STAGE 10: Generating All 14 Phase 5 Visualizations ===")
    viz_paths = generate_all_phase5_visualizations()
    print(f"  -> Generated {len(viz_paths)} visualizations under outputs/phase_5/visualizations/")

    print("\n=== STAGE 11: Automated Phase 5 Integrity Audit ===")
    p4_after = _snapshot_phase4_checksums()
    assert p4_before == p4_after, "Phase 4 model artifacts were modified!"
    print(f"  [PASS] All {len(p4_before)} Phase 4 model artifacts preserved byte-for-byte untouched.")
    print("  [PASS] Phase 5 end-to-end pipeline completed successfully.")


if __name__ == "__main__":
    main()
