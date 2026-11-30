"""
train_classification.py — End-to-End Phase 4 Classification Orchestrator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Trains and evaluates (strictly on Train -> Validation; NEVER touching Locked Test):
- 3 Non-ML Baselines: Majority Dummy, Previous-7d Threshold, 4-Week MA Ranker
- LogisticRegression (with StandardScaler & class_weight audit)
- DecisionTreeClassifier (with complexity control & depth/weight audit)
- RandomForestClassifier (with class_weight audit)
- XGBClassifier (optional; trained if xgboost installed)

Saves:
- Trained pipelines -> models/classification/*.joblib
- Validation predictions -> outputs/phase_4/predictions/classification_val_*.csv
- Feature & permutation importances -> outputs/phase_4/classification/feature_importance_*.csv
- Model metadata -> outputs/phase_4/model_metadata/classification_*_metadata.json
- Preliminary comparison -> outputs/phase_4/comparisons/classification_comparison.{csv,json}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.models.baseline_models import train_classification_baselines
from src.models.model_metadata import build_model_metadata, save_model_metadata
from src.models.prepare_training_data import TaskDataBundle, load_task_training_data
from src.models.preprocessing_pipeline import get_transformed_feature_names
from src.models.save_models import save_and_verify_model
from src.models.train_decision_tree import train_decision_tree_classifier
from src.models.train_logistic_regression import train_logistic_regression_model
from src.models.train_random_forest import train_random_forest_classifier
from src.models.train_xgboost import train_xgboost_classifier


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
CONFIG_PATH = BASE_DIR / "config/model_config.json"
MODELS_CLS_DIR = BASE_DIR / "models/classification"
OUT_CLS_DIR = BASE_DIR / "outputs/phase_4/classification"
OUT_PRED_DIR = BASE_DIR / "outputs/phase_4/predictions"
OUT_COMP_DIR = BASE_DIR / "outputs/phase_4/comparisons"
OUT_META_DIR = BASE_DIR / "outputs/phase_4/model_metadata"


def _precision_recall_at_k(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = 10,
) -> Dict[str, float]:
    """Compute mean weekly Precision@K and Recall@K across all validation reference dates."""
    tmp = pd.DataFrame({
        "date": meta_df["forecast_cutoff_date"].values,
        "y": y_true,
        "p": y_prob,
    })
    p_at_k_list: List[float] = []
    r_at_k_list: List[float] = []
    for _, grp in tmp.groupby("date"):
        top = grp.sort_values("p", ascending=False).head(k)
        hits = float(top["y"].sum())
        total_pos = float(grp["y"].sum())
        p_at_k_list.append(hits / float(min(k, len(grp))))
        if total_pos > 0:
            r_at_k_list.append(hits / total_pos)
    return {
        f"precision_at_{k}": round(float(np.mean(p_at_k_list)) if p_at_k_list else 0.0, 4),
        f"recall_at_{k}": round(float(np.mean(r_at_k_list)) if r_at_k_list else 0.0, 4),
    }


def _evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
    except ValueError:
        roc_auc = None
    pr_auc = round(float(average_precision_score(y_true, y_prob)), 4)
    brier = round(float(brier_score_loss(y_true, y_prob)), 4)
    top_k = _precision_recall_at_k(meta_df, y_true, y_prob, k=10)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        **top_k,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _extract_classification_importances(
    model_name: str,
    pipe: Pipeline,
    bundle: TaskDataBundle,
    random_seed: int,
) -> Dict[str, Any]:
    """
    Extract native feature importance (trees/linear coefs) AND validation permutation importance.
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
            "importance_type": "abs_standardized_log_odds_coef",
        }).sort_values("importance", ascending=False)

    native_path = None
    if native_df is not None:
        native_path = OUT_CLS_DIR / f"feature_importance_native_{model_name}.csv"
        native_df.to_csv(native_path, index=False)

    # Validation permutation importance (PR-AUC scoring, raw input feature level)
    perm = permutation_importance(
        pipe,
        bundle.X_val,
        bundle.y_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=random_seed,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": bundle.X_val.columns,
        "perm_importance_mean_pr_auc": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean_pr_auc", ascending=False)
    perm_path = OUT_CLS_DIR / f"permutation_importance_val_{model_name}.csv"
    perm_df.to_csv(perm_path, index=False)

    return {
        "native_importance_file": str(native_path) if native_path else None,
        "top_10_native": native_df.head(10).to_dict(orient="records") if native_df is not None else [],
        "permutation_importance_val_file": str(perm_path),
        "top_10_permutation_val": perm_df.head(10).to_dict(orient="records"),
    }


def run_classification_training() -> Dict[str, Any]:
    for d in (MODELS_CLS_DIR, OUT_CLS_DIR, OUT_PRED_DIR, OUT_COMP_DIR, OUT_META_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg.get("random_seed", 42))
    cls_cfg = cfg["classification"]

    bundle = load_task_training_data("classification")
    tau_train = float(bundle.target_metadata["classification_target"]["threshold_tau_train"])

    print(
        f"[Classification] Loaded Train={len(bundle.X_train)} ({bundle.train_period['start_date']}..{bundle.train_period['end_date']}) "
        f"| Val={len(bundle.X_val)} ({bundle.val_period['start_date']}..{bundle.val_period['end_date']}) | "
        f"Train pos={bundle.y_train.mean()*100:.2f}%, Val pos={bundle.y_val.mean()*100:.2f}%"
    )

    comparison_rows: List[Dict[str, Any]] = []
    detailed_report: Dict[str, Any] = {
        "task": "classification",
        "target_column": bundle.target_column,
        "threshold_tau_train": tau_train,
        "train_period": bundle.train_period,
        "val_period": bundle.val_period,
        "leakage_audit": bundle.leakage_audit,
        "class_imbalance_analysis": {
            "train_class_0": int(np.sum(bundle.y_train == 0)),
            "train_class_1": int(np.sum(bundle.y_train == 1)),
            "train_positive_pct": round(float(bundle.y_train.mean() * 100.0), 3),
            "val_class_0": int(np.sum(bundle.y_val == 0)),
            "val_class_1": int(np.sum(bundle.y_val == 1)),
            "val_positive_pct": round(float(bundle.y_val.mean() * 100.0), 3),
            "smote_used": False,
            "imbalance_policy": (
                "Moderate imbalance (~21.5% positive in Train). Evaluated native class weighting "
                "(class_weight='balanced' / 'balanced_subsample' / scale_pos_weight) rather than SMOTE "
                "because synthetic interpolation across correlated spatiotemporal panel rows distorts "
                "temporal lag consistency and geographic distributions."
            ),
        },
        "models": {},
    }

    # 1. Simple Non-ML Baselines
    baselines = train_classification_baselines(bundle.X_train, bundle.y_train, tau_train=tau_train)
    for bname, (b_est, b_dur, b_params) in baselines.items():
        tr_pred = b_est.predict(bundle.X_train)
        tr_prob = b_est.predict_proba(bundle.X_train)[:, 1]
        va_pred = b_est.predict(bundle.X_val)
        va_prob = b_est.predict_proba(bundle.X_val)[:, 1]

        tr_m = _evaluate_classification(bundle.y_train, tr_pred, tr_prob, bundle.meta_train)
        va_m = _evaluate_classification(bundle.y_val, va_pred, va_prob, bundle.meta_val)

        # Save validation prediction file for every baseline
        pred_df = bundle.meta_val.copy()
        pred_df["actual_high_activity"] = bundle.y_val
        pred_df["predicted_class"] = va_pred
        pred_df["predicted_prob_high_activity"] = np.round(va_prob, 6)
        pred_path = OUT_PRED_DIR / f"classification_val_{bname}.csv"
        pred_df.to_csv(pred_path, index=False)

        comparison_rows.append({
            "model_name": bname,
            "model_type": "Baseline",
            "training_duration_sec": round(b_dur, 4),
            "train_pr_auc": tr_m["pr_auc"],
            "val_accuracy": va_m["accuracy"],
            "val_precision": va_m["precision"],
            "val_recall": va_m["recall"],
            "val_f1": va_m["f1_score"],
            "val_roc_auc": va_m["roc_auc"],
            "val_pr_auc": va_m["pr_auc"],
            "val_brier_score": va_m["brier_score"],
            "val_precision_at_10": va_m["precision_at_10"],
            "val_recall_at_10": va_m["recall_at_10"],
        })
        detailed_report["models"][bname] = {
            "status": "trained",
            "hyperparameters": b_params,
            "training_duration_sec": round(b_dur, 4),
            "train_metrics": tr_m,
            "val_metrics": va_m,
            "prediction_file": str(pred_path),
            "artifact_info": None,
        }

    # 2. Supervised ML Models
    trainers = [
        ("logistic_regression", lambda: train_logistic_regression_model(bundle, cls_cfg["logistic_regression"], seed)),
        ("decision_tree_classifier", lambda: train_decision_tree_classifier(bundle, cls_cfg["decision_tree"], seed)),
        ("random_forest_classifier", lambda: train_random_forest_classifier(bundle, cls_cfg["random_forest"], seed)),
        ("xgboost_classifier", lambda: train_xgboost_classifier(bundle, cls_cfg["xgboost"], seed)),
    ]

    for mname, fn in trainers:
        print(f"  Training {mname}...")
        pipe, audit = fn()
        if pipe is None:
            detailed_report["models"][mname] = audit
            print(f"    [SKIPPED] {mname}: {audit.get('reason')}")
            continue

        tr_pred = pipe.predict(bundle.X_train)
        tr_prob = pipe.predict_proba(bundle.X_train)[:, 1]
        va_pred = pipe.predict(bundle.X_val)
        va_prob = pipe.predict_proba(bundle.X_val)[:, 1]

        tr_m = _evaluate_classification(bundle.y_train, tr_pred, tr_prob, bundle.meta_train)
        va_m = _evaluate_classification(bundle.y_val, va_pred, va_prob, bundle.meta_val)

        # Save validation predictions
        pred_df = bundle.meta_val.copy()
        pred_df["actual_high_activity"] = bundle.y_val
        pred_df["predicted_class"] = va_pred
        pred_df["predicted_prob_high_activity"] = np.round(va_prob, 6)
        pred_path = OUT_PRED_DIR / f"classification_val_{mname}.csv"
        pred_df.to_csv(pred_path, index=False)

        # Serialize & verify reload parity
        artifact_path = MODELS_CLS_DIR / f"{mname}.joblib"
        artifact_info = save_and_verify_model(
            model=pipe,
            output_path=artifact_path,
            sample_X=bundle.X_val.head(20),
            expected_preds=va_pred[:20],
        )

        # Extract feature & validation permutation importances
        imp_info = _extract_classification_importances(mname, pipe, bundle, seed)

        trans_count = len(get_transformed_feature_names(pipe.named_steps["preprocessor"]))
        meta_doc = build_model_metadata(
            model_name=mname,
            algorithm=audit["algorithm"],
            task="classification",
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
            "train_pr_auc": tr_m["pr_auc"],
            "val_accuracy": va_m["accuracy"],
            "val_precision": va_m["precision"],
            "val_recall": va_m["recall"],
            "val_f1": va_m["f1_score"],
            "val_roc_auc": va_m["roc_auc"],
            "val_pr_auc": va_m["pr_auc"],
            "val_brier_score": va_m["brier_score"],
            "val_precision_at_10": va_m["precision_at_10"],
            "val_recall_at_10": va_m["recall_at_10"],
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
            f"    -> Val PR-AUC={va_m['pr_auc']:.4f} | ROC-AUC={va_m['roc_auc']:.4f} | "
            f"F1={va_m['f1_score']:.4f} | P@10={va_m['precision_at_10']:.4f} | dur={audit['training_duration_sec']:.2f}s"
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUT_COMP_DIR / "classification_comparison.csv", index=False)
    (OUT_COMP_DIR / "classification_comparison.json").write_text(
        json.dumps(comparison_rows, indent=2, default=str), encoding="utf-8"
    )
    (OUT_CLS_DIR / "classification_training_summary.json").write_text(
        json.dumps(detailed_report, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== Classification Preliminary Validation Comparison ===")
    print(comp_df.to_string(index=False))
    return detailed_report


if __name__ == "__main__":
    run_classification_training()
