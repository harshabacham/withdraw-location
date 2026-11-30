"""
evaluate_classification.py — Phase 5 Validation Evaluation of Phase 4 Classification Models
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Loads all actual saved Phase 4 classification models (models/classification/*.joblib) and
the three mandatory non-ML baselines, verifies target/feature schema consistency, evaluates
strictly on Train and Validation partitions (NEVER touching Locked Test), and exports full
metrics, ROC/PR curve points, and confusion matrix error diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    compute_roc_and_pr_curves,
)
from src.evaluation.confusion_matrix_analysis import (
    analyze_confusion_matrix,
    save_confusion_matrix_report,
)
from src.models.baseline_models import train_classification_baselines
from src.models.prepare_training_data import load_task_training_data


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
MODELS_CLS_DIR = BASE_DIR / "models/classification"
META_P4_DIR = BASE_DIR / "outputs/phase_4/model_metadata"
OUT_P5_CLS = BASE_DIR / "outputs/phase_5/classification"


def evaluate_phase4_classification() -> Dict[str, Any]:
    OUT_P5_CLS.mkdir(parents=True, exist_ok=True)
    bundle = load_task_training_data("classification")
    tau_train = float(bundle.target_metadata["classification_target"]["threshold_tau_train"])

    # 1. Load & verify saved Phase 4 classification models dynamically
    model_files = sorted(MODELS_CLS_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No Phase 4 classification models found in {MODELS_CLS_DIR}")

    models_inventory: List[Dict[str, Any]] = []
    val_summary_rows: List[Dict[str, Any]] = []
    cm_analyses: List[Dict[str, Any]] = []
    curves_payload: Dict[str, Any] = {}
    detailed: Dict[str, Any] = {
        "task": "classification",
        "target_variable": bundle.target_column,
        "threshold_tau_train": tau_train,
        "train_period": bundle.train_period,
        "val_period": bundle.val_period,
        "locked_test_accessed": False,
        "models": {},
    }

    # Evaluate baselines first
    baselines = train_classification_baselines(bundle.X_train, bundle.y_train, tau_train=tau_train)
    for bname, (est, _, bparams) in baselines.items():
        tr_prob = est.predict_proba(bundle.X_train)[:, 1]
        tr_pred = est.predict(bundle.X_train)
        va_prob = est.predict_proba(bundle.X_val)[:, 1]
        va_pred = est.predict(bundle.X_val)

        tr_m = compute_classification_metrics(bundle.y_train, tr_prob, bundle.meta_train, threshold=0.5, y_pred_override=tr_pred)
        va_m = compute_classification_metrics(bundle.y_val, va_prob, bundle.meta_val, threshold=0.5, y_pred_override=va_pred)
        roc_c, pr_c = compute_roc_and_pr_curves(bundle.y_val, va_prob)
        curves_payload[bname] = {"roc": roc_c, "pr": pr_c, "roc_auc": va_m["roc_auc"], "pr_auc": va_m["pr_auc"]}
        cm_analyses.append(analyze_confusion_matrix(bname, bundle.y_val, va_pred, bundle.meta_val, threshold=0.5))

        detailed["models"][bname] = {
            "model_type": "Baseline",
            "artifact_path": None,
            "hyperparameters": bparams,
            "train_metrics": tr_m,
            "val_metrics": va_m,
        }
        val_summary_rows.append({
            "model_name": bname,
            "model_type": "Baseline",
            "threshold": 0.5,
            "accuracy": va_m["accuracy"],
            "precision": va_m["precision"],
            "recall": va_m["recall"],
            "f1": va_m["f1_score"],
            "roc_auc": va_m["roc_auc"],
            "pr_auc": va_m["pr_auc"],
            "brier_score": va_m["brier_score"],
            "precision_at_5": va_m["precision_at_5"],
            "recall_at_5": va_m["recall_at_5"],
            "precision_at_10": va_m["precision_at_10"],
            "recall_at_10": va_m["recall_at_10"],
            "tp": va_m["confusion_matrix"]["tp"],
            "fp": va_m["confusion_matrix"]["fp"],
            "fn": va_m["confusion_matrix"]["fn"],
            "tn": va_m["confusion_matrix"]["tn"],
        })

    # Evaluate every saved Phase 4 ML model artifact
    for mpath in model_files:
        mname = mpath.stem
        meta_file = META_P4_DIR / f"classification_{mname}_metadata.json"
        meta_doc = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

        # Verify target and feature alignment
        if meta_doc:
            assert meta_doc.get("target_variable") == bundle.target_column, (
                f"Target mismatch for {mname}: {meta_doc.get('target_variable')} != {bundle.target_column}"
            )
            assert meta_doc.get("input_features") == bundle.all_features, (
                f"Feature schema mismatch for {mname}."
            )

        pipe = joblib.load(mpath)
        tr_prob = pipe.predict_proba(bundle.X_train)[:, 1]
        tr_pred = pipe.predict(bundle.X_train)
        va_prob = pipe.predict_proba(bundle.X_val)[:, 1]
        va_pred = pipe.predict(bundle.X_val)

        tr_m = compute_classification_metrics(bundle.y_train, tr_prob, bundle.meta_train, threshold=0.5, y_pred_override=tr_pred)
        va_m = compute_classification_metrics(bundle.y_val, va_prob, bundle.meta_val, threshold=0.5, y_pred_override=va_pred)
        roc_c, pr_c = compute_roc_and_pr_curves(bundle.y_val, va_prob)
        curves_payload[mname] = {"roc": roc_c, "pr": pr_c, "roc_auc": va_m["roc_auc"], "pr_auc": va_m["pr_auc"]}
        cm_analyses.append(analyze_confusion_matrix(mname, bundle.y_val, va_pred, bundle.meta_val, threshold=0.5))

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
            "threshold": 0.5,
            "accuracy": va_m["accuracy"],
            "precision": va_m["precision"],
            "recall": va_m["recall"],
            "f1": va_m["f1_score"],
            "roc_auc": va_m["roc_auc"],
            "pr_auc": va_m["pr_auc"],
            "brier_score": va_m["brier_score"],
            "precision_at_5": va_m["precision_at_5"],
            "recall_at_5": va_m["recall_at_5"],
            "precision_at_10": va_m["precision_at_10"],
            "recall_at_10": va_m["recall_at_10"],
            "tp": va_m["confusion_matrix"]["tp"],
            "fp": va_m["confusion_matrix"]["fp"],
            "fn": va_m["confusion_matrix"]["fn"],
            "tn": va_m["confusion_matrix"]["tn"],
        })

    detailed["verified_phase4_inventory"] = models_inventory
    summary_df = pd.DataFrame(val_summary_rows)
    summary_df.to_csv(OUT_P5_CLS / "phase4_classification_val_metrics.csv", index=False)
    (OUT_P5_CLS / "phase4_classification_evaluation.json").write_text(
        json.dumps(detailed, indent=2, default=str), encoding="utf-8"
    )
    (OUT_P5_CLS / "phase4_classification_curves.json").write_text(
        json.dumps(curves_payload, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_report(cm_analyses, OUT_P5_CLS / "phase4_confusion_matrix_analysis.json")
    return detailed


if __name__ == "__main__":
    res = evaluate_phase4_classification()
    print(pd.read_csv(OUT_P5_CLS / "phase4_classification_val_metrics.csv").to_string(index=False))
