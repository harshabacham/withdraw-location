"""
overfitting_analysis.py — Train vs Validation Generalization, Overfitting & Underfitting Diagnostics
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def analyze_classification_overfitting(
    cls_eval: Dict[str, Any],
    output_dir: str | Path,
    filename_prefix: str = "classification_overfitting_analysis",
) -> Dict[str, Any]:
    """Compare Train vs Validation F1, ROC-AUC, and PR-AUC across classification models."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for mname, info in cls_eval["models"].items():
        tr = info["train_metrics"]
        va = info["val_metrics"]
        f1_gap = round(float(tr["f1_score"]) - float(va["f1_score"]), 4)
        roc_gap = (
            round(float(tr["roc_auc"]) - float(va["roc_auc"]), 4)
            if tr["roc_auc"] is not None and va["roc_auc"] is not None
            else None
        )
        pr_gap = round(float(tr["pr_auc"]) - float(va["pr_auc"]), 4)

        if info["model_type"] == "Baseline":
            regime = "Non-ML Baseline Reference"
            action = "Use as benchmark floor (not fitted with complex parameters)."
        elif float(tr["pr_auc"]) < 0.55 and float(va["pr_auc"]) < 0.45:
            regime = "Underfitting"
            action = "Increase model expressiveness or enrich temporal/spatial predictors."
        elif pr_gap > 0.20 or (roc_gap is not None and roc_gap > 0.10):
            regime = "Severe Overfitting"
            action = "Apply stronger regularization (reduce max_depth, increase min_samples_leaf/reg_lambda/min_child_weight, prune noisy features)."
        elif pr_gap > 0.12 or (roc_gap is not None and roc_gap > 0.05):
            regime = "Moderate Overfitting"
            action = "Tighten regularization and tune complexity via embargoed chronological CV."
        else:
            regime = "Well-Generalized (Low Variance Gap)"
            action = "Tune L2 strength C and optimize decision threshold strictly on Validation."

        rows.append({
            "model_name": mname,
            "model_type": info["model_type"],
            "train_f1": tr["f1_score"],
            "val_f1": va["f1_score"],
            "f1_gap_train_minus_val": f1_gap,
            "train_roc_auc": tr["roc_auc"],
            "val_roc_auc": va["roc_auc"],
            "roc_auc_gap": roc_gap,
            "train_pr_auc": tr["pr_auc"],
            "val_pr_auc": va["pr_auc"],
            "pr_auc_gap": pr_gap,
            "diagnosis": regime,
            "recommended_action": action,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{filename_prefix}.csv", index=False)
    payload = {"task": "classification", "analysis": rows}
    (out_dir / f"{filename_prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def analyze_regression_overfitting(
    reg_eval: Dict[str, Any],
    output_dir: str | Path,
    filename_prefix: str = "regression_overfitting_analysis",
) -> Dict[str, Any]:
    """Compare Train vs Validation MAE, RMSE, and R² across regression models."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for mname, info in reg_eval["models"].items():
        tr = info["train_metrics"]
        va = info["val_metrics"]
        mae_gap = round(float(va["mae"]) - float(tr["mae"]), 4)  # positive => worse on Val
        rmse_gap = round(float(va["rmse"]) - float(tr["rmse"]), 4)
        r2_gap = (
            round(float(tr["r2"]) - float(va["r2"]), 4)
            if tr["r2"] is not None and va["r2"] is not None
            else None
        )

        if info["model_type"] == "Baseline":
            regime = "Non-ML Baseline Reference"
            action = "Use as benchmark floor; expanding historical mean shows lower summer Val MAE due to lower Val variance."
        elif float(tr["r2"] or 0.0) < 0.25 and float(va["r2"] or 0.0) < 0.25:
            regime = "Underfitting"
            action = "Increase model flexibility or capture non-linear lag/seasonal patterns."
        elif mae_gap > 0.50 or rmse_gap > 0.70 or (r2_gap is not None and r2_gap > 0.20):
            regime = "Severe Overfitting"
            action = "Strongly constrain tree depth, raise min_samples_leaf/reg_lambda, and limit noisy high-variance features."
        elif mae_gap > 0.20 or rmse_gap > 0.30 or (r2_gap is not None and r2_gap > 0.10):
            regime = "Moderate Overfitting"
            action = "Increase regularization strength via embargoed chronological CV."
        else:
            regime = "Low Generalization Gap (Bias-Dominated / Mild Noise)"
            action = "Increase L2 regularization (alpha) to shrink collinear 30-day share features toward stable historical mean."

        rows.append({
            "model_name": mname,
            "model_type": info["model_type"],
            "train_mae": tr["mae"],
            "val_mae": va["mae"],
            "mae_degradation_val_minus_train": mae_gap,
            "train_rmse": tr["rmse"],
            "val_rmse": va["rmse"],
            "rmse_degradation_val_minus_train": rmse_gap,
            "train_r2": tr["r2"],
            "val_r2": va["r2"],
            "r2_gap_train_minus_val": r2_gap,
            "diagnosis": regime,
            "recommended_action": action,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{filename_prefix}.csv", index=False)
    payload = {"task": "regression", "analysis": rows}
    (out_dir / f"{filename_prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
