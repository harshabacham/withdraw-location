"""
threshold_optimization.py — Validation-Only Classification Decision Threshold Optimization
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Sweeps probability thresholds [0.05 .. 0.95] strictly on the Validation partition (NEVER Test),
comparing:
- Default threshold (0.50)
- F1-maximizing threshold (primary balanced operating point)
- High-recall operational threshold (highest F1 subject to Recall >= 0.70)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.confusion_matrix_analysis import analyze_confusion_matrix


def sweep_thresholds_on_validation(
    model_name: str,
    y_val: np.ndarray,
    val_prob: np.ndarray,
    meta_val: pd.DataFrame,
    thresholds: np.ndarray | None = None,
    min_operational_recall: float = 0.70,
) -> Dict[str, Any]:
    """Evaluate classification metrics across thresholds strictly on Validation data."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    sweep_rows: List[Dict[str, Any]] = []
    for th in thresholds:
        m = compute_classification_metrics(y_val, val_prob, meta_val, threshold=float(th), k_values=(10,))
        cm = m["confusion_matrix"]
        sweep_rows.append({
            "threshold": round(float(th), 2),
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "specificity": m["specificity"],
            "fpr": m["false_positive_rate"],
            "fnr": m["false_negative_rate"],
            "alert_count": cm["tp"] + cm["fp"],
            "tp": cm["tp"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tn": cm["tn"],
        })

    sweep_df = pd.DataFrame(sweep_rows)
    default_row = sweep_df.loc[(sweep_df["threshold"] - 0.50).abs().idxmin()].to_dict()

    # Best F1 threshold (tie-break toward higher recall, then closer to 0.50)
    best_f1_df = sweep_df.sort_values(
        ["f1_score", "recall", "precision"], ascending=[False, False, False]
    )
    best_f1_row = best_f1_df.iloc[0].to_dict()

    # Best operational high-recall threshold (Recall >= min_operational_recall, maximizing F1 then Precision)
    recall_ok = sweep_df[sweep_df["recall"] >= min_operational_recall]
    if len(recall_ok) > 0:
        op_row = recall_ok.sort_values(
            ["f1_score", "precision", "recall"], ascending=[False, False, False]
        ).iloc[0].to_dict()
        op_feasible = True
    else:
        op_row = best_f1_row
        op_feasible = False

    # Select balanced F1-optimal operating threshold when it maintains reasonable recall (>= 0.50),
    # otherwise fall back to high-recall operational threshold
    if float(best_f1_row["recall"]) >= 0.50:
        selected_row = best_f1_row
        selection_method = "Validation F1-maximizing threshold (verified Recall >= 0.50; strictly Validation-only)"
    else:
        selected_row = op_row
        selection_method = (
            f"Validation recall-constrained F1 optimization (Recall >= {min_operational_recall:.2f}; "
            "strictly Validation-only)"
        )

    sel_th = float(selected_row["threshold"])
    sel_pred = (np.asarray(val_prob) >= sel_th).astype(int)
    sel_cm = analyze_confusion_matrix(model_name, y_val, sel_pred, meta_val, threshold=sel_th)
    def_pred = (np.asarray(val_prob) >= 0.50).astype(int)
    def_cm = analyze_confusion_matrix(model_name, y_val, def_pred, meta_val, threshold=0.50)

    return {
        "model_name": model_name,
        "validation_only_verified": True,
        "test_labels_used": False,
        "default_threshold": 0.50,
        "default_metrics": default_row,
        "default_confusion_analysis": def_cm,
        "best_f1_threshold": float(best_f1_row["threshold"]),
        "best_f1_metrics": best_f1_row,
        "high_recall_threshold_target": min_operational_recall,
        "high_recall_feasible": op_feasible,
        "high_recall_metrics": op_row,
        "selected_threshold": sel_th,
        "selection_method": selection_method,
        "selected_metrics": selected_row,
        "selected_confusion_analysis": sel_cm,
        "operational_tradeoff_note": (
            f"Moving threshold from 0.50 to {sel_th:.2f} changes Validation Precision "
            f"{default_row['precision']:.4f} -> {selected_row['precision']:.4f}, "
            f"Recall {default_row['recall']:.4f} -> {selected_row['recall']:.4f}, "
            f"F1 {default_row['f1_score']:.4f} -> {selected_row['f1_score']:.4f}, and "
            f"total weekly-panel alerts {int(default_row['alert_count'])} -> {int(selected_row['alert_count'])} "
            f"(out of {len(y_val)} district-weeks)."
        ),
        "sweep_curve": sweep_rows,
    }


def run_threshold_optimization_suite(
    models_probs: Dict[str, np.ndarray],
    y_val: np.ndarray,
    meta_val: pd.DataFrame,
    output_dir: str | Path,
) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    for mname, probs in models_probs.items():
        res = sweep_thresholds_on_validation(mname, y_val, probs, meta_val)
        suite[mname] = res
        pd.DataFrame(res["sweep_curve"]).to_csv(out_dir / f"threshold_sweep_{mname}.csv", index=False)
        d = res["default_metrics"]
        s = res["selected_metrics"]
        summary_rows.append({
            "model_name": mname,
            "default_th": 0.50,
            "default_precision": d["precision"],
            "default_recall": d["recall"],
            "default_f1": d["f1_score"],
            "default_fp": d["fp"],
            "default_fn": d["fn"],
            "selected_th": res["selected_threshold"],
            "selected_precision": s["precision"],
            "selected_recall": s["recall"],
            "selected_f1": s["f1_score"],
            "selected_fp": s["fp"],
            "selected_fn": s["fn"],
            "f1_gain": round(float(s["f1_score"]) - float(d["f1_score"]), 4),
        })

    pd.DataFrame(summary_rows).to_csv(out_dir / "threshold_optimization_summary.csv", index=False)
    (out_dir / "threshold_optimization_report.json").write_text(
        json.dumps(suite, indent=2), encoding="utf-8"
    )
    return suite
