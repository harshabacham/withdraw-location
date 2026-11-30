"""
confusion_matrix_analysis.py — Detailed Confusion Matrix Diagnostics & Operational Error Semantics
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def analyze_confusion_matrix(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float,
) -> Dict[str, Any]:
    """Compute confusion matrix counts, error rates, and top misclassified districts."""
    y_t = np.asarray(y_true, dtype=int)
    y_h = np.asarray(y_pred, dtype=int)

    tp_mask = (y_t == 1) & (y_h == 1)
    tn_mask = (y_t == 0) & (y_h == 0)
    fp_mask = (y_t == 0) & (y_h == 1)
    fn_mask = (y_t == 1) & (y_h == 0)

    tp, tn, fp, fn = int(tp_mask.sum()), int(tn_mask.sum()), int(fp_mask.sum()), int(fn_mask.sum())
    n = len(y_t)

    df = meta_df.copy().reset_index(drop=True)
    df["actual"] = y_t
    df["predicted"] = y_h
    df["is_fp"] = fp_mask.astype(int)
    df["is_fn"] = fn_mask.astype(int)

    top_fp_districts = (
        df.groupby("district")["is_fp"].sum().sort_values(ascending=False).head(5).to_dict()
    )
    top_fn_districts = (
        df.groupby("district")["is_fn"].sum().sort_values(ascending=False).head(5).to_dict()
    )

    return {
        "model_name": model_name,
        "threshold": round(float(threshold), 4),
        "counts": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": n},
        "rates": {
            "tpr_recall": round(tp / max(tp + fn, 1), 4),
            "tnr_specificity": round(tn / max(tn + fp, 1), 4),
            "fpr_false_alert_rate": round(fp / max(tn + fp, 1), 4),
            "fnr_miss_rate": round(fn / max(tp + fn, 1), 4),
            "alert_volume_pct": round((tp + fp) / max(n, 1) * 100.0, 2),
        },
        "operational_meaning": {
            "tp": "District correctly flagged as elevated cash-withdrawal activity (>= 13 reported events in next 7d) — enables proactive monitoring & bank coordination.",
            "tn": "Baseline-activity district correctly left unflagged — preserves investigative bandwidth.",
            "fp": "False alert: district flagged as elevated but actual next-7d count remained below threshold — causes analyst triage overhead / alert fatigue (NEVER implies wrongdoing).",
            "fn": "Missed elevated-activity district: actual next-7d count reached >= 13 without being flagged — missed opportunity for early preventive advisories.",
        },
        "top_fp_districts": {str(k): int(v) for k, v in top_fp_districts.items() if int(v) > 0},
        "top_fn_districts": {str(k): int(v) for k, v in top_fn_districts.items() if int(v) > 0},
    }


def save_confusion_matrix_report(analyses: List[Dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(analyses, indent=2), encoding="utf-8")
    return path
