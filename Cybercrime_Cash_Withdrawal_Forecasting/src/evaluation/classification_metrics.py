"""
classification_metrics.py — Comprehensive Classification Metrics & Weekly Top-K Ranking Evaluator
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Computes:
- Confusion Matrix (TP, TN, FP, FN)
- Accuracy, Precision, Recall, F1-score, Specificity
- ROC-AUC, PR-AUC (Average Precision), Brier Score
- Weekly Precision@K and Recall@K (K=5, 10, 15) strictly ranked within each weekly forecast cutoff
- Curve coordinates (ROC & PR) for visualization
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_weekly_top_k_metrics(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_values: Iterable[int] = (5, 10, 15),
    date_col: str = "forecast_cutoff_date",
) -> Dict[str, Any]:
    """
    Calculate weekly Precision@K and Recall@K strictly within each forecast week cutoff
    (never aggregating unrelated weeks before ranking) and average across weeks.
    """
    df = pd.DataFrame({
        "date": meta_df[date_col].astype(str).values,
        "district": meta_df["district"].astype(str).values if "district" in meta_df.columns else np.arange(len(y_true)),
        "y": np.asarray(y_true, dtype=int),
        "p": np.asarray(y_prob, dtype=float),
    })

    results: Dict[str, Any] = {
        "n_forecast_weeks": int(df["date"].nunique()),
        "districts_per_week": int(df.groupby("date").size().median()) if len(df) else 0,
    }

    for k in k_values:
        k_int = int(k)
        p_scores: List[float] = []
        r_scores: List[float] = []
        weeks_with_pos = 0
        for _, grp in df.groupby("date", sort=True):
            # Stable deterministic tie-breaking by district name after probability descending
            top = grp.sort_values(["p", "district"], ascending=[False, True]).head(k_int)
            hits = float(top["y"].sum())
            total_pos = float(grp["y"].sum())
            denom = float(min(k_int, len(grp)))
            p_scores.append(hits / denom if denom > 0 else 0.0)
            if total_pos > 0:
                weeks_with_pos += 1
                r_scores.append(hits / total_pos)

        results[f"precision_at_{k_int}"] = round(float(np.mean(p_scores)) if p_scores else 0.0, 4)
        results[f"precision_at_{k_int}_std"] = round(float(np.std(p_scores, ddof=1)) if len(p_scores) > 1 else 0.0, 4)
        results[f"recall_at_{k_int}"] = round(float(np.mean(r_scores)) if r_scores else 0.0, 4)
        results[f"recall_at_{k_int}_std"] = round(float(np.std(r_scores, ddof=1)) if len(r_scores) > 1 else 0.0, 4)
        results[f"weeks_with_positives_for_k{k_int}"] = int(weeks_with_pos)

    return results


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float = 0.5,
    y_pred_override: np.ndarray | None = None,
    k_values: Iterable[int] = (5, 10, 15),
) -> Dict[str, Any]:
    """Compute complete classification evaluation dictionary at a given decision threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    if y_pred_override is not None:
        y_hat = np.asarray(y_pred_override, dtype=int)
    else:
        y_hat = (y_p >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_t, y_hat, labels=[0, 1]).ravel()
    specificity = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0
    fpr = float(fp) / float(tn + fp) if (tn + fp) > 0 else 0.0
    fnr = float(fn) / float(tp + fn) if (tp + fn) > 0 else 0.0

    roc_auc: float | None
    roc_note: str | None = None
    if len(np.unique(y_t)) < 2:
        roc_auc = None
        roc_note = "Undefined: only one class present in y_true."
    else:
        roc_auc = round(float(roc_auc_score(y_t, y_p)), 4)

    pr_auc = round(float(average_precision_score(y_t, y_p)), 4)
    brier = round(float(brier_score_loss(y_t, np.clip(y_p, 0.0, 1.0))), 4)
    top_k = compute_weekly_top_k_metrics(meta_df, y_t, y_p, k_values=k_values)

    return {
        "n_samples": int(len(y_t)),
        "positive_count": int(np.sum(y_t == 1)),
        "negative_count": int(np.sum(y_t == 0)),
        "positive_rate": round(float(np.mean(y_t)), 4),
        "predicted_positive_count": int(np.sum(y_hat == 1)),
        "predicted_positive_rate": round(float(np.mean(y_hat)), 4),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_t, y_hat)), 4),
        "precision": round(float(precision_score(y_t, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_hat, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_t, y_hat, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "roc_auc": roc_auc,
        "roc_auc_note": roc_note,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "top_k": top_k,
        "precision_at_5": top_k.get("precision_at_5"),
        "recall_at_5": top_k.get("recall_at_5"),
        "precision_at_10": top_k.get("precision_at_10"),
        "recall_at_10": top_k.get("recall_at_10"),
        "precision_at_15": top_k.get("precision_at_15"),
        "recall_at_15": top_k.get("recall_at_15"),
    }


def compute_roc_and_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """Return ROC and PR curve coordinate lists for serialization & plotting."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    fpr, tpr, roc_th = roc_curve(y_t, y_p)
    prec, rec, pr_th = precision_recall_curve(y_t, y_p)
    return (
        {
            "fpr": [round(float(x), 6) for x in fpr],
            "tpr": [round(float(x), 6) for x in tpr],
            "thresholds": [round(float(x), 6) if np.isfinite(x) else None for x in roc_th],
        },
        {
            "precision": [round(float(x), 6) for x in prec],
            "recall": [round(float(x), 6) for x in rec],
            "thresholds": [round(float(x), 6) for x in pr_th],
        },
    )
