"""
cross_validation.py — Leakage-Free Embargoed Rolling-Origin Temporal CV & Spatial Group CV
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Implements:
1. EmbargoedExpandingWindowCV:
   - Splits unique weekly reference dates strictly chronologically inside the Training partition.
   - Enforces a mandatory 1-week (7-day) embargo gap between EVERY inner train fold and inner
     validation fold so 7-day future target windows NEVER overlap across the fold boundary.
   - Fits preprocessing strictly on each inner training fold.
2. GeographicGroupCV (State-Grouped 5-Fold CV inside Train):
   - Evaluates unseen-geography transferability when holding out entire states, documenting
     why geographic generalization differs from temporal forecasting on monitored districts.

NEVER touches the locked Test partition.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold

from src.models.baseline_models import HistoricalBaselineRegressor, HistoricalThresholdClassifier
from src.models.prepare_training_data import TaskDataBundle


@dataclass
class TemporalFoldSpec:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_start: str
    train_end: str
    embargo_dates: List[str]
    val_start: str
    val_end: str
    n_train_rows: int
    n_val_rows: int


def build_embargoed_expanding_folds(
    meta_train: pd.DataFrame,
    n_splits: int = 5,
    min_train_weeks: int = 20,
    val_weeks: int = 8,
    embargo_weeks: int = 1,
) -> List[TemporalFoldSpec]:
    """
    Create expanding-window chronological folds strictly over unique weekly cutoffs
    with a mandatory embargo gap (default 1 week = 7 days) preventing target-window overlap.
    """
    dates = sorted(meta_train["forecast_cutoff_date"].astype(str).unique().tolist())
    n_dates = len(dates)
    required = min_train_weeks + embargo_weeks + val_weeks
    if n_dates < required:
        raise ValueError(f"Insufficient weeks ({n_dates}) for embargoed CV (need >= {required}).")

    # Evenly space fold end boundaries across the available training weeks
    available_span = n_dates - (min_train_weeks + embargo_weeks + val_weeks)
    step = max(1, available_span // max(n_splits - 1, 1)) if n_splits > 1 else 0

    folds: List[TemporalFoldSpec] = []
    date_series = meta_train["forecast_cutoff_date"].astype(str).values

    for k in range(n_splits):
        train_end_pos = min_train_weeks + k * step
        val_start_pos = train_end_pos + embargo_weeks
        val_end_pos = min(val_start_pos + val_weeks, n_dates)
        if val_start_pos >= n_dates or (val_end_pos - val_start_pos) < 4:
            break

        tr_dates = set(dates[:train_end_pos])
        emb_dates = dates[train_end_pos:val_start_pos]
        va_dates = set(dates[val_start_pos:val_end_pos])

        tr_idx = np.where(np.isin(date_series, list(tr_dates)))[0]
        va_idx = np.where(np.isin(date_series, list(va_dates)))[0]

        folds.append(TemporalFoldSpec(
            fold_id=k + 1,
            train_idx=tr_idx,
            val_idx=va_idx,
            train_start=dates[0],
            train_end=dates[train_end_pos - 1],
            embargo_dates=emb_dates,
            val_start=dates[val_start_pos],
            val_end=dates[val_end_pos - 1],
            n_train_rows=int(len(tr_idx)),
            n_val_rows=int(len(va_idx)),
        ))

    return folds


def evaluate_temporal_cv_classification(
    bundle: TaskDataBundle,
    model_builders: Dict[str, Callable[[], Any]],
    folds: List[TemporalFoldSpec],
    tau_train: float,
) -> Dict[str, Any]:
    """Run embargoed expanding-window CV for classification models + MA4W baseline."""
    results: Dict[str, Any] = {}

    # Add non-ML MA4W ranker baseline for fold-by-fold reference
    all_builders: Dict[str, Callable[[], Any]] = {
        "baseline_ma4w_ranker": lambda: HistoricalThresholdClassifier(strategy="ma4w", threshold_tau=tau_train),
        **model_builders,
    }

    for mname, builder in all_builders.items():
        fold_metrics: List[Dict[str, Any]] = []
        for f in folds:
            X_tr = bundle.X_train.iloc[f.train_idx]
            y_tr = bundle.y_train[f.train_idx]
            X_va = bundle.X_train.iloc[f.val_idx]
            y_va = bundle.y_train[f.val_idx]

            est = builder()
            est.fit(X_tr, y_tr)
            probs = est.predict_proba(X_va)[:, 1]
            preds = est.predict(X_va)

            pr_auc = float(average_precision_score(y_va, probs))
            roc_auc = float(roc_auc_score(y_va, probs)) if len(np.unique(y_va)) > 1 else np.nan
            f1 = float(f1_score(y_va, preds, zero_division=0))

            fold_metrics.append({
                "fold": f.fold_id,
                "train_period": f"{f.train_start}..{f.train_end}",
                "val_period": f"{f.val_start}..{f.val_end}",
                "pr_auc": round(pr_auc, 4),
                "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
                "f1": round(f1, 4),
            })

        pr_vals = [x["pr_auc"] for x in fold_metrics]
        roc_vals = [x["roc_auc"] for x in fold_metrics if x["roc_auc"] is not None]
        f1_vals = [x["f1"] for x in fold_metrics]
        results[mname] = {
            "mean_pr_auc": round(float(np.mean(pr_vals)), 4),
            "std_pr_auc": round(float(np.std(pr_vals, ddof=1)), 4) if len(pr_vals) > 1 else 0.0,
            "mean_roc_auc": round(float(np.mean(roc_vals)), 4) if roc_vals else None,
            "std_roc_auc": round(float(np.std(roc_vals, ddof=1)), 4) if len(roc_vals) > 1 else 0.0,
            "mean_f1": round(float(np.mean(f1_vals)), 4),
            "std_f1": round(float(np.std(f1_vals, ddof=1)), 4) if len(f1_vals) > 1 else 0.0,
            "folds": fold_metrics,
        }
    return results


def evaluate_temporal_cv_regression(
    bundle: TaskDataBundle,
    model_builders: Dict[str, Callable[[], Any]],
    folds: List[TemporalFoldSpec],
) -> Dict[str, Any]:
    """Run embargoed expanding-window CV for regression models + expanding-mean & MA4W baselines."""
    results: Dict[str, Any] = {}
    all_builders: Dict[str, Callable[[], Any]] = {
        "baseline_expanding_mean": lambda: HistoricalBaselineRegressor(strategy="expanding_mean"),
        "baseline_ma4w": lambda: HistoricalBaselineRegressor(strategy="ma4w"),
        **model_builders,
    }

    for mname, builder in all_builders.items():
        fold_metrics: List[Dict[str, Any]] = []
        for f in folds:
            X_tr = bundle.X_train.iloc[f.train_idx]
            y_tr = bundle.y_train[f.train_idx]
            X_va = bundle.X_train.iloc[f.val_idx]
            y_va = bundle.y_train[f.val_idx]

            est = builder()
            est.fit(X_tr, y_tr)
            preds = est.predict(X_va)

            mae = float(mean_absolute_error(y_va, preds))
            rmse = float(root_mean_squared_error(y_va, preds))
            fold_metrics.append({
                "fold": f.fold_id,
                "train_period": f"{f.train_start}..{f.train_end}",
                "val_period": f"{f.val_start}..{f.val_end}",
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
            })

        maes = [x["mae"] for x in fold_metrics]
        rmses = [x["rmse"] for x in fold_metrics]
        results[mname] = {
            "mean_mae": round(float(np.mean(maes)), 4),
            "std_mae": round(float(np.std(maes, ddof=1)), 4) if len(maes) > 1 else 0.0,
            "mean_rmse": round(float(np.mean(rmses)), 4),
            "std_rmse": round(float(np.std(rmses, ddof=1)), 4) if len(rmses) > 1 else 0.0,
            "folds": fold_metrics,
        }
    return results


def evaluate_spatial_group_cv(
    cls_bundle: TaskDataBundle,
    reg_bundle: TaskDataBundle,
    cls_builder: Callable[[], Any],
    reg_builder: Callable[[], Any],
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Geographic GroupKFold (grouped by State) inside Train to diagnose unseen-geography
    generalization when entire states are held out.
    """
    gkf = GroupKFold(n_splits=n_splits)
    states_cls = cls_bundle.meta_train["state"].values
    states_reg = reg_bundle.meta_train["state"].values

    cls_folds: List[Dict[str, Any]] = []
    for fold_i, (tr_i, va_i) in enumerate(gkf.split(cls_bundle.X_train, cls_bundle.y_train, groups=states_cls), start=1):
        est = cls_builder()
        est.fit(cls_bundle.X_train.iloc[tr_i], cls_bundle.y_train[tr_i])
        probs = est.predict_proba(cls_bundle.X_train.iloc[va_i])[:, 1]
        y_va = cls_bundle.y_train[va_i]
        held_states = sorted(set(states_cls[va_i].tolist()))
        cls_folds.append({
            "fold": fold_i,
            "held_out_states": held_states,
            "n_val_rows": int(len(va_i)),
            "pr_auc": round(float(average_precision_score(y_va, probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_va, probs)), 4) if len(np.unique(y_va)) > 1 else None,
        })

    reg_folds: List[Dict[str, Any]] = []
    for fold_i, (tr_i, va_i) in enumerate(gkf.split(reg_bundle.X_train, reg_bundle.y_train, groups=states_reg), start=1):
        est = reg_builder()
        est.fit(reg_bundle.X_train.iloc[tr_i], reg_bundle.y_train[tr_i])
        preds = est.predict(reg_bundle.X_train.iloc[va_i])
        y_va = reg_bundle.y_train[va_i]
        held_states = sorted(set(states_reg[va_i].tolist()))
        reg_folds.append({
            "fold": fold_i,
            "held_out_states": held_states,
            "n_val_rows": int(len(va_i)),
            "mae": round(float(mean_absolute_error(y_va, preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_va, preds)), 4),
        })

    return {
        "grouping_column": "state",
        "n_splits": n_splits,
        "purpose": (
            "Measures zero-shot spatial transferability to completely unseen states (where state OHE "
            "and district frequency encoding are unseen). Contrasts with operational temporal forecasting "
            "across already-monitored national districts."
        ),
        "classification_spatial_cv": {
            "mean_pr_auc": round(float(np.mean([f["pr_auc"] for f in cls_folds])), 4),
            "std_pr_auc": round(float(np.std([f["pr_auc"] for f in cls_folds], ddof=1)), 4),
            "mean_roc_auc": round(float(np.mean([f["roc_auc"] for f in cls_folds if f["roc_auc"] is not None])), 4),
            "folds": cls_folds,
        },
        "regression_spatial_cv": {
            "mean_mae": round(float(np.mean([f["mae"] for f in reg_folds])), 4),
            "std_mae": round(float(np.std([f["mae"] for f in reg_folds], ddof=1)), 4),
            "mean_rmse": round(float(np.mean([f["rmse"] for f in reg_folds])), 4),
            "folds": reg_folds,
        },
    }


def save_cv_report(
    folds: List[TemporalFoldSpec],
    cls_cv: Dict[str, Any],
    reg_cv: Dict[str, Any],
    spatial_cv: Dict[str, Any],
    output_dir: str | Path,
) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_table = [
        {
            "fold_id": f.fold_id,
            "train_start": f.train_start,
            "train_end": f.train_end,
            "embargo_dates": f.embargo_dates,
            "val_start": f.val_start,
            "val_end": f.val_end,
            "n_train_rows": f.n_train_rows,
            "n_val_rows": f.n_val_rows,
        }
        for f in folds
    ]

    report = {
        "splitting_method": "Embargoed Expanding-Window Rolling-Origin Temporal CV (7-day embargo between every inner train/val fold)",
        "locked_test_used": False,
        "n_folds": len(folds),
        "fold_schedule": fold_table,
        "classification_temporal_cv": cls_cv,
        "regression_temporal_cv": reg_cv,
        "spatial_group_cv": spatial_cv,
    }
    (out_dir / "cross_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export clean summary CSVs
    cls_rows = [
        {
            "model_name": m,
            "cv_mean_pr_auc": v["mean_pr_auc"],
            "cv_std_pr_auc": v["std_pr_auc"],
            "cv_mean_roc_auc": v["mean_roc_auc"],
            "cv_std_roc_auc": v["std_roc_auc"],
            "cv_mean_f1": v["mean_f1"],
        }
        for m, v in cls_cv.items()
    ]
    pd.DataFrame(cls_rows).to_csv(out_dir / "classification_cv_summary.csv", index=False)

    reg_rows = [
        {
            "model_name": m,
            "cv_mean_mae": v["mean_mae"],
            "cv_std_mae": v["std_mae"],
            "cv_mean_rmse": v["mean_rmse"],
            "cv_std_rmse": v["std_rmse"],
        }
        for m, v in reg_cv.items()
    ]
    pd.DataFrame(reg_rows).to_csv(out_dir / "regression_cv_summary.csv", index=False)
    return report
