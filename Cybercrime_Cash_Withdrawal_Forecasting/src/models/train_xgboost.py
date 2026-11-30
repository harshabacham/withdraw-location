"""
train_xgboost.py — Optional XGBoost Classification & Regression Pipeline Trainer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Safely handles environments where xgboost is unavailable without blocking the pipeline.
Compares scale_pos_weight weighting for classification and count:poisson vs reg:squarederror
objectives for regression.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_poisson_deviance,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import (
    build_classification_preprocessor,
    build_regression_preprocessor,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore
    XGBRegressor = None  # type: ignore
    XGBOOST_AVAILABLE = False


def train_xgboost_classifier(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline | None, Dict[str, Any]]:
    """Train XGBClassifier comparing scale_pos_weight=1.0 vs balanced train ratio."""
    if not XGBOOST_AVAILABLE:
        return None, {
            "model_name": "xgboost_classifier",
            "algorithm": "XGBClassifier",
            "status": "skipped_dependency_unavailable",
            "reason": "xgboost package could not be imported in the active Python environment.",
        }

    neg_cnt = int(np.sum(bundle.y_train == 0))
    pos_cnt = max(int(np.sum(bundle.y_train == 1)), 1)
    balanced_spw = round(neg_cnt / pos_cnt, 4)

    base_params = {
        "n_estimators": int(cfg.get("n_estimators", 250)),
        "learning_rate": float(cfg.get("learning_rate", 0.04)),
        "max_depth": int(cfg.get("max_depth", 4)),
        "subsample": float(cfg.get("subsample", 0.8)),
        "colsample_bytree": float(cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(cfg.get("reg_alpha", 0.5)),
        "reg_lambda": float(cfg.get("reg_lambda", 2.0)),
        "min_child_weight": float(cfg.get("min_child_weight", 5)),
        "eval_metric": "logloss",
        "random_state": random_seed,
        "n_jobs": -1,
    }

    variant_results: List[Dict[str, Any]] = []
    primary_pipe: Pipeline | None = None
    primary_dur = 0.0
    captured_warnings: List[str] = []

    for spw_label, spw_val in [("unweighted_1.0", 1.0), ("balanced_train_ratio", balanced_spw)]:
        pre = build_classification_preprocessor(
            numeric_cols=bundle.numeric_features,
            onehot_cols=bundle.categorical_onehot_features,
            freq_cols=bundle.categorical_frequency_features,
            scale_numeric=False,
        )
        clf = XGBClassifier(**base_params, scale_pos_weight=spw_val)
        pipe = Pipeline([("preprocessor", pre), ("model", clf)])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(bundle.X_train, bundle.y_train)
            for w in caught:
                captured_warnings.append(f"[spw={spw_val}] {w.category.__name__}: {w.message}")
        dur = time.perf_counter() - t0

        va_prob = pipe.predict_proba(bundle.X_val)[:, 1]
        va_pred = pipe.predict(bundle.X_val)
        variant_results.append({
            "variant": spw_label,
            "scale_pos_weight": spw_val,
            "duration_sec": round(dur, 4),
            "val_precision": round(float(precision_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_f1": round(float(f1_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_roc_auc": round(float(roc_auc_score(bundle.y_val, va_prob)), 4),
            "val_pr_auc": round(float(average_precision_score(bundle.y_val, va_prob)), 4),
        })

        if spw_label == "balanced_train_ratio":
            primary_pipe = pipe
            primary_dur = dur

    assert primary_pipe is not None
    audit = {
        "model_name": "xgboost_classifier",
        "algorithm": "XGBClassifier",
        "status": "trained",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {**base_params, "scale_pos_weight": balanced_spw},
        "training_duration_sec": primary_dur,
        "scale_pos_weight_comparison": variant_results,
        "warnings_logged": captured_warnings,
    }
    return primary_pipe, audit


def train_xgboost_regressor(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline | None, Dict[str, Any]]:
    """Train XGBRegressor comparing count:poisson (non-negative) vs reg:squarederror."""
    if not XGBOOST_AVAILABLE:
        return None, {
            "model_name": "xgboost_regressor",
            "algorithm": "XGBRegressor",
            "status": "skipped_dependency_unavailable",
            "reason": "xgboost package could not be imported in the active Python environment.",
        }

    obj_candidates = cfg.get("objective_candidates", ["reg:squarederror", "count:poisson"])
    primary_obj = str(cfg.get("primary_objective", "count:poisson"))

    base_params = {
        "n_estimators": int(cfg.get("n_estimators", 250)),
        "learning_rate": float(cfg.get("learning_rate", 0.04)),
        "max_depth": int(cfg.get("max_depth", 4)),
        "subsample": float(cfg.get("subsample", 0.8)),
        "colsample_bytree": float(cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(cfg.get("reg_alpha", 0.5)),
        "reg_lambda": float(cfg.get("reg_lambda", 2.0)),
        "min_child_weight": float(cfg.get("min_child_weight", 5)),
        "random_state": random_seed,
        "n_jobs": -1,
    }

    variant_results: List[Dict[str, Any]] = []
    primary_pipe: Pipeline | None = None
    primary_dur = 0.0
    captured_warnings: List[str] = []

    for obj in obj_candidates:
        pre = build_regression_preprocessor(
            numeric_cols=bundle.numeric_features,
            onehot_cols=bundle.categorical_onehot_features,
            freq_cols=bundle.categorical_frequency_features,
            scale_numeric=False,
        )
        reg = XGBRegressor(**base_params, objective=obj)
        pipe = Pipeline([("preprocessor", pre), ("model", reg)])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(bundle.X_train, bundle.y_train)
            for w in caught:
                captured_warnings.append(f"[obj={obj}] {w.category.__name__}: {w.message}")
        dur = time.perf_counter() - t0

        va_pred = pipe.predict(bundle.X_val)
        neg_cnt = int(np.sum(va_pred < 0))
        pdev = (
            round(float(mean_poisson_deviance(bundle.y_val, va_pred)), 4)
            if np.all(va_pred > 0)
            else None
        )
        variant_results.append({
            "objective": obj,
            "duration_sec": round(dur, 4),
            "val_mae": round(float(mean_absolute_error(bundle.y_val, va_pred)), 4),
            "val_rmse": round(float(root_mean_squared_error(bundle.y_val, va_pred)), 4),
            "val_poisson_deviance": pdev,
            "val_negative_preds": neg_cnt,
            "val_min_pred": round(float(np.min(va_pred)), 4),
        })

        if obj == primary_obj:
            primary_pipe = pipe
            primary_dur = dur

    assert primary_pipe is not None
    audit = {
        "model_name": "xgboost_regressor",
        "algorithm": "XGBRegressor",
        "status": "trained",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {**base_params, "objective": primary_obj},
        "training_duration_sec": primary_dur,
        "objective_comparison": variant_results,
        "warnings_logged": captured_warnings,
    }
    return primary_pipe, audit
