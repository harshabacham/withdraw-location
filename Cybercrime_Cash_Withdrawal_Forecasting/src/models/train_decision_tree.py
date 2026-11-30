"""
train_decision_tree.py — Decision Tree Classification & Regression Pipeline Trainer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Explores max_depth, min_samples_split, min_samples_leaf, and class_weight to control
overfitting while keeping full tree-unscaled preprocessing inside the saved Pipeline.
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
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import (
    build_classification_preprocessor,
    build_regression_preprocessor,
)


def train_decision_tree_classifier(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Investigate depth/class_weight complexity trade-offs and train primary DecisionTreeClassifier."""
    depth_candidates = cfg.get("max_depth_candidates", [3, 4, 5, 6, 8])
    min_split = int(cfg.get("min_samples_split", 20))
    min_leaf = int(cfg.get("min_samples_leaf", 10))
    cw_candidates = cfg.get("class_weight_candidates", [None, "balanced"])
    primary_cfg = cfg.get("primary_config", {})

    exploration: List[Dict[str, Any]] = []
    captured_warnings: List[str] = []

    for depth in depth_candidates:
        for cw in cw_candidates:
            pre = build_classification_preprocessor(
                numeric_cols=bundle.numeric_features,
                onehot_cols=bundle.categorical_onehot_features,
                freq_cols=bundle.categorical_frequency_features,
                scale_numeric=False,
            )
            clf = DecisionTreeClassifier(
                max_depth=int(depth),
                min_samples_split=min_split,
                min_samples_leaf=min_leaf,
                class_weight=cw,
                random_state=random_seed,
            )
            pipe = Pipeline([("preprocessor", pre), ("model", clf)])
            pipe.fit(bundle.X_train, bundle.y_train)
            tr_pr = float(average_precision_score(bundle.y_train, pipe.predict_proba(bundle.X_train)[:, 1]))
            va_prob = pipe.predict_proba(bundle.X_val)[:, 1]
            va_pred = pipe.predict(bundle.X_val)
            exploration.append({
                "max_depth": int(depth),
                "class_weight": "None" if cw is None else str(cw),
                "train_pr_auc": round(tr_pr, 4),
                "val_pr_auc": round(float(average_precision_score(bundle.y_val, va_prob)), 4),
                "val_f1": round(float(f1_score(bundle.y_val, va_pred, zero_division=0)), 4),
            })

    # Fit primary configured regularized tree
    p_depth = int(primary_cfg.get("max_depth", 5))
    p_split = int(primary_cfg.get("min_samples_split", min_split))
    p_leaf = int(primary_cfg.get("min_samples_leaf", min_leaf))
    p_cw = primary_cfg.get("class_weight", "balanced")

    pre = build_classification_preprocessor(
        numeric_cols=bundle.numeric_features,
        onehot_cols=bundle.categorical_onehot_features,
        freq_cols=bundle.categorical_frequency_features,
        scale_numeric=False,
    )
    primary_clf = DecisionTreeClassifier(
        max_depth=p_depth,
        min_samples_split=p_split,
        min_samples_leaf=p_leaf,
        class_weight=p_cw,
        random_state=random_seed,
    )
    pipe = Pipeline([("preprocessor", pre), ("model", primary_clf)])

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(bundle.X_train, bundle.y_train)
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")
    dur = time.perf_counter() - t0

    audit = {
        "model_name": "decision_tree_classifier",
        "algorithm": "DecisionTreeClassifier",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {
            "max_depth": p_depth,
            "min_samples_split": p_split,
            "min_samples_leaf": p_leaf,
            "class_weight": p_cw,
            "random_state": random_seed,
        },
        "training_duration_sec": dur,
        "depth_and_weight_exploration": exploration,
        "warnings_logged": captured_warnings,
    }
    return pipe, audit


def train_decision_tree_regressor(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Investigate depth complexity trade-offs and train primary DecisionTreeRegressor."""
    depth_candidates = cfg.get("max_depth_candidates", [3, 4, 5, 6, 8])
    min_split = int(cfg.get("min_samples_split", 20))
    min_leaf = int(cfg.get("min_samples_leaf", 10))
    primary_cfg = cfg.get("primary_config", {})

    exploration: List[Dict[str, Any]] = []
    captured_warnings: List[str] = []

    for depth in depth_candidates:
        pre = build_regression_preprocessor(
            numeric_cols=bundle.numeric_features,
            onehot_cols=bundle.categorical_onehot_features,
            freq_cols=bundle.categorical_frequency_features,
            scale_numeric=False,
        )
        reg = DecisionTreeRegressor(
            max_depth=int(depth),
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            random_state=random_seed,
        )
        pipe = Pipeline([("preprocessor", pre), ("model", reg)])
        pipe.fit(bundle.X_train, bundle.y_train)
        tr_pred = pipe.predict(bundle.X_train)
        va_pred = pipe.predict(bundle.X_val)
        exploration.append({
            "max_depth": int(depth),
            "train_mae": round(float(mean_absolute_error(bundle.y_train, tr_pred)), 4),
            "val_mae": round(float(mean_absolute_error(bundle.y_val, va_pred)), 4),
            "val_rmse": round(float(root_mean_squared_error(bundle.y_val, va_pred)), 4),
        })

    p_depth = int(primary_cfg.get("max_depth", 5))
    p_split = int(primary_cfg.get("min_samples_split", min_split))
    p_leaf = int(primary_cfg.get("min_samples_leaf", min_leaf))

    pre = build_regression_preprocessor(
        numeric_cols=bundle.numeric_features,
        onehot_cols=bundle.categorical_onehot_features,
        freq_cols=bundle.categorical_frequency_features,
        scale_numeric=False,
    )
    primary_reg = DecisionTreeRegressor(
        max_depth=p_depth,
        min_samples_split=p_split,
        min_samples_leaf=p_leaf,
        random_state=random_seed,
    )
    pipe = Pipeline([("preprocessor", pre), ("model", primary_reg)])

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(bundle.X_train, bundle.y_train)
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")
    dur = time.perf_counter() - t0

    audit = {
        "model_name": "decision_tree_regressor",
        "algorithm": "DecisionTreeRegressor",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {
            "max_depth": p_depth,
            "min_samples_split": p_split,
            "min_samples_leaf": p_leaf,
            "random_state": random_seed,
        },
        "training_duration_sec": dur,
        "depth_exploration": exploration,
        "warnings_logged": captured_warnings,
    }
    return pipe, audit
