"""
train_random_forest.py — Random Forest Classification & Regression Pipeline Trainer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import (
    build_classification_preprocessor,
    build_regression_preprocessor,
)


def train_random_forest_classifier(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train RandomForestClassifier comparing unweighted vs balanced_subsample class weights."""
    n_est = int(cfg.get("n_estimators", 300))
    max_depth = int(cfg.get("max_depth", 8))
    min_split = int(cfg.get("min_samples_split", 15))
    min_leaf = int(cfg.get("min_samples_leaf", 6))
    max_feats = cfg.get("max_features", "sqrt")
    cw_candidates = cfg.get("class_weight_candidates", [None, "balanced_subsample"])
    primary_cw = cfg.get("primary_class_weight", "balanced_subsample")

    variant_results: List[Dict[str, Any]] = []
    primary_pipe: Pipeline | None = None
    primary_duration = 0.0
    captured_warnings: List[str] = []

    for cw in cw_candidates:
        pre = build_classification_preprocessor(
            numeric_cols=bundle.numeric_features,
            onehot_cols=bundle.categorical_onehot_features,
            freq_cols=bundle.categorical_frequency_features,
            scale_numeric=False,
        )
        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            max_features=max_feats,
            class_weight=cw,
            random_state=random_seed,
            n_jobs=-1,
        )
        pipe = Pipeline([("preprocessor", pre), ("model", clf)])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(bundle.X_train, bundle.y_train)
            for w in caught:
                captured_warnings.append(f"[cw={cw}] {w.category.__name__}: {w.message}")
        dur = time.perf_counter() - t0

        va_prob = pipe.predict_proba(bundle.X_val)[:, 1]
        va_pred = pipe.predict(bundle.X_val)
        variant_results.append({
            "class_weight": "None" if cw is None else str(cw),
            "duration_sec": round(dur, 4),
            "val_precision": round(float(precision_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_f1": round(float(f1_score(bundle.y_val, va_pred, zero_division=0)), 4),
            "val_roc_auc": round(float(roc_auc_score(bundle.y_val, va_prob)), 4),
            "val_pr_auc": round(float(average_precision_score(bundle.y_val, va_prob)), 4),
        })

        if cw == primary_cw:
            primary_pipe = pipe
            primary_duration = dur

    assert primary_pipe is not None, "Primary RandomForestClassifier configuration was not trained."

    audit = {
        "model_name": "random_forest_classifier",
        "algorithm": "RandomForestClassifier",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {
            "n_estimators": n_est,
            "max_depth": max_depth,
            "min_samples_split": min_split,
            "min_samples_leaf": min_leaf,
            "max_features": max_feats,
            "class_weight": primary_cw,
            "random_state": random_seed,
        },
        "training_duration_sec": primary_duration,
        "class_weight_comparison": variant_results,
        "warnings_logged": captured_warnings,
    }
    return primary_pipe, audit


def train_random_forest_regressor(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train RandomForestRegressor on unscaled full tree feature set."""
    n_est = int(cfg.get("n_estimators", 300))
    max_depth = int(cfg.get("max_depth", 10))
    min_split = int(cfg.get("min_samples_split", 12))
    min_leaf = int(cfg.get("min_samples_leaf", 5))
    max_feats = cfg.get("max_features", 0.6)

    pre = build_regression_preprocessor(
        numeric_cols=bundle.numeric_features,
        onehot_cols=bundle.categorical_onehot_features,
        freq_cols=bundle.categorical_frequency_features,
        scale_numeric=False,
    )
    reg = RandomForestRegressor(
        n_estimators=n_est,
        max_depth=max_depth,
        min_samples_split=min_split,
        min_samples_leaf=min_leaf,
        max_features=max_feats,
        random_state=random_seed,
        n_jobs=-1,
    )
    pipe = Pipeline([("preprocessor", pre), ("model", reg)])

    captured_warnings: List[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(bundle.X_train, bundle.y_train)
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")
    dur = time.perf_counter() - t0

    audit = {
        "model_name": "random_forest_regressor",
        "algorithm": "RandomForestRegressor",
        "preprocessing_mode": "full_tree_unscaled",
        "numeric_features_used": bundle.numeric_features,
        "hyperparameters": {
            "n_estimators": n_est,
            "max_depth": max_depth,
            "min_samples_split": min_split,
            "min_samples_leaf": min_leaf,
            "max_features": max_feats,
            "random_state": random_seed,
        },
        "training_duration_sec": dur,
        "warnings_logged": captured_warnings,
    }
    return pipe, audit
