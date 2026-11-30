"""
train_logistic_regression.py — Logistic Regression Classification Pipeline Trainer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Trains L2-regularized LogisticRegression inside a train-only StandardScaler + OHE/Freq
Pipeline using the compact low-collinearity numeric feature set, comparing unweighted
(class_weight=None) vs class_weight='balanced' trade-offs on Validation.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import build_classification_preprocessor


def train_logistic_regression_model(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
    random_seed: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Compare LogisticRegression class_weight configurations on Validation and return
    the configured primary Pipeline + complete experiment audit.
    """
    C_val = float(cfg.get("C", 0.5))
    max_iter = int(cfg.get("max_iter", 1000))
    solver = str(cfg.get("solver", "lbfgs"))
    cw_candidates = cfg.get("class_weight_candidates", [None, "balanced"])
    primary_cw = cfg.get("primary_class_weight", "balanced")

    num_cols = bundle.compact_linear_numeric_features
    ohe_cols = bundle.categorical_onehot_features
    freq_cols = bundle.categorical_frequency_features

    variant_results: List[Dict[str, Any]] = []
    primary_pipe: Pipeline | None = None
    primary_duration = 0.0
    captured_warnings: List[str] = []

    for cw in cw_candidates:
        pre = build_classification_preprocessor(
            numeric_cols=num_cols,
            onehot_cols=ohe_cols,
            freq_cols=freq_cols,
            scale_numeric=True,
        )
        clf = LogisticRegression(
            C=C_val,
            max_iter=max_iter,
            solver=solver,
            class_weight=cw,
            random_state=random_seed,
        )
        pipe = Pipeline([("preprocessor", pre), ("model", clf)])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(bundle.X_train, bundle.y_train)
            for w in caught:
                captured_warnings.append(f"[cw={cw}] {w.category.__name__}: {w.message}")
        dur = time.perf_counter() - t0

        val_prob = pipe.predict_proba(bundle.X_val)[:, 1]
        val_pred = pipe.predict(bundle.X_val)

        variant_results.append({
            "class_weight": "None" if cw is None else str(cw),
            "C": C_val,
            "duration_sec": round(dur, 4),
            "val_precision": round(float(precision_score(bundle.y_val, val_pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(bundle.y_val, val_pred, zero_division=0)), 4),
            "val_f1": round(float(f1_score(bundle.y_val, val_pred, zero_division=0)), 4),
            "val_roc_auc": round(float(roc_auc_score(bundle.y_val, val_prob)), 4),
            "val_pr_auc": round(float(average_precision_score(bundle.y_val, val_prob)), 4),
        })

        if cw == primary_cw:
            primary_pipe = pipe
            primary_duration = dur

    assert primary_pipe is not None, "Primary LogisticRegression configuration was not trained."

    audit = {
        "model_name": "logistic_regression",
        "algorithm": "LogisticRegression",
        "preprocessing_mode": "compact_linear_standard_scaled",
        "numeric_features_used": num_cols,
        "hyperparameters": {
            "C": C_val,
            "max_iter": max_iter,
            "solver": solver,
            "class_weight": primary_cw,
            "random_state": random_seed,
        },
        "training_duration_sec": primary_duration,
        "class_weight_comparison": variant_results,
        "warnings_logged": captured_warnings,
    }
    return primary_pipe, audit
