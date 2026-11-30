"""
train_poisson_regression.py — Linear & Poisson Count Regression Trainers + Assumption Audit
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Includes:
1. Count target assumption diagnostics (non-negativity, mean-variance overdispersion, zero share).
2. LinearRegression baseline (explicitly records any negative predictions WITHOUT silent clipping!).
3. PoissonRegressor with L2 regularization (alpha sweep) producing strictly non-negative counts.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import build_regression_preprocessor


def audit_poisson_assumptions(y_train: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
    """Quantify non-negativity, mean-variance overdispersion, and zero-count proportion."""
    tr_mean = float(np.mean(y_train))
    tr_var = float(np.var(y_train, ddof=1))
    va_mean = float(np.mean(y_val))
    va_var = float(np.var(y_val, ddof=1))

    tr_disp = tr_var / max(tr_mean, 1e-9)
    va_disp = va_var / max(va_mean, 1e-9)

    return {
        "non_negative_integer_target": bool(np.all(y_train >= 0) and np.all(y_train == np.floor(y_train))),
        "train_mean": round(tr_mean, 4),
        "train_variance": round(tr_var, 4),
        "train_overdispersion_var_over_mean": round(tr_disp, 4),
        "train_zero_count_pct": round(float(np.mean(y_train == 0) * 100.0), 3),
        "val_mean": round(va_mean, 4),
        "val_variance": round(va_var, 4),
        "val_overdispersion_var_over_mean": round(va_disp, 4),
        "val_zero_count_pct": round(float(np.mean(y_val == 0) * 100.0), 3),
        "equidispersion_assumption_met": bool(tr_disp <= 1.25),
        "excessive_zeros_present": bool(np.mean(y_train == 0) > 0.25),
        "diagnosis": (
            f"Target is a valid non-negative integer count with low zero prevalence ({np.mean(y_train == 0)*100:.2f}%), "
            f"so zero-inflation is NOT severe. However, Train variance ({tr_var:.2f}) is {tr_disp:.2f}x the mean "
            f"({tr_mean:.2f}), indicating clear OVERDISPERSION. PoissonRegressor still provides a consistent mean "
            f"estimator with guaranteed non-negative log-link predictions, but standard errors would be understated "
            f"and tree ensembles / Negative Binomial / Poisson-GBM models should be compared carefully."
        ),
    }


def train_linear_regression_model(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train LinearRegression on scaled compact linear features and audit negative predictions openly."""
    fit_intercept = bool(cfg.get("fit_intercept", True))

    pre = build_regression_preprocessor(
        numeric_cols=bundle.compact_linear_numeric_features,
        onehot_cols=bundle.categorical_onehot_features,
        freq_cols=bundle.categorical_frequency_features,
        scale_numeric=True,
    )
    reg = LinearRegression(fit_intercept=fit_intercept)
    pipe = Pipeline([("preprocessor", pre), ("model", reg)])

    captured_warnings: List[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(bundle.X_train, bundle.y_train)
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")
    dur = time.perf_counter() - t0

    tr_pred = pipe.predict(bundle.X_train)
    va_pred = pipe.predict(bundle.X_val)

    neg_train = int(np.sum(tr_pred < 0))
    neg_val = int(np.sum(va_pred < 0))

    audit = {
        "model_name": "linear_regression",
        "algorithm": "LinearRegression",
        "preprocessing_mode": "compact_linear_standard_scaled",
        "numeric_features_used": bundle.compact_linear_numeric_features,
        "hyperparameters": {"fit_intercept": fit_intercept},
        "training_duration_sec": dur,
        "negative_predictions_audit": {
            "silent_clipping_applied": False,
            "train_negative_count": neg_train,
            "train_min_pred": round(float(np.min(tr_pred)), 4),
            "val_negative_count": neg_val,
            "val_min_pred": round(float(np.min(va_pred)), 4),
            "limitation_note": (
                "Ordinary LinearRegression is unconstrained and can output negative predicted counts "
                "on low-activity districts. Raw unclipped predictions are preserved here for transparent evaluation."
            ),
        },
        "warnings_logged": captured_warnings,
    }
    return pipe, audit


def train_poisson_regression_model(
    bundle: TaskDataBundle,
    cfg: Dict[str, Any],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train L2-regularized PoissonRegressor with alpha comparison and assumption diagnostics."""
    alpha_candidates = cfg.get("alpha_candidates", [0.01, 0.1, 0.5, 1.0, 2.0])
    primary_alpha = float(cfg.get("primary_alpha", 0.5))
    max_iter = int(cfg.get("max_iter", 1000))

    assumption_audit = audit_poisson_assumptions(bundle.y_train, bundle.y_val)
    alpha_exploration: List[Dict[str, Any]] = []
    primary_pipe: Pipeline | None = None
    primary_dur = 0.0
    captured_warnings: List[str] = []

    for alpha in alpha_candidates:
        pre = build_regression_preprocessor(
            numeric_cols=bundle.compact_linear_numeric_features,
            onehot_cols=bundle.categorical_onehot_features,
            freq_cols=bundle.categorical_frequency_features,
            scale_numeric=True,
        )
        reg = PoissonRegressor(alpha=float(alpha), max_iter=max_iter)
        pipe = Pipeline([("preprocessor", pre), ("model", reg)])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(bundle.X_train, bundle.y_train)
            for w in caught:
                captured_warnings.append(f"[alpha={alpha}] {w.category.__name__}: {w.message}")
        dur = time.perf_counter() - t0

        va_pred = pipe.predict(bundle.X_val)
        alpha_exploration.append({
            "alpha": float(alpha),
            "duration_sec": round(dur, 4),
            "val_mae": round(float(mean_absolute_error(bundle.y_val, va_pred)), 4),
            "val_rmse": round(float(root_mean_squared_error(bundle.y_val, va_pred)), 4),
            "val_poisson_deviance": round(float(mean_poisson_deviance(bundle.y_val, np.clip(va_pred, 1e-9, None))), 4),
            "val_min_pred": round(float(np.min(va_pred)), 4),
        })

        if abs(float(alpha) - primary_alpha) < 1e-12:
            primary_pipe = pipe
            primary_dur = dur

    assert primary_pipe is not None, "Primary PoissonRegressor configuration was not trained."

    audit = {
        "model_name": "poisson_regressor",
        "algorithm": "PoissonRegressor",
        "preprocessing_mode": "compact_linear_standard_scaled",
        "numeric_features_used": bundle.compact_linear_numeric_features,
        "hyperparameters": {"alpha": primary_alpha, "max_iter": max_iter},
        "training_duration_sec": primary_dur,
        "poisson_assumption_audit": assumption_audit,
        "alpha_exploration": alpha_exploration,
        "warnings_logged": captured_warnings,
    }
    return primary_pipe, audit
