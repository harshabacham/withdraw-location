"""
hyperparameter_tuning.py — Chronological Embargoed CV Hyperparameter Optimization
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Optimizes Classification and Regression algorithms using Embargoed Expanding-Window CV
strictly inside the Training partition (preprocessing refitted inside EVERY fold; NEVER
using random K-Fold and NEVER touching the locked Test partition).

Saves tuned pipelines separately under:
- models/tuned/classification/*.joblib
- models/tuned/regression/*.joblib
Preserves all Phase 4 models in models/classification/ and models/regression/ untouched.
"""

from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.cross_validation import TemporalFoldSpec, build_embargoed_expanding_folds
from src.evaluation.regression_metrics import compute_regression_metrics
from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import (
    build_classification_preprocessor,
    build_regression_preprocessor,
)
from src.models.save_models import save_and_verify_model

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore
    XGBRegressor = None  # type: ignore
    XGBOOST_AVAILABLE = False


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
TUNED_CLS_DIR = BASE_DIR / "models/tuned/classification"
TUNED_REG_DIR = BASE_DIR / "models/tuned/regression"
OUT_TUNING_DIR = BASE_DIR / "outputs/phase_5/tuning"


def _expand_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(param_grid.keys())
    combos = list(itertools.product(*(param_grid[k] for k in keys)))
    return [dict(zip(keys, vals)) for vals in combos]


def _sample_grid(param_grid: Dict[str, List[Any]], max_candidates: int, seed: int = 42) -> List[Dict[str, Any]]:
    all_combos = _expand_grid(param_grid)
    if len(all_combos) <= max_candidates:
        return all_combos
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_combos), size=max_candidates, replace=False)
    return [all_combos[int(i)] for i in sorted(idx)]


def _cv_score_classification(
    bundle: TaskDataBundle,
    folds: List[TemporalFoldSpec],
    build_pipe: Callable[[Dict[str, Any]], Pipeline],
    params: Dict[str, Any],
) -> Tuple[float, float]:
    scores: List[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in folds:
            pipe = build_pipe(params)
            pipe.fit(bundle.X_train.iloc[f.train_idx], bundle.y_train[f.train_idx])
            probs = pipe.predict_proba(bundle.X_train.iloc[f.val_idx])[:, 1]
            scores.append(float(average_precision_score(bundle.y_train[f.val_idx], probs)))
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0


def _cv_score_regression(
    bundle: TaskDataBundle,
    folds: List[TemporalFoldSpec],
    build_pipe: Callable[[Dict[str, Any]], Pipeline],
    params: Dict[str, Any],
) -> Tuple[float, float, float]:
    maes: List[float] = []
    rmses: List[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in folds:
            pipe = build_pipe(params)
            pipe.fit(bundle.X_train.iloc[f.train_idx], bundle.y_train[f.train_idx])
            preds = pipe.predict(bundle.X_train.iloc[f.val_idx])
            maes.append(float(mean_absolute_error(bundle.y_train[f.val_idx], preds)))
            rmses.append(float(root_mean_squared_error(bundle.y_train[f.val_idx], preds)))
    return (
        float(np.mean(maes)),
        float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
        float(np.mean(rmses)),
    )


def tune_classification_models(
    bundle: TaskDataBundle,
    folds: List[TemporalFoldSpec] | None = None,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Chronological CV hyperparameter search for LogisticRegression, DecisionTree, RandomForest, XGBoost."""
    TUNED_CLS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TUNING_DIR.mkdir(parents=True, exist_ok=True)

    if folds is None:
        folds = build_embargoed_expanding_folds(bundle.meta_train, n_splits=5)

    neg_cnt = int(np.sum(bundle.y_train == 0))
    pos_cnt = max(int(np.sum(bundle.y_train == 1)), 1)
    balanced_spw = round(neg_cnt / pos_cnt, 4)

    # Search specifications (explicitly documented; preprocessing rebuilt fresh per fold)
    specs: List[Dict[str, Any]] = [
        {
            "name": "logistic_regression_tuned",
            "algorithm": "LogisticRegression",
            "search_method": "Exact Chronological Grid Search (Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "C": [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
                "solver_l1_ratio": [("lbfgs", 0.0), ("saga", 1.0), ("saga", 0.5)],
                "class_weight": [None, "balanced"],
            },
            "max_candidates": 60,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_classification_preprocessor(
                    bundle.compact_linear_numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=True,
                )),
                ("model", LogisticRegression(
                    C=float(p["C"]),
                    solver=str(p["solver_l1_ratio"][0]),
                    l1_ratio=float(p["solver_l1_ratio"][1]),
                    class_weight=p["class_weight"],
                    max_iter=2000,
                    random_state=random_seed,
                )),
            ]),
        },
        {
            "name": "decision_tree_classifier_tuned",
            "algorithm": "DecisionTreeClassifier",
            "search_method": "Exact Chronological Grid Search (Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "max_depth": [2, 3, 4, 5, 6],
                "min_samples_split": [20, 40, 60],
                "min_samples_leaf": [10, 20, 35, 50],
                "class_weight": [None, "balanced"],
            },
            "max_candidates": 120,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_classification_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", DecisionTreeClassifier(
                    max_depth=int(p["max_depth"]),
                    min_samples_split=int(p["min_samples_split"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    class_weight=p["class_weight"],
                    random_state=random_seed,
                )),
            ]),
        },
        {
            "name": "random_forest_classifier_tuned",
            "algorithm": "RandomForestClassifier",
            "search_method": "Chronological Randomized Search (28 candidates, Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "n_estimators": [200, 350],
                "max_depth": [3, 4, 5, 6, 8],
                "min_samples_split": [15, 30, 50],
                "min_samples_leaf": [8, 15, 25, 40],
                "max_features": ["sqrt", 0.3, 0.5],
                "class_weight": [None, "balanced_subsample"],
            },
            "max_candidates": 28,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_classification_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", RandomForestClassifier(
                    n_estimators=int(p["n_estimators"]),
                    max_depth=int(p["max_depth"]),
                    min_samples_split=int(p["min_samples_split"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    max_features=p["max_features"],
                    class_weight=p["class_weight"],
                    random_state=random_seed,
                    n_jobs=-1,
                )),
            ]),
        },
    ]

    if XGBOOST_AVAILABLE:
        specs.append({
            "name": "xgboost_classifier_tuned",
            "algorithm": "XGBClassifier",
            "search_method": "Chronological Randomized Search (32 candidates, Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "learning_rate": [0.02, 0.03, 0.05],
                "n_estimators": [80, 140, 220],
                "max_depth": [2, 3, 4],
                "subsample": [0.7, 0.85],
                "colsample_bytree": [0.5, 0.75],
                "reg_alpha": [0.5, 2.0, 5.0],
                "reg_lambda": [2.0, 8.0, 20.0],
                "min_child_weight": [5, 15, 30],
                "scale_pos_weight": [1.0, balanced_spw],
            },
            "max_candidates": 32,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_classification_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", XGBClassifier(
                    learning_rate=float(p["learning_rate"]),
                    n_estimators=int(p["n_estimators"]),
                    max_depth=int(p["max_depth"]),
                    subsample=float(p["subsample"]),
                    colsample_bytree=float(p["colsample_bytree"]),
                    reg_alpha=float(p["reg_alpha"]),
                    reg_lambda=float(p["reg_lambda"]),
                    min_child_weight=float(p["min_child_weight"]),
                    scale_pos_weight=float(p["scale_pos_weight"]),
                    eval_metric="logloss",
                    random_state=random_seed,
                    n_jobs=-1,
                )),
            ]),
        })

    tuning_results: Dict[str, Any] = {}
    for spec in specs:
        mname = spec["name"]
        candidates = _sample_grid(spec["search_space"], spec["max_candidates"], seed=random_seed)
        print(f"  [Tuning-CLS] {mname}: evaluating {len(candidates)} candidates across {len(folds)} embargoed folds...")
        t0 = time.perf_counter()

        best_score = -1.0
        best_std = 0.0
        best_params: Dict[str, Any] = {}
        trial_log: List[Dict[str, Any]] = []

        for cand in candidates:
            mean_pr, std_pr = _cv_score_classification(bundle, folds, spec["builder"], cand)
            trial_log.append({
                "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cand.items()},
                "cv_mean_pr_auc": round(mean_pr, 4),
                "cv_std_pr_auc": round(std_pr, 4),
            })
            if mean_pr > best_score:
                best_score = mean_pr
                best_std = std_pr
                best_params = cand

        dur = time.perf_counter() - t0

        # Refit best tuned pipeline strictly on full Training split, evaluate on Validation (NEVER Test!)
        best_pipe = spec["builder"](best_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_pipe.fit(bundle.X_train, bundle.y_train)

        tr_prob = best_pipe.predict_proba(bundle.X_train)[:, 1]
        tr_pred = best_pipe.predict(bundle.X_train)
        va_prob = best_pipe.predict_proba(bundle.X_val)[:, 1]
        va_pred = best_pipe.predict(bundle.X_val)

        tr_m = compute_classification_metrics(bundle.y_train, tr_prob, bundle.meta_train, threshold=0.5, y_pred_override=tr_pred)
        va_m = compute_classification_metrics(bundle.y_val, va_prob, bundle.meta_val, threshold=0.5, y_pred_override=va_pred)

        artifact_path = TUNED_CLS_DIR / f"{mname}.joblib"
        art_info = save_and_verify_model(best_pipe, artifact_path, bundle.X_val.head(20), va_pred[:20])

        clean_best_params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()}
        tuning_results[mname] = {
            "algorithm": spec["algorithm"],
            "search_method": spec["search_method"],
            "validation_strategy": f"Embargoed {len(folds)}-Fold Expanding-Window Temporal CV (scoring=PR-AUC)",
            "search_space": {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in spec["search_space"].items()},
            "n_candidates_evaluated": len(candidates),
            "best_params": clean_best_params,
            "best_cv_mean_pr_auc": round(best_score, 4),
            "best_cv_std_pr_auc": round(best_std, 4),
            "computation_time_sec": round(dur, 3),
            "train_metrics_default_th": tr_m,
            "val_metrics_default_th": va_m,
            "artifact_info": art_info,
            "top_5_trials": sorted(trial_log, key=lambda x: x["cv_mean_pr_auc"], reverse=True)[:5],
        }
        print(
            f"    -> Best CV PR-AUC={best_score:.4f} (+/-{best_std:.4f}) | "
            f"Val PR-AUC={va_m['pr_auc']:.4f} | Val ROC-AUC={va_m['roc_auc']:.4f} | "
            f"Val P@10={va_m['precision_at_10']:.4f} | dur={dur:.1f}s"
        )

    (OUT_TUNING_DIR / "classification_tuning_report.json").write_text(
        json.dumps(tuning_results, indent=2, default=str), encoding="utf-8"
    )
    return tuning_results


def tune_regression_models(
    bundle: TaskDataBundle,
    folds: List[TemporalFoldSpec] | None = None,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Chronological CV hyperparameter search for DecisionTree, RandomForest, PoissonRegressor, XGBRegressor."""
    TUNED_REG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TUNING_DIR.mkdir(parents=True, exist_ok=True)

    if folds is None:
        folds = build_embargoed_expanding_folds(bundle.meta_train, n_splits=5)

    tau_train = float(bundle.target_metadata["classification_target"]["threshold_tau_train"])

    specs: List[Dict[str, Any]] = [
        {
            "name": "poisson_regressor_tuned",
            "algorithm": "PoissonRegressor",
            "search_method": "Exact Chronological Grid Search (Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "alpha": [0.05, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0],
                "max_iter": [1000, 2000],
            },
            "max_candidates": 25,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_regression_preprocessor(
                    bundle.compact_linear_numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=True,
                )),
                ("model", PoissonRegressor(
                    alpha=float(p["alpha"]),
                    max_iter=int(p["max_iter"]),
                )),
            ]),
        },
        {
            "name": "decision_tree_regressor_tuned",
            "algorithm": "DecisionTreeRegressor",
            "search_method": "Exact Chronological Grid Search (Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "max_depth": [2, 3, 4, 5, 6],
                "min_samples_split": [20, 40, 60],
                "min_samples_leaf": [10, 20, 35, 50],
            },
            "max_candidates": 60,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_regression_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", DecisionTreeRegressor(
                    max_depth=int(p["max_depth"]),
                    min_samples_split=int(p["min_samples_split"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    random_state=random_seed,
                )),
            ]),
        },
        {
            "name": "random_forest_regressor_tuned",
            "algorithm": "RandomForestRegressor",
            "search_method": "Chronological Randomized Search (28 candidates, Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "n_estimators": [200, 350],
                "max_depth": [3, 4, 5, 7, 10],
                "min_samples_split": [15, 30, 50],
                "min_samples_leaf": [8, 15, 25, 40],
                "max_features": [0.3, 0.5, 0.7, "sqrt"],
            },
            "max_candidates": 28,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_regression_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", RandomForestRegressor(
                    n_estimators=int(p["n_estimators"]),
                    max_depth=int(p["max_depth"]),
                    min_samples_split=int(p["min_samples_split"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    max_features=p["max_features"],
                    random_state=random_seed,
                    n_jobs=-1,
                )),
            ]),
        },
    ]

    if XGBOOST_AVAILABLE:
        specs.append({
            "name": "xgboost_regressor_tuned",
            "algorithm": "XGBRegressor",
            "search_method": "Chronological Randomized Search (32 candidates, Embargoed 5-Fold Expanding CV)",
            "search_space": {
                "objective": ["count:poisson", "reg:squarederror"],
                "learning_rate": [0.02, 0.03, 0.05],
                "n_estimators": [60, 100, 160, 220],
                "max_depth": [2, 3, 4],
                "subsample": [0.7, 0.85],
                "colsample_bytree": [0.5, 0.75],
                "reg_alpha": [0.5, 2.0, 5.0],
                "reg_lambda": [2.0, 10.0, 25.0],
                "min_child_weight": [5, 15, 30],
            },
            "max_candidates": 32,
            "builder": lambda p: Pipeline([
                ("preprocessor", build_regression_preprocessor(
                    bundle.numeric_features,
                    bundle.categorical_onehot_features,
                    bundle.categorical_frequency_features,
                    scale_numeric=False,
                )),
                ("model", XGBRegressor(
                    objective=str(p["objective"]),
                    learning_rate=float(p["learning_rate"]),
                    n_estimators=int(p["n_estimators"]),
                    max_depth=int(p["max_depth"]),
                    subsample=float(p["subsample"]),
                    colsample_bytree=float(p["colsample_bytree"]),
                    reg_alpha=float(p["reg_alpha"]),
                    reg_lambda=float(p["reg_lambda"]),
                    min_child_weight=float(p["min_child_weight"]),
                    random_state=random_seed,
                    n_jobs=-1,
                )),
            ]),
        })

    tuning_results: Dict[str, Any] = {}
    for spec in specs:
        mname = spec["name"]
        candidates = _sample_grid(spec["search_space"], spec["max_candidates"], seed=random_seed)
        print(f"  [Tuning-REG] {mname}: evaluating {len(candidates)} candidates across {len(folds)} embargoed folds...")
        t0 = time.perf_counter()

        best_mae = float("inf")
        best_std = 0.0
        best_rmse = float("inf")
        best_params: Dict[str, Any] = {}
        trial_log: List[Dict[str, Any]] = []

        for cand in candidates:
            mean_mae, std_mae, mean_rmse = _cv_score_regression(bundle, folds, spec["builder"], cand)
            trial_log.append({
                "params": cand,
                "cv_mean_mae": round(mean_mae, 4),
                "cv_std_mae": round(std_mae, 4),
                "cv_mean_rmse": round(mean_rmse, 4),
            })
            if mean_mae < best_mae:
                best_mae = mean_mae
                best_std = std_mae
                best_rmse = mean_rmse
                best_params = cand

        dur = time.perf_counter() - t0

        best_pipe = spec["builder"](best_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_pipe.fit(bundle.X_train, bundle.y_train)

        tr_pred = best_pipe.predict(bundle.X_train)
        va_pred = best_pipe.predict(bundle.X_val)

        tr_m = compute_regression_metrics(bundle.y_train, tr_pred, bundle.meta_train, high_count_threshold=tau_train)
        va_m = compute_regression_metrics(bundle.y_val, va_pred, bundle.meta_val, high_count_threshold=tau_train)

        artifact_path = TUNED_REG_DIR / f"{mname}.joblib"
        art_info = save_and_verify_model(best_pipe, artifact_path, bundle.X_val.head(20), va_pred[:20])

        tuning_results[mname] = {
            "algorithm": spec["algorithm"],
            "search_method": spec["search_method"],
            "validation_strategy": f"Embargoed {len(folds)}-Fold Expanding-Window Temporal CV (scoring=MAE)",
            "search_space": spec["search_space"],
            "n_candidates_evaluated": len(candidates),
            "best_params": best_params,
            "best_cv_mean_mae": round(best_mae, 4),
            "best_cv_std_mae": round(best_std, 4),
            "best_cv_mean_rmse": round(best_rmse, 4),
            "computation_time_sec": round(dur, 3),
            "train_metrics": tr_m,
            "val_metrics": va_m,
            "artifact_info": art_info,
            "top_5_trials": sorted(trial_log, key=lambda x: x["cv_mean_mae"])[:5],
        }
        print(
            f"    -> Best CV MAE={best_mae:.4f} (+/-{best_std:.4f}) | "
            f"Val MAE={va_m['mae']:.4f} | Val RMSE={va_m['rmse']:.4f} | Val R2={va_m['r2']:.4f} | dur={dur:.1f}s"
        )

    (OUT_TUNING_DIR / "regression_tuning_report.json").write_text(
        json.dumps(tuning_results, indent=2, default=str), encoding="utf-8"
    )
    return tuning_results
