"""
baseline_models.py — Simple Non-ML Chronological Baselines (Classification & Regression)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Implements Scikit-learn compatible estimators so baselines can be serialized with joblib
and evaluated on identical chronological validation splits:
- Classification Baselines:
  1. Majority-Class Dummy (always predicts 0; PR-AUC = class prevalence)
  2. Previous-Period Threshold Baseline (count_prev_7d >= tau_train)
  3. 4-Week Moving Average Baseline (rolling_mean_7d_4w >= tau_train)
- Regression Baselines:
  1. Previous-Period Persistence (count_prev_7d)
  2. Expanding Historical Area Average (expanding_area_mean_7d)
  3. 4-Week Rolling Moving Average (rolling_mean_7d_4w)
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class HistoricalBaselineRegressor(BaseEstimator, RegressorMixin):
    """Transparent non-ML count forecasting baseline using a single strictly past feature column."""

    def __init__(self, strategy: str = "expanding_mean") -> None:
        self.strategy = strategy
        self.feature_col_: str = ""
        self.fallback_mean_: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HistoricalBaselineRegressor":
        col_map = {
            "prev_7d": "count_prev_7d",
            "expanding_mean": "expanding_area_mean_7d",
            "ma4w": "rolling_mean_7d_4w",
        }
        if self.strategy not in col_map:
            raise ValueError(f"Unknown baseline strategy: {self.strategy}")
        self.feature_col_ = col_map[self.strategy]
        if self.feature_col_ not in X.columns:
            raise KeyError(f"Required baseline column '{self.feature_col_}' missing from X.")
        self.fallback_mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        vals = pd.to_numeric(X[self.feature_col_], errors="coerce").fillna(self.fallback_mean_).to_numpy(dtype=float)
        return np.clip(vals, 0.0, None)


class HistoricalThresholdClassifier(BaseEstimator, ClassifierMixin):
    """
    Transparent non-ML classification baseline:
    - strategy='majority_dummy': always predicts 0 (probability = train positive rate).
    - strategy='prev_7d' or 'ma4w': predicts 1 if feature >= tau_train, and uses a smooth
      logistic transform centered at tau_train (fit scale strictly on train) for ranking scores.
    """

    def __init__(self, strategy: str = "ma4w", threshold_tau: float = 13.0) -> None:
        self.strategy = strategy
        self.threshold_tau = float(threshold_tau)
        self.classes_ = np.array([0, 1], dtype=int)
        self.feature_col_: str | None = None
        self.train_pos_rate_: float = 0.0
        self.train_scale_: float = 1.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HistoricalThresholdClassifier":
        self.classes_ = np.array([0, 1], dtype=int)
        self.train_pos_rate_ = float(np.mean(y))
        if self.strategy == "majority_dummy":
            self.feature_col_ = None
            return self
        col_map = {
            "prev_7d": "count_prev_7d",
            "ma4w": "rolling_mean_7d_4w",
            "expanding_mean": "expanding_area_mean_7d",
        }
        if self.strategy not in col_map:
            raise ValueError(f"Unknown classification baseline strategy: {self.strategy}")
        self.feature_col_ = col_map[self.strategy]
        vals = pd.to_numeric(X[self.feature_col_], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self.train_scale_ = max(float(np.std(vals)), 1.0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        if self.strategy == "majority_dummy" or self.feature_col_ is None:
            p1 = np.full(n, self.train_pos_rate_, dtype=float)
            return np.column_stack([1.0 - p1, p1])
        vals = pd.to_numeric(X[self.feature_col_], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        z = (vals - self.threshold_tau) / (self.train_scale_ * 0.5)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.strategy == "majority_dummy" or self.feature_col_ is None:
            return np.zeros(len(X), dtype=int)
        vals = pd.to_numeric(X[self.feature_col_], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return (vals >= self.threshold_tau).astype(int)


def train_regression_baselines(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> Dict[str, Tuple[HistoricalBaselineRegressor, float, Dict[str, Any]]]:
    """Fit all three mandatory regression baselines (Prev7d, Expanding Historical Mean, 4-Week MA)."""
    results: Dict[str, Tuple[HistoricalBaselineRegressor, float, Dict[str, Any]]] = {}
    for strat, label in [
        ("prev_7d", "baseline_prev_7d"),
        ("expanding_mean", "baseline_expanding_mean"),
        ("ma4w", "baseline_ma4w"),
    ]:
        t0 = time.perf_counter()
        est = HistoricalBaselineRegressor(strategy=strat).fit(X_train, y_train)
        dur = time.perf_counter() - t0
        results[label] = (est, dur, {"strategy": strat, "feature_col": est.feature_col_})
    return results


def train_classification_baselines(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    tau_train: float,
) -> Dict[str, Tuple[HistoricalThresholdClassifier, float, Dict[str, Any]]]:
    """Fit all three mandatory classification baselines (Majority Dummy, Prev7d Threshold, 4W MA Ranker)."""
    results: Dict[str, Tuple[HistoricalThresholdClassifier, float, Dict[str, Any]]] = {}
    for strat, label in [
        ("majority_dummy", "baseline_majority_dummy"),
        ("prev_7d", "baseline_prev_7d_threshold"),
        ("ma4w", "baseline_ma4w_ranker"),
    ]:
        t0 = time.perf_counter()
        est = HistoricalThresholdClassifier(strategy=strat, threshold_tau=tau_train).fit(X_train, y_train)
        dur = time.perf_counter() - t0
        results[label] = (
            est,
            dur,
            {"strategy": strat, "threshold_tau": float(tau_train), "feature_col": est.feature_col_},
        )
    return results
