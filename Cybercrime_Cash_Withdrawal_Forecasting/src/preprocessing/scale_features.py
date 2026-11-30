"""
scale_features.py — Train-Only Numerical Feature Scaling & Preprocessing Pipeline Builder
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Prepares reusable Scikit-learn preprocessing pipelines (StandardScaler and MinMaxScaler variants,
plus unscaled tree-model ColumnTransformer) fitted STRICTLY on training data only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.preprocessing.encode_features import TrainOnlyFrequencyEncoder


def build_preprocessing_pipelines(
    numeric_cols: List[str],
    onehot_cols: List[str],
    freq_cols: List[str],
) -> Dict[str, ColumnTransformer]:
    """
    Construct three reusable, unfitted ColumnTransformer pipelines:
    1. 'linear_standard': Median Imputer + StandardScaler (for Logistic, Linear/Ridge, Poisson GLM)
    2. 'linear_minmax':   Median Imputer + MinMaxScaler [0,1] (alternative bounded scaling)
    3. 'tree_unscaled':   Median Imputer without scaling (for Decision Tree, Random Forest, XGBoost)
    """
    cat_ohe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    cat_freq = Pipeline([
        ("freq", TrainOnlyFrequencyEncoder()),
    ])

    linear_standard = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
            ("ohe", cat_ohe, onehot_cols),
            ("freq", cat_freq, freq_cols),
        ],
        remainder="drop",
    )

    linear_minmax = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", MinMaxScaler())]), numeric_cols),
            ("ohe", cat_ohe, onehot_cols),
            ("freq", cat_freq, freq_cols),
        ],
        remainder="drop",
    )

    tree_unscaled = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
            ("ohe", cat_ohe, onehot_cols),
            ("freq", cat_freq, freq_cols),
        ],
        remainder="drop",
    )

    return {
        "linear_standard": linear_standard,
        "linear_minmax": linear_minmax,
        "tree_unscaled": tree_unscaled,
    }


def fit_and_audit_scalers(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: List[str],
    onehot_cols: List[str],
    freq_cols: List[str],
) -> Tuple[Dict[str, ColumnTransformer], Dict[str, Any]]:
    """Fit all three pipelines strictly on X_train and audit transformed output ranges on train/val/test."""
    pipes = build_preprocessing_pipelines(numeric_cols, onehot_cols, freq_cols)
    audit: Dict[str, Any] = {
        "fit_partition": "train_only",
        "numeric_columns_count": len(numeric_cols),
        "pipelines": {},
    }

    for name, pipe in pipes.items():
        Xt_tr = pipe.fit_transform(X_train)
        Xt_va = pipe.transform(X_val)
        Xt_te = pipe.transform(X_test)

        # Inspect numerical slice statistics after transformation
        n_num = len(numeric_cols)
        num_tr = Xt_tr[:, :n_num]
        num_va = Xt_va[:, :n_num]
        audit["pipelines"][name] = {
            "output_feature_count": int(Xt_tr.shape[1]),
            "train_shape": list(Xt_tr.shape),
            "val_shape": list(Xt_va.shape),
            "test_shape": list(Xt_te.shape),
            "nan_count_train": int(np.isnan(Xt_tr).sum()),
            "nan_count_val": int(np.isnan(Xt_va).sum()),
            "nan_count_test": int(np.isnan(Xt_te).sum()),
            "train_numeric_mean_range": [round(float(num_tr.mean(axis=0).min()), 4), round(float(num_tr.mean(axis=0).max()), 4)],
            "train_numeric_std_range": [round(float(num_tr.std(axis=0).min()), 4), round(float(num_tr.std(axis=0).max()), 4)],
            "val_numeric_min_max": [round(float(num_va.min()), 4), round(float(num_va.max()), 4)],
        }

    return pipes, audit
