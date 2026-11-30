"""
preprocessing_pipeline.py — Reusable Task-Specific Scikit-learn Preprocessing Pipelines
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Builds fresh, unfitted ColumnTransformer pipelines tailored to each algorithm family so
preprocessing lives INSIDE every saved model Pipeline and is fitted STRICTLY on X_train:
- Linear / Logistic / Poisson models: Compact low-collinearity numeric set + Median Imputer + StandardScaler
  + OneHotEncoder(handle_unknown='ignore') + TrainOnlyFrequencyEncoder.
- Tree / Ensemble models (Decision Tree, Random Forest, XGBoost): Full numeric set + Median Imputer
  (unscaled, scale-invariant) + OneHotEncoder(handle_unknown='ignore') + TrainOnlyFrequencyEncoder.
"""

from __future__ import annotations

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.encode_features import TrainOnlyFrequencyEncoder


def _make_preprocessor(
    numeric_cols: List[str],
    onehot_cols: List[str],
    freq_cols: List[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    if scale_numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])

    cat_ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    cat_freq_pipe = Pipeline([
        ("freq", TrainOnlyFrequencyEncoder()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(numeric_cols)),
            ("ohe", cat_ohe_pipe, list(onehot_cols)),
            ("freq", cat_freq_pipe, list(freq_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_classification_preprocessor(
    numeric_cols: List[str],
    onehot_cols: List[str],
    freq_cols: List[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create a fresh unfitted preprocessing ColumnTransformer for Classification models."""
    return _make_preprocessor(
        numeric_cols=numeric_cols,
        onehot_cols=onehot_cols,
        freq_cols=freq_cols,
        scale_numeric=scale_numeric,
    )


def build_regression_preprocessor(
    numeric_cols: List[str],
    onehot_cols: List[str],
    freq_cols: List[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create a fresh unfitted preprocessing ColumnTransformer for Regression models."""
    return _make_preprocessor(
        numeric_cols=numeric_cols,
        onehot_cols=onehot_cols,
        freq_cols=freq_cols,
        scale_numeric=scale_numeric,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Safely extract transformed dense feature names after fitting a ColumnTransformer."""
    names: List[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if name == "num":
            names.extend([str(c) for c in cols])
        elif name == "ohe":
            ohe_step = trans.named_steps["ohe"]
            names.extend([str(x) for x in ohe_step.get_feature_names_out(cols)])
        elif name == "freq":
            freq_step = trans.named_steps["freq"]
            names.extend([str(x) for x in freq_step.get_feature_names_out(cols)])
    return names
