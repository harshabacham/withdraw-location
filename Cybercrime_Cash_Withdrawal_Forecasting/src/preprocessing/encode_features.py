"""
encode_features.py — Leakage-Free Categorical Encoding Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Implements reusable Scikit-learn compatible encoders fit STRICTLY on training data:
- OneHotEncoder (handle_unknown='ignore') for nominal low-cardinality features (e.g., state,
  dominant_bank_category, dominant_channel, peak_time_of_day).
- OrdinalEncoder ONLY for strictly ordered categories (e.g., volume_tier_ordinal if used).
- FrequencyEncoder (custom BaseEstimator/TransformerMixin fit on train only) for high-cardinality
  nominal identifiers like district—avoiding false numeric distance/ranking from arbitrary label IDs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


class TrainOnlyFrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Encode high-cardinality nominal columns by their relative frequency observed strictly in training data.
    Unseen categories at transform time receive 0.0 safely.
    """

    def __init__(self) -> None:
        self.freq_maps_: Dict[str, Dict[str, float]] = {}
        self.feature_names_in_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainOnlyFrequencyEncoder":
        X_df = pd.DataFrame(X)
        self.feature_names_in_ = [str(c) for c in X_df.columns]
        self.freq_maps_ = {}
        n = max(len(X_df), 1)
        for col in self.feature_names_in_:
            vc = X_df[col].astype(str).value_counts(dropna=False)
            self.freq_maps_[col] = {str(k): float(v / n) for k, v in vc.items()}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_df = pd.DataFrame(X, columns=self.feature_names_in_)
        cols = []
        for col in self.feature_names_in_:
            fmap = self.freq_maps_.get(col, {})
            mapped = X_df[col].astype(str).map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=float)
            cols.append(mapped.reshape(-1, 1))
        return np.hstack(cols) if cols else np.empty((len(X_df), 0))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([f"{c}_freq_enc" for c in self.feature_names_in_], dtype=object)


def build_categorical_encoders(
    onehot_cols: List[str],
    freq_cols: List[str],
    ordinal_cols: List[str] | None = None,
    ordinal_categories: List[List[str]] | None = None,
) -> Dict[str, Any]:
    """Return configured (unfitted) Scikit-learn categorical encoders ready for train-only fitting."""
    encoders: Dict[str, Any] = {
        "onehot": {
            "columns": onehot_cols,
            "transformer": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            "rationale": "Nominal low-cardinality features without natural order; unseen categories handled safely.",
        },
        "frequency": {
            "columns": freq_cols,
            "transformer": TrainOnlyFrequencyEncoder(),
            "rationale": "High-cardinality nominal district key encoded by train-only historical frequency without introducing arbitrary label-integer distances.",
        },
    }
    if ordinal_cols and ordinal_categories:
        encoders["ordinal"] = {
            "columns": ordinal_cols,
            "transformer": OrdinalEncoder(
                categories=ordinal_categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            "rationale": "Strictly ordered categorical tiers only.",
        }
    return encoders


def fit_and_audit_encoding(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    onehot_cols: List[str],
    freq_cols: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit encoders strictly on X_train, verify zero-error transform on X_val and X_test, and return audit metadata."""
    spec = build_categorical_encoders(onehot_cols=onehot_cols, freq_cols=freq_cols)

    ohe: OneHotEncoder = spec["onehot"]["transformer"]
    ohe.fit(X_train[onehot_cols].astype(str))
    ohe_train_shape = ohe.transform(X_train[onehot_cols].astype(str)).shape
    ohe_val_shape = ohe.transform(X_val[onehot_cols].astype(str)).shape
    ohe_test_shape = ohe.transform(X_test[onehot_cols].astype(str)).shape

    freq_enc: TrainOnlyFrequencyEncoder = spec["frequency"]["transformer"]
    freq_enc.fit(X_train[freq_cols])
    freq_train_shape = freq_enc.transform(X_train[freq_cols]).shape
    freq_val_shape = freq_enc.transform(X_val[freq_cols]).shape
    freq_test_shape = freq_enc.transform(X_test[freq_cols]).shape

    # Check if validation or test contains any unseen categories
    unseen_report: Dict[str, Dict[str, List[str]]] = {}
    for col in onehot_cols + freq_cols:
        tr_set = set(X_train[col].astype(str).unique())
        val_unseen = sorted(set(X_val[col].astype(str).unique()) - tr_set)
        test_unseen = sorted(set(X_test[col].astype(str).unique()) - tr_set)
        unseen_report[col] = {"val_unseen": val_unseen, "test_unseen": test_unseen}

    fitted = {"onehot": ohe, "frequency": freq_enc}
    audit = {
        "fit_partition": "train_only",
        "onehot_columns": onehot_cols,
        "onehot_output_features": list(ohe.get_feature_names_out(onehot_cols)),
        "onehot_shapes": {"train": list(ohe_train_shape), "val": list(ohe_val_shape), "test": list(ohe_test_shape)},
        "frequency_columns": freq_cols,
        "frequency_output_features": list(freq_enc.get_feature_names_out()),
        "frequency_shapes": {"train": list(freq_train_shape), "val": list(freq_val_shape), "test": list(freq_test_shape)},
        "unseen_category_check": unseen_report,
    }
    return fitted, audit
