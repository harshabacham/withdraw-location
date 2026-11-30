"""
prepare_training_data.py — Validated Chronological Training & Validation Data Loader
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Loads strictly validated Phase 3 processed datasets for:
- Task A (Classification): high_activity
- Task B (Regression): future_7d_withdrawal_count

Anti-Leakage Enforcement:
- NEVER loads or touches locked Test splits (classification_test.csv / regression_test.csv).
- Verifies strict chronological ordering (max Train date < min Validation date with >= 7d embargo).
- Verifies zero cross-target leakage and zero prohibited PII/identifier columns.
- Computes SHA-256 dataset fingerprints for reproducible model metadata.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
PROCESSED_DIR = BASE_DIR / "data/processed"

PROHIBITED_INPUT_COLS = {
    "record_ref_id",
    "id",
    "case_number",
    "is_synthetic_record",
    "high_activity",
    "future_7d_withdrawal_count",
    "feature_cutoff_ts",
    "target_window_start",
    "target_window_end",
    "split",
    "reference_date",
    "victim_name",
    "phone",
    "email",
    "account_number",
    "aadhaar",
    "pan",
}


@dataclass
class TaskDataBundle:
    task_name: str
    target_column: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: np.ndarray
    meta_val: pd.DataFrame
    all_features: List[str]
    numeric_features: List[str]
    compact_linear_numeric_features: List[str]
    categorical_onehot_features: List[str]
    categorical_frequency_features: List[str]
    train_period: Dict[str, Any]
    val_period: Dict[str, Any]
    target_metadata: Dict[str, Any]
    dataset_fingerprints: Dict[str, str]
    leakage_audit: Dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_task_training_data(
    task: str,
    processed_dir: str | Path = PROCESSED_DIR,
) -> TaskDataBundle:
    """
    Load and validate Training and Validation splits for 'classification' or 'regression'.
    Locked Test files are deliberately NOT accessed in Phase 4.
    """
    if task not in ("classification", "regression"):
        raise ValueError(f"Unsupported task '{task}'. Must be 'classification' or 'regression'.")

    pdir = Path(processed_dir)
    feat_meta_path = pdir / "feature_metadata.json"
    targ_meta_path = pdir / "target_metadata.json"
    train_path = pdir / f"{task}_train.csv"
    val_path = pdir / f"{task}_val.csv"

    for p in (feat_meta_path, targ_meta_path, train_path, val_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 3 artifact missing: {p}")

    feat_meta = json.loads(feat_meta_path.read_text(encoding="utf-8"))
    targ_meta = json.loads(targ_meta_path.read_text(encoding="utf-8"))

    train_df = pd.read_csv(train_path, parse_dates=["reference_date"])
    val_df = pd.read_csv(val_path, parse_dates=["reference_date"])

    # Enforce strict chronological ordering (never shuffle!)
    train_df = train_df.sort_values(["reference_date", "district"]).reset_index(drop=True)
    val_df = val_df.sort_values(["reference_date", "district"]).reset_index(drop=True)

    task_feat_spec = feat_meta[f"{task}_features"]
    target_col: str = task_feat_spec["target_column"]
    other_target = "future_7d_withdrawal_count" if task == "classification" else "high_activity"

    # Anti-leakage checks
    if other_target in train_df.columns or other_target in val_df.columns:
        raise RuntimeError(f"Cross-target leakage detected: '{other_target}' found in {task} splits!")

    all_features: List[str] = list(task_feat_spec["all_features"])
    num_features: List[str] = list(task_feat_spec["numeric_features"])
    compact_num_features: List[str] = list(task_feat_spec["compact_linear_numeric_features"])
    ohe_features: List[str] = list(task_feat_spec["categorical_onehot_features"])
    freq_features: List[str] = list(task_feat_spec["categorical_frequency_features"])

    bad_feats = sorted(set(all_features) & PROHIBITED_INPUT_COLS)
    if bad_feats:
        raise RuntimeError(f"Prohibited columns detected in {task} features: {bad_feats}")

    # Check chronological boundary & embargo gap
    tr_max_ref = train_df["reference_date"].max()
    va_min_ref = val_df["reference_date"].min()
    horizon_days = int(targ_meta.get("forecast_horizon_days", 7))
    tr_max_target_end = tr_max_ref + pd.Timedelta(days=horizon_days)
    embargo_gap_days = int((va_min_ref - tr_max_target_end).days)
    if embargo_gap_days < horizon_days:
        raise RuntimeError(
            f"Chronological embargo violated: train target end {tr_max_target_end.date()} vs "
            f"val start {va_min_ref.date()} (gap={embargo_gap_days}d < {horizon_days}d)."
        )

    # Validate target domains
    if task == "classification":
        y_train = train_df[target_col].to_numpy(dtype=int)
        y_val = val_df[target_col].to_numpy(dtype=int)
        if not set(np.unique(y_train)).issubset({0, 1}) or not set(np.unique(y_val)).issubset({0, 1}):
            raise ValueError("Invalid classification target values outside {0, 1}.")
    else:
        y_train = train_df[target_col].to_numpy(dtype=float)
        y_val = val_df[target_col].to_numpy(dtype=float)
        if np.any(y_train < 0) or np.any(y_val < 0):
            raise ValueError("Invalid negative values detected in regression count target.")

    X_train = train_df[all_features].copy()
    X_val = val_df[all_features].copy()

    # Build geographic & forecast-window metadata aligned row-for-row with predictions
    def _build_meta(df: pd.DataFrame) -> pd.DataFrame:
        m = pd.DataFrame({
            "district": df["district"].astype(str),
            "state": df["state"].astype(str) if "state" in df.columns else "Unknown",
            "forecast_cutoff_date": df["reference_date"].dt.strftime("%Y-%m-%d"),
            "forecast_period_start": (df["reference_date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
            "forecast_period_end": (df["reference_date"] + pd.Timedelta(days=horizon_days)).dt.strftime("%Y-%m-%d"),
        })
        return m

    meta_train = _build_meta(train_df)
    meta_val = _build_meta(val_df)

    train_period = {
        "rows": int(len(train_df)),
        "unique_weeks": int(train_df["reference_date"].nunique()),
        "start_date": str(train_df["reference_date"].min().date()),
        "end_date": str(tr_max_ref.date()),
        "max_target_end_date": str(tr_max_target_end.date()),
    }
    val_period = {
        "rows": int(len(val_df)),
        "unique_weeks": int(val_df["reference_date"].nunique()),
        "start_date": str(va_min_ref.date()),
        "end_date": str(val_df["reference_date"].max().date()),
        "max_target_end_date": str((val_df["reference_date"].max() + pd.Timedelta(days=horizon_days)).date()),
    }

    fingerprints = {
        f"{task}_train_sha256": _sha256_file(train_path),
        f"{task}_val_sha256": _sha256_file(val_path),
        "feature_metadata_sha256": _sha256_file(feat_meta_path),
        "target_metadata_sha256": _sha256_file(targ_meta_path),
    }

    leakage_audit = {
        "task": task,
        "test_set_accessed": False,
        "random_shuffling_used": False,
        "cross_target_present": False,
        "prohibited_features_present": [],
        "train_missing_cells": int(X_train.isna().sum().sum()),
        "val_missing_cells": int(X_val.isna().sum().sum()),
        "embargo_gap_days": embargo_gap_days,
        "chronological_separation_verified": True,
    }

    return TaskDataBundle(
        task_name=task,
        target_column=target_col,
        X_train=X_train,
        y_train=y_train,
        meta_train=meta_train,
        X_val=X_val,
        y_val=y_val,
        meta_val=meta_val,
        all_features=all_features,
        numeric_features=num_features,
        compact_linear_numeric_features=compact_num_features,
        categorical_onehot_features=ohe_features,
        categorical_frequency_features=freq_features,
        train_period=train_period,
        val_period=val_period,
        target_metadata=targ_meta,
        dataset_fingerprints=fingerprints,
        leakage_audit=leakage_audit,
    )
