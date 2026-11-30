"""
model_metadata.py — Standardized Phase 4 Model Metadata Builder & Serializer
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn


def get_library_versions() -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except ImportError:
        versions["xgboost"] = "not_installed"
    return versions


def build_model_metadata(
    model_name: str,
    algorithm: str,
    task: str,
    target_variable: str,
    input_features: List[str],
    transformed_feature_count: int,
    preprocessing_mode: str,
    train_period: Dict[str, Any],
    val_period: Dict[str, Any],
    hyperparameters: Dict[str, Any],
    training_duration_sec: float,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    random_seed: int,
    dataset_fingerprints: Dict[str, str],
    model_artifact_path: str | None,
    warnings_logged: List[str] | None = None,
    extra_notes: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build complete auditable metadata record for a trained Phase 4 model."""
    return {
        "project": "SIH 2026 - SIH26184: Cybercrime Cash-Withdrawal Location Forecasting",
        "phase": "Phase 4 - Supervised Model Development",
        "dataset_disclosure": "Documented Synthetic Indian Prototype Dataset (district-level granularity only).",
        "model_name": model_name,
        "algorithm": algorithm,
        "task": task,
        "target_variable": target_variable,
        "input_feature_count": len(input_features),
        "input_features": input_features,
        "transformed_feature_count": int(transformed_feature_count),
        "preprocessing_mode": preprocessing_mode,
        "training_period": train_period,
        "validation_period": val_period,
        "locked_test_used": False,
        "hyperparameters": hyperparameters,
        "training_duration_sec": round(float(training_duration_sec), 4),
        "train_metrics_preliminary": train_metrics,
        "validation_metrics_preliminary": val_metrics,
        "random_seed": int(random_seed),
        "library_versions": get_library_versions(),
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprints": dataset_fingerprints,
        "model_artifact_path": model_artifact_path,
        "warnings_logged": warnings_logged or [],
        "extra_notes": extra_notes or {},
    }


def save_model_metadata(metadata: Dict[str, Any], output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{metadata['task']}_{metadata['model_name']}_metadata.json"
    out_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return out_path
