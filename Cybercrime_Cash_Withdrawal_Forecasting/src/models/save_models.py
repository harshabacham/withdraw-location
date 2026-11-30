"""
save_models.py — Secure Model Serialization & Round-Trip Verification Utility
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 4)

Saves ONLY successfully trained model pipelines using Joblib (compress=3), computes
SHA-256 artifact checksums, and verifies reload prediction parity on a sample slice.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_and_verify_model(
    model: Any,
    output_path: str | Path,
    sample_X: pd.DataFrame,
    expected_preds: np.ndarray,
) -> Dict[str, Any]:
    """
    Serialize trained pipeline with joblib and verify exact reload prediction parity.
    Never leaves empty/corrupt artifact files if serialization fails.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".joblib.tmp")

    try:
        joblib.dump(model, tmp_path, compress=3)
        reloaded = joblib.load(tmp_path)
        reloaded_preds = np.asarray(reloaded.predict(sample_X))
        max_abs_diff = float(np.max(np.abs(reloaded_preds - np.asarray(expected_preds))))
        if max_abs_diff > 1e-9:
            raise RuntimeError(f"Reloaded model predictions diverged (max_abs_diff={max_abs_diff}).")
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "artifact_path": str(path),
        "file_size_bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
        "reload_verified": True,
        "max_abs_diff_on_reload": max_abs_diff,
    }
