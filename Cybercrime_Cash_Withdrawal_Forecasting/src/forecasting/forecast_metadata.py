"""
forecast_metadata.py — Run Metadata, Fingerprinting, Privacy & Governance Helpers
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
GEO_DIR = DATA_DIR / "geographic"
MODELS_FINAL_DIR = PROJECT_ROOT / "models" / "final"
MODELS_EVAL_DIR = PROJECT_ROOT / "models" / "evaluation"
OUTPUTS_P6_DIR = PROJECT_ROOT / "outputs" / "phase_6"

FORECAST_CUTOFF_DATE = "2025-12-31"
FORECAST_START_DATE = "2026-01-01"
FORECAST_END_DATE = "2026-01-07"
FORECAST_HORIZON_DAYS = 7

# Backtest comparison week (most recent completed Test week with observed ground truth)
BACKTEST_CUTOFF_DATE = "2025-12-21"
BACKTEST_START_DATE = "2025-12-22"
BACKTEST_END_DATE = "2025-12-28"

# Privacy / Small-Count Suppression Threshold for public/summary display
SMALL_COUNT_SUPPRESSION_THRESHOLD = 5

FORBIDDEN_PII_KEYWORDS = [
    "victim",
    "complainant",
    "suspect",
    "accused",
    "name",
    "phone",
    "mobile",
    "email",
    "aadhaar",
    "pan_number",
    "account_number",
    "card_number",
    "ifsc",
    "upi_id",
    "address",
    "street",
    "atm_id",
    "terminal_id",
    "ip_address",
    "device_id",
    "record_ref_id",
]

ALLOWED_NAME_COLUMNS = {
    "geographic_name",
    "model_name",
    "classification_model_name",
    "regression_model_name",
    "top_bank_name",
    "dominant_bank_name",
    "bank_name",
}

DATASET_DISCLOSURE = (
    "Documented Synthetic Indian Prototype Dataset (district-level granularity only; "
    "40 districts across 10 states, 2024-01-01 to 2025-12-31). "
    "Outputs represent analytical forecasts of reported withdrawal activity, "
    "NOT verified forensic withdrawal locations, ATM-level predictions, or proof of criminal activity."
)

GEOGRAPHY_DISTINCTION_NOTE = (
    "Geographic records distinguish complaint-associated/reported withdrawal geography "
    "(synthetic_reported_withdrawal_location and synthetic_reported_transaction_location "
    "at district centroid level) from field-verified physical cash-withdrawal locations. "
    "No ATM, street, bank-branch, or individual-level precision exists in this dataset."
)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_forecast_run_id(cutoff_date: str = FORECAST_CUTOFF_DATE) -> str:
    compact = cutoff_date.replace("-", "")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"FCST-SIH26184-{compact}-{ts}"


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def suppress_small_count_display(count_val: float | int, threshold: int = SMALL_COUNT_SUPPRESSION_THRESHOLD) -> str:
    """Return privacy-preserving display label for small observed counts (< threshold)."""
    if pd.isna(count_val):
        return "N/A"
    v = int(round(float(count_val)))
    if 0 < v < threshold:
        return f"<{threshold} (suppressed)"
    return str(v)


def audit_columns_for_pii(columns: Iterable[str]) -> List[str]:
    """Return any suspicious column names that may indicate PII or record-level identifiers."""
    flagged: List[str] = []
    for col in columns:
        c_low = str(col).lower()
        if c_low in ALLOWED_NAME_COLUMNS:
            continue
        for kw in FORBIDDEN_PII_KEYWORDS:
            if kw == "name" and c_low.endswith("_name") and c_low in ALLOWED_NAME_COLUMNS:
                continue
            if kw in c_low:
                flagged.append(str(col))
                break
    return sorted(set(flagged))


def build_run_metadata(
    forecast_run_id: str,
    model_metadata: Dict[str, Any],
    threshold_meta: Dict[str, Any],
    n_areas: int,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cls_info = model_metadata["classification_final"]
    reg_info = model_metadata["regression_final"]
    payload: Dict[str, Any] = {
        "project": "SIH 2026 - SIH26184: Cybercrime Cash-Withdrawal Location Forecasting",
        "phase": "Phase 6 - Geographic Analysis & Forecasting",
        "forecast_run_id": forecast_run_id,
        "generated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_disclosure": DATASET_DISCLOSURE,
        "geography_distinction_note": GEOGRAPHY_DISTINCTION_NOTE,
        "geographic_level": "district",
        "supported_geographic_areas": int(n_areas),
        "forecast_cutoff_date": FORECAST_CUTOFF_DATE,
        "forecast_start_date": FORECAST_START_DATE,
        "forecast_end_date": FORECAST_END_DATE,
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "backtest_reference_window": {
            "cutoff_date": BACKTEST_CUTOFF_DATE,
            "start_date": BACKTEST_START_DATE,
            "end_date": BACKTEST_END_DATE,
            "purpose": "Latest completed Test week with observed ground truth for observed-vs-predicted verification only.",
        },
        "classification_model": {
            "model_name": cls_info["selected_model_name"],
            "algorithm": cls_info["algorithm"],
            "model_version": "phase5_frozen_v1",
            "decision_threshold": float(threshold_meta["selected_threshold"]),
            "high_activity_count_threshold_tau": int(cls_info["threshold_tau_train"]),
            "artifact_sha256": compute_file_sha256(MODELS_FINAL_DIR / "classification_model.joblib"),
            "expected_sha256": cls_info["artifact_info"]["sha256"],
        },
        "regression_model": {
            "model_name": reg_info["selected_model_name"],
            "algorithm": reg_info["algorithm"],
            "model_version": "phase5_frozen_v1",
            "target_variable": reg_info["target_variable"],
            "artifact_sha256": compute_file_sha256(MODELS_FINAL_DIR / "regression_model.joblib"),
            "expected_sha256": reg_info["artifact_info"]["sha256"],
        },
        "privacy_and_governance": {
            "pii_present": False,
            "record_level_outputs_included": False,
            "small_count_suppression_threshold": SMALL_COUNT_SUPPRESSION_THRESHOLD,
            "human_verification_required": True,
            "responsible_use_statement": (
                "Analytical decision-support forecasts only. Must not be used as sole basis for "
                "enforcement action, attribution, or accusations against individuals or institutions."
            ),
        },
        "runtime_environment": {
            "python_version": platform.python_version(),
        },
    }
    if extra:
        payload.update(extra)
    return payload
