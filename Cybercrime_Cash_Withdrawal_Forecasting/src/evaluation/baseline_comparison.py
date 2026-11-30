"""
baseline_comparison.py — Unified Classification & Regression Model-vs-Baseline Comparison Tables
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def build_classification_comparison(
    rows: List[Dict[str, Any]],
    output_dir: str | Path,
    filename_prefix: str = "classification_model_comparison",
) -> Dict[str, Any]:
    """Create standardized classification comparison table & compute delta vs strongest baseline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)

    baselines = df[df["model_type"] == "Baseline"]
    strongest_base_row = baselines.sort_values("pr_auc", ascending=False).iloc[0]
    base_name = str(strongest_base_row["model_name"])
    base_pr_auc = float(strongest_base_row["pr_auc"])
    base_f1 = float(strongest_base_row["f1"])
    base_p10 = float(strongest_base_row["precision_at_10"])

    df["delta_pr_auc_vs_best_baseline"] = (df["pr_auc"] - base_pr_auc).round(4)
    df["delta_f1_vs_best_baseline"] = (df["f1"] - base_f1).round(4)
    df["beats_best_baseline_pr_auc"] = df["pr_auc"] > base_pr_auc

    df = df.sort_values(["pr_auc", "f1"], ascending=[False, False]).reset_index(drop=True)
    df.to_csv(out_dir / f"{filename_prefix}.csv", index=False)

    best_by_metric = {}
    for col in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "precision_at_10", "recall_at_10"):
        if col in df.columns and df[col].notna().any():
            idx = df[col].idxmax()
            best_by_metric[col] = {
                "model_name": str(df.loc[idx, "model_name"]),
                "value": float(df.loc[idx, col]),
            }

    payload = {
        "strongest_baseline": {
            "model_name": base_name,
            "pr_auc": base_pr_auc,
            "f1": base_f1,
            "precision_at_10": base_p10,
        },
        "best_by_metric": best_by_metric,
        "table": df.to_dict(orient="records"),
    }
    (out_dir / f"{filename_prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_regression_comparison(
    rows: List[Dict[str, Any]],
    output_dir: str | Path,
    filename_prefix: str = "regression_model_comparison",
) -> Dict[str, Any]:
    """Create standardized regression comparison table & compute delta vs strongest baseline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)

    baselines = df[df["model_type"] == "Baseline"]
    strongest_base_row = baselines.sort_values("mae", ascending=True).iloc[0]
    base_name = str(strongest_base_row["model_name"])
    base_mae = float(strongest_base_row["mae"])
    base_rmse = float(strongest_base_row["rmse"])
    base_r2 = float(strongest_base_row["r2"])

    df["delta_mae_vs_best_baseline"] = (df["mae"] - base_mae).round(4)
    df["pct_mae_improvement_vs_best_baseline"] = (((base_mae - df["mae"]) / max(base_mae, 1e-9)) * 100.0).round(2)
    df["delta_rmse_vs_best_baseline"] = (df["rmse"] - base_rmse).round(4)
    df["beats_best_baseline_mae"] = df["mae"] < base_mae
    df["beats_best_baseline_rmse"] = df["rmse"] < base_rmse

    df = df.sort_values(["mae", "rmse"], ascending=[True, True]).reset_index(drop=True)
    df.to_csv(out_dir / f"{filename_prefix}.csv", index=False)

    best_by_metric = {}
    for col, mode in [("mae", "min"), ("mse", "min"), ("rmse", "min"), ("r2", "max"), ("poisson_deviance", "min"), ("top_10_capture", "max")]:
        if col in df.columns and df[col].notna().any():
            idx = df[col].idxmin() if mode == "min" else df[col].idxmax()
            best_by_metric[col] = {
                "model_name": str(df.loc[idx, "model_name"]),
                "value": float(df.loc[idx, col]),
            }

    payload = {
        "strongest_baseline": {
            "model_name": base_name,
            "mae": base_mae,
            "rmse": base_rmse,
            "r2": base_r2,
        },
        "best_by_metric": best_by_metric,
        "table": df.to_dict(orient="records"),
    }
    (out_dir / f"{filename_prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
