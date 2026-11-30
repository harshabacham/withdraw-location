"""
feature_importance.py — Native & Validation Permutation Feature Importance Consensus
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Extracts:
- Native model importances (tree impurity/gain or standardized linear/GLM coefficients)
- Validation permutation importance (strictly on Validation split, NEVER Test!)
- Cross-model rank consensus tables for Classification and Regression

Explicit Caveat: Feature importance reflects statistical association in the historical
synthetic prototype panel — NEVER causality and NEVER proof of criminal behavior.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import get_transformed_feature_names


def extract_model_importances(
    model_name: str,
    pipe: Pipeline,
    bundle: TaskDataBundle,
    scoring: str,
    output_dir: Path,
    random_seed: int = 42,
    n_repeats: int = 10,
) -> Dict[str, Any]:
    """Extract native transformed importance + raw-feature Validation permutation importance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pre = pipe.named_steps["preprocessor"]
    est = pipe.named_steps["model"]
    trans_names = get_transformed_feature_names(pre)

    native_df = None
    if hasattr(est, "feature_importances_"):
        native_df = pd.DataFrame({
            "feature": trans_names,
            "importance": np.asarray(est.feature_importances_, dtype=float),
            "importance_type": "tree_impurity_or_gain",
        }).sort_values("importance", ascending=False).reset_index(drop=True)
    elif hasattr(est, "coef_"):
        coefs = np.ravel(est.coef_)
        native_df = pd.DataFrame({
            "feature": trans_names,
            "coefficient": coefs,
            "importance": np.abs(coefs),
            "importance_type": "abs_standardized_coef",
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    native_file = None
    if native_df is not None:
        native_file = output_dir / f"native_importance_{model_name}.csv"
        native_df.to_csv(native_file, index=False)

    perm = permutation_importance(
        pipe,
        bundle.X_val,
        bundle.y_val,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_seed,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": list(bundle.X_val.columns),
        "perm_importance_mean": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)
    perm_file = output_dir / f"perm_importance_val_{model_name}.csv"
    perm_df.to_csv(perm_file, index=False)

    return {
        "model_name": model_name,
        "scoring": scoring,
        "native_file": str(native_file) if native_file else None,
        "top_15_native": native_df.head(15).to_dict(orient="records") if native_df is not None else [],
        "perm_file": str(perm_file),
        "top_15_permutation_val": perm_df.head(15).to_dict(orient="records"),
    }


def run_feature_importance_analysis(
    cls_models: Dict[str, Pipeline],
    reg_models: Dict[str, Pipeline],
    cls_bundle: TaskDataBundle,
    reg_bundle: TaskDataBundle,
    output_dir: str | Path,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Compute native + validation permutation importance and cross-model consensus rankings."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cls_results: Dict[str, Any] = {}
    cls_perm_frames: List[pd.DataFrame] = []
    for mname, pipe in cls_models.items():
        if not isinstance(pipe, Pipeline):
            continue
        res = extract_model_importances(
            mname, pipe, cls_bundle, scoring="average_precision", output_dir=out_dir / "classification", random_seed=random_seed
        )
        cls_results[mname] = res
        df_p = pd.read_csv(res["perm_file"])[["feature", "perm_importance_mean"]].rename(
            columns={"perm_importance_mean": mname}
        )
        cls_perm_frames.append(df_p)

    reg_results: Dict[str, Any] = {}
    reg_perm_frames: List[pd.DataFrame] = []
    for mname, pipe in reg_models.items():
        if not isinstance(pipe, Pipeline):
            continue
        res = extract_model_importances(
            mname, pipe, reg_bundle, scoring="neg_mean_absolute_error", output_dir=out_dir / "regression", random_seed=random_seed
        )
        reg_results[mname] = res
        df_p = pd.read_csv(res["perm_file"])[["feature", "perm_importance_mean"]].rename(
            columns={"perm_importance_mean": mname}
        )
        reg_perm_frames.append(df_p)

    def _build_consensus(frames: List[pd.DataFrame], out_csv: Path) -> List[Dict[str, Any]]:
        if not frames:
            return []
        merged = frames[0]
        for f in frames[1:]:
            merged = merged.merge(f, on="feature", how="outer")
        score_cols = [c for c in merged.columns if c != "feature"]
        merged["mean_perm_importance"] = merged[score_cols].mean(axis=1)
        merged["positive_model_count"] = (merged[score_cols] > 0).sum(axis=1)
        merged = merged.sort_values("mean_perm_importance", ascending=False).reset_index(drop=True)
        for c in score_cols + ["mean_perm_importance"]:
            merged[c] = merged[c].round(5)
        merged.to_csv(out_csv, index=False)
        return merged.head(20).to_dict(orient="records")

    cls_consensus = _build_consensus(cls_perm_frames, out_dir / "classification_feature_consensus.csv")
    reg_consensus = _build_consensus(reg_perm_frames, out_dir / "regression_feature_consensus.csv")

    report = {
        "evaluation_partition": "validation_only",
        "locked_test_used": False,
        "causality_and_collinearity_disclaimer": (
            "Feature importance measures predictive contribution under correlated spatiotemporal lag features "
            "(e.g., expanding_area_mean_7d, count_prev_30d, rolling_mean_7d_4w). High importance does NOT prove "
            "causation, and correlated lags can split permutation credit across collinear predictors."
        ),
        "classification": {
            "models": cls_results,
            "top_20_consensus_val_pr_auc": cls_consensus,
        },
        "regression": {
            "models": reg_results,
            "top_20_consensus_val_mae_drop": reg_consensus,
        },
    }
    (out_dir / "feature_importance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
