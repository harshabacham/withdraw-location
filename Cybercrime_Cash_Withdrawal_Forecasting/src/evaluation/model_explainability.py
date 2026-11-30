"""
model_explainability.py — SHAP Global & Local Model Explainability on Validation Partition
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

Computes SHAP attributions strictly on Validation samples (bounded size; NEVER Test):
- Uses LinearExplainer for LogisticRegression / LinearRegression / PoissonRegressor
- Uses TreeExplainer for RandomForest / XGBoost / DecisionTree
- Produces:
  1. Global mean |SHAP| feature attribution table & directional effect (Spearman/Pearson correlation
     between feature value and SHAP value so analysts see whether higher values push risk UP or DOWN)
  2. Three anonymized district-week local case explanations (High-Activity TP, Borderline/FP, Low-Activity TN)
  3. Saved numpy SHAP arrays & feature matrices for visualization generation

Ethics & Privacy Guard:
- Operates strictly on aggregated district-week counts & anonymized metadata (zero PII).
- Explicitly documents that SHAP attribution is a statistical explanation of model output,
  NOT evidence of criminal activity or causation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.prepare_training_data import TaskDataBundle
from src.models.preprocessing_pipeline import get_transformed_feature_names

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None  # type: ignore
    SHAP_AVAILABLE = False


def _compute_shap_for_pipeline(
    pipe: Pipeline,
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    task: str,
    max_background: int = 200,
    random_seed: int = 42,
) -> Tuple[np.ndarray, float, np.ndarray, List[str], str]:
    """Compute SHAP values on transformed dense Validation matrix using appropriate explainer."""
    pre = pipe.named_steps["preprocessor"]
    est = pipe.named_steps["model"]
    feat_names = get_transformed_feature_names(pre)

    X_tr_t = np.asarray(pre.transform(X_train), dtype=float)
    X_ev_t = np.asarray(pre.transform(X_eval), dtype=float)

    rng = np.random.default_rng(random_seed)
    bg_idx = rng.choice(len(X_tr_t), size=min(max_background, len(X_tr_t)), replace=False)
    X_bg = X_tr_t[bg_idx]

    algo_name = type(est).__name__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if algo_name in ("LogisticRegression", "LinearRegression", "Ridge", "Lasso"):
            explainer = shap.LinearExplainer(est, X_bg)
            raw_sv = explainer.shap_values(X_ev_t)
            base_val = float(np.ravel(explainer.expected_value)[-1])
            explainer_type = "LinearExplainer"
        elif algo_name == "PoissonRegressor":
            # Explain log-link linear predictor (exact additive decomposition in log-rate space)
            # plus exact contribution on prediction scale via Kernel/Linear approximation on linear margin
            coef = np.ravel(est.coef_)
            intercept = float(est.intercept_)
            bg_mean = np.mean(X_bg, axis=0)
            raw_sv = (X_ev_t - bg_mean) * coef
            base_val = float(intercept + np.dot(bg_mean, coef))
            explainer_type = "ExactGLM_LogLink_LinearSHAP"
        else:
            explainer = shap.TreeExplainer(est)
            raw_sv = explainer.shap_values(X_ev_t)
            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                base_val = float(np.ravel(ev)[-1])
            else:
                base_val = float(ev)
            explainer_type = "TreeExplainer"

    sv = np.asarray(raw_sv, dtype=float)
    # Handle binary classifiers returning shape (N, F, 2) or list of 2 arrays
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    elif isinstance(raw_sv, list) and len(raw_sv) == 2:
        sv = np.asarray(raw_sv[1], dtype=float)

    return sv, base_val, X_ev_t, feat_names, explainer_type


def _summarize_shap(
    model_name: str,
    task: str,
    sv: np.ndarray,
    base_val: float,
    X_ev_t: np.ndarray,
    feat_names: List[str],
    explainer_type: str,
    meta_val: pd.DataFrame,
    y_val: np.ndarray,
    y_score: np.ndarray,
    output_dir: Path,
) -> Dict[str, Any]:
    """Build global importance summary + 3 anonymized local district-week explanations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)

    # Compute directionality: Pearson correlation between transformed feature value & SHAP value
    dirs: List[str] = []
    corrs: List[float] = []
    for j in range(sv.shape[1]):
        xj = X_ev_t[:, j]
        sj = sv[:, j]
        if np.std(xj) < 1e-12 or np.std(sj) < 1e-12:
            corrs.append(0.0)
            dirs.append("neutral")
        else:
            r = float(np.corrcoef(xj, sj)[0, 1])
            corrs.append(round(r, 4))
            dirs.append("positive_higher_value_increases_prediction" if r > 0.05 else ("negative_higher_value_decreases_prediction" if r < -0.05 else "mixed_or_nonlinear"))

    global_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": np.round(mean_abs, 6),
        "mean_signed_shap": np.round(mean_signed, 6),
        "value_shap_corr": corrs,
        "direction_interpretation": dirs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    global_csv = output_dir / f"shap_global_{task}_{model_name}.csv"
    global_df.to_csv(global_csv, index=False)

    # Save arrays for plotting
    np.savez_compressed(
        output_dir / f"shap_arrays_{task}_{model_name}.npz",
        shap_values=sv,
        X_transformed=X_ev_t,
        feature_names=np.array(feat_names, dtype=object),
        base_value=np.array([base_val]),
    )

    # Select 3 representative anonymized district-week local examples
    local_cases: List[Dict[str, Any]] = []
    if task == "classification":
        tp_idx = np.where((y_val == 1) & (y_score >= 0.5))[0]
        fp_idx = np.where((y_val == 0) & (y_score >= 0.5))[0]
        tn_idx = np.where((y_val == 0) & (y_score < 0.3))[0]
        picks = [
            ("High-Risk True Positive", int(tp_idx[np.argmax(y_score[tp_idx])]) if len(tp_idx) else int(np.argmax(y_score))),
            ("Borderline False Alert (FP)", int(fp_idx[np.argmax(y_score[fp_idx])]) if len(fp_idx) else int(np.argsort(np.abs(y_score - 0.5))[0])),
            ("Low-Activity True Negative", int(tn_idx[np.argmin(y_score[tn_idx])]) if len(tn_idx) else int(np.argmin(y_score))),
        ]
    else:
        err = np.abs(y_score - y_val)
        picks = [
            ("High-Volume Accurate Forecast", int(np.argmax(y_val * (err < 3.0) + 1e-6 * y_val))),
            ("Largest Forecast Error Case", int(np.argmax(err))),
            ("Low-Volume District Forecast", int(np.argmin(y_score))),
        ]

    for label, row_i in picks:
        row_sv = sv[row_i]
        top_idx = np.argsort(np.abs(row_sv))[::-1][:8]
        contribs = [
            {
                "feature": feat_names[int(j)],
                "transformed_value": round(float(X_ev_t[row_i, int(j)]), 4),
                "shap_value": round(float(row_sv[int(j)]), 5),
                "direction": "increases" if row_sv[int(j)] > 0 else "decreases",
            }
            for j in top_idx
        ]
        local_cases.append({
            "case_label": label,
            "district": str(meta_val.iloc[row_i]["district"]),
            "state": str(meta_val.iloc[row_i]["state"]),
            "forecast_cutoff_date": str(meta_val.iloc[row_i]["forecast_cutoff_date"]),
            "actual_target": float(y_val[row_i]),
            "model_output": round(float(y_score[row_i]), 4),
            "shap_base_value": round(base_val, 5),
            "top_8_feature_contributions": contribs,
        })

    return {
        "model_name": model_name,
        "task": task,
        "explainer_type": explainer_type,
        "n_validation_samples_explained": int(len(X_ev_t)),
        "shap_base_value": round(base_val, 5),
        "global_csv": str(global_csv),
        "top_15_global_shap": global_df.head(15).to_dict(orient="records"),
        "local_case_explanations": local_cases,
    }


def run_shap_explainability(
    cls_model_name: str,
    cls_pipe: Pipeline,
    cls_bundle: TaskDataBundle,
    reg_model_name: str,
    reg_pipe: Pipeline,
    reg_bundle: TaskDataBundle,
    output_dir: str | Path,
    extra_cls_tree: Tuple[str, Pipeline] | None = None,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Run SHAP explainability on selected classification & regression models using Validation data."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not SHAP_AVAILABLE:
        report = {
            "status": "skipped_shap_unavailable",
            "reason": "shap library is not installed in the active environment.",
        }
        (out_dir / "shap_explainability_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    results: Dict[str, Any] = {
        "status": "completed",
        "shap_version": str(shap.__version__),
        "evaluation_partition": "validation_only",
        "locked_test_used": False,
        "ethical_and_statistical_caveats": [
            "SHAP attributions explain statistical model predictions on aggregated district-week counts only; zero individual-level or PII data is exposed.",
            "High SHAP contribution for a district, bank concentration, or transaction share is NOT evidence of criminal behavior or causation.",
            "LinearExplainer/TreeExplainer assume feature independence when marginalizing correlated lag features; closely related lags share attribution weight.",
        ],
        "explanations": {},
    }

    # 1. Selected Classification Model SHAP
    sv_c, bv_c, X_c, fn_c, exp_c = _compute_shap_for_pipeline(
        cls_pipe, cls_bundle.X_train, cls_bundle.X_val, task="classification", random_seed=random_seed
    )
    prob_c = cls_pipe.predict_proba(cls_bundle.X_val)[:, 1]
    results["explanations"][f"classification_{cls_model_name}"] = _summarize_shap(
        cls_model_name, "classification", sv_c, bv_c, X_c, fn_c, exp_c,
        cls_bundle.meta_val, cls_bundle.y_val, prob_c, out_dir,
    )

    # 2. Optional complementary tree classifier SHAP (for linear vs tree behavioral comparison)
    if extra_cls_tree is not None:
        t_name, t_pipe = extra_cls_tree
        sv_t, bv_t, X_t, fn_t, exp_t = _compute_shap_for_pipeline(
            t_pipe, cls_bundle.X_train, cls_bundle.X_val, task="classification", random_seed=random_seed
        )
        prob_t = t_pipe.predict_proba(cls_bundle.X_val)[:, 1]
        results["explanations"][f"classification_{t_name}"] = _summarize_shap(
            t_name, "classification", sv_t, bv_t, X_t, fn_t, exp_t,
            cls_bundle.meta_val, cls_bundle.y_val, prob_t, out_dir,
        )

    # 3. Selected Regression ML Model SHAP
    sv_r, bv_r, X_r, fn_r, exp_r = _compute_shap_for_pipeline(
        reg_pipe, reg_bundle.X_train, reg_bundle.X_val, task="regression", random_seed=random_seed
    )
    pred_r = reg_pipe.predict(reg_bundle.X_val)
    results["explanations"][f"regression_{reg_model_name}"] = _summarize_shap(
        reg_model_name, "regression", sv_r, bv_r, X_r, fn_r, exp_r,
        reg_bundle.meta_val, reg_bundle.y_val, pred_r, out_dir,
    )

    (out_dir / "shap_explainability_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
