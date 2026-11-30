"""
final_test_evaluation.py — One-Shot Evaluation on Untouched Locked Final Test Period
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 5)

STRICT PROTOCOL:
- Executed ONLY AFTER final classification model, classification threshold, regression model,
  and embedded preprocessing pipelines are frozen under models/final/.
- Evaluates frozen models + mandatory non-ML baselines ONCE on classification_test.csv and
  regression_test.csv (2025-09-14 to 2025-12-21, 600 rows, 15 weekly cutoffs).
- NEVER modifies hyperparameters, threshold, or preprocessing after seeing test results.
- Saves final evaluation artifacts to:
  - models/evaluation/classification_metrics.json
  - models/evaluation/regression_metrics.json
  - outputs/phase_5/comparison/final_test_summary.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    compute_roc_and_pr_curves,
)
from src.evaluation.confusion_matrix_analysis import analyze_confusion_matrix
from src.evaluation.regression_metrics import (
    compute_geographic_error_table,
    compute_regression_metrics,
)
from src.models.baseline_models import train_classification_baselines, train_regression_baselines
from src.models.prepare_training_data import load_task_training_data


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
PROCESSED_DIR = BASE_DIR / "data/processed"
FINAL_DIR = BASE_DIR / "models/final"
EVAL_DIR = BASE_DIR / "models/evaluation"
OUT_P5_DIR = BASE_DIR / "outputs/phase_5"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_locked_test(task: str, all_features: List[str], target_col: str, horizon_days: int = 7):
    test_path = PROCESSED_DIR / f"{task}_test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Locked test file missing: {test_path}")

    df = pd.read_csv(test_path, parse_dates=["reference_date"])
    df = df.sort_values(["reference_date", "district"]).reset_index(drop=True)
    X_test = df[all_features].copy()
    y_test = df[target_col].to_numpy(dtype=int if task == "classification" else float)

    meta_test = pd.DataFrame({
        "district": df["district"].astype(str),
        "state": df["state"].astype(str) if "state" in df.columns else "Unknown",
        "forecast_cutoff_date": df["reference_date"].dt.strftime("%Y-%m-%d"),
        "forecast_period_start": (df["reference_date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
        "forecast_period_end": (df["reference_date"] + pd.Timedelta(days=horizon_days)).dt.strftime("%Y-%m-%d"),
    })
    period_info = {
        "rows": int(len(df)),
        "unique_weeks": int(df["reference_date"].nunique()),
        "start_date": str(df["reference_date"].min().date()),
        "end_date": str(df["reference_date"].max().date()),
        "max_target_end_date": str((df["reference_date"].max() + pd.Timedelta(days=horizon_days)).date()),
        "sha256": _sha256(test_path),
    }
    return X_test, y_test, meta_test, period_info


def run_final_test_evaluation() -> Dict[str, Any]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_P5_DIR / "comparison").mkdir(parents=True, exist_ok=True)
    (OUT_P5_DIR / "classification").mkdir(parents=True, exist_ok=True)
    (OUT_P5_DIR / "regression").mkdir(parents=True, exist_ok=True)

    # Verify frozen artifacts exist
    cls_model_path = FINAL_DIR / "classification_model.joblib"
    reg_model_path = FINAL_DIR / "regression_model.joblib"
    th_path = FINAL_DIR / "classification_threshold.json"
    meta_path = FINAL_DIR / "model_metadata.json"
    for p in (cls_model_path, reg_model_path, th_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Frozen final artifact missing prior to test evaluation: {p}")

    th_doc = json.loads(th_path.read_text(encoding="utf-8"))
    final_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cls_pipe = joblib.load(cls_model_path)
    reg_pipe = joblib.load(reg_model_path)
    frozen_th = float(th_doc["selected_threshold"])

    # Load Train bundles ONLY to instantiate non-ML baselines identically (never refitting frozen ML models!)
    cls_bundle = load_task_training_data("classification")
    reg_bundle = load_task_training_data("regression")
    tau_train = float(cls_bundle.target_metadata["classification_target"]["threshold_tau_train"])

    # Load untouched locked Test splits ONCE
    X_test_cls, y_test_cls, meta_test_cls, cls_test_period = _load_locked_test(
        "classification", cls_bundle.all_features, cls_bundle.target_column
    )
    X_test_reg, y_test_reg, meta_test_reg, reg_test_period = _load_locked_test(
        "regression", reg_bundle.all_features, reg_bundle.target_column
    )

    # Verify strict embargo between Val and Test
    val_end_max = pd.to_datetime(cls_bundle.val_period["max_target_end_date"])
    test_start = pd.to_datetime(cls_test_period["start_date"])
    val_test_embargo = int((test_start - val_end_max).days)
    assert val_test_embargo >= 7, f"Val->Test embargo violated: {val_test_embargo}d"

    # ------------------------------------------------------------------
    # 1. FINAL CLASSIFICATION TEST EVALUATION
    # ------------------------------------------------------------------
    cls_prob = cls_pipe.predict_proba(X_test_cls)[:, 1]
    cls_pred_opt = (cls_prob >= frozen_th).astype(int)
    cls_pred_def = (cls_prob >= 0.50).astype(int)

    cls_test_opt = compute_classification_metrics(
        y_test_cls, cls_prob, meta_test_cls, threshold=frozen_th, y_pred_override=cls_pred_opt
    )
    cls_test_def = compute_classification_metrics(
        y_test_cls, cls_prob, meta_test_cls, threshold=0.50, y_pred_override=cls_pred_def
    )
    cls_cm_opt = analyze_confusion_matrix(
        final_meta["classification_final"]["selected_model_name"],
        y_test_cls, cls_pred_opt, meta_test_cls, threshold=frozen_th,
    )
    cls_roc, cls_pr = compute_roc_and_pr_curves(y_test_cls, cls_prob)

    # Evaluate classification baselines on identical locked Test split
    cls_baselines = train_classification_baselines(cls_bundle.X_train, cls_bundle.y_train, tau_train=tau_train)
    cls_base_test: Dict[str, Any] = {}
    for bname, (best, _, _) in cls_baselines.items():
        bp = best.predict_proba(X_test_cls)[:, 1]
        by = best.predict(X_test_cls)
        cls_base_test[bname] = compute_classification_metrics(
            y_test_cls, bp, meta_test_cls, threshold=0.50, y_pred_override=by
        )

    # Save locked test classification predictions
    cls_pred_df = meta_test_cls.copy()
    cls_pred_df["actual_high_activity"] = y_test_cls
    cls_pred_df["predicted_prob_high_activity"] = np.round(cls_prob, 6)
    cls_pred_df["predicted_class_selected_th"] = cls_pred_opt
    cls_pred_df["predicted_class_default_050"] = cls_pred_def
    cls_pred_df.to_csv(OUT_P5_DIR / "classification/final_test_classification_predictions.csv", index=False)

    cls_eval_doc = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_compliance": {
            "one_shot_untouched_test": True,
            "tuning_after_test_prohibited": True,
            "val_to_test_embargo_days": val_test_embargo,
        },
        "selected_model_name": final_meta["classification_final"]["selected_model_name"],
        "algorithm": final_meta["classification_final"]["algorithm"],
        "frozen_artifact_path": str(cls_model_path),
        "frozen_threshold": frozen_th,
        "test_period": cls_test_period,
        "final_model_test_metrics_selected_threshold": cls_test_opt,
        "final_model_test_metrics_default_050_reference": cls_test_def,
        "confusion_matrix_analysis": cls_cm_opt,
        "test_curves": {"roc": cls_roc, "pr": cls_pr},
        "baseline_test_metrics": cls_base_test,
    }
    (EVAL_DIR / "classification_metrics.json").write_text(
        json.dumps(cls_eval_doc, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 2. FINAL REGRESSION TEST EVALUATION
    # ------------------------------------------------------------------
    reg_pred = np.asarray(reg_pipe.predict(X_test_reg), dtype=float)
    reg_test_m = compute_regression_metrics(y_test_reg, reg_pred, meta_test_reg, high_count_threshold=tau_train)
    reg_geo_df = compute_geographic_error_table(meta_test_reg, y_test_reg, reg_pred)
    reg_geo_df.to_csv(OUT_P5_DIR / "regression/final_test_geographic_errors.csv", index=False)

    reg_baselines = train_regression_baselines(reg_bundle.X_train, reg_bundle.y_train)
    reg_base_test: Dict[str, Any] = {}
    for bname, (best, _, _) in reg_baselines.items():
        bp = best.predict(X_test_reg)
        reg_base_test[bname] = compute_regression_metrics(y_test_reg, bp, meta_test_reg, high_count_threshold=tau_train)

    # Save locked test regression predictions
    reg_pred_df = meta_test_reg.copy()
    reg_pred_df["actual_7d_withdrawal_count"] = y_test_reg.astype(int)
    reg_pred_df["predicted_7d_withdrawal_count"] = np.round(reg_pred, 4)
    reg_pred_df["residual_actual_minus_pred"] = np.round(y_test_reg - reg_pred, 4)
    reg_pred_df.to_csv(OUT_P5_DIR / "regression/final_test_regression_predictions.csv", index=False)

    reg_eval_doc = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_compliance": {
            "one_shot_untouched_test": True,
            "tuning_after_test_prohibited": True,
            "val_to_test_embargo_days": val_test_embargo,
        },
        "selected_model_name": final_meta["regression_final"]["selected_model_name"],
        "algorithm": final_meta["regression_final"]["algorithm"],
        "frozen_artifact_path": str(reg_model_path),
        "test_period": reg_test_period,
        "final_model_test_metrics": reg_test_m,
        "baseline_test_metrics": reg_base_test,
        "top_10_highest_error_districts": reg_geo_df.head(10).to_dict(orient="records"),
        "top_10_lowest_error_districts": reg_geo_df.tail(10).to_dict(orient="records"),
    }
    (EVAL_DIR / "regression_metrics.json").write_text(
        json.dumps(reg_eval_doc, indent=2), encoding="utf-8"
    )

    # Record test period & one-shot test metrics back into models/final/model_metadata.json (WITHOUT altering models!)
    final_meta["test_period"] = cls_test_period
    final_meta["classification_final"]["final_test_metrics_selected_th"] = cls_test_opt
    final_meta["regression_final"]["final_test_metrics"] = reg_test_m
    meta_path.write_text(json.dumps(final_meta, indent=2, default=str), encoding="utf-8")

    summary = {
        "classification_test": cls_eval_doc,
        "regression_test": reg_eval_doc,
    }
    (OUT_P5_DIR / "comparison/final_test_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_final_test_evaluation()
    c = out["classification_test"]["final_model_test_metrics_selected_threshold"]
    r = out["regression_test"]["final_model_test_metrics"]
    print(f"[FINAL TEST - CLS] {out['classification_test']['selected_model_name']} (th={out['classification_test']['frozen_threshold']}): "
          f"PR-AUC={c['pr_auc']} | ROC-AUC={c['roc_auc']} | F1={c['f1_score']} | P={c['precision']} | R={c['recall']} | P@10={c['precision_at_10']}")
    print(f"[FINAL TEST - REG] {out['regression_test']['selected_model_name']}: "
          f"MAE={r['mae']} | RMSE={r['rmse']} | R2={r['r2']} | PDev={r['mean_poisson_deviance']} | Top10Cap={r['top_10_activity_capture_rate']}")
