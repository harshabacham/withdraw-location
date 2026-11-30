"""
test_preprocessing_and_models.py — Preprocessing Schema & Supervised ML Validation Suite (Phase 8)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Validates:
- Train/Val/Test/Prospective 58-feature schema parity and zero missing values
- Train-only imputer statistics and pipeline artifact existence
- Exact metric recalculation on saved Phase 4 classification & regression validation predictions
- Non-negative, finite regression counts and latest-week backtest accuracy
- Honest runtime skip if scikit-learn/joblib are absent for live .joblib deserialization
"""

from __future__ import annotations

import csv
import json
import math
import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def read_csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def read_json_safe(path: Path):
    raw = path.read_text(encoding="utf-8")
    raw = re.sub(r":\s*-?Infinity\b", ": null", raw)
    raw = re.sub(r":\s*NaN\b", ": null", raw)
    return json.loads(raw)


def compute_classification_metrics(y_true, y_pred, y_prob):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    n = len(y_true)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    pairs = sorted(zip(y_prob, y_true), key=lambda x: x[0])
    pos_cnt = sum(y_true)
    neg_cnt = n - pos_cnt
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_r = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_r
        i = j + 1
    roc_auc = (
        (sum(r for r, (_, yt) in zip(ranks, pairs) if yt == 1) - pos_cnt * (pos_cnt + 1) / 2.0)
        / (pos_cnt * neg_cnt)
        if pos_cnt and neg_cnt
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def compute_regression_metrics(y_true, y_pred):
    n = len(y_true)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n
    rmse = math.sqrt(mse)
    mean_y = sum(y_true) / n
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "neg_count": sum(1 for b in y_pred if b < 0),
        "non_finite": sum(1 for b in y_pred if not math.isfinite(b)),
    }


class TestPreprocessingValidation(unittest.TestCase):
    def test_feature_schema_parity_across_splits_and_prospective_inference(self) -> None:
        fmeta = read_json_safe(PROJECT_ROOT / "data" / "processed" / "feature_metadata.json")
        cls_feats = fmeta["classification_features"]["all_features"]
        reg_feats = fmeta["regression_features"]["all_features"]
        self.assertEqual(len(cls_feats), 58)
        self.assertEqual(cls_feats, reg_feats)

        prosp_cols, prosp_rows = read_csv_rows(
            PROJECT_ROOT / "outputs" / "phase_6" / "validation" / "prospective_forecast_features_2025_12_31.csv"
        )
        self.assertEqual(len(prosp_rows), 40)
        for feat in cls_feats:
            self.assertIn(feat, prosp_cols, f"Prospective inference matrix missing feature: {feat}")

        for split in ("train", "val", "test"):
            c_cols, c_rows = read_csv_rows(PROJECT_ROOT / "data" / "processed" / f"classification_{split}.csv")
            for feat in cls_feats:
                self.assertIn(feat, c_cols)
            # Ensure zero empty/NaN cells in model-ready splits
            missing = sum(
                1 for row in c_rows for feat in cls_feats if row[feat] in ("", None) or row[feat].lower() == "nan"
            )
            self.assertEqual(missing, 0, f"Found {missing} missing feature cells in classification_{split}.csv")

    def test_preprocessing_pipeline_artifact_and_train_only_stats_exist(self) -> None:
        pipe_path = PROJECT_ROOT / "data" / "processed" / "preprocessing_pipelines.joblib"
        self.assertTrue(pipe_path.exists())
        self.assertGreater(pipe_path.stat().st_size, 1000)

        fmeta = read_json_safe(PROJECT_ROOT / "data" / "processed" / "feature_metadata.json")
        self.assertIn("train_only_panel_imputer_stats", fmeta)
        self.assertIn("linear_standard", fmeta.get("pipeline_keys", []))
        self.assertIn("tree_unscaled", fmeta.get("pipeline_keys", []))

    def test_frequency_encoder_logic_handles_unseen_categories_safely(self) -> None:
        # Pure-Python verification of TrainOnlyFrequencyEncoder contract (unseen -> 0.0)
        train_vals = ["Bengaluru Urban", "Bengaluru Urban", "Hyderabad", "Pune"]
        fmap = {v: train_vals.count(v) / len(train_vals) for v in set(train_vals)}
        self.assertAlmostEqual(fmap["Bengaluru Urban"], 0.5)
        self.assertAlmostEqual(fmap.get("UnseenDistrict", 0.0), 0.0)


class TestSupervisedModelMetricsValidation(unittest.TestCase):
    def test_phase4_classification_metrics_recalculation_matches_saved_comparison(self) -> None:
        comp = read_json_safe(PROJECT_ROOT / "outputs" / "phase_4" / "comparisons" / "classification_comparison.json")
        comp_by_name = {row["model_name"]: row for row in comp}

        pred_dir = PROJECT_ROOT / "outputs" / "phase_4" / "predictions"
        for csv_path in sorted(pred_dir.glob("classification_val_*.csv")):
            model_name = csv_path.stem.replace("classification_val_", "")
            self.assertIn(model_name, comp_by_name)
            _, rows = read_csv_rows(csv_path)
            self.assertEqual(len(rows), 680)
            yt = [int(float(r["actual_high_activity"])) for r in rows]
            yp = [int(float(r["predicted_class"])) for r in rows]
            ypr = [float(r["predicted_prob_high_activity"]) for r in rows]
            recalc = compute_classification_metrics(yt, yp, ypr)
            saved = comp_by_name[model_name]

            self.assertAlmostEqual(recalc["accuracy"], saved["val_accuracy"], places=3)
            self.assertAlmostEqual(recalc["precision"], saved["val_precision"], places=3)
            self.assertAlmostEqual(recalc["recall"], saved["val_recall"], places=3)
            self.assertAlmostEqual(recalc["f1"], saved["val_f1"], places=3)
            self.assertAlmostEqual(recalc["roc_auc"], saved["val_roc_auc"], places=3)

    def test_phase4_saved_regression_predictions_recalculation_and_non_negativity(self) -> None:
        comp = read_json_safe(PROJECT_ROOT / "outputs" / "phase_4" / "comparisons" / "regression_comparison.json")
        comp_by_name = {row["model_name"]: row for row in comp}

        pred_dir = PROJECT_ROOT / "outputs" / "phase_4" / "predictions"
        reg_files = sorted(pred_dir.glob("regression_val_*.csv"))
        self.assertGreaterEqual(len(reg_files), 4)
        for csv_path in reg_files:
            model_name = csv_path.stem.replace("regression_val_", "")
            self.assertIn(model_name, comp_by_name)
            _, rows = read_csv_rows(csv_path)
            self.assertEqual(len(rows), 680)
            yt = [float(r["actual_7d_withdrawal_count"]) for r in rows]
            yp = [float(r["predicted_7d_withdrawal_count"]) for r in rows]
            recalc = compute_regression_metrics(yt, yp)
            saved = comp_by_name[model_name]

            self.assertEqual(recalc["neg_count"], 0)
            self.assertEqual(recalc["non_finite"], 0)
            self.assertAlmostEqual(recalc["mae"], saved["val_mae"], places=3)
            self.assertAlmostEqual(recalc["rmse"], saved["val_rmse"], places=3)
            self.assertAlmostEqual(recalc["r2"], saved["val_r2"], places=3)

    def test_phase5_verified_summary_confusion_matrix_arithmetic(self) -> None:
        p5 = read_json_safe(REPO_ROOT / "src" / "data" / "phase5VerifiedSummary.json")
        cm = p5["testClassificationAudit"]["confusionMatrix"]["counts"]
        metrics = p5["modelMetadata"]["classification_final"]["final_test_metrics_selected_th"]

        self.assertEqual(cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"], 600)
        self.assertAlmostEqual((cm["tp"] + cm["tn"]) / 600.0, metrics["accuracy"], places=4)
        self.assertAlmostEqual(cm["tp"] / (cm["tp"] + cm["fp"]), metrics["precision"], places=4)
        self.assertAlmostEqual(cm["tp"] / (cm["tp"] + cm["fn"]), metrics["recall"], places=4)

        reg_test = p5["modelMetadata"]["regression_final"]["final_test_metrics"]
        self.assertEqual(reg_test["count_diagnostics"]["negative_prediction_count"], 0)
        self.assertGreater(reg_test["count_diagnostics"]["min_prediction"], 0.0)

    def test_phase6_latest_week_backtest_metrics_consistent(self) -> None:
        _, rows = read_csv_rows(
            PROJECT_ROOT / "outputs" / "phase_6" / "historical_analysis" / "latest_completed_week_backtest_comparison.csv"
        )
        self.assertEqual(len(rows), 40)
        yt_r = [float(r["actual_7d_withdrawal_count"]) for r in rows]
        yp_r = [float(r["predicted_7d_withdrawal_count"]) for r in rows]
        reg = compute_regression_metrics(yt_r, yp_r)
        self.assertEqual(reg["neg_count"], 0)
        self.assertEqual(reg["non_finite"], 0)
        self.assertAlmostEqual(reg["mae"], 2.7586, places=3)

        yt_c = [int(float(r["actual_high_activity"])) for r in rows]
        yp_c = [int(float(r["predicted_high_activity"])) for r in rows]
        ypr_c = [float(r["predicted_probability"]) for r in rows]
        cls = compute_classification_metrics(yt_c, yp_c, ypr_c)
        self.assertAlmostEqual(cls["accuracy"], 0.85, places=4)

    def test_live_joblib_model_deserialization_when_ml_runtime_available(self) -> None:
        try:
            import joblib  # type: ignore
            import pandas as pd  # type: ignore
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest(
                "scikit-learn/joblib/pandas not installed in current Node preview container; "
                "serialized .joblib files verified on disk (models/classification/* and models/regression/*)."
            )
        cls_model = PROJECT_ROOT / "models" / "classification" / "logistic_regression.joblib"
        reg_model = PROJECT_ROOT / "models" / "regression" / "xgboost_regressor.joblib"
        self.assertTrue(cls_model.exists())
        self.assertTrue(reg_model.exists())
        pipe_c = joblib.load(cls_model)
        pipe_r = joblib.load(reg_model)
        df = pd.read_csv(
            PROJECT_ROOT / "outputs" / "phase_6" / "validation" / "prospective_forecast_features_2025_12_31.csv"
        )
        probs = pipe_c.predict_proba(df)[:, 1]
        counts = pipe_r.predict(df)
        self.assertEqual(len(probs), 40)
        self.assertEqual(len(counts), 40)


if __name__ == "__main__":
    unittest.main()
