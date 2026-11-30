"""
generate_phase5_visuals.py — Publication-Grade Phase 5 Evaluation & Explainability Charts
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Generates 14 labeled PNG charts strictly from real Phase 5 evaluation artifacts under:
Cybercrime_Cash_Withdrawal_Forecasting/outputs/phase_5/visualizations/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
OUT_P5 = BASE_DIR / "outputs/phase_5"
VIZ_DIR = OUT_P5 / "visualizations"
FINAL_DIR = BASE_DIR / "models/final"
EVAL_DIR = BASE_DIR / "models/evaluation"


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 150,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
    })


def generate_all_phase5_visualizations() -> List[str]:
    _setup_style()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    cls_comp = json.loads((OUT_P5 / "comparison/classification_all_models_comparison.json").read_text(encoding="utf-8"))
    reg_comp = json.loads((OUT_P5 / "comparison/regression_all_models_comparison.json").read_text(encoding="utf-8"))
    curves = json.loads((OUT_P5 / "classification/all_classification_val_curves.json").read_text(encoding="utf-8"))
    th_report = json.loads((OUT_P5 / "classification/threshold_optimization_report.json").read_text(encoding="utf-8"))
    cls_overfit = json.loads((OUT_P5 / "comparison/classification_overfitting_analysis.json").read_text(encoding="utf-8"))
    reg_overfit = json.loads((OUT_P5 / "comparison/regression_overfitting_analysis.json").read_text(encoding="utf-8"))
    cv_report = json.loads((OUT_P5 / "tuning/cross_validation_report.json").read_text(encoding="utf-8"))
    fi_report = json.loads((OUT_P5 / "explainability/feature_importance_report.json").read_text(encoding="utf-8"))
    shap_report = json.loads((OUT_P5 / "explainability/shap_explainability_report.json").read_text(encoding="utf-8"))
    final_meta = json.loads((FINAL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    cls_test_doc = json.loads((EVAL_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    reg_test_doc = json.loads((EVAL_DIR / "regression_metrics.json").read_text(encoding="utf-8"))

    win_cls = final_meta["classification_final"]["selected_model_name"]
    win_reg = final_meta["regression_final"]["selected_model_name"]

    # ------------------------------------------------------------------
    # 01. Confusion Matrices (2x2 Grid: Top 3 Val Models + Final Locked Test)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
    cm_panels = []
    # Pick top 3 ML models from threshold report (at selected threshold) + final test
    for mname in [win_cls, "xgboost_classifier_tuned", "random_forest_classifier_tuned", "logistic_regression_tuned"]:
        if mname in th_report and len(cm_panels) < 3 and all(p[0] != mname for p in cm_panels):
            s = th_report[mname]["selected_metrics"]
            cm_panels.append((
                mname,
                f"{mname} (Val, th={th_report[mname]['selected_threshold']:.2f})\nF1={s['f1_score']:.3f} | P={s['precision']:.3f} | R={s['recall']:.3f}",
                np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]]),
            ))
    t_cm = cls_test_doc["final_model_test_metrics_selected_threshold"]["confusion_matrix"]
    t_m = cls_test_doc["final_model_test_metrics_selected_threshold"]
    cm_panels.append((
        "FINAL_TEST",
        f"LOCKED TEST: {win_cls} (th={cls_test_doc['frozen_threshold']:.2f})\nF1={t_m['f1_score']:.3f} | P={t_m['precision']:.3f} | R={t_m['recall']:.3f}",
        np.array([[t_cm["tn"], t_cm["fp"]], [t_cm["fn"], t_cm["tp"]]]),
    ))

    for ax, (_, title, mat) in zip(axes.flat, cm_panels):
        sns.heatmap(
            mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred Low (0)", "Pred High (1)"],
            yticklabels=["Actual Low (0)", "Actual High (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

    fig.suptitle("Phase 5 Confusion Matrices — Validation (Optimized Thresholds) & Locked Final Test\n(Synthetic Indian Prototype Dataset — District-Week Level)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p01 = VIZ_DIR / "01_classification_confusion_matrices.png"
    fig.savefig(p01)
    plt.close(fig)
    generated.append(str(p01))

    # ------------------------------------------------------------------
    # 02. Classification ROC Curves (Validation)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    plot_order = [
        win_cls, "logistic_regression_tuned", "xgboost_classifier_tuned",
        "random_forest_classifier_tuned", "decision_tree_classifier_tuned",
        "baseline_ma4w_ranker", "baseline_prev_7d_threshold",
    ]
    seen = set()
    for mname in plot_order:
        if mname in curves and mname not in seen:
            seen.add(mname)
            c = curves[mname]
            lw = 2.6 if mname == win_cls else (1.5 if "baseline" in mname else 1.8)
            ls = "--" if "baseline" in mname else "-"
            ax.plot(c["roc"]["fpr"], c["roc"]["tpr"], lw=lw, ls=ls, label=f"{mname} (AUC = {c['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748B", ls=":", lw=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_title("Validation ROC Curves — High-Activity District Forecasting (May–Aug 2025)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p02 = VIZ_DIR / "02_classification_roc_curves.png"
    fig.savefig(p02)
    plt.close(fig)
    generated.append(str(p02))

    # ------------------------------------------------------------------
    # 03. Classification Precision-Recall Curves (Validation)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    seen = set()
    for mname in plot_order:
        if mname in curves and mname not in seen:
            seen.add(mname)
            c = curves[mname]
            lw = 2.6 if mname == win_cls else (1.5 if "baseline" in mname else 1.8)
            ls = "--" if "baseline" in mname else "-"
            ax.plot(c["pr"]["recall"], c["pr"]["precision"], lw=lw, ls=ls, label=f"{mname} (PR-AUC = {c['pr_auc']:.4f})")
    val_prev = cls_comp["strongest_baseline"].get("val_positive_rate", 0.1662)
    ax.axhline(0.1662, color="#64748B", ls=":", lw=1.3, label="Validation Class Prevalence Baseline (0.1662)")
    ax.set_title("Validation Precision-Recall Curves — High-Activity District Forecasting (Imbalanced Target)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p03 = VIZ_DIR / "03_classification_pr_curves.png"
    fig.savefig(p03)
    plt.close(fig)
    generated.append(str(p03))

    # ------------------------------------------------------------------
    # 04. Threshold Optimization Trade-Off Curve (Selected Classifier, Validation Only)
    # ------------------------------------------------------------------
    th_win = th_report[win_cls]
    sw = pd.DataFrame(th_win["sweep_curve"])
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.plot(sw["threshold"], sw["precision"], lw=2.2, label="Precision", color="#1D4ED8")
    ax.plot(sw["threshold"], sw["recall"], lw=2.2, label="Recall", color="#DC2626")
    ax.plot(sw["threshold"], sw["f1_score"], lw=2.6, label="F1-Score", color="#059669")
    ax.axvline(0.50, color="#64748B", ls="--", lw=1.4, label=f"Default Threshold = 0.50 (F1={th_win['default_metrics']['f1_score']:.3f})")
    ax.axvline(
        th_win["selected_threshold"], color="#0F172A", ls="-", lw=2.0,
        label=f"Validation-Selected Threshold = {th_win['selected_threshold']:.2f} (F1={th_win['selected_metrics']['f1_score']:.3f})",
    )
    ax.set_title(f"Validation-Only Decision Threshold Optimization — {win_cls}\n(Zero Test Labels Used)")
    ax.set_xlabel("Probability Decision Threshold")
    ax.set_ylabel("Metric Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    p04 = VIZ_DIR / "04_threshold_optimization_tradeoffs.png"
    fig.savefig(p04)
    plt.close(fig)
    generated.append(str(p04))

    # ------------------------------------------------------------------
    # 05. Classification Model Comparison Bar Chart (Validation)
    # ------------------------------------------------------------------
    cdf = pd.DataFrame(cls_comp["table"])
    cdf_plot = cdf.sort_values("pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    y_pos = np.arange(len(cdf_plot))
    h = 0.26
    ax.barh(y_pos + h, cdf_plot["pr_auc"], height=h, label="Val PR-AUC (Primary)", color="#1D4ED8")
    ax.barh(y_pos, cdf_plot["f1_at_opt_th"] if "f1_at_opt_th" in cdf_plot.columns else cdf_plot["f1"], height=h, label="Val F1 (Opt/Eval Th)", color="#059669")
    ax.barh(y_pos - h, cdf_plot["precision_at_10"], height=h, label="Val Weekly Precision@10", color="#D97706")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cdf_plot["model_name"])
    ax.set_xlabel("Validation Score")
    ax.set_title("Classification Model Comparison on Validation (Baselines vs Phase 4 vs Phase 5 Tuned)")
    ax.set_xlim(0.0, max(0.75, float(cdf_plot["pr_auc"].max()) + 0.12))
    ax.legend(loc="lower right")
    fig.tight_layout()
    p05 = VIZ_DIR / "05_classification_metric_comparison.png"
    fig.savefig(p05)
    plt.close(fig)
    generated.append(str(p05))

    # ------------------------------------------------------------------
    # 06. Regression Actual vs Predicted Scatter (Val & Locked Test)
    # ------------------------------------------------------------------
    val_reg_pred = pd.read_csv(OUT_P5 / f"regression/val_predictions_{win_reg}.csv")
    test_reg_pred = pd.read_csv(OUT_P5 / "regression/final_test_regression_predictions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), sharex=True, sharey=True)
    for ax, df_p, split_label, col in [
        (axes[0], val_reg_pred, f"Validation Split (May–Aug 2025)\nMAE={final_meta['regression_final']['validation_metrics']['mae']:.3f}, RMSE={final_meta['regression_final']['validation_metrics']['rmse']:.3f}", "#1D4ED8"),
        (axes[1], test_reg_pred, f"Locked Test Split (Sep–Dec 2025)\nMAE={reg_test_doc['final_model_test_metrics']['mae']:.3f}, RMSE={reg_test_doc['final_model_test_metrics']['rmse']:.3f}", "#059669"),
    ]:
        ax.scatter(df_p["actual_7d_withdrawal_count"], df_p["predicted_7d_withdrawal_count"], alpha=0.45, s=26, color=col, edgecolor="none", label="District-Week Observations")
        lim = max(float(df_p["actual_7d_withdrawal_count"].max()), float(df_p["predicted_7d_withdrawal_count"].max())) + 2
        ax.plot([0, lim], [0, lim], color="#DC2626", ls="--", lw=1.6, label="Perfect Prediction (y = x)")
        ax.axvline(13, color="#64748B", ls=":", lw=1.2, label="High-Activity Cutoff (τ = 13)")
        ax.set_title(split_label)
        ax.set_xlabel("Actual Next-7d Withdrawal Count")
        ax.set_ylabel("Predicted Next-7d Withdrawal Count")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Actual vs Predicted Weekly Withdrawal Counts — Selected Regressor ({win_reg})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p06 = VIZ_DIR / "06_regression_actual_vs_predicted.png"
    fig.savefig(p06)
    plt.close(fig)
    generated.append(str(p06))

    # ------------------------------------------------------------------
    # 07. Regression Residual Plot & Error Distribution (Validation & Test)
    # ------------------------------------------------------------------
    val_res = val_reg_pred["actual_7d_withdrawal_count"] - val_reg_pred["predicted_7d_withdrawal_count"]
    test_res = test_reg_pred["actual_7d_withdrawal_count"] - test_reg_pred["predicted_7d_withdrawal_count"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    axes[0].scatter(val_reg_pred["predicted_7d_withdrawal_count"], val_res, alpha=0.45, s=24, color="#1D4ED8", label="Validation")
    axes[0].scatter(test_reg_pred["predicted_7d_withdrawal_count"], test_res, alpha=0.45, s=24, color="#059669", label="Locked Test")
    axes[0].axhline(0, color="#DC2626", ls="--", lw=1.5, label="Zero Residual")
    axes[0].set_title("Residuals vs Predicted Count (Actual − Predicted)")
    axes[0].set_xlabel("Predicted 7-Day Withdrawal Count")
    axes[0].set_ylabel("Residual (Actual − Predicted)")
    axes[0].legend()

    sns.histplot(val_res, bins=28, kde=True, stat="density", alpha=0.45, color="#1D4ED8", ax=axes[1], label=f"Val (mean={val_res.mean():.2f})")
    sns.histplot(test_res, bins=28, kde=True, stat="density", alpha=0.45, color="#059669", ax=axes[1], label=f"Test (mean={test_res.mean():.2f})")
    axes[1].axvline(0, color="#DC2626", ls="--", lw=1.5)
    axes[1].set_title("Residual Error Distribution (Positive = Under-Prediction)")
    axes[1].set_xlabel("Residual (Actual − Predicted Count)")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.suptitle(f"Count Regression Residual Diagnostics — {win_reg}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p07 = VIZ_DIR / "07_regression_residuals_and_distribution.png"
    fig.savefig(p07)
    plt.close(fig)
    generated.append(str(p07))

    # ------------------------------------------------------------------
    # 08. Regression MAE & RMSE Comparison (Validation)
    # ------------------------------------------------------------------
    rdf = pd.DataFrame(reg_comp["table"]).sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y_pos = np.arange(len(rdf))
    h = 0.36
    ax.barh(y_pos + h / 2, rdf["mae"], height=h, label="Val MAE (Lower is Better)", color="#1D4ED8")
    ax.barh(y_pos - h / 2, rdf["rmse"], height=h, label="Val RMSE (Lower is Better)", color="#0F766E")
    ax.axvline(reg_comp["strongest_baseline"]["mae"], color="#DC2626", ls="--", lw=1.4, label=f"Best Baseline MAE ({reg_comp['strongest_baseline']['mae']:.3f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["model_name"])
    ax.set_xlabel("Count Prediction Error (Reported Withdrawals / District-Week)")
    ax.set_title("Regression MAE & RMSE Comparison on Validation (Baselines vs Phase 4 vs Phase 5 Tuned)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p08 = VIZ_DIR / "08_regression_mae_rmse_comparison.png"
    fig.savefig(p08)
    plt.close(fig)
    generated.append(str(p08))

    # ------------------------------------------------------------------
    # 09. Regression Prediction Error by Geographic Unit (Top 15 Districts by Test MAE)
    # ------------------------------------------------------------------
    geo_test = pd.read_csv(OUT_P5 / "regression/final_test_geographic_errors.csv")
    geo_top = geo_test.head(15).sort_values("mae", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = ["#DC2626" if b < -1.0 else ("#2563EB" if b > 1.0 else "#475569") for b in geo_top["mean_bias"]]
    ax.barh(geo_top["district"] + " (" + geo_top["state"] + ")", geo_top["mae"], color=colors)
    for i, (_, row) in enumerate(geo_top.iterrows()):
        ax.text(row["mae"] + 0.08, i, f"MAE={row['mae']:.2f} | Bias={row['mean_bias']:+.2f}", va="center", fontsize=8.2)
    ax.set_xlim(0, float(geo_top["mae"].max()) * 1.38)
    ax.set_xlabel("Mean Absolute Error (Reported Withdrawals / Week)")
    ax.set_title(f"Top 15 Highest-Error Districts on Locked Test — {win_reg}\n(Red = Under-Predicted Seasonal Surge | Blue = Over-Predicted | Slate = Near-Zero Bias)")
    fig.tight_layout()
    p09 = VIZ_DIR / "09_regression_geographic_error_by_district.png"
    fig.savefig(p09)
    plt.close(fig)
    generated.append(str(p09))

    # ------------------------------------------------------------------
    # 10. Overfitting Analysis: Train vs Validation Comparison
    # ------------------------------------------------------------------
    co = pd.DataFrame(cls_overfit["analysis"])
    ro = pd.DataFrame(reg_overfit["analysis"])
    co_ml = co[co["model_type"] != "Baseline"]
    ro_ml = ro[ro["model_type"] != "Baseline"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    x1 = np.arange(len(co_ml))
    w = 0.36
    axes[0].bar(x1 - w / 2, co_ml["train_pr_auc"], width=w, label="Train PR-AUC", color="#93C5FD")
    axes[0].bar(x1 + w / 2, co_ml["val_pr_auc"], width=w, label="Validation PR-AUC", color="#1D4ED8")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(co_ml["model_name"], rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("PR-AUC (Higher is Better)")
    axes[0].set_title("Classification: Train vs Validation PR-AUC Gap")
    axes[0].legend()

    x2 = np.arange(len(ro_ml))
    axes[1].bar(x2 - w / 2, ro_ml["train_mae"], width=w, label="Train MAE", color="#6EE7B7")
    axes[1].bar(x2 + w / 2, ro_ml["val_mae"], width=w, label="Validation MAE", color="#047857")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(ro_ml["model_name"], rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("MAE (Lower is Better)")
    axes[1].set_title("Regression: Train vs Validation MAE Degradation")
    axes[1].legend()

    fig.suptitle("Overfitting & Underfitting Diagnostics — Phase 4 Default vs Phase 5 Tuned Models", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p10 = VIZ_DIR / "10_overfitting_train_vs_val_comparison.png"
    fig.savefig(p10)
    plt.close(fig)
    generated.append(str(p10))

    # ------------------------------------------------------------------
    # 11. Embargoed 5-Fold Expanding-Window Cross-Validation Performance
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for mname, info in cv_report["classification_temporal_cv"].items():
        fids = [f["fold"] for f in info["folds"]]
        vals = [f["pr_auc"] for f in info["folds"]]
        ls = "--" if "baseline" in mname else "-"
        axes[0].plot(fids, vals, marker="o", ls=ls, lw=2.0, label=f"{mname} (mean={info['mean_pr_auc']:.3f})")
    axes[0].set_title("Classification: Embargoed 5-Fold Temporal CV (PR-AUC)")
    axes[0].set_xlabel("Chronological Expanding Fold")
    axes[0].set_ylabel("Inner-Fold PR-AUC")
    axes[0].set_xticks([f["fold_id"] for f in cv_report["fold_schedule"]])
    axes[0].legend(fontsize=8)

    for mname, info in cv_report["regression_temporal_cv"].items():
        fids = [f["fold"] for f in info["folds"]]
        vals = [f["mae"] for f in info["folds"]]
        ls = "--" if "baseline" in mname else "-"
        axes[1].plot(fids, vals, marker="s", ls=ls, lw=2.0, label=f"{mname} (mean={info['mean_mae']:.3f})")
    axes[1].set_title("Regression: Embargoed 5-Fold Temporal CV (MAE)")
    axes[1].set_xlabel("Chronological Expanding Fold")
    axes[1].set_ylabel("Inner-Fold MAE (Lower is Better)")
    axes[1].set_xticks([f["fold_id"] for f in cv_report["fold_schedule"]])
    axes[1].legend(fontsize=8)

    fig.suptitle("Leakage-Free Rolling-Origin Cross-Validation Stability (7-Day Embargo per Fold)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p11 = VIZ_DIR / "11_cross_validation_fold_performance.png"
    fig.savefig(p11)
    plt.close(fig)
    generated.append(str(p11))

    # ------------------------------------------------------------------
    # 12. Feature Importance Consensus (Validation Permutation Importance)
    # ------------------------------------------------------------------
    cls_fi = pd.DataFrame(fi_report["classification"]["top_20_consensus_val_pr_auc"]).head(12).iloc[::-1]
    reg_fi = pd.DataFrame(fi_report["regression"]["top_20_consensus_val_mae_drop"]).head(12).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    axes[0].barh(cls_fi["feature"], cls_fi["mean_perm_importance"], color="#1D4ED8")
    axes[0].set_title("Classification: Top 12 Features\n(Mean Val Permutation PR-AUC Drop)")
    axes[0].set_xlabel("Mean PR-AUC Drop When Permuted")

    axes[1].barh(reg_fi["feature"], reg_fi["mean_perm_importance"], color="#047857")
    axes[1].set_title("Regression: Top 12 Features\n(Mean Val Permutation MAE Increase)")
    axes[1].set_xlabel("Mean MAE Increase When Permuted")

    fig.suptitle("Validation Permutation Feature Importance Consensus (Correlation ≠ Causation)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p12 = VIZ_DIR / "12_feature_importance_consensus.png"
    fig.savefig(p12)
    plt.close(fig)
    generated.append(str(p12))

    # ------------------------------------------------------------------
    # 13. SHAP Global Explainability (Selected Classification & Regression Models)
    # ------------------------------------------------------------------
    if shap_report.get("status") == "completed":
        c_key = f"classification_{win_cls}"
        r_key = f"regression_{win_reg}"
        c_sh = pd.DataFrame(shap_report["explanations"][c_key]["top_15_global_shap"]).head(12).iloc[::-1]
        r_sh = pd.DataFrame(shap_report["explanations"][r_key]["top_15_global_shap"]).head(12).iloc[::-1]

        fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0))
        for ax, df_s, title in [
            (axes[0], c_sh, f"Classification SHAP ({win_cls})\nExplainer: {shap_report['explanations'][c_key]['explainer_type']}"),
            (axes[1], r_sh, f"Regression SHAP ({win_reg})\nExplainer: {shap_report['explanations'][r_key]['explainer_type']}"),
        ]:
            bar_cols = ["#DC2626" if r > 0.05 else ("#2563EB" if r < -0.05 else "#64748B") for r in df_s["value_shap_corr"]]
            ax.barh(df_s["feature"], df_s["mean_abs_shap"], color=bar_cols)
            ax.set_title(title)
            ax.set_xlabel("Mean |SHAP Value| on Validation")
        fig.suptitle("SHAP Global Feature Attributions on Validation (Red = Higher Feature Value Increases Output | Blue = Decreases)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        p13 = VIZ_DIR / "13_shap_global_explainability.png"
        fig.savefig(p13)
        plt.close(fig)
        generated.append(str(p13))

    # ------------------------------------------------------------------
    # 14. Final Locked Test Summary: Selected Models vs Non-ML Baselines
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    cls_test_models = [
        ("Final Selected ML", cls_test_doc["final_model_test_metrics_selected_threshold"]),
        ("MA4W Baseline", cls_test_doc["baseline_test_metrics"]["baseline_ma4w_ranker"]),
        ("Prev-7d Baseline", cls_test_doc["baseline_test_metrics"]["baseline_prev_7d_threshold"]),
        ("Majority Dummy", cls_test_doc["baseline_test_metrics"]["baseline_majority_dummy"]),
    ]
    labels_c = [x[0] for x in cls_test_models]
    x_c = np.arange(len(labels_c))
    w = 0.25
    axes[0].bar(x_c - w, [x[1]["pr_auc"] for x in cls_test_models], width=w, label="Test PR-AUC", color="#1D4ED8")
    axes[0].bar(x_c, [x[1]["f1_score"] for x in cls_test_models], width=w, label="Test F1", color="#059669")
    axes[0].bar(x_c + w, [x[1]["precision_at_10"] for x in cls_test_models], width=w, label="Test P@10", color="#D97706")
    axes[0].set_xticks(x_c)
    axes[0].set_xticklabels(labels_c, rotation=15)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Score (Higher is Better)")
    axes[0].set_title(f"Locked Test Classification ({win_cls})")
    axes[0].legend()

    reg_test_models = [
        ("Final Selected ML", reg_test_doc["final_model_test_metrics"]),
        ("Expanding Mean Base", reg_test_doc["baseline_test_metrics"]["baseline_expanding_mean"]),
        ("MA4W Baseline", reg_test_doc["baseline_test_metrics"]["baseline_ma4w"]),
        ("Prev-7d Baseline", reg_test_doc["baseline_test_metrics"]["baseline_prev_7d"]),
    ]
    labels_r = [x[0] for x in reg_test_models]
    x_r = np.arange(len(labels_r))
    axes[1].bar(x_r - 0.18, [x[1]["mae"] for x in reg_test_models], width=0.35, label="Test MAE", color="#047857")
    axes[1].bar(x_r + 0.18, [x[1]["rmse"] for x in reg_test_models], width=0.35, label="Test RMSE", color="#0F766E")
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(labels_r, rotation=15)
    axes[1].set_ylabel("Error in Counts (Lower is Better)")
    axes[1].set_title(f"Locked Test Regression ({win_reg})")
    axes[1].legend()

    fig.suptitle("One-Shot Untouched Locked Test Period Evaluation (Sep 14 – Dec 21, 2025; 600 District-Weeks)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p14 = VIZ_DIR / "14_final_test_vs_baseline_summary.png"
    fig.savefig(p14)
    plt.close(fig)
    generated.append(str(p14))

    return generated


if __name__ == "__main__":
    paths = generate_all_phase5_visualizations()
    print(f"Generated {len(paths)} Phase 5 evaluation charts.")
    for p in paths:
        print(" -", p)
