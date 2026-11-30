"""
rank_geographic_areas.py — Separate Classification & Regression Rankings + Disagreement Analysis
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

DESIGN PRINCIPLES (Strict Anti-Arbitrary-Score Discipline):
1. Classification Ranking: ranked strictly by predicted_probability (descending).
2. Regression Ranking: ranked strictly by predicted_event_count (descending).
3. NO unvalidated combined/blended risk score is invented.
4. Side-by-side comparison table joins strictly on (geographic_id, forecast_start_date, forecast_end_date),
   computes rank differences, and transparently explains every significant disagreement between
   classification probability rank and regression expected-count rank.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.forecasting.forecast_metadata import (
    DATASET_DISCLOSURE,
    OUTPUTS_P6_DIR,
    save_json,
)


def build_geographic_rankings(
    cls_forecasts: pd.DataFrame,
    reg_forecasts: pd.DataFrame,
    unc_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    out_dir = OUTPUTS_P6_DIR / "geographic_rankings"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Separate Classification Ranking (by predicted_probability DESC, tie-break geographic_id ASC)
    cls_rank = (
        cls_forecasts.sort_values(
            ["predicted_probability", "geographic_id"], ascending=[False, True]
        )
        .reset_index(drop=True)
        .copy()
    )
    cls_rank.insert(0, "classification_rank", np.arange(1, len(cls_rank) + 1))

    # 2. Separate Regression Ranking (by predicted_event_count DESC, tie-break geographic_id ASC)
    reg_rank = (
        reg_forecasts.sort_values(
            ["predicted_event_count", "geographic_id"], ascending=[False, True]
        )
        .reset_index(drop=True)
        .copy()
    )
    reg_rank.insert(0, "regression_rank", np.arange(1, len(reg_rank) + 1))

    # 3. Side-by-side comparison table (NO arbitrary blended score!)
    comp = cls_rank[
        [
            "geographic_id",
            "geographic_name",
            "geographic_level",
            "state",
            "forecast_cutoff_date",
            "forecast_start_date",
            "forecast_end_date",
            "classification_rank",
            "predicted_class",
            "predicted_probability",
            "decision_threshold",
        ]
    ].merge(
        reg_rank[
            [
                "geographic_id",
                "forecast_start_date",
                "forecast_end_date",
                "regression_rank",
                "predicted_event_count",
                "predicted_event_count_rounded_display",
            ]
        ],
        on=["geographic_id", "forecast_start_date", "forecast_end_date"],
        how="inner",
    ).merge(
        unc_df[
            [
                "geographic_id",
                "reg_conformal_80_lower",
                "reg_conformal_80_upper",
                "cls_near_threshold_flag",
            ]
        ],
        on="geographic_id",
        how="left",
    )

    comp["rank_difference_cls_minus_reg"] = comp["classification_rank"] - comp["regression_rank"]
    comp["abs_rank_difference"] = comp["rank_difference_cls_minus_reg"].abs()

    # Check threshold-consistency & rank-gap disagreements
    tau = 13.0
    agreement_categories = []
    disagreement_flags = []
    explanations = []

    for _, r in comp.iterrows():
        p_cls = int(r["predicted_class"])
        prob = float(r["predicted_probability"])
        cnt = float(r["predicted_event_count"])
        c_rk = int(r["classification_rank"])
        r_rk = int(r["regression_rank"])
        gap = int(r["abs_rank_difference"])

        threshold_mismatch = (p_cls == 1 and cnt < tau) or (p_cls == 0 and cnt >= tau)
        rank_gap_flag = gap >= 5
        is_disagree = bool(threshold_mismatch or rank_gap_flag)
        disagreement_flags.append(is_disagree)

        if p_cls == 1 and cnt >= tau and gap < 5:
            cat = "Strong High-Activity Agreement"
            exp = (
                f"Both models align: classification flags High Activity (P={prob:.3f}, rank #{c_rk}) "
                f"and regression predicts {cnt:.2f} events (>=13, rank #{r_rk})."
            )
        elif p_cls == 0 and cnt < tau and gap < 5:
            cat = "Consistent Low/Moderate Agreement"
            exp = (
                f"Both models align below high-activity cutoff: P={prob:.3f} (rank #{c_rk}), "
                f"predicted count={cnt:.2f} (rank #{r_rk})."
            )
        elif p_cls == 1 and cnt < tau:
            cat = "Threshold Divergence (High Prob, Sub-13 Point Count)"
            exp = (
                f"Classification flags High Activity (P={prob:.3f} >= 0.42, rank #{c_rk}), while regression "
                f"point forecast is {cnt:.2f} (<13, rank #{r_rk}; 80% interval [{r['reg_conformal_80_lower']:.1f}, "
                f"{r['reg_conformal_80_upper']:.1f}] spans 13). Reflects decision threshold 0.42 balancing recall "
                f"against conservative regularized tree shrinkage toward mean counts."
            )
        elif p_cls == 0 and cnt >= tau:
            cat = "Threshold Divergence (Sub-Threshold Prob, >=13 Point Count)"
            exp = (
                f"Regression predicts {cnt:.2f} events (>=13, rank #{r_rk}), while linear logistic classifier "
                f"estimates P={prob:.3f} (<0.42, rank #{c_rk}). Reflects non-linear tree feature interactions vs "
                f"L1/L2-penalized linear probability boundary."
            )
        else:
            cat = "Ordinal Rank Divergence (Same Side of Threshold)"
            direction = "higher in classification" if c_rk < r_rk else "higher in regression"
            exp = (
                f"Both models agree on class side (class={p_cls}, count={cnt:.2f}), but district ranks "
                f"{direction} (cls rank #{c_rk} vs reg rank #{r_rk}, gap={gap}) due to ElasticNet linear "
                f"weights vs XGBoost non-linear split thresholds."
            )

        agreement_categories.append(cat)
        explanations.append(exp)

    comp["agreement_category"] = agreement_categories
    comp["disagreement_flag"] = disagreement_flags
    comp["interpretation_note"] = explanations

    # Compute Spearman rank correlation between separate rankings
    rho, pval = spearmanr(comp["predicted_probability"], comp["predicted_event_count"])
    top10_cls_set = set(cls_rank.head(10)["geographic_id"])
    top10_reg_set = set(reg_rank.head(10)["geographic_id"])
    top10_overlap = sorted(top10_cls_set.intersection(top10_reg_set))
    top5_cls_set = set(cls_rank.head(5)["geographic_id"])
    top5_reg_set = set(reg_rank.head(5)["geographic_id"])
    top5_overlap = sorted(top5_cls_set.intersection(top5_reg_set))

    # Sort comparison table by classification_rank for deterministic presentation
    comp = comp.sort_values("classification_rank").reset_index(drop=True)

    # Save CSVs & JSONs
    cls_rank.to_csv(out_dir / "classification_ranking.csv", index=False)
    reg_rank.to_csv(out_dir / "regression_ranking.csv", index=False)
    comp.to_csv(out_dir / "ranking_comparison_and_disagreements.csv", index=False)

    save_json(
        {
            "ranking_type": "CLASSIFICATION_PROBABILITY_RANKING",
            "sort_criterion": "predicted_probability DESC (tie-break geographic_id ASC)",
            "dataset_disclosure": DATASET_DISCLOSURE,
            "rankings": cls_rank.to_dict(orient="records"),
        },
        out_dir / "classification_ranking.json",
    )
    save_json(
        {
            "ranking_type": "REGRESSION_EVENT_COUNT_RANKING",
            "sort_criterion": "predicted_event_count DESC (tie-break geographic_id ASC)",
            "dataset_disclosure": DATASET_DISCLOSURE,
            "rankings": reg_rank.to_dict(orient="records"),
        },
        out_dir / "regression_ranking.json",
    )

    ranking_summary: Dict[str, Any] = {
        "methodology_note": (
            "Classification and Regression rankings are maintained strictly SEPARATE. "
            "No arbitrary or unvalidated composite/blended risk score is created."
        ),
        "spearman_rank_correlation": round(float(rho), 4),
        "spearman_p_value": float(pval),
        "top_5_overlap_count": int(len(top5_overlap)),
        "top_5_overlap_ids": top5_overlap,
        "top_10_overlap_count": int(len(top10_overlap)),
        "top_10_overlap_ids": top10_overlap,
        "mean_abs_rank_difference": round(float(comp["abs_rank_difference"].mean()), 2),
        "max_abs_rank_difference": int(comp["abs_rank_difference"].max()),
        "disagreement_areas_count": int(comp["disagreement_flag"].sum()),
        "agreement_category_counts": comp["agreement_category"].value_counts().to_dict(),
        "top_10_classification": cls_rank.head(10)[
            ["classification_rank", "geographic_id", "geographic_name", "state", "predicted_probability", "predicted_class"]
        ].to_dict(orient="records"),
        "top_10_regression": reg_rank.head(10)[
            ["regression_rank", "geographic_id", "geographic_name", "state", "predicted_event_count", "predicted_event_count_rounded_display"]
        ].to_dict(orient="records"),
        "disagreement_cases": comp[comp["disagreement_flag"]][
            [
                "geographic_id",
                "geographic_name",
                "state",
                "classification_rank",
                "regression_rank",
                "abs_rank_difference",
                "predicted_class",
                "predicted_probability",
                "predicted_event_count",
                "agreement_category",
                "interpretation_note",
            ]
        ].to_dict(orient="records"),
        "comparison_table": comp.to_dict(orient="records"),
    }
    save_json(ranking_summary, out_dir / "ranking_comparison_and_disagreements.json")
    return cls_rank, reg_rank, comp, ranking_summary
