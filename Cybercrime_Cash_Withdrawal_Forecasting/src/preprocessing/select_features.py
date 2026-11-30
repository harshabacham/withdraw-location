"""
select_features.py — Train-Only Feature Selection & Multicollinearity Analysis Module
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

CRITICAL ANTI-LEAKAGE RULE:
ALL feature selection statistics (VarianceThreshold, Correlation, Mutual Information,
SelectKBest F-test, and multicollinearity checks) are computed EXCLUSIVELY on the
TRAINING partition (`split == 'train'`). Validation and Test splits are NEVER touched here.

Produces separate candidate feature sets for:
A. Supervised Classification (`high_activity`)
B. Supervised Regression (`future_7d_withdrawal_count`)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer


def run_train_only_feature_selection(
    train_df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate all candidate numeric features strictly on TRAINING data using:
    1. VarianceThreshold (near-zero variance detection)
    2. Pearson & Spearman correlation with targets
    3. Pairwise multicollinearity audit (|r| >= 0.85)
    4. Mutual Information (classification & regression)
    5. SelectKBest ANOVA F-score (classification) & F-regression (regression)
    """
    X_num_raw = train_df[numeric_features].copy()
    imputer = SimpleImputer(strategy="median")
    X_num = pd.DataFrame(imputer.fit_transform(X_num_raw), columns=numeric_features)

    y_cls = train_df["high_activity"].to_numpy(dtype=int)
    y_reg = train_df["future_7d_withdrawal_count"].to_numpy(dtype=float)

    # 1. VarianceThreshold audit (threshold=1e-4 to catch constant/near-constant columns)
    vt = VarianceThreshold(threshold=1e-4)
    vt.fit(X_num)
    variances = {col: round(float(v), 6) for col, v in zip(numeric_features, vt.variances_)}
    low_var_cols = [col for col, keep in zip(numeric_features, vt.get_support()) if not keep]

    # 2. Target correlations (Pearson & Spearman)
    pearson_cls = {c: round(float(X_num[c].corr(pd.Series(y_cls))), 4) for c in numeric_features}
    pearson_reg = {c: round(float(X_num[c].corr(pd.Series(y_reg))), 4) for c in numeric_features}
    spearman_reg = {c: round(float(X_num[c].corr(pd.Series(y_reg), method="spearman")), 4) for c in numeric_features}

    # 3. Pairwise multicollinearity check (|Pearson r| >= 0.85)
    corr_mat = X_num.corr().abs()
    high_corr_pairs = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_mat.iloc[i, j])
            if val >= 0.85:
                high_corr_pairs.append({
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "abs_pearson_r": round(val, 4),
                })
    high_corr_pairs.sort(key=lambda d: d["abs_pearson_r"], reverse=True)

    # 4. Mutual Information (train only, fixed random_state)
    mi_cls = mutual_info_classif(X_num, y_cls, random_state=random_state)
    mi_reg = mutual_info_regression(X_num, y_reg, random_state=random_state)

    # 5. SelectKBest F-statistics (train only)
    k_val = min(20, len(numeric_features))
    skb_cls = SelectKBest(score_func=f_classif, k=k_val).fit(X_num, y_cls)
    skb_reg = SelectKBest(score_func=f_regression, k=k_val).fit(X_num, y_reg)

    ranking_rows = []
    for idx, col in enumerate(numeric_features):
        f_c = float(skb_cls.scores_[idx]) if np.isfinite(skb_cls.scores_[idx]) else 0.0
        f_r = float(skb_reg.scores_[idx]) if np.isfinite(skb_reg.scores_[idx]) else 0.0
        ranking_rows.append({
            "feature": col,
            "variance": variances[col],
            "pearson_cls": pearson_cls[col],
            "pearson_reg": pearson_reg[col],
            "spearman_reg": spearman_reg[col],
            "mi_cls": round(float(mi_cls[idx]), 4),
            "mi_reg": round(float(mi_reg[idx]), 4),
            "f_score_cls": round(f_c, 2),
            "f_score_reg": round(f_r, 2),
            "in_selectkbest_cls_top20": bool(skb_cls.get_support()[idx]),
            "in_selectkbest_reg_top20": bool(skb_reg.get_support()[idx]),
        })

    rank_df = pd.DataFrame(ranking_rows)

    # Prune exact redundant duplicates (e.g. lag_1w_count == count_prev_7d exactly!)
    exact_redundant = ["lag_1w_count"]  # mathematically identical to count_prev_7d by definition

    # Select well-justified, non-redundant candidate sets for Classification and Regression
    # Keep all domain-relevant features passing variance threshold, pruning exact duplicate lag_1w_count
    # and documenting collinear linear-model subset separately from full tree-model feature set
    cls_ranked = rank_df.sort_values(["mi_cls", "f_score_cls"], ascending=False)
    reg_ranked = rank_df.sort_values(["mi_reg", "f_score_reg"], ascending=False)

    cls_selected_num = [
        c for c in numeric_features
        if c not in low_var_cols and c not in exact_redundant
    ]
    reg_selected_num = [
        c for c in numeric_features
        if c not in low_var_cols and c not in exact_redundant
    ]

    # Compact low-collinearity subset recommended specifically for Linear/Logistic/Poisson GLMs
    # (drops redundant rolling/cumulative clones with |r| > 0.92 while preserving core signal groups)
    linear_pruned_extra = {"count_prev_14d", "count_prev_30d", "log1p_mean_amount_30d", "state_total_prev_30d"}
    cls_linear_compact = [c for c in cls_selected_num if c not in linear_pruned_extra]
    reg_linear_compact = [c for c in reg_selected_num if c not in linear_pruned_extra]

    return {
        "fit_partition": "train_only",
        "train_rows_used": int(len(train_df)),
        "total_numeric_evaluated": len(numeric_features),
        "categorical_candidates": categorical_features,
        "low_variance_dropped": low_var_cols,
        "exact_redundant_dropped": exact_redundant,
        "high_multicollinearity_pairs_gt_085": high_corr_pairs,
        "top_15_classification_by_mi": cls_ranked.head(15).to_dict(orient="records"),
        "top_15_regression_by_mi": reg_ranked.head(15).to_dict(orient="records"),
        "full_feature_scores": ranking_rows,
        "selected_feature_sets": {
            "classification": {
                "full_tree_numeric": cls_selected_num,
                "compact_linear_numeric": cls_linear_compact,
                "categorical": categorical_features,
            },
            "regression": {
                "full_tree_numeric": reg_selected_num,
                "compact_linear_numeric": reg_linear_compact,
                "categorical": categorical_features,
            },
        },
    }
