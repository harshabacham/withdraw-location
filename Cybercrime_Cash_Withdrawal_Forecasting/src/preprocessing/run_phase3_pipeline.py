"""
run_phase3_pipeline.py — End-to-End Reproducible Phase 3 Preprocessing & Feature Pipeline
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Executes all Phase 3 preprocessing, feature engineering, target construction, train-only
feature selection, encoding, scaling, EDA summary generation, and 12-point validation
without modifying any raw files under data/raw/ and without training predictive ML models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.preprocessing.build_targets import (
    assign_chronological_splits_and_targets,
    compute_future_7d_counts,
)
from src.preprocessing.clean_data import clean_event_dataset, load_raw_safely
from src.preprocessing.detect_outliers import run_outlier_audit
from src.preprocessing.encode_features import fit_and_audit_encoding
from src.preprocessing.geographic_features import build_geographic_features
from src.preprocessing.handle_duplicates import audit_and_handle_duplicates
from src.preprocessing.handle_missing_values import (
    fit_panel_numeric_imputer,
    handle_event_level_missing,
)
from src.preprocessing.scale_features import fit_and_audit_scalers
from src.preprocessing.select_features import run_train_only_feature_selection
from src.preprocessing.temporal_features import (
    build_temporal_features,
    generate_reference_dates,
)
from src.preprocessing.transaction_features import build_transaction_and_banking_features
from src.preprocessing.validate_processed_data import validate_phase3_outputs


BASE_DIR = Path("Cybercrime_Cash_Withdrawal_Forecasting")
RAW_SYNTH_PATH = BASE_DIR / "data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv"
INTERIM_DIR = BASE_DIR / "data/interim"
PROCESSED_DIR = BASE_DIR / "data/processed"
REPORTS_DIR = BASE_DIR / "outputs/phase_3/reports"
VAL_DIR = BASE_DIR / "outputs/phase_3/validation"


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def compute_eda_summary_stats(
    raw_df: pd.DataFrame,
    clean_all_df: pd.DataFrame,
    wd_events_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute verified event-level and panel-level EDA statistics for Phase 3 documentation."""
    ev = wd_events_df.copy()
    ev["month"] = ev["event_timestamp"].dt.to_period("M").astype(str)
    ev["dow"] = ev["event_timestamp"].dt.day_name()
    ev["hour"] = ev["event_timestamp"].dt.hour
    ev["reporting_lag_hrs"] = (
        ev["complaint_reported_timestamp"] - ev["event_timestamp"]
    ).dt.total_seconds() / 3600.0

    # District Pareto concentration
    dist_counts = ev["district"].value_counts()
    total_wd = int(len(ev))
    cum_share = (dist_counts.cumsum() / max(total_wd, 1) * 100.0).round(2)

    state_counts = ev["state"].value_counts()
    bank_counts = ev["bank_name"].value_counts()
    bcat_counts = ev["bank_category"].value_counts()
    chan_counts = ev["withdrawal_channel"].value_counts()
    cat_all_counts = clean_all_df["event_category"].value_counts()

    # Monthly counts and median reported transaction amounts
    monthly_counts = ev.groupby("month").size()
    monthly_med_amt = ev.groupby("month")["transaction_amount"].median().round(2)

    # Day of week and hour distributions
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_counts = ev["dow"].value_counts().reindex(dow_order).fillna(0).astype(int)
    hour_counts = ev["hour"].value_counts().sort_index()

    # Time-of-day buckets
    tod = pd.cut(
        ev["hour"], bins=[-1, 5, 11, 17, 23], labels=["Night (00-05)", "Morning (06-11)", "Afternoon (12-17)", "Evening (18-23)"]
    ).value_counts()

    # Bank category vs median amount
    bcat_amt = ev.groupby("bank_category")["transaction_amount"].agg(["count", "median", "mean"]).round(2)
    chan_amt = ev.groupby("withdrawal_channel")["transaction_amount"].agg(["count", "median", "mean"]).round(2)

    # Panel overview
    panel_cnt = panel_df["future_7d_withdrawal_count"]
    var_to_mean = float(panel_cnt.var(ddof=1) / max(panel_cnt.mean(), 1e-9))

    return {
        "dataset_disclosure": "SYNTHETIC PROTOTYPE DATA (documented in Phase 2; real I4C/NCRP data unavailable publicly).",
        "dimensions": {
            "raw_rows": int(len(raw_df)),
            "raw_cols": int(raw_df.shape[1]),
            "cleaned_all_events_rows": int(len(clean_all_df)),
            "cleaned_all_events_cols": int(clean_all_df.shape[1]),
            "withdrawal_events_rows": int(len(wd_events_df)),
            "withdrawal_events_pct_of_cleaned": round(float(len(wd_events_df) / max(len(clean_all_df), 1) * 100.0), 3),
            "non_withdrawal_events_rows": int((~clean_all_df["is_withdrawal_related"]).sum()),
            "panel_rows_post_embargo": int(len(panel_df)),
            "panel_cols": int(panel_df.shape[1]),
            "unique_districts": int(wd_events_df["district"].nunique()),
            "unique_states": int(wd_events_df["state"].nunique()),
            "unique_banks_excluding_unknown": int(wd_events_df.loc[wd_events_df["bank_name"] != "Unknown_Bank", "bank_name"].nunique()),
            "event_date_min": str(wd_events_df["event_timestamp"].min()),
            "event_date_max": str(wd_events_df["event_timestamp"].max()),
        },
        "event_category_distribution_all_cleaned": {str(k): int(v) for k, v in cat_all_counts.items()},
        "withdrawal_channel_distribution": {str(k): int(v) for k, v in chan_counts.items()},
        "bank_category_distribution": {str(k): int(v) for k, v in bcat_counts.items()},
        "top_banks_withdrawal": {str(k): int(v) for k, v in bank_counts.items()},
        "state_distribution_withdrawal": {str(k): int(v) for k, v in state_counts.items()},
        "top_10_districts_withdrawal": {str(k): int(v) for k, v in dist_counts.head(10).items()},
        "bottom_5_districts_withdrawal": {str(k): int(v) for k, v in dist_counts.tail(5).items()},
        "district_pareto_concentration_pct": {
            "top_5_districts_share_pct": float(cum_share.iloc[4]),
            "top_10_districts_share_pct": float(cum_share.iloc[9]),
            "top_15_districts_share_pct": float(cum_share.iloc[14]),
            "top_20_districts_share_pct": float(cum_share.iloc[19]),
        },
        "temporal_patterns": {
            "monthly_withdrawal_counts": {str(k): int(v) for k, v in monthly_counts.items()},
            "monthly_median_amount_inr": {str(k): float(v) for k, v in monthly_med_amt.items()},
            "peak_month": str(monthly_counts.idxmax()),
            "peak_month_count": int(monthly_counts.max()),
            "lowest_month": str(monthly_counts.idxmin()),
            "lowest_month_count": int(monthly_counts.min()),
            "day_of_week_counts": {str(k): int(v) for k, v in dow_counts.items()},
            "time_of_day_counts": {str(k): int(v) for k, v in tod.items()},
            "peak_hour": int(hour_counts.idxmax()),
            "peak_hour_count": int(hour_counts.max()),
            "lowest_hour": int(hour_counts.idxmin()),
            "lowest_hour_count": int(hour_counts.min()),
            "median_reporting_lag_hours": round(float(ev["reporting_lag_hrs"].median()), 3),
            "p90_reporting_lag_hours": round(float(ev["reporting_lag_hrs"].quantile(0.90)), 3),
        },
        "amount_by_bank_category": bcat_amt.to_dict(orient="index"),
        "amount_by_withdrawal_channel": chan_amt.to_dict(orient="index"),
        "panel_count_summary": {
            "mean": round(float(panel_cnt.mean()), 4),
            "median": float(panel_cnt.median()),
            "std": round(float(panel_cnt.std(ddof=1)), 4),
            "variance": round(float(panel_cnt.var(ddof=1)), 4),
            "overdispersion_var_over_mean": round(var_to_mean, 4),
            "min": int(panel_cnt.min()),
            "max": int(panel_cnt.max()),
            "zero_rows": int((panel_cnt == 0).sum()),
            "zero_pct": round(float((panel_cnt == 0).mean() * 100.0), 3),
        },
    }


def run_pipeline() -> Dict[str, Any]:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/10] Loading raw dataset read-only...")
    raw_df = load_raw_safely(RAW_SYNTH_PATH)

    print("[2/10] Cleaning event-level dataset...")
    cleaned_df, cleaning_audit = clean_event_dataset(raw_df)

    print("[3/10] Detecting and handling duplicates...")
    dedup_df, duplicate_audit = audit_and_handle_duplicates(cleaned_df)

    print("[4/10] Analyzing and handling event-level missing values...")
    event_clean_df, missing_audit = handle_event_level_missing(dedup_df)

    # Save interim all-cleaned events and processed withdrawal-only events
    event_clean_df.to_csv(INTERIM_DIR / "cleaned_events_all.csv", index=False)
    wd_events_df = (
        event_clean_df[event_clean_df["is_withdrawal_related"] == True]
        .copy()
        .sort_values("event_timestamp")
        .reset_index(drop=True)
    )
    wd_events_df.to_csv(PROCESSED_DIR / "processed_events_withdrawal.csv", index=False)

    print("[5/10] Engineering point-in-time temporal, transaction, and geographic panel features...")
    districts = sorted(wd_events_df["district"].unique().tolist())
    min_date = wd_events_df["event_timestamp"].min()
    max_date = wd_events_df["event_timestamp"].max()
    reference_dates = generate_reference_dates(
        min_date=min_date,
        max_date=max_date,
        warmup_days=30,
        horizon_days=7,
        step_days=7,
    )

    temp_df = build_temporal_features(wd_events_df, districts, reference_dates)
    tx_df = build_transaction_and_banking_features(event_clean_df, wd_events_df, districts, reference_dates)
    geo_df = build_geographic_features(wd_events_df, temp_df, districts, reference_dates)

    # Merge feature blocks strictly on (district, reference_date)
    panel_features = (
        temp_df
        .merge(tx_df, on=["district", "reference_date"], how="inner")
        .merge(geo_df, on=["district", "reference_date"], how="inner")
    )

    print("[6/10] Constructing future 7-day targets and strict chronological splits with 7-day embargo...")
    targets_df = compute_future_7d_counts(
        wd_events=wd_events_df,
        panel_keys=panel_features[["district", "reference_date"]],
        horizon_days=7,
    )
    full_panel = panel_features.merge(targets_df, on=["district", "reference_date"], how="inner")

    panel_split_df, target_metadata = assign_chronological_splits_and_targets(
        panel_df=full_panel,
        train_frac=0.66,
        val_frac=0.17,
        horizon_days=7,
        high_activity_quantile=0.80,
        min_threshold_floor=3,
    )

    # Audit outliers non-destructively across event & panel datasets
    outlier_audit = run_outlier_audit(event_clean_df, panel_split_df)

    # Define candidate feature groups (strictly excluding IDs, targets, split, and audit timestamps)
    identifier_and_audit_cols = [
        "district",
        "reference_date",
        "feature_cutoff_ts",
        "target_window_start",
        "target_window_end",
        "split",
    ]
    categorical_onehot_cols = [
        "state",
        "peak_tod_mode_30d",
        "dominant_bank_category_30d",
        "dominant_channel_30d",
    ]
    categorical_freq_cols = ["district"]
    categorical_all_cols = categorical_onehot_cols + categorical_freq_cols

    excluded_from_numeric = set(identifier_and_audit_cols + categorical_all_cols + ["high_activity", "future_7d_withdrawal_count"])
    candidate_numeric_cols = [c for c in panel_split_df.columns if c not in excluded_from_numeric]

    print("[7/10] Running strictly train-only feature selection & multicollinearity analysis...")
    train_panel = panel_split_df[panel_split_df["split"] == "train"].copy()
    val_panel = panel_split_df[panel_split_df["split"] == "val"].copy()
    test_panel = panel_split_df[panel_split_df["split"] == "test"].copy()

    fs_report = run_train_only_feature_selection(
        train_df=train_panel,
        numeric_features=candidate_numeric_cols,
        categorical_features=categorical_all_cols,
        random_state=42,
    )

    cls_num_feats: List[str] = fs_report["selected_feature_sets"]["classification"]["full_tree_numeric"]
    reg_num_feats: List[str] = fs_report["selected_feature_sets"]["regression"]["full_tree_numeric"]
    cls_all_feats: List[str] = cls_num_feats + categorical_all_cols
    reg_all_feats: List[str] = reg_num_feats + categorical_all_cols

    print("[8/10] Fitting train-only panel imputer, categorical encoders, and numerical scaling pipelines...")
    _, panel_imputer_audit = fit_panel_numeric_imputer(train_panel, cls_num_feats, strategy="median")

    _, encoding_audit = fit_and_audit_encoding(
        X_train=train_panel[cls_all_feats],
        X_val=val_panel[cls_all_feats],
        X_test=test_panel[cls_all_feats],
        onehot_cols=categorical_onehot_cols,
        freq_cols=categorical_freq_cols,
    )

    fitted_pipelines, scaling_audit = fit_and_audit_scalers(
        X_train=train_panel[cls_all_feats],
        X_val=val_panel[cls_all_feats],
        X_test=test_panel[cls_all_feats],
        numeric_cols=cls_num_feats,
        onehot_cols=categorical_onehot_cols,
        freq_cols=categorical_freq_cols,
    )

    # Save reusable fitted preprocessing pipelines
    joblib.dump(fitted_pipelines, PROCESSED_DIR / "preprocessing_pipelines.joblib")

    print("[9/10] Exporting separated classification & regression split CSVs and metadata...")
    panel_split_df.to_csv(PROCESSED_DIR / "aggregated_district_weekly_panel.csv", index=False)

    # Preserve reference_date & district as metadata/keys; NEVER cross-contaminate targets!
    # Note: district is already in cls_all_feats (as freq-encoded feature), so deduplicate column order cleanly
    def _ordered_cols(meta_cols: List[str], feat_cols: List[str], target_col: str) -> List[str]:
        seen = set()
        cols = []
        for c in meta_cols + feat_cols + [target_col]:
            if c not in seen:
                cols.append(c)
                seen.add(c)
        return cols

    cls_export_cols = _ordered_cols(["district", "reference_date"], cls_all_feats, "high_activity")
    reg_export_cols = _ordered_cols(["district", "reference_date"], reg_all_feats, "future_7d_withdrawal_count")

    train_panel[cls_export_cols].to_csv(PROCESSED_DIR / "classification_train.csv", index=False)
    val_panel[cls_export_cols].to_csv(PROCESSED_DIR / "classification_val.csv", index=False)
    test_panel[cls_export_cols].to_csv(PROCESSED_DIR / "classification_test.csv", index=False)

    train_panel[reg_export_cols].to_csv(PROCESSED_DIR / "regression_train.csv", index=False)
    val_panel[reg_export_cols].to_csv(PROCESSED_DIR / "regression_val.csv", index=False)
    test_panel[reg_export_cols].to_csv(PROCESSED_DIR / "regression_test.csv", index=False)

    feature_metadata: Dict[str, Any] = {
        "dataset_type": "SYNTHETIC_PROTOTYPE",
        "geographic_granularity": "district",
        "temporal_granularity": "weekly_sunday_cutoff",
        "candidate_numeric_before_pruning": candidate_numeric_cols,
        "exact_redundant_pruned": fs_report["exact_redundant_dropped"],
        "low_variance_pruned": fs_report["low_variance_dropped"],
        "classification_features": {
            "numeric_features": cls_num_feats,
            "compact_linear_numeric_features": fs_report["selected_feature_sets"]["classification"]["compact_linear_numeric"],
            "categorical_onehot_features": categorical_onehot_cols,
            "categorical_frequency_features": categorical_freq_cols,
            "all_features": cls_all_feats,
            "target_column": "high_activity",
        },
        "regression_features": {
            "numeric_features": reg_num_feats,
            "compact_linear_numeric_features": fs_report["selected_feature_sets"]["regression"]["compact_linear_numeric"],
            "categorical_onehot_features": categorical_onehot_cols,
            "categorical_frequency_features": categorical_freq_cols,
            "all_features": reg_all_feats,
            "target_column": "future_7d_withdrawal_count",
        },
        "panel_numeric_missing_before_pipeline_imputation": {
            col: {
                "train_na": int(train_panel[col].isna().sum()),
                "val_na": int(val_panel[col].isna().sum()),
                "test_na": int(test_panel[col].isna().sum()),
            }
            for col in cls_num_feats
            if int(panel_split_df[col].isna().sum()) > 0
        },
        "train_only_panel_imputer_stats": panel_imputer_audit,
        "preprocessing_pipelines_file": "data/processed/preprocessing_pipelines.joblib",
        "pipeline_keys": list(fitted_pipelines.keys()),
    }

    _write_json(PROCESSED_DIR / "feature_metadata.json", feature_metadata)
    _write_json(PROCESSED_DIR / "target_metadata.json", target_metadata)

    # Save Phase 3 audit reports
    eda_summary = compute_eda_summary_stats(raw_df, event_clean_df, wd_events_df, panel_split_df)
    _write_json(REPORTS_DIR / "cleaning_audit.json", cleaning_audit)
    _write_json(REPORTS_DIR / "duplicate_audit.json", duplicate_audit)
    _write_json(REPORTS_DIR / "missing_audit.json", missing_audit)
    _write_json(REPORTS_DIR / "outlier_audit.json", outlier_audit)
    _write_json(REPORTS_DIR / "encoding_audit.json", encoding_audit)
    _write_json(REPORTS_DIR / "scaling_audit.json", scaling_audit)
    _write_json(REPORTS_DIR / "feature_selection_report.json", fs_report)
    _write_json(REPORTS_DIR / "eda_summary_stats.json", eda_summary)

    print("[10/10] Running 12-check automated Phase 3 validation gate...")
    validation_report = validate_phase3_outputs(PROCESSED_DIR)
    _write_json(VAL_DIR / "validation_report.json", validation_report)

    print(
        f"\nPhase 3 Validation Result: {validation_report['passed_count']}/{validation_report['total_checks']} PASSED "
        f"(overall_passed={validation_report['overall_passed']})"
    )
    for chk in validation_report["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check']}: {chk['detail']}")

    if not validation_report["overall_passed"]:
        raise RuntimeError("Phase 3 validation gate failed! Inspect validation_report.json.")

    return validation_report


if __name__ == "__main__":
    run_pipeline()
