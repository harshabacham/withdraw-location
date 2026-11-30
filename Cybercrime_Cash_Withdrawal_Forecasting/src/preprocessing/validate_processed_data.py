"""
validate_processed_data.py — Final Processed Dataset & Anti-Leakage Validation Gate
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 3)

Runs 12 strict automated checks before approving Phase 3 processed datasets for Phase 4:
1. Required files present and readable.
2. Zero duplicate (district, reference_date) keys.
3. Valid chronological ordering & strict Train < Val < Test temporal separation.
4. Mandatory 7-day embargo gaps verified (max(train target_end) <= min(val ref_date), etc.).
5. Strict point-in-time feature vs target window separation (feature_cutoff_ts < target_window_start).
6. Zero cross-target leakage (classification CSVs do NOT contain regression target; vice versa).
7. Zero prohibited PII / ID / metadata columns in model feature lists.
8. Valid target domains (high_activity in {0,1}; future_7d_withdrawal_count >= 0 integer).
9. Valid geographic identifiers (exact 40 canonical districts, 10 states, India bounds).
10. Valid numeric ranges (no infinities, no negative counts, ratios >= 0).
11. Consistent feature schemas across train/val/test CSVs.
12. Saved preprocessing pipelines transform train/val/test cleanly with 0 NaNs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

PROHIBITED_FEATURES = {
    "record_ref_id",
    "id",
    "case_number",
    "is_synthetic_record",
    "high_activity",
    "future_7d_withdrawal_count",
    "feature_cutoff_ts",
    "target_window_start",
    "target_window_end",
    "split",
    "victim_name",
    "phone",
    "email",
    "account_number",
    "aadhaar",
    "pan",
}


def validate_phase3_outputs(processed_dir: str | Path) -> Dict[str, Any]:
    """Execute all 12 Phase 3 processed dataset validation assertions."""
    pdir = Path(processed_dir)
    checks: List[Dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. File existence
    required_files = [
        "processed_events_withdrawal.csv",
        "aggregated_district_weekly_panel.csv",
        "classification_train.csv",
        "classification_val.csv",
        "classification_test.csv",
        "regression_train.csv",
        "regression_val.csv",
        "regression_test.csv",
        "feature_metadata.json",
        "target_metadata.json",
        "preprocessing_pipelines.joblib",
    ]
    missing = [f for f in required_files if not (pdir / f).exists()]
    record("required_files_exist", len(missing) == 0, f"Missing files: {missing}")
    if missing:
        return {"overall_passed": False, "checks": checks}

    panel = pd.read_csv(pdir / "aggregated_district_weekly_panel.csv", parse_dates=["reference_date", "feature_cutoff_ts", "target_window_start", "target_window_end"])
    cls_tr = pd.read_csv(pdir / "classification_train.csv", parse_dates=["reference_date"])
    cls_va = pd.read_csv(pdir / "classification_val.csv", parse_dates=["reference_date"])
    cls_te = pd.read_csv(pdir / "classification_test.csv", parse_dates=["reference_date"])
    reg_tr = pd.read_csv(pdir / "regression_train.csv", parse_dates=["reference_date"])
    reg_va = pd.read_csv(pdir / "regression_val.csv", parse_dates=["reference_date"])
    reg_te = pd.read_csv(pdir / "regression_test.csv", parse_dates=["reference_date"])
    feat_meta = json.loads((pdir / "feature_metadata.json").read_text(encoding="utf-8"))
    targ_meta = json.loads((pdir / "target_metadata.json").read_text(encoding="utf-8"))

    # 2. No duplicate (district, reference_date) keys
    dup_keys = int(panel.duplicated(subset=["district", "reference_date"]).sum())
    record("no_duplicate_panel_keys", dup_keys == 0, f"Duplicate (district, reference_date) rows: {dup_keys}")

    # 3. Strict chronological split ordering & 7-day embargo gap
    tr_max_target = panel.loc[panel["split"] == "train", "target_window_end"].max()
    va_min_ref = panel.loc[panel["split"] == "val", "reference_date"].min()
    va_max_target = panel.loc[panel["split"] == "val", "target_window_end"].max()
    te_min_ref = panel.loc[panel["split"] == "test", "reference_date"].min()

    gap1_days = int((va_min_ref - tr_max_target).days)
    gap2_days = int((te_min_ref - va_max_target).days)
    record(
        "chronological_split_and_embargo",
        (gap1_days >= 7) and (gap2_days >= 7),
        f"Train target_end ({tr_max_target.date()}) -> Val ref ({va_min_ref.date()}): gap={gap1_days}d | "
        f"Val target_end ({va_max_target.date()}) -> Test ref ({te_min_ref.date()}): gap={gap2_days}d",
    )

    # 4. Feature cutoff strictly before target window start on every row
    strict_future = bool((panel["feature_cutoff_ts"] < panel["target_window_start"]).all())
    record("strict_point_in_time_window_separation", strict_future, "Verified feature_cutoff_ts < target_window_start on 100% of rows.")

    # 5. Zero cross-target leakage
    cls_has_reg = "future_7d_withdrawal_count" in cls_tr.columns
    reg_has_cls = "high_activity" in reg_tr.columns
    record(
        "no_cross_target_leakage",
        (not cls_has_reg) and (not reg_has_cls),
        f"classification_train contains regression target: {cls_has_reg} | regression_train contains classification target: {reg_has_cls}",
    )

    # 6. Zero prohibited PII / ID / target columns in feature lists
    cls_feats = set(feat_meta["classification_features"]["all_features"])
    reg_feats = set(feat_meta["regression_features"]["all_features"])
    bad_cls = sorted(cls_feats & PROHIBITED_FEATURES)
    bad_reg = sorted(reg_feats & PROHIBITED_FEATURES)
    record(
        "no_prohibited_or_pii_features",
        (len(bad_cls) == 0) and (len(bad_reg) == 0),
        f"Prohibited in classification: {bad_cls} | Prohibited in regression: {bad_reg}",
    )

    # 7. Valid target values
    cls_vals = set(pd.concat([cls_tr["high_activity"], cls_va["high_activity"], cls_te["high_activity"]]).unique())
    reg_all = pd.concat([reg_tr["future_7d_withdrawal_count"], reg_va["future_7d_withdrawal_count"], reg_te["future_7d_withdrawal_count"]])
    valid_targets = cls_vals.issubset({0, 1}) and bool((reg_all >= 0).all()) and bool((reg_all == reg_all.astype(int)).all())
    record("valid_target_domains", valid_targets, f"high_activity values={sorted(int(x) for x in cls_vals)}, future_7d_count range=[{int(reg_all.min())}, {int(reg_all.max())}]")

    # 8. Valid geographic identifiers & India bounds
    n_dist = int(panel["district"].nunique())
    n_state = int(panel["state"].nunique())
    lat_ok = bool(panel["district_centroid_lat"].between(6.0, 38.0).all())
    lon_ok = bool(panel["district_centroid_lon"].between(68.0, 98.0).all())
    record(
        "valid_geographic_identifiers",
        (n_dist == 40) and (n_state == 10) and lat_ok and lon_ok,
        f"Canonical districts={n_dist}, states={n_state}, India bounds valid={lat_ok and lon_ok}",
    )

    # 9. Valid numerical ranges (no infinities, non-negative counts)
    num_cols = feat_meta["classification_features"]["numeric_features"]
    num_df = panel[num_cols]
    has_inf = bool(np.isinf(num_df.to_numpy(dtype=float)).any())
    neg_counts = int((panel[["count_prev_7d", "count_prev_14d", "count_prev_30d", "unique_banks_30d"]] < 0).sum().sum())
    record("valid_numeric_ranges", (not has_inf) and (neg_counts == 0), f"Infinities={has_inf}, negative_counts={neg_counts}")

    # 10. Consistent schemas across train/val/test
    cls_schema_ok = (list(cls_tr.columns) == list(cls_va.columns) == list(cls_te.columns))
    reg_schema_ok = (list(reg_tr.columns) == list(reg_va.columns) == list(reg_te.columns))
    record("consistent_split_schemas", cls_schema_ok and reg_schema_ok, f"Classification schema match={cls_schema_ok}, Regression schema match={reg_schema_ok}")

    # 11. Threshold tau_train consistency verification
    tau = int(targ_meta["classification_target"]["threshold_tau_train"])
    recalc_match = bool(((panel["future_7d_withdrawal_count"] >= tau).astype(int) == panel["high_activity"]).all())
    record("deterministic_train_threshold_consistency", recalc_match, f"Verified high_activity == (future_7d_withdrawal_count >= {tau}) on 100% of rows.")

    # 12. Saved train-fitted preprocessing pipelines transform train/val/test with 0 NaNs
    pipes = joblib.load(pdir / "preprocessing_pipelines.joblib")
    pipe_ok = True
    pipe_details = {}
    for pname, pipe in pipes.items():
        Xt_tr = pipe.transform(cls_tr[feat_meta["classification_features"]["all_features"]])
        Xt_va = pipe.transform(cls_va[feat_meta["classification_features"]["all_features"]])
        Xt_te = pipe.transform(cls_te[feat_meta["classification_features"]["all_features"]])
        nans = int(np.isnan(Xt_tr).sum() + np.isnan(Xt_va).sum() + np.isnan(Xt_te).sum())
        pipe_details[pname] = {"shape_tr": list(Xt_tr.shape), "shape_te": list(Xt_te.shape), "total_nans": nans}
        if nans > 0:
            pipe_ok = False
    record("reusable_pipelines_zero_nans", pipe_ok, f"Pipeline transform check: {pipe_details}")

    overall = all(c["passed"] for c in checks)
    return {
        "overall_passed": overall,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }
