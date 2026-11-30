"""
test_dataset_and_leakage.py — Automated Dataset Validation & Data Leakage Audit Suite (Phase 8)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting

Uses Python standard library unittest so tests execute reliably in any Python 3.11+ environment.
"""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def read_csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


class TestDatasetValidation(unittest.TestCase):
    def test_synthetic_dataset_provenance_explicitly_labeled(self) -> None:
        prov_path = DATA_DIR / "metadata" / "synthetic_dataset_provenance.json"
        self.assertTrue(prov_path.exists(), "Synthetic dataset provenance metadata missing")
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertIs(prov.get("is_synthetic"), True, "Synthetic dataset MUST set is_synthetic=True")
        self.assertEqual(prov.get("rows"), 45047)
        self.assertEqual(prov.get("districts_count"), 40)
        self.assertEqual(prov.get("states_count"), 10)
        self.assertIs(prov.get("target_labels_present"), False)

    def test_real_chicago_reference_dataset_present_and_labeled(self) -> None:
        prov_path = DATA_DIR / "metadata" / "real_chicago_provenance.json"
        raw_path = DATA_DIR / "raw" / "real" / "chicago_deceptive_practice_2023_2024.csv"
        self.assertTrue(prov_path.exists())
        self.assertTrue(raw_path.exists())
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertIs(prov.get("is_synthetic"), False)
        cols, rows = read_csv_rows(raw_path)
        self.assertEqual(len(rows), 34182)
        self.assertEqual(len(cols), 22)

    def test_raw_and_cleaned_deduplication_counts(self) -> None:
        raw_cols, raw_rows = read_csv_rows(
            DATA_DIR / "raw" / "synthetic" / "synthetic_india_cybercrime_withdrawals_2024_2025.csv"
        )
        clean_cols, clean_rows = read_csv_rows(DATA_DIR / "interim" / "cleaned_events_all.csv")
        wd_cols, wd_rows = read_csv_rows(DATA_DIR / "processed" / "processed_events_withdrawal.csv")

        self.assertEqual(len(raw_rows), 45047)
        self.assertEqual(len(raw_cols), 17)
        self.assertEqual(len(clean_rows), 44868)
        self.assertEqual(len(raw_rows) - len(clean_rows), 179, "Expected 179 exact duplicates removed")
        self.assertEqual(len(wd_rows), 35900)
        self.assertIn("is_withdrawal_related", clean_cols)
        self.assertIn("is_withdrawal_related", wd_cols)
        # Verify withdrawal-only processed dataset strictly excludes non-withdrawal complaints
        non_wd_in_wd = sum(1 for r in wd_rows if str(r["is_withdrawal_related"]).lower() != "true")
        self.assertEqual(non_wd_in_wd, 0, "Non-withdrawal records leaked into withdrawal-only table")

    def test_zero_pii_columns_across_datasets(self) -> None:
        forbidden_tokens = (
            "victim",
            "suspect",
            "phone",
            "mobile",
            "email",
            "aadhaar",
            "aadhar",
            "pan_number",
            "account_number",
            "card_number",
            "ip_address",
            "full_name",
            "dob",
        )
        paths = [
            DATA_DIR / "raw" / "synthetic" / "synthetic_india_cybercrime_withdrawals_2024_2025.csv",
            DATA_DIR / "interim" / "cleaned_events_all.csv",
            DATA_DIR / "processed" / "processed_events_withdrawal.csv",
            DATA_DIR / "processed" / "classification_train.csv",
            DATA_DIR / "processed" / "regression_train.csv",
            DATA_DIR / "geographic" / "reference" / "geographic_master_districts.csv",
        ]
        for p in paths:
            cols, _ = read_csv_rows(p)
            for col in cols:
                lower = col.lower()
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, lower, f"Potential PII column '{col}' found in {p.name}")


class TestChronologicalSplitsAndLeakageAudit(unittest.TestCase):
    def test_chronological_splits_strictly_ordered_and_embargoed(self) -> None:
        tmeta = json.loads((DATA_DIR / "processed" / "target_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(tmeta["forecast_horizon_days"], 7)
        self.assertEqual(tmeta["classification_target"]["threshold_fit_partition"], "train_only")
        self.assertEqual(tmeta["classification_target"]["threshold_tau_train"], 13)
        self.assertEqual(tmeta["embargo_policy"]["embargo_days"], 7)
        self.assertEqual(tmeta["embargo_policy"]["embargo_rows_excluded"], 80)

        split_dates = {}
        for split in ("train", "val", "test"):
            _, rows = read_csv_rows(DATA_DIR / "processed" / f"classification_{split}.csv")
            dates = sorted({r["reference_date"] for r in rows})
            split_dates[split] = dates

        # Zero date overlap
        self.assertEqual(len(set(split_dates["train"]) & set(split_dates["val"])), 0)
        self.assertEqual(len(set(split_dates["val"]) & set(split_dates["test"])), 0)
        self.assertEqual(len(set(split_dates["train"]) & set(split_dates["test"])), 0)

        # Strict temporal ordering with 7-day embargo gap (14-day difference between consecutive Sunday cutoffs)
        self.assertLess(split_dates["train"][-1], split_dates["val"][0])
        self.assertLess(split_dates["val"][-1], split_dates["test"][0])
        self.assertEqual(split_dates["train"][-1], "2025-04-27")
        self.assertEqual(split_dates["val"][0], "2025-05-11")
        self.assertEqual(split_dates["val"][-1], "2025-08-31")
        self.assertEqual(split_dates["test"][0], "2025-09-14")

    def test_classification_and_regression_targets_consistent_with_train_tau(self) -> None:
        tau = 13
        for split in ("train", "val", "test"):
            _, cls_rows = read_csv_rows(DATA_DIR / "processed" / f"classification_{split}.csv")
            _, reg_rows = read_csv_rows(DATA_DIR / "processed" / f"regression_{split}.csv")
            self.assertEqual(len(cls_rows), len(reg_rows))
            for cr, rr in zip(cls_rows, reg_rows):
                self.assertEqual(cr["district"], rr["district"])
                self.assertEqual(cr["reference_date"], rr["reference_date"])
                future_cnt = int(float(rr["future_7d_withdrawal_count"]))
                self.assertGreaterEqual(future_cnt, 0)
                expected_cls = 1 if future_cnt >= tau else 0
                self.assertEqual(int(float(cr["high_activity"])), expected_cls)

    def test_no_target_or_future_columns_in_model_feature_lists(self) -> None:
        fmeta = json.loads((DATA_DIR / "processed" / "feature_metadata.json").read_text(encoding="utf-8"))
        for key in ("classification_features", "regression_features"):
            feats = fmeta[key]["all_features"]
            for feat in feats:
                self.assertNotIn("future_", feat.lower(), f"Future column leaked into {key}: {feat}")
                self.assertNotIn("target", feat.lower(), f"Target column leaked into {key}: {feat}")
                self.assertNotEqual(feat, "high_activity")


if __name__ == "__main__":
    unittest.main()
