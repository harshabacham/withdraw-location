"""
test_geographic_forecasts.py — Phase 6 Geographic Forecast Validation Suite (Phase 8)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting
"""

from __future__ import annotations

import csv
import json
import math
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE6_DIR = PROJECT_ROOT / "outputs" / "phase_6"


def read_csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


class TestGeographicForecastValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.master_rows = read_csv_rows(
            PROJECT_ROOT / "data" / "geographic" / "reference" / "geographic_master_districts.csv"
        )
        cls.master_by_id = {r["geographic_id"]: r for r in cls.master_rows}
        cls.combined = json.loads(
            (PHASE6_DIR / "geographic_rankings" / "combined_geographic_forecasts.json").read_text(encoding="utf-8")
        )
        cls.areas = cls.combined["areas"]

    def test_exact_40_districts_matching_master_reference_and_india_bounds(self) -> None:
        self.assertEqual(len(self.master_by_id), 40)
        self.assertEqual(len(self.areas), 40)
        seen = set()
        for area in self.areas:
            gid = area["geographic_id"]
            self.assertNotIn(gid, seen, f"Duplicate forecast row for {gid}")
            seen.add(gid)
            self.assertIn(gid, self.master_by_id)
            ref = self.master_by_id[gid]
            self.assertEqual(area["geographic_name"], ref["geographic_name"])
            self.assertEqual(area["state"], ref["state"])
            lat = float(area["latitude"])
            lon = float(area["longitude"])
            self.assertAlmostEqual(lat, float(ref["latitude"]), places=4)
            self.assertAlmostEqual(lon, float(ref["longitude"]), places=4)
            # India bounding box verification
            self.assertTrue(6.0 <= lat <= 37.5, f"Latitude out of India bounds: {lat}")
            self.assertTrue(68.0 <= lon <= 97.5, f"Longitude out of India bounds: {lon}")
            self.assertEqual(area["coordinate_precision_level"], "district_administrative_centroid")

    def test_forecast_dates_strictly_future_relative_to_cutoff(self) -> None:
        meta = self.combined["metadata"]
        self.assertEqual(meta["forecast_cutoff_date"], "2025-12-31")
        self.assertEqual(meta["forecast_start_date"], "2026-01-01")
        self.assertEqual(meta["forecast_end_date"], "2026-01-07")
        self.assertLess(meta["forecast_cutoff_date"], meta["forecast_start_date"])
        self.assertLess(meta["forecast_start_date"], meta["forecast_end_date"])

    def test_finite_bounds_nonnegative_counts_and_nested_conformal_intervals(self) -> None:
        for area in self.areas:
            prob = float(area["predicted_probability"])
            pred = float(area["predicted_event_count"])
            lo80 = float(area["reg_conformal_80_lower"])
            hi80 = float(area["reg_conformal_80_upper"])
            lo90 = float(area["reg_conformal_90_lower"])
            hi90 = float(area["reg_conformal_90_upper"])
            th = float(area["decision_threshold"])

            self.assertTrue(math.isfinite(prob) and 0.0 <= prob <= 1.0)
            self.assertTrue(math.isfinite(pred) and pred >= 0.0)
            self.assertAlmostEqual(th, 0.42, places=4)
            expected_class = 1 if prob >= th else 0
            self.assertEqual(int(area["predicted_class"]), expected_class)
            # Nested conformal interval monotonicity
            self.assertLessEqual(lo90, lo80 + 1e-6)
            self.assertLessEqual(lo80, pred + 1e-6)
            self.assertLessEqual(pred, hi80 + 1e-6)
            self.assertLessEqual(hi80, hi90 + 1e-6)

    def test_separate_classification_and_regression_rankings_without_composite_score(self) -> None:
        for area in self.areas:
            for key in area.keys():
                self.assertNotIn("composite_risk", key.lower())
                self.assertNotIn("combined_risk_score", key.lower())

        cls_ranks = sorted(a["classification_rank"] for a in self.areas)
        reg_ranks = sorted(a["regression_rank"] for a in self.areas)
        self.assertEqual(cls_ranks, list(range(1, 41)))
        self.assertEqual(reg_ranks, list(range(1, 41)))

    def test_small_count_suppression_display_policy(self) -> None:
        suppressed_cnt = 0
        for area in self.areas:
            raw = int(area["observed_last_7d_events"])
            if 1 <= raw < 5:
                self.assertTrue(area["small_count_flag_last_7d"])
                self.assertEqual(area["observed_last_7d_display"], "<5 (suppressed)")
                suppressed_cnt += 1
        self.assertEqual(suppressed_cnt, 10)

    def test_phase6_maps_and_10_visualizations_exist(self) -> None:
        self.assertTrue((PHASE6_DIR / "maps" / "india_cybercrime_forecast_folium_map.html").exists())
        self.assertTrue((PHASE6_DIR / "maps" / "india_cybercrime_forecast_plotly_map.html").exists())
        pngs = sorted((PHASE6_DIR / "visualizations").glob("*.png"))
        self.assertEqual(len(pngs), 10)


if __name__ == "__main__":
    unittest.main()
