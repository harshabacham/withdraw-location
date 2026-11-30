"""
geographic_master_data.py — Verified District-Level Geographic Master Reference Builder
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 6)

Builds the single source of truth for all supported geographic areas (40 Indian districts
across 10 states) strictly from observed columns in processed_events_withdrawal.csv and
cleaned_events_all.csv.

INTEGRITY RULES:
- Zero fabricated coordinates: uses exact verified district centroids from processed data.
- Zero fabricated polygon boundaries: explicitly documents absence of official Census /
  Survey of India district GeoJSON/shapefile polygons.
- Clear distinction between complaint-associated / reported withdrawal geography and
  field-verified withdrawal locations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.forecasting.forecast_metadata import (
    DATA_DIR,
    DATASET_DISCLOSURE,
    GEO_DIR,
    GEOGRAPHY_DISTINCTION_NOTE,
    compute_file_sha256,
    save_json,
)


def build_geographic_master_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    wd_path = DATA_DIR / "processed" / "processed_events_withdrawal.csv"
    all_path = DATA_DIR / "interim" / "cleaned_events_all.csv"

    wd_df = pd.read_csv(wd_path, parse_dates=["event_timestamp", "complaint_reported_timestamp"])
    all_df = pd.read_csv(all_path, parse_dates=["event_timestamp", "complaint_reported_timestamp"])

    # Aggregate withdrawal-related records per (state, district)
    wd_agg = (
        wd_df.groupby(["state", "district"], as_index=False)
        .agg(
            city=("city", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
            latitude=("geo_latitude", "median"),
            longitude=("geo_longitude", "median"),
            lat_unique_count=("geo_latitude", "nunique"),
            lon_unique_count=("geo_longitude", "nunique"),
            historical_withdrawal_events=("record_ref_id", "count"),
            reported_withdrawal_loc_count=(
                "location_type",
                lambda s: int((s == "synthetic_reported_withdrawal_location").sum()),
            ),
            reported_transaction_loc_count=(
                "location_type",
                lambda s: int((s == "synthetic_reported_transaction_location").sum()),
            ),
            first_observed_date=("event_timestamp", lambda s: s.min().strftime("%Y-%m-%d")),
            last_observed_date=("event_timestamp", lambda s: s.max().strftime("%Y-%m-%d")),
        )
        .sort_values(["state", "district"])
        .reset_index(drop=True)
    )

    all_counts = (
        all_df.groupby(["state", "district"], as_index=False)
        .agg(
            historical_all_cybercrime_events=("record_ref_id", "count"),
            historical_non_withdrawal_events=(
                "is_withdrawal_related",
                lambda s: int((s == False).sum()),  # noqa: E712
            ),
        )
    )

    master = wd_agg.merge(all_counts, on=["state", "district"], how="left")

    # Deterministic, standardized geographic_id ordered alphabetically by (state, district)
    master.insert(0, "geographic_id", [f"IND_DIST_{i:03d}" for i in range(1, len(master) + 1)])
    master.insert(1, "geographic_name", master["district"])
    master.insert(2, "geographic_level", "district")
    master["country"] = "India"
    master["coordinate_precision_level"] = "district_administrative_centroid"
    master["geographic_source"] = "processed_events_withdrawal.csv (Synthetic Indian Prototype Dataset)"
    master["reported_withdrawal_loc_share"] = (
        master["reported_withdrawal_loc_count"] / master["historical_withdrawal_events"]
    ).round(4)
    master["reported_transaction_loc_share"] = (
        master["reported_transaction_loc_count"] / master["historical_withdrawal_events"]
    ).round(4)
    master["latitude"] = master["latitude"].round(6)
    master["longitude"] = master["longitude"].round(6)
    master["is_supported_forecast_area"] = True
    master["boundary_geometry_available"] = False

    # Validate strict uniqueness & coordinate sanity (India bounding box: lat 6..38, lon 68..98)
    assert master["geographic_id"].is_unique, "Duplicate geographic_id detected!"
    assert master["district"].is_unique, "Duplicate district name detected!"
    assert master["latitude"].notna().all() and master["longitude"].notna().all(), "Missing centroid coordinates!"
    assert ((master["latitude"] >= 6.0) & (master["latitude"] <= 38.0)).all(), "Latitude outside India bounds!"
    assert ((master["longitude"] >= 68.0) & (master["longitude"] <= 98.0)).all(), "Longitude outside India bounds!"
    assert int(master["lat_unique_count"].max()) == 1, "Multiple latitudes per district detected!"
    assert int(master["lon_unique_count"].max()) == 1, "Multiple longitudes per district detected!"

    # Reorder clean canonical columns
    cols = [
        "geographic_id",
        "geographic_name",
        "geographic_level",
        "country",
        "state",
        "district",
        "city",
        "latitude",
        "longitude",
        "coordinate_precision_level",
        "geographic_source",
        "boundary_geometry_available",
        "is_supported_forecast_area",
        "historical_withdrawal_events",
        "historical_non_withdrawal_events",
        "historical_all_cybercrime_events",
        "reported_withdrawal_loc_count",
        "reported_transaction_loc_count",
        "reported_withdrawal_loc_share",
        "reported_transaction_loc_share",
        "first_observed_date",
        "last_observed_date",
    ]
    master = master[cols].copy()

    # Save reference artifacts
    ref_dir = GEO_DIR / "reference"
    bnd_dir = GEO_DIR / "boundaries"
    meta_dir = GEO_DIR / "metadata"
    ref_dir.mkdir(parents=True, exist_ok=True)
    bnd_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    csv_path = ref_dir / "geographic_master_districts.csv"
    json_path = ref_dir / "geographic_master_districts.json"
    master.to_csv(csv_path, index=False)
    save_json(
        {
            "metadata": {
                "geographic_level": "district",
                "supported_areas": int(len(master)),
                "states_covered": int(master["state"].nunique()),
                "dataset_disclosure": DATASET_DISCLOSURE,
                "geography_distinction_note": GEOGRAPHY_DISTINCTION_NOTE,
            },
            "areas": master.to_dict(orient="records"),
        },
        json_path,
    )

    # Boundary status specification (explicitly transparent: NO fake polygons)
    boundary_status = {
        "boundary_polygons_available": False,
        "polygon_source": None,
        "visualization_geometry_used": "verified_district_administrative_centroids_point_markers",
        "rationale": (
            "Official Survey of India / Census of India district polygon shapefiles or GeoJSON files "
            "are not bundled in this repository. In accordance with strict anti-fabrication rules, "
            "no synthetic or approximate district boundaries were generated. Interactive maps use "
            "verified district administrative centroids with proportional circle markers and density overlays."
        ),
        "upgrade_path": (
            "When authoritative GeoJSON/Shapefile district polygons matching standardized Census/LGD "
            "district codes are provisioned in data/geographic/boundaries/, choropleth layers can join "
            "directly on (state, district) or standardized LGD district codes."
        ),
    }
    save_json(boundary_status, bnd_dir / "boundary_status.json")
    (bnd_dir / "README.md").write_text(
        "# Geographic Boundary Status — SIH26184\n\n"
        "No official Survey of India or Census of India district polygon GeoJSON/Shapefile boundaries "
        "are bundled with this prototype workspace.\n\n"
        "- **Anti-Fabrication Policy:** Synthetic or hand-drawn district polygons are strictly prohibited.\n"
        "- **Current Mapping Geometry:** Verified district administrative centroids (`latitude`, `longitude`) "
        "from `data/geographic/reference/geographic_master_districts.csv` rendered as proportional circle markers "
        "and spatial density layers in Folium and Plotly.\n"
        "- **Future Upgrade:** Place verified LGD/Census district GeoJSON polygons here and join on `(state, district)`.\n",
        encoding="utf-8",
    )

    # Geographic unit formal specification
    unit_spec = {
        "geographic_unit": "district",
        "country": "India",
        "states_count": int(master["state"].nunique()),
        "states_list": sorted(master["state"].unique().tolist()),
        "districts_count": int(len(master)),
        "coordinate_fields": ["latitude", "longitude"],
        "coordinate_precision": "district_administrative_centroid",
        "unsupported_granularities": [
            "ATM terminal / machine ID",
            "Bank branch address",
            "Street / locality / pin-code micro-grid",
            "Individual suspect or victim residence",
        ],
        "geography_semantics": {
            "complaint_geography": "State/district associated with the reported cybercrime complaint record.",
            "reported_withdrawal_geography": (
                "District centroid tagged as synthetic_reported_withdrawal_location "
                f"({int(master['reported_withdrawal_loc_count'].sum())} events, "
                f"{master['reported_withdrawal_loc_count'].sum() / master['historical_withdrawal_events'].sum() * 100:.2f}%) "
                "or synthetic_reported_transaction_location "
                f"({int(master['reported_transaction_loc_count'].sum())} events, "
                f"{master['reported_transaction_loc_count'].sum() / master['historical_withdrawal_events'].sum() * 100:.2f}%)."
            ),
            "verified_withdrawal_location": (
                "NOT PRESENT in this dataset. Verified physical withdrawal locations require bank switch logs, "
                "ATM CCTV/journal verification, and law-enforcement investigation."
            ),
        },
        "source_file_fingerprints": {
            "processed_events_withdrawal_sha256": compute_file_sha256(wd_path),
            "cleaned_events_all_sha256": compute_file_sha256(all_path),
            "geographic_master_districts_csv_sha256": compute_file_sha256(csv_path),
        },
        "data_coverage": {
            "first_observed_date": str(master["first_observed_date"].min()),
            "last_observed_date": str(master["last_observed_date"].max()),
            "min_district_withdrawal_events": int(master["historical_withdrawal_events"].min()),
            "max_district_withdrawal_events": int(master["historical_withdrawal_events"].max()),
            "total_withdrawal_events": int(master["historical_withdrawal_events"].sum()),
            "total_all_cybercrime_events": int(master["historical_all_cybercrime_events"].sum()),
        },
    }
    save_json(unit_spec, meta_dir / "geographic_unit_spec.json")
    return master, unit_spec


if __name__ == "__main__":
    df, spec = build_geographic_master_dataset()
    print(f"Built geographic master reference: {len(df)} districts across {spec['states_count']} states.")
