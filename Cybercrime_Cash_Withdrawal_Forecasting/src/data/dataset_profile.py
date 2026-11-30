"""
dataset_profile.py — End-to-End Dataset Profile Report Exporter
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting (Phase 2)

Combines structural inspection, data quality checks, and geographic inspection into
a unified JSON + Markdown profile report without altering raw datasets.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.data.data_quality import assess_data_quality
from src.data.geographic_inspection import inspect_geography
from src.data.inspect_dataset import create_safe_preview, inspect_structure, load_dataset


def build_full_profile(
    input_path: str | Path,
    dataset_label: str,
    provenance_type: str = "unspecified",
    date_col: Optional[str] = None,
    amount_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Run structure, quality, and geographic audits on a dataset and return a unified profile."""
    df, load_meta = load_dataset(input_path)
    structure = inspect_structure(df, load_meta)
    quality = assess_data_quality(df, date_col=date_col, amount_col=amount_col)
    geography = inspect_geography(df)

    sens_cols = list(structure["sensitive_columns_flagged"].keys())
    head_preview = create_safe_preview(df, sens_cols, n=5, mode="head").astype(object).fillna("NULL").astype(str).to_dict(orient="records")
    tail_preview = create_safe_preview(df, sens_cols, n=5, mode="tail").astype(object).fillna("NULL").astype(str).to_dict(orient="records")
    sample_preview = create_safe_preview(df, sens_cols, n=5, mode="sample").astype(object).fillna("NULL").astype(str).to_dict(orient="records")

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_label": dataset_label,
        "provenance_type": provenance_type,
        "structure": structure,
        "quality": quality,
        "geography": geography,
        "safe_previews": {
            "head_5": head_preview,
            "tail_5": tail_preview,
            "random_sample_5": sample_preview,
        },
    }


def render_profile_markdown(profile: Dict[str, Any]) -> str:
    """Render a concise human-readable Markdown profile summary."""
    st = profile["structure"]
    ql = profile["quality"]
    geo = profile["geography"]

    lines = [
        f"# Dataset Profile Report: {profile['dataset_label']}",
        "",
        f"- **Generated (UTC):** `{profile['generated_at_utc']}`",
        f"- **Provenance Type:** `{profile['provenance_type']}`",
        f"- **Source File:** `{st['load_metadata'].get('file_name')}`",
        f"- **Format / Encoding:** `{st['load_metadata'].get('file_format')}` / `{st['load_metadata'].get('encoding')}`",
        f"- **Shape:** `{st['shape']['rows']:,}` rows × `{st['shape']['columns']}` columns",
        f"- **Memory Usage:** `{st['memory_usage_mb']} MB`",
        f"- **Exact Duplicate Rows:** `{st['exact_duplicate_rows']:,}` ({st['exact_duplicate_pct']}%)",
        "",
        "## Column Missingness & Types",
        "",
        "| Column | Dtype | Missing Count | Missing % | Unique Values |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    for col in st["columns"]:
        dtype = st["dtypes"][col]
        miss_c = st["missing_values"][col]["count"]
        miss_p = st["missing_values"][col]["pct"]
        if col in st["categorical_summary"]:
            uniq = st["categorical_summary"][col]["unique_count"]
        elif col in st["numeric_summary"]:
            uniq = "numeric"
        else:
            uniq = "—"
        lines.append(f"| `{col}` | `{dtype}` | {miss_c:,} | {miss_p:.2f}% | {uniq} |")

    lines.extend([
        "",
        "## Date Coverage",
        "",
    ])
    if st["date_coverage"]:
        for dcol, dinfo in st["date_coverage"].items():
            lines.append(f"- **`{dcol}`**: {json.dumps(dinfo)}")
    else:
        lines.append("- No parseable datetime columns detected.")

    lines.extend([
        "",
        "## Geographic Summary",
        "",
        f"- **Detected Geographic Columns:** `{geo['detected_geo_columns']}`",
        f"- **Finest Reliable Granularity Assessment:** `{geo['finest_granularity_candidate']}`",
        "",
        "## Privacy & Sensitive Field Scan",
        "",
    ])
    if st["sensitive_columns_flagged"]:
        for scol, sinfo in st["sensitive_columns_flagged"].items():
            lines.append(f"- **`{scol}`**: categories={sinfo['name_categories']}, sample_matches={sinfo['value_pattern_matches_in_sample']}")
    else:
        lines.append("- No PII / direct identifier columns detected by automated scan.")

    lines.extend([
        "",
        "## Key Data Quality Highlights",
        "",
        f"- **Excessive Missingness (>20%):** `{ql['missing_analysis']['columns_above_20pct']}`",
        f"- **Formatting Inconsistencies Detected:** `{list(ql['formatting_issues'].keys())}`",
        f"- **Invalid Value Flags:** `{ql['invalid_values']}`",
    ])
    return "\n".join(lines) + "\n"


def export_profile(
    profile: Dict[str, Any],
    output_dir: str | Path,
    stem: str,
) -> Dict[str, str]:
    """Write JSON and Markdown profile artifacts to disk."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{stem}_profile.json"
    md_path = out_dir / f"{stem}_profile.md"

    json_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    md_path.write_text(render_profile_markdown(profile), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full JSON and Markdown dataset profile.")
    parser.add_argument("--input", required=True, help="Input CSV/Excel dataset path")
    parser.add_argument("--label", required=True, help="Human-readable dataset label")
    parser.add_argument("--provenance", default="unspecified", help="e.g., real_aggregate, real_open_crime, synthetic_prototype")
    parser.add_argument("--date-col", default=None, help="Primary event date column name")
    parser.add_argument("--amount-col", default=None, help="Primary transaction amount column name")
    parser.add_argument("--output-dir", required=True, help="Directory to export profile reports")
    parser.add_argument("--stem", required=True, help="Output filename stem")
    args = parser.parse_args()

    profile = build_full_profile(
        input_path=args.input,
        dataset_label=args.label,
        provenance_type=args.provenance,
        date_col=args.date_col,
        amount_col=args.amount_col,
    )
    paths = export_profile(profile, args.output_dir, args.stem)
    print(f"Exported profile JSON: {paths['json']}")
    print(f"Exported profile Markdown: {paths['markdown']}")


if __name__ == "__main__":
    main()
