"""
schemas.py — Strict Pydantic Request Validation Schemas (Phase 7 Backend)
SIH 2026 (SIH26184) — Cybercrime Cash-Withdrawal Location Forecasting
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


GEO_ID_PATTERN = re.compile(r"^(ALL|IND_DIST_\d{3})$")
REPORT_ID_PATTERN = re.compile(r"^RPT-SIH26184-[A-Z0-9_-]{4,64}$")


class ReportGenerateRequest(BaseModel):
    geographic_id: str = Field(
        default="ALL",
        description="Target geographic area ID ('ALL' for national summary or 'IND_DIST_001'..'IND_DIST_040').",
    )
    start_date: date = Field(
        default=date(2024, 1, 1),
        description="Historical analysis start date (YYYY-MM-DD).",
    )
    end_date: date = Field(
        default=date(2025, 12, 31),
        description="Historical analysis end date (YYYY-MM-DD).",
    )
    report_type: Literal["historical", "forecast", "comprehensive"] = Field(
        default="comprehensive",
        description="Report scope: 'historical', 'forecast', or 'comprehensive'.",
    )
    include_visualizations: bool = Field(
        default=True,
        description="Embed verified Phase 6 visualization charts when available on disk.",
    )

    @field_validator("geographic_id")
    @classmethod
    def validate_geographic_id(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not GEO_ID_PATTERN.match(cleaned):
            raise ValueError("geographic_id must be 'ALL' or a valid district ID (e.g., IND_DIST_013).")
        return cleaned

    @model_validator(mode="after")
    def validate_date_order(self) -> "ReportGenerateRequest":
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date.")
        if self.start_date < date(2020, 1, 1) or self.end_date > date(2030, 12, 31):
            raise ValueError("Date range is outside supported analytical bounds (2020-01-01 to 2030-12-31).")
        return self


class ReportMetadata(BaseModel):
    report_id: str
    filename: str
    generated_at_utc: str
    geographic_id: str
    geographic_name: str
    report_type: str
    start_date: str
    end_date: str
    size_bytes: int
    download_url: str
    includes_charts: bool
    note: Optional[str] = None
