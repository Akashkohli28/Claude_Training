"""Pydantic v2 schemas for the Triage Agent."""
from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PROTOCOL_RE = re.compile(r"^PRT-\d{3}$")
LOT_RE = re.compile(r"^LOT-\d{4}-\d{3}$")
AREAS = {"oncology", "cardiology", "immunology", "general", "manufacturing", "medical affairs", "regulatory affairs"}
DOC_TYPES = {"protocol", "sop", "batch_log", "safety_log"}


class Route(str, Enum):
    DIRECT_GREETING = "DIRECT_GREETING"
    RAG_PROTOCOL_LOOKUP = "RAG_PROTOCOL_LOOKUP"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    CLINICAL_BOUNDARY_BLOCK = "CLINICAL_BOUNDARY_BLOCK"


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_id: str | None = None
    batch_lot: str | None = None
    therapeutic_area: str | None = None
    doc_type: str | None = None

    @field_validator("protocol_id", "batch_lot", mode="before")
    @classmethod
    def _upper(cls, v):
        return v.strip().upper() if isinstance(v, str) and v.strip() else None

    @field_validator("therapeutic_area", "doc_type", mode="before")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if isinstance(v, str) and v.strip() else None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v}


class LLMTriageOutput(BaseModel):
    """Strict schema the triage LLM must return."""
    model_config = ConfigDict(extra="forbid")

    route: Route
    reason: str = ""
    filters: Filters = Field(default_factory=Filters)
    missing_identifiers: list[str] = Field(default_factory=list)


class TriageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    reason: str = ""
    filters: Filters = Field(default_factory=Filters)
    missing: list[str] = Field(default_factory=list)
    source: Literal["guard", "llm", "rules"] = "rules"
