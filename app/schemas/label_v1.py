"""Pydantic schemas for the /v1/label/whole-mesh endpoint.

These mirror the wire contract that UE-side FUWBackendContract::ParseResponse
expects, so the schema-enforcement round-trip can be validated end-to-end
without GPU inference (Phase 1 stub) or with real model output (Phase 2).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class StageConfig(BaseModel):
    """Per-stage knobs sent by UE orchestrator."""

    min_confidence: float = 0.5
    max_tags_per_axis: int = 3
    timeout_ms: int = 5000


class LabelRequest(BaseModel):
    """POST body for /v1/label/whole-mesh.

    image_b64 is required (min_length=1) so omitting it surfaces as 422
    Unprocessable Entity rather than passing an empty string downstream.
    """

    image_b64: str = Field(min_length=1)
    views: list[str] = []
    asset_hash: str = ""
    allowed_tags: dict[str, list[str]] = {}
    stage_config: StageConfig = StageConfig()


class AxisResult(BaseModel):
    """Classification result for a single taxonomy axis."""

    tags: list[str]
    confidence: float
    source: str


class Provenance(BaseModel):
    """Where this result came from — model id + wall-clock latency."""

    model: str
    latency_ms: float


class LabelResponse(BaseModel):
    """Response body for /v1/label/whole-mesh."""

    axes: dict[str, AxisResult]
    provenance: Provenance
