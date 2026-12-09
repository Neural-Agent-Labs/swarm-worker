"""Pydantic schemas for the /v1/label/rich-vision endpoint.

Phase 2 of the auto-tagging cascade: a vision-model-backed labelling pass
that takes a captured image (single or multi-view), the asset hash for
caching/dedup, and a per-axis allowed-tag vocabulary, and returns
taxonomy-constrained classifications with provenance.

The wire contract mirrors UE-side FUWBackendContract::ParseResponse:
- top-level `axes` (axis name -> {tags, confidence, source})
- top-level `provenance` (nested `model` + `latency_ms`)
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class RichVisionRequest(BaseModel):
    """POST body for /v1/label/rich-vision.

    image_b64 is required (min_length=1) so omitting it surfaces as 422
    Unprocessable Entity rather than passing an empty string downstream.
    """

    image_b64: str = Field(min_length=1)
    views: list[str] = []
    asset_hash: str
    allowed_tags: dict[str, list[str]]
    min_confidence: float = 0.5
    max_tags_per_axis: int = 3
    timeout_ms: int = 5000


class AxisResult(BaseModel):
    """Classification result for a single taxonomy axis."""

    tags: list[str]
    confidence: float
    source: str


class Provenance(BaseModel):
    """Where this result came from — model id + wall-clock latency."""

    model: str
    latency_ms: float


class RichVisionResponse(BaseModel):
    """Response body for /v1/label/rich-vision."""

    axes: dict[str, AxisResult]
    provenance: Provenance
