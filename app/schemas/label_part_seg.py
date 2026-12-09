"""Pydantic schemas for the /v1/label/part-seg endpoint.

Phase 2 of the auto-tagging cascade: a part-segmentation pass that extends
the rich-vision contract with a `sockets` array describing per-part
attachment points (SAM2 mask centroids in the real implementation).

The wire contract mirrors UE-side FUWBackendContract::ParseResponse:
- top-level `axes` (axis name -> {tags, confidence, source})
- top-level `provenance` (nested `model` + `latency_ms`)
- top-level `sockets` (named attachment points with transform + affordance tag)
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class PartSegRequest(BaseModel):
    """POST body for /v1/label/part-seg.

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


class SocketTransform(BaseModel):
    """Local-space transform for a named socket (UE coordinate convention)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


class NamedSocket(BaseModel):
    """An attachment point exposed by the part-segmentation pass."""

    name: str
    transform: SocketTransform
    affordance_tag: str
    confidence: float


class Provenance(BaseModel):
    """Where this result came from — model id + wall-clock latency."""

    model: str
    latency_ms: float


class PartSegResponse(BaseModel):
    """Response body for /v1/label/part-seg."""

    axes: dict[str, AxisResult]
    sockets: list[NamedSocket] = []
    provenance: Provenance
