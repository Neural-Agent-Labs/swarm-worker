"""Pydantic schemas for the /v1/label/scene-graph endpoint.

Phase 2 of the auto-tagging cascade: a scene-graph pass that classifies an
overview render along the standard taxonomy axes AND emits a free-form
`room_caption` describing the scene as a whole (e.g., "kitchen with island",
"outdoor courtyard at dusk"). The caption is consumed by the AI Editor for
high-level scene grounding and by downstream search/index pipelines.

The wire contract mirrors UE-side FUWBackendContract::ParseResponse:
- top-level `axes` (axis name -> {tags, confidence, source})
- top-level `room_caption` (free-form scene description)
- top-level `provenance` (nested `model` + `latency_ms`)

Unlike rich-vision and part-seg, `image_b64` defaults to an empty string here
(no min_length=1 guard) because scene-graph is often called from the AI Editor
before the overview render has been captured -- the stub must be tolerant of
that case so callers can pre-warm the contract without a real image.
"""
from __future__ import annotations

from pydantic import BaseModel


class SceneGraphRequest(BaseModel):
    """POST body for /v1/label/scene-graph.

    image_b64 has a default of "" (no min_length validator) because the
    scene-graph endpoint may be called with an overview render that has not
    yet been captured. Empty is tolerated and downstream stubs treat it as
    "use allowed-vocabulary heuristics only".
    """

    image_b64: str = ""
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
    """Where this result came from -- model id + wall-clock latency."""

    model: str
    latency_ms: float


class SceneGraphResponse(BaseModel):
    """Response body for /v1/label/scene-graph."""

    axes: dict[str, AxisResult]
    room_caption: str
    provenance: Provenance
