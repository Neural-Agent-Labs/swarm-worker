"""Phase 2 implementation for /v1/label/scene-graph.

Uses Florence-2 DETAILED_CAPTION to produce a free-form scene description,
then substring-matches each axis's allowed-tag leaves against the caption to
populate the `axes` map. Same wire contract as the previous stub:

- axes: { AxisName: { tags, confidence, source } }
- room_caption: str
- provenance: { model, latency_ms }

`image_b64` is optional here. When empty, we return a valid envelope with
empty axes / empty caption so callers can pre-warm the contract.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from app.schemas.label_scene_graph import (
    AxisResult,
    Provenance,
    SceneGraphRequest,
    SceneGraphResponse,
)

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

logger = logging.getLogger(__name__)

MODEL_ID = "florence2"
MODEL_NAME = "florence-2-base"
SOURCE = "florence2-caption"


def _decode_image(b64: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _match_caption(caption: str, allowed: list[str], cap: int) -> list[str]:
    """Substring-match each tag's leaf segment against caption (lowercase)."""
    if not caption or not allowed:
        return []
    caption_lower = caption.lower()
    chosen: list[str] = []
    for tag in allowed:
        leaf = tag.split(".")[-1].lower()
        if leaf and leaf in caption_lower:
            chosen.append(tag)
            if len(chosen) >= cap:
                break
    return chosen


async def run_scene_graph(
    req: SceneGraphRequest, manager: VisionModelManager
) -> SceneGraphResponse:
    """Florence-2 detailed-caption-backed scene classification."""
    start = time.perf_counter()

    # Tolerate empty image -- pre-warm path
    if not req.image_b64:
        return SceneGraphResponse(
            axes={},
            room_caption="",
            provenance=Provenance(
                model=MODEL_NAME,
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    try:
        img = _decode_image(req.image_b64)
    except Exception:
        logger.exception("Failed to decode image for scene-graph")
        return SceneGraphResponse(
            axes={},
            room_caption="",
            provenance=Provenance(
                model="invalid-image",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    try:
        result = await manager.classify_image(
            model_id=MODEL_ID,
            image=img,
            query=(
                "Describe the scene in detail. "
                "What kind of room or environment is this?"
            ),
        )
    except Exception:
        logger.exception("Florence-2 classify_image failed for scene-graph")
        return SceneGraphResponse(
            axes={},
            room_caption="",
            provenance=Provenance(
                model="error",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    if "error" in result:
        logger.warning("scene-graph: model unavailable: %s", result.get("error"))
        return SceneGraphResponse(
            axes={},
            room_caption="",
            provenance=Provenance(
                model="unavailable",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    caption = str(result.get("caption", "") or "")
    cap = max(1, req.max_tags_per_axis)

    axes: dict[str, AxisResult] = {}
    for axis_name, allowed in req.allowed_tags.items():
        if not allowed:
            continue
        chosen = _match_caption(caption, allowed, cap)
        if chosen:
            axes[axis_name] = AxisResult(
                tags=chosen,
                confidence=0.7,
                source=SOURCE,
            )

    return SceneGraphResponse(
        axes=axes,
        room_caption=caption,
        provenance=Provenance(
            model=MODEL_NAME,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        ),
    )
