"""Phase 2 implementation for /v1/label/rich-vision.

Calls Molmo2-4B (via VisionModelManager.classify_image) and constrains the
returned per-axis labels to the supplied allowed-tag vocabulary. Same wire
contract as whole-mesh.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from app.schemas.label_rich_vision import (
    AxisResult,
    Provenance,
    RichVisionRequest,
    RichVisionResponse,
)

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

logger = logging.getLogger(__name__)

MODEL_ID = "molmo2-4b"
MODEL_NAME = "molmo2-4b"

# Axis name -> (manager-result-key, fallback for unknown axes)
_AXIS_KEYS = {
    "Taxonomy": "matched_categories",
    "Material": "matched_materials",
    "Function": "matched_functions",
}


def _decode_image(b64: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _pick(values: list[str], allowed: list[str], cap: int) -> list[str]:
    chosen: list[str] = []
    seen: set[str] = set()
    for tag in values or []:
        if tag in allowed and tag not in seen:
            chosen.append(tag)
            seen.add(tag)
            if len(chosen) >= cap:
                break
    return chosen


def _match_against_caption(caption: str, allowed: list[str], cap: int) -> list[str]:
    """Fallback matcher: a tag matches if its leaf (last segment) appears in caption."""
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


def _confidence(result: dict, floor: float = 0.5) -> float:
    try:
        c = float(result.get("confidence", floor))
    except (TypeError, ValueError):
        c = floor
    return max(floor, c)


async def run_rich_vision(
    req: RichVisionRequest, manager: VisionModelManager
) -> RichVisionResponse:
    """Molmo2-4B-backed taxonomy-constrained classification."""
    start = time.perf_counter()

    try:
        img = _decode_image(req.image_b64)
    except Exception:
        logger.exception("Failed to decode image for rich-vision")
        return RichVisionResponse(
            axes={},
            provenance=Provenance(
                model="invalid-image",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    tax_tags = req.allowed_tags.get("Taxonomy", [])
    mat_tags = req.allowed_tags.get("Material", [])
    fn_tags = req.allowed_tags.get("Function", [])

    try:
        result = await manager.classify_image(
            model_id=MODEL_ID,
            image=img,
            taxonomy_tags=tax_tags or None,
            taxonomy_materials=mat_tags or None,
            taxonomy_functions=fn_tags or None,
            query=(
                "What is this object used for? "
                "What materials is it made of? "
                "What category does it belong to?"
            ),
        )
    except Exception:
        logger.exception("Molmo2-4B classify_image failed")
        return RichVisionResponse(
            axes={},
            provenance=Provenance(
                model="error",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    if "error" in result:
        logger.warning("rich-vision: model unavailable: %s", result.get("error"))
        return RichVisionResponse(
            axes={},
            provenance=Provenance(
                model="unavailable",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    cap = max(1, req.max_tags_per_axis)
    conf = _confidence(result)
    caption = str(result.get("caption", "") or "")

    axes: dict[str, AxisResult] = {}
    for axis_name, allowed in req.allowed_tags.items():
        if not allowed:
            continue
        key = _AXIS_KEYS.get(axis_name)
        if key:
            chosen = _pick(result.get(key, []) or [], allowed, cap)
        else:
            chosen = []
        # Fallback: substring-match the caption against allowed leaf names
        if not chosen:
            chosen = _match_against_caption(caption, allowed, cap)
        if chosen:
            axes[axis_name] = AxisResult(
                tags=chosen,
                confidence=conf,
                source=MODEL_NAME,
            )

    return RichVisionResponse(
        axes=axes,
        provenance=Provenance(
            model=MODEL_NAME,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        ),
    )
