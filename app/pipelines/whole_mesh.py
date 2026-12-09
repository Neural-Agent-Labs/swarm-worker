"""Phase 2 implementation for /v1/label/whole-mesh.

Calls Florence-2 (via VisionModelManager.classify_image) and constrains the
returned categories / materials / functions to the supplied allowed-tag
vocabulary so the response always satisfies the UE wire contract.

The wire contract (FUWBackendContract::ParseResponse on the UE side) is:
- axes: { AxisName: { tags, confidence, source } }
- provenance: { model, latency_ms }
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from app.schemas.label_v1 import AxisResult, LabelRequest, LabelResponse, Provenance

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

logger = logging.getLogger(__name__)

MODEL_ID = "florence2"
MODEL_NAME = "florence-2-base"


def _decode_image(b64: str):
    """Decode a base64 PNG/JPEG into a PIL Image (RGB)."""
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _pick(result: dict, key: str, allowed: list[str], cap: int) -> list[str]:
    """Filter Florence-2 result list to those in `allowed`, deduped, capped."""
    raw = result.get(key, []) or []
    chosen: list[str] = []
    seen: set[str] = set()
    for tag in raw:
        if tag in allowed and tag not in seen:
            chosen.append(tag)
            seen.add(tag)
            if len(chosen) >= cap:
                break
    return chosen


def _confidence(result: dict, floor: float = 0.5) -> float:
    """Get model confidence with a floor for real detections."""
    try:
        c = float(result.get("confidence", floor))
    except (TypeError, ValueError):
        c = floor
    return max(floor, c)


async def classify_whole_mesh(
    req: LabelRequest, manager: VisionModelManager
) -> LabelResponse:
    """Florence-2-backed taxonomy-constrained classification."""
    start = time.perf_counter()

    try:
        img = _decode_image(req.image_b64)
    except Exception:
        logger.exception("Failed to decode image for whole-mesh")
        return LabelResponse(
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
            query="Identify the object's category, material, and function.",
        )
    except Exception:
        logger.exception("Florence-2 classify_image failed")
        return LabelResponse(
            axes={},
            provenance=Provenance(
                model="error",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    # Manager returns {"error": "..."} when the model isn't loaded / available.
    if "error" in result:
        logger.warning("whole-mesh: model unavailable: %s", result.get("error"))
        return LabelResponse(
            axes={},
            provenance=Provenance(
                model="unavailable",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    cap = max(1, req.stage_config.max_tags_per_axis)
    conf = _confidence(result)

    axes: dict[str, AxisResult] = {}

    if "Taxonomy" in req.allowed_tags:
        chosen = _pick(result, "matched_categories", tax_tags, cap)
        if chosen:
            axes["Taxonomy"] = AxisResult(tags=chosen, confidence=conf, source=MODEL_ID)

    if "Material" in req.allowed_tags:
        chosen = _pick(result, "matched_materials", mat_tags, cap)
        if chosen:
            axes["Material"] = AxisResult(tags=chosen, confidence=conf, source=MODEL_ID)

    if "Function" in req.allowed_tags:
        chosen = _pick(result, "matched_functions", fn_tags, cap)
        if chosen:
            axes["Function"] = AxisResult(tags=chosen, confidence=conf, source=MODEL_ID)

    return LabelResponse(
        axes=axes,
        provenance=Provenance(
            model=MODEL_NAME,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        ),
    )
