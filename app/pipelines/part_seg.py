"""Phase 2 implementation for /v1/label/part-seg.

Uses Florence-2 OPEN_VOCABULARY_DETECTION to find candidate parts whose labels
match the allowed Affordance vocabulary, then emits one NamedSocket per
detection (centroid of the bbox, in image-pixel local space). Returns the same
wire contract as the previous stub:

- axes: { AxisName: { tags, confidence, source } }
- sockets: [ NamedSocket ]
- provenance: { model, latency_ms }

SAM2 is intentionally NOT used here -- SAM2 requires foreground prompts
(points or boxes) to produce masks, but our endpoint receives only an image
and an allowed-tag list. Detection bboxes already give us a usable socket
position, so SAM2 would only refine the centroid by a few pixels for much
more GPU cost. If a future caller passes explicit prompts, a separate
endpoint can wire SAM2 directly.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from app.schemas.label_part_seg import (
    AxisResult,
    NamedSocket,
    PartSegRequest,
    PartSegResponse,
    Provenance,
    SocketTransform,
)

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

logger = logging.getLogger(__name__)

MODEL_ID = "florence2"
MODEL_NAME = "florence-2-base"
SOURCE = "florence2-detect"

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


def _confidence(result: dict, floor: float = 0.5) -> float:
    try:
        c = float(result.get("confidence", floor))
    except (TypeError, ValueError):
        c = floor
    return max(floor, c)


def _bbox_centroid(bbox) -> tuple[float, float]:
    """bbox is typically [x1, y1, x2, y2] in pixel coords from Florence."""
    try:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5
    except Exception:
        return 0.0, 0.0


def _match_affordance(label: str, allowed: list[str]) -> str | None:
    """Match a detection label against allowed Affordance tags using leaf-substring."""
    if not label:
        return None
    label_lower = label.lower()
    for tag in allowed:
        leaf = tag.split(".")[-1].lower()
        if not leaf:
            continue
        if leaf in label_lower or label_lower in leaf:
            return tag
    return None


def _sockets_from_detections(
    detections: list[dict],
    affordance_allowed: list[str],
    confidence: float,
    cap: int,
) -> tuple[list[NamedSocket], list[str]]:
    """Build NamedSocket list from Florence-2 detections, matched to allowed Affordance tags."""
    sockets: list[NamedSocket] = []
    matched_affordances: list[str] = []
    seen_tags: set[str] = set()

    for i, det in enumerate(detections):
        label = str(det.get("label", "") or "")
        bbox = det.get("bbox", [])
        if not bbox:
            continue
        affordance = _match_affordance(label, affordance_allowed)
        if affordance is None:
            continue
        cx, cy = _bbox_centroid(bbox)
        socket_name = f"Socket_{label.replace(' ', '_')}_{i}" if label else f"Socket_{i}"
        sockets.append(
            NamedSocket(
                name=socket_name,
                transform=SocketTransform(x=cx, y=cy, z=0.0),
                affordance_tag=affordance,
                confidence=confidence,
            )
        )
        if affordance not in seen_tags:
            matched_affordances.append(affordance)
            seen_tags.add(affordance)
        if len(sockets) >= max(cap, 8):
            break

    return sockets, matched_affordances


async def run_part_seg(
    req: PartSegRequest, manager: VisionModelManager
) -> PartSegResponse:
    """Florence-2-detection-backed part segmentation + sockets."""
    start = time.perf_counter()

    try:
        img = _decode_image(req.image_b64)
    except Exception:
        logger.exception("Failed to decode image for part-seg")
        return PartSegResponse(
            axes={},
            sockets=[],
            provenance=Provenance(
                model="invalid-image",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    tax_tags = req.allowed_tags.get("Taxonomy", [])
    mat_tags = req.allowed_tags.get("Material", [])
    fn_tags = req.allowed_tags.get("Function", [])
    affordance_tags = req.allowed_tags.get("Affordance", [])

    # Florence's classify_image runs both DETAILED_CAPTION and OPEN_VOCAB_DETECTION,
    # populating `detections`. We feed Affordance leaf names as taxonomy_tags so
    # they end up as detection prompts.
    detection_terms = list(tax_tags)
    for tag in affordance_tags:
        leaf = tag.split(".")[-1]
        if leaf and leaf not in detection_terms:
            detection_terms.append(leaf)

    try:
        result = await manager.classify_image(
            model_id=MODEL_ID,
            image=img,
            taxonomy_tags=detection_terms or None,
            taxonomy_materials=mat_tags or None,
            taxonomy_functions=fn_tags or None,
            query="Identify parts of the object and what each part is used for.",
        )
    except Exception:
        logger.exception("Florence-2 classify_image failed for part-seg")
        return PartSegResponse(
            axes={},
            sockets=[],
            provenance=Provenance(
                model="error",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    if "error" in result:
        logger.warning("part-seg: model unavailable: %s", result.get("error"))
        return PartSegResponse(
            axes={},
            sockets=[],
            provenance=Provenance(
                model="unavailable",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    cap = max(1, req.max_tags_per_axis)
    conf = _confidence(result)
    detections = result.get("detections", []) or []

    axes: dict[str, AxisResult] = {}
    for axis_name, allowed in req.allowed_tags.items():
        if not allowed:
            continue
        if axis_name == "Affordance":
            continue  # filled from detections below
        key = _AXIS_KEYS.get(axis_name)
        if not key:
            continue
        chosen = _pick(result.get(key, []) or [], allowed, cap)
        if chosen:
            axes[axis_name] = AxisResult(
                tags=chosen, confidence=conf, source=MODEL_ID
            )

    sockets, matched_affordances = _sockets_from_detections(
        detections, affordance_tags, conf, cap
    )
    if "Affordance" in req.allowed_tags and matched_affordances:
        axes["Affordance"] = AxisResult(
            tags=matched_affordances[:cap],
            confidence=conf,
            source=SOURCE,
        )

    return PartSegResponse(
        axes=axes,
        sockets=sockets,
        provenance=Provenance(
            model=MODEL_NAME,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        ),
    )
