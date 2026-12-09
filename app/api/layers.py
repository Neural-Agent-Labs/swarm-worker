"""Layer decomposition API endpoints.

POST /api/layers/decompose  -- decompose an image into layers
GET  /api/layers/status     -- check layer decomposition model status

All GPU operations go through SmartQueue for model-affinity scheduling.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from PIL import Image

from app.models.schemas import (
    LayerDecomposeRequest,
    LayerDecomposeResponse,
)
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.qwen_layered.manager import QwenLayeredManager
    from app.seethrough.manager import SeeThroughManager
    from app.segment.manager import SegmentManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_seethrough_manager(request: Request) -> SeeThroughManager:
    """Extract SeeThroughManager from app state or raise 503."""
    mgr = getattr(request.app.state, "seethrough_manager", None)
    if mgr is None:
        raise HTTPException(503, "Layer decomposition not configured")
    return mgr


def _get_segment_manager(request: Request) -> SegmentManager | None:
    """Extract SegmentManager from app state (optional, for sam2 strategy)."""
    return getattr(request.app.state, "segment_manager", None)


def _get_qwen_layered_manager(request: Request) -> QwenLayeredManager | None:
    """Extract QwenLayeredManager from app state (optional, for qwen_layered strategy)."""
    return getattr(request.app.state, "qwen_layered_manager", None)


def _get_smart_queue(request: Request) -> SmartQueue:
    """Extract SmartQueue from app state or raise 503."""
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


def _decode_image(b64: str) -> Image.Image:
    """Decode a base64 string to an RGB PIL Image."""
    try:
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/decompose", response_model=LayerDecomposeResponse)
async def layer_decompose(request: Request, body: LayerDecomposeRequest):
    """Decompose an image into semantic layers.

    Supports multiple strategies:
    - "auto": Tries seethrough first, falls back to sam2
    - "seethrough": Full LayerDiffuse pipeline (stub by default)
    - "sam2": Uses SAM 2 auto-segmentation

    Submits to SmartQueue — uses VISION category for sam2, INPAINT for seethrough.
    """
    queue = _get_smart_queue(request)
    image = _decode_image(body.image)
    strategy = body.strategy

    # qwen_layered: route to dedicated manager. Uses INPAINT category since it's
    # a diffusion generation (heavy VRAM, model-affinity scheduling matters).
    if strategy == "qwen_layered":
        qwen_mgr = _get_qwen_layered_manager(request)
        if qwen_mgr is None:
            raise HTTPException(503, "qwen_layered strategy not configured on this service")

        async def _execute_qwen() -> LayerDecomposeResponse:
            await qwen_mgr.ensure_loaded()
            result = await qwen_mgr.decompose(
                image=image,
                num_layers=body.num_layers,
                guidance_scale=body.guidance_scale,
                num_inference_steps=body.num_inference_steps,
                seed=body.seed,
                prompt=body.prompt,
            )
            return LayerDecomposeResponse(
                layers=result["layers"],
                processing_time=round(result["processing_time"], 3),
                strategy_used=result["strategy_used"],
                model_id=result.get("model_id", qwen_mgr.model_id),
            )

        return await queue.submit(
            _execute_qwen,
            category=TaskCategory.INPAINT,
            model_key=f"qwen_layered:{qwen_mgr.model_id}",
        )

    # Existing strategies: seethrough / sam2 / auto via SeeThroughManager.
    mgr = _get_seethrough_manager(request)
    segment_mgr = _get_segment_manager(request)

    if strategy == "sam2":
        category = TaskCategory.SAM2
        model_key = "segment:sam2"
    else:
        category = TaskCategory.VISION
        model_key = f"seethrough:{mgr.model_id}"

    async def _execute() -> LayerDecomposeResponse:
        await mgr.ensure_loaded()
        result = await mgr.decompose(
            image=image,
            strategy=strategy,
            segment_manager=segment_mgr,
        )
        return LayerDecomposeResponse(
            layers=result["layers"],
            processing_time=round(result["processing_time"], 3),
            strategy_used=result["strategy_used"],
            model_id=mgr.model_id,
        )

    return await queue.submit(
        _execute,
        category=category,
        model_key=model_key,
    )


@router.get("/status")
async def layers_status(request: Request):
    """Check layer decomposition model status."""
    mgr = getattr(request.app.state, "seethrough_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}

    return mgr.get_status()
