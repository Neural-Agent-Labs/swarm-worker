"""Depth estimation API endpoints.

POST /api/depth/estimate  -- run DepthAnythingV2 on a single image
GET  /api/depth/status    -- check if the depth model is loaded

All GPU operations go through SmartQueue for model-affinity scheduling.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.photo3d.depth_manager import DepthManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class DepthEstimateRequest(BaseModel):
    """Request payload for depth estimation."""

    image: str  # base64-encoded PNG/JPEG (no data: URI prefix)
    bit_depth: Literal[8, 16] = Field(
        16, description="PNG bit depth: 16 for shader precision, 8 for smaller payload"
    )
    input_size: int = Field(
        518, ge=252, le=1022, description="Model input resolution (must be multiple of 14)"
    )


class DepthEstimateResponse(BaseModel):
    """Response with depth map."""

    depth_png: str  # base64-encoded grayscale PNG (8 or 16 bit)
    bit_depth: int
    width: int
    height: int
    depth_min: float  # raw model min (before normalization)
    depth_max: float  # raw model max (before normalization)
    model: str
    processing_time: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_depth_manager(request: Request) -> DepthManager:
    """Extract DepthManager from app state or raise 503."""
    mgr = getattr(request.app.state, "depth_manager", None)
    if mgr is None:
        raise HTTPException(503, "Depth estimation not configured")
    return mgr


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


def _encode_depth_png(depth: np.ndarray, bit_depth: int) -> str:
    """Normalize depth to [0, 1] and encode as 8-bit or 16-bit grayscale PNG.

    Returns base64-encoded PNG string.
    """
    d_min = float(depth.min())
    d_max = float(depth.max())
    if d_max - d_min < 1e-8:
        normalized = np.zeros_like(depth, dtype=np.float32)
    else:
        normalized = (depth - d_min) / (d_max - d_min)

    if bit_depth == 16:
        arr = (normalized * 65535.0).clip(0, 65535).astype(np.uint16)
        img = Image.fromarray(arr, mode="I;16")
    else:
        arr = (normalized * 255.0).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/estimate", response_model=DepthEstimateResponse)
async def depth_estimate(request: Request, body: DepthEstimateRequest):
    """Estimate depth for a single image using DepthAnythingV2.

    Returns a normalized grayscale PNG depth map (16-bit by default for
    shader-grade precision). Depth is affine-invariant relative — near = 0,
    far = 1 (or vice-versa depending on model convention; DepthAnythingV2
    returns higher values for closer objects).

    Submits to SmartQueue under the DEPTH task category (light, can coexist
    with other light workloads).
    """
    mgr = _get_depth_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)

    # Round input_size to nearest multiple of 14 (DINOv2 requirement)
    input_size = max(252, (body.input_size // 14) * 14)

    async def _execute() -> DepthEstimateResponse:
        await mgr.ensure_loaded()
        result = mgr.estimate(image=image, input_size=input_size)
        depth_png = _encode_depth_png(result["depth"], bit_depth=body.bit_depth)
        return DepthEstimateResponse(
            depth_png=depth_png,
            bit_depth=body.bit_depth,
            width=result["width"],
            height=result["height"],
            depth_min=result["depth_min"],
            depth_max=result["depth_max"],
            model=mgr.model_id,
            processing_time=round(result["processing_time"], 3),
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.DEPTH,
        model_key=f"depth:{mgr.model_id}",
    )


@router.get("/status")
async def depth_status(request: Request):
    """Check depth model status."""
    mgr = getattr(request.app.state, "depth_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}

    return {
        "available": mgr.is_loaded,
        "status": "loaded" if mgr.is_loaded else "not_loaded",
        "model": mgr.model_id,
        "variant": mgr.variant,
    }
