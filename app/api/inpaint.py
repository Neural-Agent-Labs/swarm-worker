"""Inpainting API endpoints.

POST /api/inpaint/fill  -- run SD-XL inpainting on a masked image
POST /api/inpaint/batch -- batch inpaint multiple images in one GPU lock
GET  /api/inpaint/status -- check if the inpaint model is loaded

All GPU operations go through the SmartQueue for unified model-affinity
scheduling (replaces the old standalone _inpaint_gpu_lock).
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.inpaint.pipeline import InpaintPipelineManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class InpaintRequest(BaseModel):
    """Request payload for inpainting."""

    image: str  # base64-encoded PNG/JPEG (raw, no data: URI prefix)
    mask: str  # base64-encoded mask (white = inpaint region)
    prompt: str = ""
    negative_prompt: str = ""
    num_inference_steps: int = Field(25, ge=1, le=100)
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0)
    width: int | None = Field(None, ge=64, le=2048)
    height: int | None = Field(None, ge=64, le=2048)
    seed: int | None = None


class InpaintResponse(BaseModel):
    """Response with inpainted result."""

    image: str  # base64-encoded PNG
    processing_time: float
    model: str
    seed: int



class InpaintBatchItem(BaseModel):
    """A single item in a batch inpaint request."""

    image: str  # base64-encoded PNG/JPEG
    mask: str  # base64-encoded mask (white = inpaint region)
    prompt: str = ""
    negative_prompt: str = ""


class InpaintBatchRequest(BaseModel):
    """Request payload for batch inpainting."""

    items: list[InpaintBatchItem] = Field(..., max_length=30)
    steps: int = Field(default=25, ge=1, le=100)
    guidance: float = Field(default=7.5, ge=1.0, le=20.0)
    width: int | None = Field(default=None, ge=64, le=2048)
    height: int | None = Field(default=None, ge=64, le=2048)
    seed: int = -1


class InpaintBatchResultItem(BaseModel):
    """A single result in a batch inpaint response."""

    image: str  # base64-encoded PNG
    seed: int


class InpaintBatchResponse(BaseModel):
    """Response with batch inpaint results."""

    results: list[InpaintBatchResultItem]
    total_processing_time: float
    model: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_inpaint_manager(request: Request) -> InpaintPipelineManager:
    """Extract InpaintPipelineManager from app state or raise 503."""
    mgr = getattr(request.app.state, "inpaint_manager", None)
    if mgr is None:
        raise HTTPException(503, "Inpainting not configured")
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


def _decode_mask(b64: str) -> Image.Image:
    """Decode a base64 string to a grayscale PIL Image (mask)."""
    try:
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data)).convert("L")
    except Exception as e:
        raise HTTPException(400, f"Invalid mask data: {e}") from e


def _encode_image(img: Image.Image) -> str:
    """Encode a PIL Image to base64 PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/fill", response_model=InpaintResponse)
async def inpaint_fill(request: Request, body: InpaintRequest):
    """Run inpainting on a masked image.

    Submits to SmartQueue for unified GPU scheduling.
    """
    mgr = _get_inpaint_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)
    mask = _decode_mask(body.mask)

    async def _execute() -> InpaintResponse:
        loaded = mgr.ensure_loaded()
        if not loaded:
            raise HTTPException(
                503,
                detail=(
                    "Inpainting model not available. Download with: "
                    "huggingface-cli download "
                    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
                ),
            )
        start = time.time()
        result_img, seed_used = mgr.inpaint(
            image=image,
            mask=mask,
            prompt=body.prompt,
            negative_prompt=body.negative_prompt,
            num_inference_steps=body.num_inference_steps,
            guidance_scale=body.guidance_scale,
            width=body.width,
            height=body.height,
            seed=body.seed,
        )
        elapsed = time.time() - start

        return InpaintResponse(
            image=_encode_image(result_img),
            processing_time=round(elapsed, 2),
            model=mgr.model_id,
            seed=seed_used,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.INPAINT,
        model_key=f"inpaint:{mgr.model_id}",
    )


@router.post("/batch", response_model=InpaintBatchResponse)
async def inpaint_batch(request: Request, body: InpaintBatchRequest):
    """Run batch inpainting on multiple masked images.

    Submits to SmartQueue — entire batch runs under a single GPU slot.
    """
    mgr = _get_inpaint_manager(request)
    queue = _get_smart_queue(request)

    # Decode all images upfront (fail fast on bad input)
    decoded_items: list[dict] = []
    for i, item in enumerate(body.items):
        # `from exc` on purpose: the item index is what the caller needs, but
        # throwing away the decoder's own reason makes a bad-input report
        # unactionable from the log side.
        try:
            image = _decode_image(item.image)
        except HTTPException as exc:
            raise HTTPException(400, f"Invalid image data in item {i}") from exc
        try:
            mask = _decode_mask(item.mask)
        except HTTPException as exc:
            raise HTTPException(400, f"Invalid mask data in item {i}") from exc
        decoded_items.append({
            "image": image,
            "mask": mask,
            "prompt": item.prompt,
            "negative_prompt": item.negative_prompt,
        })

    async def _execute() -> InpaintBatchResponse:
        loaded = mgr.ensure_loaded()
        if not loaded:
            raise HTTPException(
                503,
                detail=(
                    "Inpainting model not available. Download with: "
                    "huggingface-cli download "
                    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
                ),
            )
        start = time.time()
        batch_results = mgr.inpaint_batch(
            items=decoded_items,
            num_inference_steps=body.steps,
            guidance_scale=body.guidance,
            width=body.width,
            height=body.height,
            seed=body.seed,
        )
        elapsed = time.time() - start

        results = [
            InpaintBatchResultItem(
                image=_encode_image(img),
                seed=seed_used,
            )
            for img, seed_used in batch_results
        ]

        return InpaintBatchResponse(
            results=results,
            total_processing_time=round(elapsed, 2),
            model=mgr.model_id,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.INPAINT,
        model_key=f"inpaint:{mgr.model_id}",
    )


@router.get("/status")
async def inpaint_status(request: Request):
    """Check inpaint model status."""
    mgr = getattr(request.app.state, "inpaint_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}

    return {
        "available": mgr.is_available,
        "status": "loaded" if mgr.is_available else "not_loaded",
        "model": mgr.model_id,
    }
