"""Enhancement API endpoints -- RIFE interpolation + Real-ESRGAN upscaling.

POST /api/enhance/interpolate -- increase video frame rate via RIFE
POST /api/enhance/upscale     -- increase video resolution via Real-ESRGAN
POST /api/enhance/image       -- upscale a single standalone image via Real-ESRGAN
GET  /api/enhance/status      -- list enhancement capabilities

All operations go through the SmartQueue for model-affinity scheduling.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from PIL import Image

from app.models.schemas import (
    EnhanceResponse,
    ImageUpscaleRequest,
    ImageUpscaleResponse,
    InterpolateRequest,
    UpscaleRequest,
)
from app.services.path_validator import validate_video_path
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.enhance.manager import EnhanceManager

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_enhance_manager(request: Request) -> EnhanceManager:
    """Extract EnhanceManager from app state or raise 503."""
    mgr = getattr(request.app.state, "enhance_manager", None)
    if mgr is None:
        raise HTTPException(503, "Enhancement module not initialized")
    return mgr


def _get_smart_queue(request: Request) -> SmartQueue:
    """Extract SmartQueue from app state or raise 503."""
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


def _decode_image(b64: str) -> Image.Image:
    """Decode a base64 string to an RGB PIL Image (mirrors app/api/inpaint.py)."""
    try:
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e


def _encode_image(img: Image.Image) -> str:
    """Encode a PIL Image to base64 PNG string (mirrors app/api/inpaint.py)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@router.post("/enhance/interpolate", response_model=EnhanceResponse)
async def interpolate_video(request: Request, body: InterpolateRequest):
    """Interpolate a video to a higher frame rate using RIFE.

    Submits to SmartQueue for model-affinity scheduling.
    """
    mgr = _get_enhance_manager(request)
    queue = _get_smart_queue(request)
    validated_path = validate_video_path(body.video_path)

    async def _execute():
        return await mgr.interpolate_video(
            input_path=str(validated_path),
            target_fps=body.target_fps,
            output_path=body.output_filename,
        )

    result = await queue.submit(
        _execute,
        category=TaskCategory.RIFE,
        model_key="enhance:rife",
    )

    return EnhanceResponse(
        status="completed",
        output_path=result["output_path"],
        output_url=f"/api/videos/enhanced/{result['output_path'].split('/')[-1]}",
        processing_time=result["processing_time"],
        details={
            "original_fps": result["original_fps"],
            "target_fps": result["target_fps"],
            "original_frames": result["original_frames"],
            "output_frames": result["output_frames"],
        },
    )


@router.post("/enhance/upscale", response_model=EnhanceResponse)
async def upscale_video(request: Request, body: UpscaleRequest):
    """Upscale a video to higher resolution using Real-ESRGAN.

    Submits to SmartQueue for model-affinity scheduling.
    """
    mgr = _get_enhance_manager(request)
    queue = _get_smart_queue(request)
    validated_path = validate_video_path(body.video_path)

    async def _execute():
        return await mgr.upscale_video(
            input_path=str(validated_path),
            scale_factor=body.scale_factor,
            output_path=body.output_filename,
        )

    result = await queue.submit(
        _execute,
        category=TaskCategory.ESRGAN,
        model_key="enhance:esrgan",
    )

    return EnhanceResponse(
        status="completed",
        output_path=result["output_path"],
        output_url=f"/api/videos/enhanced/{result['output_path'].split('/')[-1]}",
        processing_time=result["processing_time"],
        details={
            "scale_factor": result["scale_factor"],
            "original_resolution": result["original_resolution"],
            "output_resolution": result["output_resolution"],
        },
    )


# Cap on the SOURCE image's megapixels for /enhance/image. scale_factor
# multiplies pixel AREA by up to 16x (scale_factor=4), and the whole result
# rides back as one inline base64 JSON body (no streaming) — an
# uncapped source lets a single request blow up into a huge in-memory
# image/response (e.g. a common 4000x3000 / 12 MP phone photo at
# scale_factor=4 would produce a 16000x12000 result). 8 MP covers the vast
# majority of "upscale my photo" inputs (a 12 MP phone photo is already
# larger than most displays need for this workflow) while keeping the
# worst case (8 MP * 16 = 128 MP) bounded.
_MAX_SOURCE_MEGAPIXELS = 8.0


@router.post("/enhance/image", response_model=ImageUpscaleResponse)
async def upscale_image(request: Request, body: ImageUpscaleRequest):
    """Upscale a single standalone image using Real-ESRGAN.

    Base64-in/base64-out (same shape as /api/inpaint/fill and
    /api/segment/image), unlike /enhance/upscale (video) which takes a
    server-side file path. Submits to SmartQueue under the SAME
    model_key ("enhance:esrgan") as the video upscale path, so the two never
    load a second Real-ESRGAN instance — whichever job (image or video)
    reaches the queue first loads the model, the other reuses it.
    """
    mgr = _get_enhance_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)
    source_mp = (image.width * image.height) / 1_000_000
    if source_mp > _MAX_SOURCE_MEGAPIXELS:
        raise HTTPException(
            413,
            f"source image is {source_mp:.1f} MP ({image.width}x{image.height}), "
            f"exceeds the {_MAX_SOURCE_MEGAPIXELS:.0f} MP limit for /enhance/image "
            f"(scale_factor multiplies this into the output resolution)",
        )

    async def _execute():
        return await mgr.upscale_image(image=image, scale_factor=body.scale_factor)

    result = await queue.submit(
        _execute,
        category=TaskCategory.ESRGAN,
        model_key="enhance:esrgan",
    )

    return ImageUpscaleResponse(
        image=_encode_image(result["image"]),
        original_width=result["original_width"],
        original_height=result["original_height"],
        width=result["width"],
        height=result["height"],
        scale_factor=result["scale_factor"],
        processing_time=result["processing_time"],
        # Honest label from the manager — reflects whether the real
        # RealESRGANer ran or this silently fell back to a LANCZOS resize
        # (missing packages / stub_mode), never a hardcoded constant.
        model=result.get("model", "realesrgan"),
    )


@router.get("/enhance/status")
async def enhance_status(request: Request):
    """List enhancement capabilities and their status."""
    mgr = getattr(request.app.state, "enhance_manager", None)
    if mgr is None:
        return {"capabilities": [], "status": "not_configured"}

    return {
        "capabilities": mgr.list_capabilities(),
        "status": "ready",
    }
