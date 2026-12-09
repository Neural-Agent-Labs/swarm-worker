"""Pose estimation API endpoints (DWPose).

POST /api/pose/extract   -- extract COCO-17 keypoints from a single image
POST /api/pose/generate  -- generate pose-guided inpainted image
GET  /api/pose/status    -- check DWPose model status

All GPU operations go through SmartQueue for model-affinity scheduling.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from PIL import Image

from app.models.schemas import (
    PoseExtractRequest,
    PoseExtractResponse,
    PoseGenerateRequest,
    PoseGenerateResponse,
)
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.inpaint.pipeline import InpaintPipelineManager
    from app.pose.manager import PoseManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_pose_manager(request: Request) -> PoseManager:
    """Extract PoseManager from app state or raise 503."""
    mgr = getattr(request.app.state, "pose_manager", None)
    if mgr is None:
        raise HTTPException(503, "Pose estimation not configured")
    return mgr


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


@router.post("/extract", response_model=PoseExtractResponse)
async def pose_extract(request: Request, body: PoseExtractRequest):
    """Extract COCO-17 keypoints from a single image using DWPose.

    Submits to SmartQueue under the VISION task category (light workload).
    """
    mgr = _get_pose_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)

    async def _execute() -> PoseExtractResponse:
        await mgr.ensure_loaded()
        result = mgr.estimate_pose(image)
        return PoseExtractResponse(
            keypoints=result["keypoints"],
            width=result["width"],
            height=result["height"],
            processing_time=round(result["processing_time"], 3),
            model=mgr.model_id,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key=f"pose:{mgr.model_id}",
    )


@router.post("/generate", response_model=PoseGenerateResponse)
async def pose_generate(request: Request, body: PoseGenerateRequest):
    """Generate a pose-guided inpainted image.

    Uses the existing inpaint pipeline with pose information composited
    into the prompt. If a mask is provided, inpaints only the masked region;
    otherwise inpaints the full image.

    Submits to SmartQueue under the INPAINT task category (heavy workload).
    """
    inpaint_mgr = _get_inpaint_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)
    w, h = image.size

    # Build mask: use provided mask or generate full-image mask
    if body.mask:
        mask = _decode_mask(body.mask)
    else:
        mask = Image.new("L", (w, h), 255)

    # Build pose-augmented prompt
    pose_desc = _describe_pose(body.pose_keypoints, w, h)
    prompt = f"{body.prompt}. Pose guidance: {pose_desc}" if body.prompt else pose_desc

    async def _execute() -> PoseGenerateResponse:
        loaded = inpaint_mgr.ensure_loaded()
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
        result_img, seed_used = inpaint_mgr.inpaint(
            image=image,
            mask=mask,
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=25,
            guidance_scale=body.strength * 15.0,  # Map 0-1 strength to guidance
            width=w,
            height=h,
            seed=None,
        )
        elapsed = time.time() - start

        return PoseGenerateResponse(
            image=_encode_image(result_img),
            seed=seed_used,
            duration_ms=round(elapsed * 1000, 1),
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.INPAINT,
        model_key=f"inpaint:{inpaint_mgr.model_id}",
    )


@router.get("/status")
async def pose_status(request: Request):
    """Check DWPose model status."""
    mgr = getattr(request.app.state, "pose_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}

    return mgr.get_status()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _describe_pose(keypoints: list[dict], img_w: int, img_h: int) -> str:
    """Build a textual description of pose keypoints for prompt augmentation.

    Converts keypoint positions to relative spatial descriptions.
    """
    if not keypoints:
        return "person standing"

    parts: list[str] = []

    # Find key joints for spatial description
    kp_map: dict[str, dict] = {}
    for kp in keypoints:
        name = kp.get("name", "")
        if name:
            kp_map[name] = kp

    # Determine general pose from shoulder-hip-knee alignment
    if "left_shoulder" in kp_map and "left_hip" in kp_map:
        shoulder_y = kp_map["left_shoulder"].get("y", 0)
        hip_y = kp_map["left_hip"].get("y", 0)
        if abs(shoulder_y - hip_y) < img_h * 0.1:
            parts.append("person lying down")
        else:
            parts.append("person standing upright")

    # Describe arm positions
    for side in ["left", "right"]:
        shoulder = kp_map.get(f"{side}_shoulder")
        wrist = kp_map.get(f"{side}_wrist")
        if shoulder and wrist:
            if wrist.get("y", 0) < shoulder.get("y", 0):
                parts.append(f"{side} arm raised")
            elif abs(wrist.get("y", 0) - shoulder.get("y", 0)) < img_h * 0.1:
                parts.append(f"{side} arm extended")

    return ", ".join(parts) if parts else "person standing"
