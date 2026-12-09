"""Segmentation API endpoints (SAM 2).

POST /api/segment/image  -- segment objects in a single image
POST /api/segment/video  -- track and segment objects across video frames
GET  /api/segment/status -- check SAM 2 model status

All operations go through the SmartQueue for model-affinity scheduling.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import (
    SegmentImageRequest,
    SegmentResponse,
    SegmentVideoRequest,
)
from app.services.path_validator import validate_video_path
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.segment.manager import SegmentManager

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_segment_manager(request: Request) -> SegmentManager:
    """Extract the SegmentManager from app state or raise 503."""
    mgr = getattr(request.app.state, "segment_manager", None)
    if mgr is None:
        raise HTTPException(503, "Segmentation module not initialized")
    return mgr


def _get_smart_queue(request: Request) -> SmartQueue:
    """Extract SmartQueue from app state or raise 503."""
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


@router.post("/image", response_model=SegmentResponse)
async def segment_image(request: Request, body: SegmentImageRequest):
    """Segment objects in a single image using SAM 2.

    Submits to SmartQueue for model-affinity scheduling.
    """
    mgr = _get_segment_manager(request)
    queue = _get_smart_queue(request)

    prompts = [p.model_dump() for p in body.prompts]

    async def _execute():
        return await mgr.segment_image(body.image, prompts)

    result = await queue.submit(
        _execute,
        category=TaskCategory.SAM2,
        model_key="segment:sam2",
    )

    return SegmentResponse(
        masks=result.get("masks", []),
        scores=result.get("scores", []),
        processing_time=result.get("processing_time", 0.0),
    )


@router.post("/video", response_model=SegmentResponse)
async def segment_video(request: Request, body: SegmentVideoRequest):
    """Track and segment objects across video frames using SAM 2.

    Submits to SmartQueue for model-affinity scheduling.
    """
    mgr = _get_segment_manager(request)
    queue = _get_smart_queue(request)
    validated_path = validate_video_path(body.video_path)

    prompts = [p.model_dump() for p in body.prompts]

    async def _execute():
        # output_dir is not accepted over HTTP (path-traversal risk); the
        # manager generates its own internal mask output directory.
        return await mgr.segment_video(
            str(validated_path), prompts, None
        )

    result = await queue.submit(
        _execute,
        category=TaskCategory.SAM2,
        model_key="segment:sam2",
    )

    return SegmentResponse(
        masks=result.get("masks", []),
        scores=result.get("scores", []),
        mask_dir=result.get("mask_dir", ""),
        num_frames=result.get("num_frames", 0),
        processing_time=result.get("processing_time", 0.0),
    )


@router.get("/status")
async def segment_status(request: Request):
    """Check SAM 2 model status."""
    mgr = getattr(request.app.state, "segment_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}

    return mgr.get_status()
