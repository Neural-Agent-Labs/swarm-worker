"""POST /v1/label/rich-vision -- Molmo2-4B-backed taxonomy classification.

Phase 2: dispatches to VisionModelManager.classify_image via the async
pipeline. The wire contract (axes + provenance) is unchanged from Phase 1.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from app.pipelines.rich_vision import run_rich_vision
from app.schemas.label_rich_vision import RichVisionRequest, RichVisionResponse

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

router = APIRouter(prefix="/v1/label", tags=["label"])


def _get_vision_manager(request: Request) -> VisionModelManager:
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        raise HTTPException(503, "Vision module not initialized")
    return mgr


@router.post("/rich-vision", response_model=RichVisionResponse)
async def post_rich_vision(request: Request, req: RichVisionRequest) -> RichVisionResponse:
    if not req.allowed_tags:
        raise HTTPException(status_code=400, detail="allowed_tags is required")
    manager = _get_vision_manager(request)
    return await run_rich_vision(req, manager)
