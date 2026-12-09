"""POST /v1/label/part-seg -- Florence-2 detection-backed part sockets.

Phase 2: dispatches to VisionModelManager.classify_image via the async
pipeline; detections become NamedSockets. The wire contract
(axes + sockets + provenance) is unchanged from Phase 1.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from app.pipelines.part_seg import run_part_seg
from app.schemas.label_part_seg import PartSegRequest, PartSegResponse

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

router = APIRouter(prefix="/v1/label", tags=["label"])


def _get_vision_manager(request: Request) -> VisionModelManager:
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        raise HTTPException(503, "Vision module not initialized")
    return mgr


@router.post("/part-seg", response_model=PartSegResponse)
async def post_part_seg(request: Request, req: PartSegRequest) -> PartSegResponse:
    if not req.allowed_tags:
        raise HTTPException(status_code=400, detail="allowed_tags is required")
    manager = _get_vision_manager(request)
    return await run_part_seg(req, manager)
