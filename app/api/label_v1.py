"""POST /v1/label/whole-mesh -- Florence-2-backed taxonomy classification.

Phase 2: dispatches to VisionModelManager.classify_image via the async
pipeline. The wire contract (axes + provenance) is unchanged from Phase 1.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from app.pipelines.whole_mesh import classify_whole_mesh
from app.schemas.label_v1 import LabelRequest, LabelResponse

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

router = APIRouter(prefix="/v1/label", tags=["label"])


def _get_vision_manager(request: Request) -> VisionModelManager:
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        raise HTTPException(503, "Vision module not initialized")
    return mgr


@router.post("/whole-mesh", response_model=LabelResponse)
async def post_whole_mesh(request: Request, req: LabelRequest) -> LabelResponse:
    manager = _get_vision_manager(request)
    return await classify_whole_mesh(req, manager)
