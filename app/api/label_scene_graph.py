"""POST /v1/label/scene-graph -- Florence-2 caption-backed scene description.

Phase 2: dispatches to VisionModelManager.classify_image via the async
pipeline; the model emits a free-form room caption that we substring-match
against allowed-tag leaves. The wire contract
(axes + room_caption + provenance) is unchanged from Phase 1.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from app.pipelines.scene_graph import run_scene_graph
from app.schemas.label_scene_graph import SceneGraphRequest, SceneGraphResponse

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

router = APIRouter(prefix="/v1/label", tags=["label"])


def _get_vision_manager(request: Request) -> VisionModelManager:
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        raise HTTPException(503, "Vision module not initialized")
    return mgr


@router.post("/scene-graph", response_model=SceneGraphResponse)
async def post_scene_graph(
    request: Request, req: SceneGraphRequest
) -> SceneGraphResponse:
    if not req.allowed_tags:
        raise HTTPException(status_code=400, detail="allowed_tags is required")
    manager = _get_vision_manager(request)
    return await run_scene_graph(req, manager)
