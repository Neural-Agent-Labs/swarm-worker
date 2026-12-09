"""Gaussian Splatting API endpoint.

POST /api/gs/train   -- submit single-image → .splat job
GET  /api/gs/status  -- check LGM model status

Submitted jobs write .ply to OutputManager root and are served by the
existing /api/videos/{path} endpoint.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import TYPE_CHECKING, Literal

from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from app.gs.gs_service import train_from_single_image
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.gs.lgm_manager import LGMManager
    from app.services.output_manager import OutputManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class GSTrainRequest(BaseModel):
    image: str  # base64-encoded PNG/JPEG
    mode: Literal["single_image"] = Field(
        "single_image",
        description="Only single-image (LGM) is wired. multi_image / video coming next.",
    )
    output_name: str | None = Field(
        None, description="Filename stem (without extension). Defaults to timestamp."
    )


class GSTrainResponse(BaseModel):
    splat_url: str  # relative URL, e.g. "/api/videos/gs/abc123.ply"
    num_gaussians: int
    mode: str
    model: str
    processing_time: float
    stub: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_lgm_manager(request: Request) -> LGMManager:
    mgr = getattr(request.app.state, "lgm_manager", None)
    if mgr is None:
        raise HTTPException(503, "GS (LGM) module not configured")
    return mgr


def _get_output_manager(request: Request) -> OutputManager:
    mgr = getattr(request.app.state, "output_manager", None)
    if mgr is None:
        raise HTTPException(503, "Output manager not initialized")
    return mgr


def _get_smart_queue(request: Request) -> SmartQueue:
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


def _decode_image(b64: str) -> Image.Image:
    try:
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e


def _make_name(provided: str | None) -> str:
    if provided:
        # Sanitize — keep alphanumerics + dash/underscore
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in provided)
        return safe[:60] or f"gs-{int(time.time())}"
    return f"gs-{int(time.time() * 1000)}"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/train", response_model=GSTrainResponse)
async def gs_train(request: Request, body: GSTrainRequest) -> GSTrainResponse:
    """Train a Gaussian Splat from a single image.

    Scaffolded with stub mode: returns a minimal valid .ply so the frontend
    can round-trip. Real LGM inference requires weights + CUDA rasterizer —
    see app/gs/lgm_manager.py for wiring instructions.
    """
    lgm_mgr = _get_lgm_manager(request)
    out_mgr = _get_output_manager(request)
    queue = _get_smart_queue(request)

    image = _decode_image(body.image)
    name = _make_name(body.output_name)

    async def _execute() -> GSTrainResponse:
        result = await train_from_single_image(
            image=image,
            output_root=out_mgr.root,
            output_name=name,
            lgm_manager=lgm_mgr,
        )
        return GSTrainResponse(
            splat_url=f"/api/videos/{result.splat_relative_path}",
            num_gaussians=result.num_gaussians,
            mode=result.mode,
            model=result.model,
            processing_time=result.processing_time,
            stub=result.stub,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.GS,
        model_key=f"gs:{lgm_mgr.model_id}",
    )


@router.get("/status")
async def gs_status(request: Request):
    """Check GS (LGM) module status."""
    mgr = getattr(request.app.state, "lgm_manager", None)
    if mgr is None:
        return {"available": False, "status": "not_configured"}
    return {
        "available": mgr.is_loaded,
        "status": "loaded" if mgr.is_loaded else "not_loaded",
        "model": mgr.model_id,
    }
