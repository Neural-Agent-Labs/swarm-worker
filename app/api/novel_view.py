"""Novel view synthesis API endpoint.

POST /api/novel-view  -- generate a novel camera angle of an image using
                         Qwen-Image-Edit + Multiple-Angles LoRA

This is a THIN orchestration endpoint: it translates continuous camera pose
(from frontend orbit controls) to a discrete prompt, attaches the right LoRA,
and delegates to the existing JobManager generation pipeline.

The frontend then polls GET /api/status/{job_id} to receive the result.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.models.schemas import JobResponse
from app.photo3d.camera_pose import CameraPose
from app.photo3d.novel_view_service import orchestrate_novel_view

if TYPE_CHECKING:
    from app.services.job_manager import JobManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class NovelViewRequest(BaseModel):
    """Frontend request for a novel-view render."""

    image: str  # base64-encoded PNG/JPEG source image
    azimuth_deg: float = Field(0.0, ge=-180.0, le=180.0, description="Horizontal camera angle, 0 = front")
    elevation_deg: float = Field(0.0, ge=-90.0, le=90.0, description="Vertical camera angle, 0 = eye-level")
    distance: float = Field(1.0, ge=0.3, le=3.0, description="Relative camera distance, 1.0 = default")

    # Optional hints
    caption: str | None = Field(None, description="Optional scene description to guide generation")
    model_type: str | None = Field(
        None,
        description="Override the default Qwen-Image-Edit variant",
    )
    lora_strength: float = Field(1.0, ge=0.0, le=2.0)
    seed: int = Field(-1, description="-1 = random")
    resolution: str = Field("1024x1024", description="Output resolution")
    trigger_word: str = Field("", description="Optional LoRA trigger token")


class NovelViewResponse(BaseModel):
    """Response with job id + snapped pose diagnostics."""

    job: JobResponse
    snapped_pose: dict  # {azimuth_label, elevation_label, distance_label, ...}
    prompt: str
    warning: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_job_manager(request: Request) -> JobManager:
    mgr = getattr(request.app.state, "job_manager", None)
    if mgr is None:
        raise HTTPException(503, "Job manager not initialized")
    return mgr


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post("", response_model=NovelViewResponse)
async def novel_view(request: Request, body: NovelViewRequest) -> NovelViewResponse:
    """Generate a novel camera angle from a single image.

    Pipeline:
      1. Snap continuous pose to the nearest discrete pose (the Multi-Angles
         LoRA was trained on 96 discrete poses).
      2. Build a Qwen-Image-Edit prompt with the pose directive.
      3. Attach the Multiple-Angles LoRA.
      4. Submit generation via JobManager (same pipeline as video generation).

    Frontend should poll GET /api/status/{job_id} for the result.
    """
    job_manager = _get_job_manager(request)

    model_type = body.model_type or settings.novel_view_model_type

    gen_request, discrete, warning = orchestrate_novel_view(
        source_image_b64=body.image,
        raw_pose=CameraPose(
            azimuth_deg=body.azimuth_deg,
            elevation_deg=body.elevation_deg,
            distance=body.distance,
        ),
        source_caption=body.caption,
        model_type=model_type,
        wan2gp_path=settings.wan2gp_path,
        lora_strength=body.lora_strength,
        resolution=body.resolution,
        seed=body.seed,
        trigger_word=body.trigger_word,
    )

    job_response = await job_manager.submit(gen_request)
    logger.info(
        "Novel-view job submitted: %s pose=%s/%s/%s model=%s",
        job_response.id,
        discrete.azimuth_label,
        discrete.elevation_label,
        discrete.distance_label,
        model_type,
    )

    return NovelViewResponse(
        job=job_response,
        snapped_pose={
            "azimuth_label": discrete.azimuth_label,
            "elevation_label": discrete.elevation_label,
            "distance_label": discrete.distance_label,
            "azimuth_deg": discrete.azimuth_deg,
            "elevation_deg": discrete.elevation_deg,
            "distance": discrete.distance,
        },
        prompt=gen_request.prompt,
        warning=warning,
    )
