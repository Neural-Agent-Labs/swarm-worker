"""Generation API routes.

Provides endpoints for submitting generation jobs, polling status,
cancelling jobs, listing jobs, serving generated video files,
and querying the model registry.
"""
from __future__ import annotations

import logging
import mimetypes

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.responses import Response

from app.models.schemas import GenerateRequest, JobResponse, ModelInfo, ModelsResponse
from app.services import video_models

logger = logging.getLogger(__name__)

router = APIRouter()


class VideoModelEntry(BaseModel):
    """One curated video alias, as published to clients and to nal-net."""

    alias: str
    model_type: str
    label: str
    description: str
    min_vram_gb: int
    supports_image_input: bool
    supports_audio_output: bool
    default_fps: int
    max_duration_seconds: float
    requires_blackwell: bool
    is_default: bool


class VideoModelsResponse(BaseModel):
    models: list[VideoModelEntry]
    default: str


@router.post("/generate", response_model=JobResponse)
async def generate_video(request: Request, body: GenerateRequest) -> JobResponse:
    """Submit a video generation job.

    The job is enqueued and processing starts asynchronously.
    Use ``GET /api/status/{job_id}`` to poll for completion.

    Returns:
        A ``JobResponse`` with the assigned job ID and status=pending.
    """
    job_manager = request.app.state.job_manager
    user_id = getattr(request.state, "user_id", None)
    response = await job_manager.submit(body, user_id=user_id)
    logger.info("Generation job submitted: %s (user=%s)", response.id, user_id)
    return response


@router.get("/status/{job_id}", response_model=JobResponse)
async def get_status(request: Request, job_id: str) -> JobResponse:
    """Get the current status of a generation job.

    Args:
        job_id: The unique job identifier returned by ``POST /api/generate``.

    Returns:
        Current job status, progress, and any generated video URLs.
    """
    job_manager = request.app.state.job_manager
    user_id = getattr(request.state, "user_id", None)
    response = await job_manager.get_job_response(job_id, requesting_user_id=user_id)
    if response is None:
        # 404 (not 403) on ownership mismatch to avoid leaking job existence.
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return response


@router.post("/cancel/{job_id}")
async def cancel_job(request: Request, job_id: str) -> dict:
    """Cancel a pending or running generation job.

    Returns:
        Confirmation dict with the job ID and cancellation status.
    """
    job_manager = request.app.state.job_manager
    user_id = getattr(request.state, "user_id", None)
    success = await job_manager.cancel_job(job_id, requesting_user_id=user_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id} not found or already finished",
        )
    return {"id": job_id, "cancelled": True}


@router.get("/jobs")
async def list_jobs(request: Request) -> list[dict]:
    """List all generation jobs (most recent first).

    Returns:
        List of job status dicts.
    """
    job_manager = request.app.state.job_manager
    user_id = getattr(request.state, "user_id", None)
    return job_manager.list_jobs(requesting_user_id=user_id)


def _path_belongs_to_job(job: dict, path: str) -> bool:
    """Return True if ``path`` is one of the videos produced by ``job``.

    The requested path (relative to the output root) must match the
    ``/api/videos/{relative}`` URL recorded on one of the job's video
    outputs. This prevents a valid job_id from being used to serve an
    arbitrary file outside that job's own outputs.
    """
    wanted = path.strip("/")
    prefix = "/api/videos/"
    for video in job.get("videos", []) or []:
        for key in ("url", "scene_url"):
            url = (
                video.get(key)
                if isinstance(video, dict)
                else getattr(video, key, None)
            )
            if url and url.startswith(prefix):
                if url[len(prefix):].strip("/") == wanted:
                    return True
    return False


@router.get("/videos/{path:path}")
async def serve_video(request: Request, path: str) -> FileResponse:
    """Serve a generated video file owned by the requesting user.

    Supports both root files (``/api/videos/output.mp4``) and scene
    paths (``/api/videos/scenes/{scene_id}/take_1.mp4``).

    A ``job_id`` query parameter is required so the file can be tied to a
    job and ownership enforced. The job must belong to the requesting user
    and the requested path must be one of that job's own video outputs;
    otherwise a 404 is returned (not 403) to avoid leaking existence.

    Args:
        path: Relative path from the output root.
    """
    output_manager = request.app.state.output_manager
    job_manager = request.app.state.job_manager
    user_id = getattr(request.state, "user_id", None)

    # Tie every served file to an owning job so cross-tenant disclosure is
    # impossible. The job_id is also required by the encrypted (.enc) branch.
    job_id = request.query_params.get("job_id")
    if not job_id:
        raise HTTPException(status_code=400, detail="job_id query parameter required")

    job = await job_manager.get_job(job_id)
    # Use a single 404 for "not found", "not owner", and "path not in job"
    # so an attacker cannot distinguish these cases.
    if job is None or not job_manager.is_owner(job, user_id):
        raise HTTPException(status_code=404, detail="Video not found")

    if not _path_belongs_to_job(job, path):
        raise HTTPException(status_code=404, detail="Video not found")

    local_path = output_manager.get_local_path(path)
    if local_path is None:
        raise HTTPException(status_code=404, detail="Video not found")

    # Handle encrypted files: decrypt on-the-fly before serving
    if local_path.suffix == ".enc":
        key_b64 = job.get("_encryption_key_b64")
        if not key_b64:
            raise HTTPException(status_code=404, detail="No encryption key for job")
        import base64
        key = base64.b64decode(key_b64)
        aad = job_id.encode()
        decrypted = output_manager.read_encrypted(local_path, key, aad=aad)
        return Response(content=decrypted, media_type="video/mp4")

    content_type, _ = mimetypes.guess_type(str(local_path))
    if content_type is None:
        content_type = "video/mp4"

    return FileResponse(
        path=str(local_path),
        media_type=content_type,
        filename=local_path.name,
    )


# ---------------------------------------------------------------------------
# Model registry endpoints
# ---------------------------------------------------------------------------


@router.get("/queue/status")
async def queue_status(request: Request) -> dict:
    """Return the current SmartQueue status for debugging.

    Returns:
        Queue depth, current model key, loaded categories.
    """
    smart_queue = getattr(request.app.state, "smart_queue", None)
    if smart_queue is None:
        return {"error": "SmartQueue not initialized"}
    return smart_queue.get_status()


@router.get("/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    """List all available models from the Wan2GP defaults registry.

    Returns:
        A ``ModelsResponse`` with models, families, and total count.
    """
    registry = request.app.state.model_registry
    models = registry.get_all_models()
    families = registry.get_families()
    return ModelsResponse(models=models, families=families, total=registry.total)


@router.get("/video/models", response_model=VideoModelsResponse)
async def list_video_models() -> VideoModelsResponse:
    """The curated video aliases — the stable, client-facing catalog.

    Distinct from ``GET /api/models``, which dumps all 216 raw engine configs.
    Those are implementation detail (file stems, research variants, weights
    nobody has downloaded); these are the handful we commit to, keyed by an
    alias that is a wire contract with nal-net's job queue.

    Deliberately mounted at ``/api/video/models`` rather than under ``/models``:
    the sibling ``/models/{model_type}`` is a catch-all dynamic segment, and a
    ``/models/video`` here would be shadowed by it depending on declaration
    order. A separate first segment removes the hazard entirely.
    """
    specs = video_models.all_specs()
    return VideoModelsResponse(
        models=[
            VideoModelEntry(
                alias=s.alias,
                model_type=s.model_type,
                label=s.label,
                description=s.description,
                min_vram_gb=s.min_vram_gb,
                supports_image_input=s.supports_image_input,
                supports_audio_output=s.supports_audio_output,
                default_fps=s.default_fps,
                max_duration_seconds=s.max_duration_seconds,
                requires_blackwell=s.requires_blackwell,
                is_default=(s.alias == "t2v"),
            )
            for s in specs
        ],
        default="t2v",
    )


@router.get("/models/{model_type}", response_model=ModelInfo)
async def get_model(request: Request, model_type: str) -> ModelInfo:
    """Get detailed info for a specific model by its type key.

    Args:
        model_type: The model identifier (matches defaults JSON filename stem).

    Returns:
        The ``ModelInfo`` for the requested model.
    """
    registry = request.app.state.model_registry
    info = registry.get_model(model_type)
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_type}' not found in registry",
        )
    return info
