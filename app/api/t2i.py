"""Text-to-image API endpoints.

POST /api/t2i/generate          -- submit a t2i job (async, returns job_id)
GET  /api/t2i/status/{job_id}   -- poll job status / fetch result
POST /api/t2i/cancel/{job_id}   -- cancel a pending/running job
GET  /api/t2i/models            -- list supported aliases + constraints

The endpoint is async at the HTTP layer (clients poll for status), but each
job runs synchronously inside SmartQueue.submit() under TaskCategory.T2I —
same contract as /api/generate. This matches the worker_agent -> Pulsar
job-tracking model the runtime adapter expects.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.t2i.manager import T2IManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class T2IRequest(BaseModel):
    """Request payload for a text-to-image job."""

    model: str = "z-image-turbo"
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = Field(default=1024, ge=64, le=4096)
    height: int = Field(default=1024, ge=64, le=4096)
    num_inference_steps: int | None = Field(default=None, ge=1, le=200)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = None
    # i2i / inpaint extensions — only valid for qwen-image-edit
    reference_image: str | None = None  # base64 PNG (no data: prefix)
    mask: str | None = None  # base64 grayscale PNG (white = edit)
    # Phase 6C — registered character references. Each id must have been
    # POSTed to /characters/register first; the manager appends a textual
    # description to the prompt at generate time.
    character_ids: list[str] = Field(default_factory=list)
    # Phase 6D — ControlNet (z_image_control2_1). When `control_mode` is
    # not "none", the manager promotes the alias to its ControlNet sibling
    # and the server-side preprocessor converts `control_image_b64` (a raw
    # photo, sketch, or pre-rendered stick figure) into the proper hint.
    control_mode: Literal["pose", "lineart", "depth", "canny", "scribble", "none"] = "none"
    control_image_b64: str | None = None
    control_strength: float = Field(default=0.7, ge=0.0, le=1.5)


class CharacterRegisterRequest(BaseModel):
    """Request payload for POST /api/t2i/characters/register."""

    character_id: str = Field(..., min_length=1, max_length=64)
    image_b64: str = Field(..., min_length=1)
    name: str | None = None
    description: str | None = None


class CharacterRegisterResponse(BaseModel):
    character_id: str
    name: str
    description: str
    reference_image_path: str
    face_score: float


class CharacterEntry(BaseModel):
    character_id: str
    name: str
    description: str
    reference_image_path: str
    face_score: float
    registered_at: float


class CharacterListResponse(BaseModel):
    characters: list[CharacterEntry]


class T2IJobResponse(BaseModel):
    """Initial response after submitting a t2i job."""

    job_id: str
    state: str
    model: str


class T2IStatusResponse(BaseModel):
    """Polling response with current job state."""

    job_id: str
    state: str  # "pending" | "running" | "completed" | "failed" | "cancelled"
    progress: float = 0.0
    model: str
    image_b64: str | None = None
    image_url: str | None = None  # reserved for future filesystem-served outputs
    seed_used: int | None = None
    processing_time: float | None = None
    error: str | None = None


class T2IModelEntry(BaseModel):
    alias: str
    model_type: str
    default_steps: int
    default_guidance: float
    vram_gb: int
    supports_inpaint: bool
    description: str
    is_default: bool


class T2IModelsResponse(BaseModel):
    models: list[T2IModelEntry]
    default: str


# ---------------------------------------------------------------------------
# Lightweight in-memory job store
# ---------------------------------------------------------------------------


@dataclass
class _T2IJob:
    job_id: str
    model: str
    state: str = "pending"
    progress: float = 0.0
    image_b64: str | None = None
    seed_used: int | None = None
    processing_time: float | None = None
    error: str | None = None
    cancel_requested: bool = False
    created_at: float = field(default_factory=time.monotonic)


class T2IJobStore:
    """Tiny in-memory job store. Redis persistence is a follow-up phase."""

    _MAX_JOBS = 256
    _TTL_SECONDS = 3600

    def __init__(self) -> None:
        self._jobs: dict[str, _T2IJob] = {}
        self._lock = asyncio.Lock()

    async def create(self, model: str) -> _T2IJob:
        async with self._lock:
            await self._evict_old_locked()
            job_id = uuid.uuid4().hex[:12]
            job = _T2IJob(job_id=job_id, model=model)
            self._jobs[job_id] = job
            return job

    async def get(self, job_id: str) -> _T2IJob | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def update(self, job_id: str, **fields: Any) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for k, v in fields.items():
                setattr(job, k, v)

    async def request_cancel(self, job_id: str) -> bool:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.state in ("completed", "failed", "cancelled"):
                return False
            job.cancel_requested = True
            if job.state == "pending":
                job.state = "cancelled"
            return True

    async def _evict_old_locked(self) -> None:
        if len(self._jobs) < self._MAX_JOBS:
            return
        now = time.monotonic()
        stale = [
            jid
            for jid, j in self._jobs.items()
            if j.state in ("completed", "failed", "cancelled")
            and (now - j.created_at) > self._TTL_SECONDS
        ]
        for jid in stale:
            self._jobs.pop(jid, None)
        # If still over the cap, drop the oldest finished jobs
        if len(self._jobs) >= self._MAX_JOBS:
            finished = sorted(
                (j for j in self._jobs.values() if j.state in ("completed", "failed", "cancelled")),
                key=lambda j: j.created_at,
            )
            for j in finished[: len(self._jobs) - self._MAX_JOBS + 1]:
                self._jobs.pop(j.job_id, None)


_JOB_STORE = T2IJobStore()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_manager(request: Request) -> T2IManager:
    mgr = getattr(request.app.state, "t2i_manager", None)
    if mgr is None:
        raise HTTPException(503, "T2I not configured")
    return mgr


def _get_smart_queue(request: Request) -> SmartQueue:
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


def _decode_image(b64: str, mode: str = "RGB") -> Image.Image:
    try:
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data)).convert(mode)
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e


def _encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/generate", response_model=T2IJobResponse)
async def t2i_generate(request: Request, body: T2IRequest) -> T2IJobResponse:
    """Submit a text-to-image job. Returns job_id; poll /status/{job_id}."""
    mgr = _get_manager(request)
    queue = _get_smart_queue(request)

    # Validate alias up-front so callers fail fast
    try:
        spec = mgr.resolve(body.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    # Decode optional reference + mask before enqueueing (fail fast on bad input)
    ref_img = _decode_image(body.reference_image) if body.reference_image else None
    mask_img = _decode_image(body.mask, mode="L") if body.mask else None
    if (ref_img is not None or mask_img is not None) and not spec.supports_inpaint:
        raise HTTPException(
            400,
            f"Model {spec.alias!r} does not support reference_image/mask. "
            "Use 'qwen-image-edit' for i2i/inpaint.",
        )

    # Phase 6D — ControlNet input validation + decode. We decode here so
    # the client sees a fast 400 on bad b64 instead of a slow 500 from
    # inside the queue worker. The preprocessor itself runs inside
    # `_execute()` because pose/depth extraction touches the GPU.
    control_raw_img: Image.Image | None = None
    if body.control_mode != "none":
        if not getattr(spec, "supports_controlnet", False):
            raise HTTPException(
                400,
                f"Model {spec.alias!r} does not support ControlNet. "
                "Use 'z-image-turbo' or 'z-image-control'.",
            )
        if not body.control_image_b64:
            raise HTTPException(
                400, "control_image_b64 is required when control_mode != 'none'"
            )
        control_raw_img = _decode_image(body.control_image_b64)

    job = await _JOB_STORE.create(model=spec.alias)

    model_key = f"t2i:{spec.alias}"

    async def _execute() -> None:
        # Check for early cancel
        current = await _JOB_STORE.get(job.job_id)
        if current is None or current.cancel_requested:
            await _JOB_STORE.update(job.job_id, state="cancelled")
            return

        await _JOB_STORE.update(job.job_id, state="running", progress=0.05)
        start = time.time()
        try:
            # Phase 6D — preprocess the raw control image into the hint
            # the ControlNet expects (skeleton / depth map / canny edge / etc).
            controlnet_payload: dict | None = None
            if control_raw_img is not None:
                from app.t2i import preprocessors as _pp

                pose_mgr = getattr(request.app.state, "pose_manager", None)
                depth_mgr = getattr(request.app.state, "depth_manager", None)

                mode = body.control_mode
                if mode == "pose":
                    hint = _pp.extract_pose(
                        control_raw_img,
                        pose_manager=pose_mgr,
                        target_width=body.width,
                        target_height=body.height,
                    )
                elif mode == "depth":
                    hint = _pp.extract_depth(
                        control_raw_img,
                        depth_manager=depth_mgr,
                        target_width=body.width,
                        target_height=body.height,
                    )
                elif mode == "canny":
                    hint = _pp.extract_canny(
                        control_raw_img,
                        target_width=body.width,
                        target_height=body.height,
                    )
                elif mode == "lineart":
                    hint = _pp.extract_lineart(
                        control_raw_img,
                        target_width=body.width,
                        target_height=body.height,
                    )
                elif mode == "scribble":
                    # Scribbles are usually low-detail edge maps — reuse canny
                    # with looser thresholds so user doodles survive.
                    hint = _pp.extract_canny(
                        control_raw_img,
                        target_width=body.width,
                        target_height=body.height,
                        low_threshold=30,
                        high_threshold=100,
                    )
                else:
                    hint = _pp.extract_passthrough(
                        control_raw_img,
                        target_width=body.width,
                        target_height=body.height,
                    )

                controlnet_payload = {
                    "mode": mode,
                    "image": hint,
                    "strength": body.control_strength,
                }

            image, seed_used = await mgr.generate(
                spec.alias,
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                width=body.width,
                height=body.height,
                num_inference_steps=body.num_inference_steps,
                guidance_scale=body.guidance_scale,
                seed=body.seed,
                reference_image=ref_img,
                mask=mask_img,
                character_ids=body.character_ids or None,
                controlnet_input=controlnet_payload,
            )
        except Exception as exc:
            logger.exception("T2I job %s failed", job.job_id)
            await _JOB_STORE.update(
                job.job_id,
                state="failed",
                error=str(exc),
                processing_time=round(time.time() - start, 2),
            )
            return

        await _JOB_STORE.update(
            job.job_id,
            state="completed",
            progress=1.0,
            image_b64=_encode_image(image),
            seed_used=seed_used,
            processing_time=round(time.time() - start, 2),
        )

    # Fire-and-forget into SmartQueue. The future is wired to a callback that
    # records any exception that escapes _execute (defensive — _execute already
    # catches its own errors).
    future = await queue.submit_nowait(
        _execute,
        category=TaskCategory.T2I,
        model_key=model_key,
    )

    def _on_done(fut: asyncio.Future) -> None:
        exc = fut.exception() if not fut.cancelled() else None
        if exc is not None:
            asyncio.ensure_future(_JOB_STORE.update(job.job_id, state="failed", error=str(exc)))

    future.add_done_callback(_on_done)

    logger.info("T2I job %s submitted (model=%s)", job.job_id, spec.alias)
    return T2IJobResponse(job_id=job.job_id, state=job.state, model=spec.alias)


@router.get("/status/{job_id}", response_model=T2IStatusResponse)
async def t2i_status(request: Request, job_id: str) -> T2IStatusResponse:
    """Poll T2I job status. Returns image_b64 once state == 'completed'."""
    _ = request  # request unused but kept for signature consistency
    job = await _JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")
    return T2IStatusResponse(
        job_id=job.job_id,
        state=job.state,
        progress=job.progress,
        model=job.model,
        image_b64=job.image_b64,
        image_url=None,
        seed_used=job.seed_used,
        processing_time=job.processing_time,
        error=job.error,
    )


@router.post("/cancel/{job_id}")
async def t2i_cancel(request: Request, job_id: str) -> dict[str, Any]:
    """Request cancellation of a t2i job."""
    _ = request
    ok = await _JOB_STORE.request_cancel(job_id)
    if not ok:
        raise HTTPException(404, f"Job {job_id} not found or already finished")
    return {"job_id": job_id, "cancelled": True}


@router.get("/models", response_model=T2IModelsResponse)
async def t2i_models(request: Request) -> T2IModelsResponse:
    """List available T2I aliases and per-model constraints."""
    mgr = _get_manager(request)
    entries = [T2IModelEntry(**m) for m in mgr.list_models()]
    return T2IModelsResponse(models=entries, default=mgr.default_alias)


# ---------------------------------------------------------------------------
# Character reference endpoints (Phase 6C-light)
# ---------------------------------------------------------------------------


@router.post("/characters/register", response_model=CharacterRegisterResponse)
async def t2i_characters_register(
    request: Request, body: CharacterRegisterRequest
) -> CharacterRegisterResponse:
    """Register (or replace) a character reference image + textual description.

    The image is decoded server-side, written to disk, optionally scored by
    insightface, and the character_id becomes addressable by future
    /generate calls via `character_ids`.
    """
    mgr = _get_manager(request)
    img = _decode_image(body.image_b64)

    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".png", prefix="char_ref_", delete=False
    ) as tmp:
        img.save(tmp, format="PNG")
        tmp_path = tmp.name

    try:
        meta = mgr.register_character_reference(
            body.character_id,
            tmp_path,
            name=body.name,
            description=body.description,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        logger.exception("Character registration failed: %s", body.character_id)
        raise HTTPException(500, f"registration failed: {e}") from e

    return CharacterRegisterResponse(
        character_id=str(meta["character_id"]),
        name=str(meta["name"]),
        description=str(meta.get("description") or ""),
        reference_image_path=str(meta["reference_image_path"]),
        face_score=float(meta.get("face_score") or 0.0),
    )


@router.get("/characters", response_model=CharacterListResponse)
async def t2i_characters_list(request: Request) -> CharacterListResponse:
    """List every registered character reference."""
    mgr = _get_manager(request)
    raw = mgr.list_characters()
    out: list[CharacterEntry] = []
    for m in raw:
        try:
            out.append(
                CharacterEntry(
                    character_id=str(m["character_id"]),
                    name=str(m.get("name") or m["character_id"]),
                    description=str(m.get("description") or ""),
                    reference_image_path=str(m.get("reference_image_path") or ""),
                    face_score=float(m.get("face_score") or 0.0),
                    registered_at=float(m.get("registered_at") or 0.0),
                )
            )
        except (KeyError, TypeError, ValueError):
            logger.debug("Skipping malformed character meta %s", m, exc_info=True)
    return CharacterListResponse(characters=out)


@router.delete("/characters/{character_id}")
async def t2i_characters_delete(
    request: Request, character_id: str
) -> dict[str, Any]:
    """Delete a registered character reference. Idempotent."""
    mgr = _get_manager(request)
    deleted = mgr.delete_character(character_id)
    return {"character_id": character_id, "deleted": deleted}
