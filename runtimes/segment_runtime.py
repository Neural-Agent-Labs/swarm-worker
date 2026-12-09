"""Segment runtime plugin — SAM 2 image segmentation via the wan2gp service.

Serves nal-net Hub jobs submitted with ``model_class="image_segment"``. The
heavy lifting (SAM 2) lives in the wan2gp FastAPI service (``app/segment``) —
this adapter calls the real ``POST /api/segment/image`` endpoint (verified
against ``app/api/segment.py`` / ``app/segment/manager.py``) and materializes
the best-scoring mask as the job's billable artifact.

``POST /api/segment/image`` is synchronous at the HTTP layer (the service
queues it on SmartQueue internally and awaits completion before responding),
so ``submit`` completes the job inline and ``status`` immediately reports
completed — mirroring ``runtimes/pose_runtime.py``.

Billing: the uploaded artifact is ``image/png`` (a mask), so the existing
content-type based ``measure_output_metrics`` already yields
``{"image": 1}`` — the Hub's ``gpu.segment`` meter accepts exactly that unit,
so no output_metrics override is needed here (contrast with
``runtimes/vision_runtime.py``, which does need one).
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import uuid
from pathlib import Path

from runtimes.common import check_service_health, detect_gpu, engine_auth_headers
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.segment")

MODEL_CLASS = "image_segment"
CAPABILITIES = [MODEL_CLASS]

DEFAULT_PORT = int(
    os.getenv("NAL_NET_SEGMENT_PORT", os.getenv("NAL_NET_T2I_PORT", "8050"))
)
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

# Param keys accepted for the input image, in priority order (same convention
# as runtimes/pose_runtime.py so consumers can reuse one image-carrying field
# across photo job types).
_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")


def _pick_image_b64(params: dict) -> str:
    for key in _IMAGE_PARAM_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        f"image_segment job has no input image — expected one of {_IMAGE_PARAM_KEYS} in params"
    )


class SegmentAdapter:
    """HTTP adapter for the wan2gp ``/api/segment/image`` endpoint."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 120.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        # runtime_job_id -> {"image"} response payload from the service
        self._jobs: dict[str, dict] = {}

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        _ = job_type  # single-purpose runtime; alias routing already happened
        p = params or {}
        image_b64 = _pick_image_b64(p)
        prompts = p.get("prompts")
        if not prompts:
            raise ValueError(
                "image_segment job requires 'prompts' (list of SAM2 point/box "
                "prompts: [{'type': 'point'|'box', 'coords': [...], 'label': 0|1}])"
            )

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.post(
                "/api/segment/image",
                json={"image": image_b64, "prompts": prompts},
            )
            r.raise_for_status()
            data = r.json()

        job_id = uuid.uuid4().hex
        self._jobs[job_id] = data
        return job_id

    async def status(self, job_id: str) -> JobStatus:
        if job_id in self._jobs:
            return JobStatus(state="completed", progress=1.0)
        return JobStatus(state="failed", error=f"unknown segment job {job_id}")

    async def cancel(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _record(self, job_id: str) -> dict:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown segment job {job_id}")
        return record

    async def result_path(self, job_id: str) -> Path:
        """Materialize the best-scoring mask as the job's main artifact."""
        record = self._record(job_id)
        masks = record.get("masks") or []
        if not masks:
            # An empty Path() here would silently become
            # filename="" or "result.mp4" -> content_type=video/mp4 in
            # worker_agent/agent.py, failing the R2 upload with a confusing
            # error far from this job's actual cause. Fail loudly here
            # instead, at the point where the real problem is known.
            raise RuntimeError(
                f"image_segment job {job_id} completed with no masks in the "
                "/api/segment/image response — nothing to upload"
            )
        scores = record.get("scores") or []
        best_idx = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        raw = base64.b64decode(masks[best_idx])
        tmp = tempfile.NamedTemporaryFile(
            suffix=".png", prefix=f"segment_{job_id[:8]}_", delete=False
        )
        tmp.write(raw)
        tmp.close()
        return Path(tmp.name)

    async def result_metadata(self, job_id: str) -> dict:
        record = self._record(job_id)
        return {
            "num_masks": len(record.get("masks") or []),
            "scores": record.get("scores"),
            "processing_time": record.get("processing_time"),
            "model": "sam2",
        }

    def capabilities(self) -> list[str]:
        return list(CAPABILITIES)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Segmentation runs inside the main wan2gp service — installed iff the
    app's segment module is present (SAM 2 itself lazy-loads in the service)."""
    return (Path(__file__).resolve().parent.parent / "app" / "segment" / "manager.py").exists()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _fetch_segment_status(port: int) -> dict | None:
    """GET /api/segment/status from the local service; None if unreachable."""
    import httpx

    try:
        with httpx.Client(timeout=8, headers=engine_auth_headers()) as c:
            r = c.get(f"http://localhost:{port}/api/segment/status")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


def _should_enable(status: dict | None) -> bool:
    """Default ON when the service reports real SAM 2; stub masks are only
    advertised with NAL_NET_SEGMENT_ALLOW_STUB=1 (dev only — a billed job
    must not return a fake mask)."""
    if not _env_flag("NAL_NET_SEGMENT_ENABLE", True):
        logger.info("Segment runtime disabled via NAL_NET_SEGMENT_ENABLE")
        return False
    if not status or not status.get("available"):
        return False
    if status.get("stub_mode") and not _env_flag("NAL_NET_SEGMENT_ALLOW_STUB", False):
        logger.warning(
            "wan2gp segment module is in stub mode — NOT advertising %s "
            "(set NAL_NET_SEGMENT_ALLOW_STUB=1 to allow stub masks in dev)",
            MODEL_CLASS,
        )
        return False
    return True


def is_ready(port: int = DEFAULT_PORT) -> bool:
    """The same question `create_segment_runtime` asked to set `enabled`.

    Named and reused rather than re-spelled at the call site: this is the
    predicate `worker_agent.liveness` re-asks every minute, and a second
    spelling of it would let advertising and serving drift apart silently.
    """
    return check_service_health(port, require_gpu=True) and _should_enable(
        _fetch_segment_status(port)
    )


def create_segment_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = SegmentAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    enabled = installed and is_ready()

    return RuntimeInfo(
        id="segment",
        name="Image Segmentation (SAM 2)",
        description=(
            "Single-image object segmentation via wan2gp SAM 2. "
            "Serves 'image_segment' Hub jobs for photo cutout/selection workflows."
        ),
        category="inference",
        installed=installed,
        enabled=enabled,
        adapter=adapter,
        health=is_ready if installed else None,
        capabilities=list(CAPABILITIES) if enabled else [],
        gpu_info=gpu,
    )
