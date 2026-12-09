"""Inpaint runtime plugin — SD-XL inpainting via the wan2gp service.

Serves nal-net Hub jobs submitted with ``model_class="inpaint"``. The heavy
lifting (SD-XL inpaint pipeline) lives in the wan2gp FastAPI service
(``app/inpaint``) — this adapter calls the real ``POST /api/inpaint/fill``
endpoint (verified against ``app/api/inpaint.py`` / ``app/inpaint/pipeline.py``:
takes base64 image + base64 mask, returns a base64 PNG result inline).

``POST /api/inpaint/fill`` is synchronous at the HTTP layer (queued on
SmartQueue internally, response only sent once the fill is done), so
``submit`` completes the job inline and ``status`` immediately reports
completed — mirroring ``runtimes/pose_runtime.py`` / ``runtimes/segment_runtime.py``.

Billing: the uploaded artifact is ``image/png``, so the existing
content-type based ``measure_output_metrics`` already yields
``{"image": 1}`` — the Hub's ``gpu.inpaint`` meter accepts that unit, so no
output_metrics override is needed here.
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

logger = logging.getLogger("runtime.inpaint")

MODEL_CLASS = "inpaint"
CAPABILITIES = [MODEL_CLASS]

DEFAULT_PORT = int(
    os.getenv("NAL_NET_INPAINT_PORT", os.getenv("NAL_NET_T2I_PORT", "8050"))
)
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")
_MASK_PARAM_KEYS = ("mask_b64", "mask")


def _pick(params: dict, keys: tuple[str, ...], what: str) -> str:
    for key in keys:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(f"inpaint job has no {what} — expected one of {keys} in params")


class InpaintAdapter:
    """HTTP adapter for the wan2gp ``/api/inpaint/fill`` endpoint."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 120.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        # runtime_job_id -> InpaintResponse payload from the service
        self._jobs: dict[str, dict] = {}

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        _ = job_type  # single-purpose runtime; alias routing already happened
        p = params or {}
        image_b64 = _pick(p, _IMAGE_PARAM_KEYS, "input image")
        mask_b64 = _pick(p, _MASK_PARAM_KEYS, "mask")

        body: dict = {
            "image": image_b64,
            "mask": mask_b64,
            "prompt": p.get("prompt", ""),
            "negative_prompt": p.get("negative_prompt", ""),
        }
        steps = p.get("num_inference_steps")
        if steps is None:
            steps = p.get("steps")
        if steps is not None:
            body["num_inference_steps"] = int(steps)
        guidance = p.get("guidance_scale")
        if guidance is None:
            guidance = p.get("guidance")
        if guidance is not None:
            body["guidance_scale"] = guidance
        w, h = p.get("width"), p.get("height")
        if w is not None:
            body["width"] = int(w)
        if h is not None:
            body["height"] = int(h)
        if p.get("seed") is not None:
            body["seed"] = p["seed"]

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.post("/api/inpaint/fill", json=body)
            r.raise_for_status()
            data = r.json()

        job_id = uuid.uuid4().hex
        self._jobs[job_id] = data
        return job_id

    async def status(self, job_id: str) -> JobStatus:
        if job_id in self._jobs:
            return JobStatus(state="completed", progress=1.0)
        return JobStatus(state="failed", error=f"unknown inpaint job {job_id}")

    async def cancel(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _record(self, job_id: str) -> dict:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown inpaint job {job_id}")
        return record

    async def result_path(self, job_id: str) -> Path:
        record = self._record(job_id)
        b64 = record.get("image")
        if not b64:
            # An empty Path() here would silently become
            # filename="" or "result.mp4" -> content_type=video/mp4 in
            # worker_agent/agent.py, failing the R2 upload with a confusing
            # error far from this job's actual cause. Fail loudly here
            # instead, at the point where the real problem is known.
            raise RuntimeError(
                f"inpaint job {job_id} completed with no 'image' in the "
                "/api/inpaint/fill response — nothing to upload"
            )
        raw = base64.b64decode(b64)
        tmp = tempfile.NamedTemporaryFile(
            suffix=".png", prefix=f"inpaint_{job_id[:8]}_", delete=False
        )
        tmp.write(raw)
        tmp.close()
        return Path(tmp.name)

    async def result_metadata(self, job_id: str) -> dict:
        record = self._record(job_id)
        return {
            "model": record.get("model"),
            "seed_used": record.get("seed"),
            "processing_time": record.get("processing_time"),
        }

    def capabilities(self) -> list[str]:
        return list(CAPABILITIES)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Inpainting runs inside the main wan2gp service — installed iff the
    app's inpaint module is present (the SD-XL pipeline itself lazy-loads)."""
    return (Path(__file__).resolve().parent.parent / "app" / "inpaint" / "pipeline.py").exists()


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    return check_service_health(port, require_gpu=True)


def create_inpaint_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = InpaintAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    # NOTE: /api/inpaint/status reports `available` only after the (lazily
    # loaded) pipeline has served a first request, so it cannot be used as a
    # pre-flight stub/real signal the way segment's status can. We gate on
    # reachability only, matching runtimes/t2i_runtime.py's convention.
    running = installed and is_service_running()

    return RuntimeInfo(
        id="inpaint",
        name="Image Inpainting (SD-XL)",
        description=(
            "Masked-region inpainting via wan2gp SD-XL. "
            "Serves 'inpaint' Hub jobs for photo retouch/fill workflows."
        ),
        category="inference",
        installed=installed,
        enabled=running,
        adapter=adapter,
        health=is_service_running if installed else None,
        capabilities=list(CAPABILITIES) if running else [],
        gpu_info=gpu,
    )
