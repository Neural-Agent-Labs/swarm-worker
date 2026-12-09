"""Vision (VLM) runtime plugin — image analysis via the wan2gp service.

Serves nal-net Hub jobs submitted with ``model_class="vlm"``.

IMPORTANT — verified against ``app/api/vision.py`` (the real router) before
writing this adapter: the wan2gp vision router only exposes these routes
under ``/api/vision/``:

    POST /vision/inference  -- single model inference on a *video* file
    POST /vision/batch      -- batch inference across multiple *video* files
    POST /vision/faces      -- detect faces/characters in a single *image*
    POST /vision/classify   -- taxonomy-constrained single *image* classification
    POST /vision/benchmark  -- compare models on the same *image*
    GET  /vision/models     -- list available vision models
    GET  /vision/presets    -- prompt presets

There is NO ``/api/vision/critique`` and NO ``/api/vision/label-masks``
endpoint anywhere in this codebase (grepped the whole repo for "critique" and
"label-masks"/"label_masks" — zero hits outside this file's own docstring).
The closest label-shaped routes are ``/v1/label/{whole-mesh,part-seg,rich-vision}``
(``app/api/label_*.py``), but those are a 3D-asset taxonomy-tagging pipeline
(they require an ``allowed_tags`` vocabulary and dispatch through
``VisionModelManager.classify_image``) — a different contract from a generic
photo "critique", not a drop-in match.

Per the "don't build a dummy adapter for an endpoint that doesn't exist"
instruction, this adapter implements ONLY the one sub-operation that has a
real, single-image endpoint: **faces** (``POST /api/vision/faces``). A job
submitted with ``params["operation"]`` (or ``"op"``/``"task"``) set to
``"critique"`` or ``"label-masks"`` raises a clear ``ValueError`` at submit()
time instead of silently misrouting or fabricating a result — the job fails
loudly and visibly instead of the worker lying about what it did.

Billing: ``/api/vision/faces`` returns a JSON face list, not a transformed
image — there is no meaningful visual artifact to upload. Rather than
re-uploading the analyzed photo (wasteful), this adapter uploads the
structured face-detection result as a small JSON file (mirroring the sidecar
pattern
``runtimes/pose_runtime.py`` already uses for its keypoints.json), and sets
``metadata["output_metrics"] = {"call": 1}`` explicitly — the Hub's
``gpu.vlm`` meter only accepts ``call|input_tokens|output_tokens``, so the
default content-type-based ``{"image": 1}`` inference would be silently
dropped by the Hub's unit whitelist. See the override support added to
``worker_agent/output_metrics.py``.

(``result_text`` used to be disqualified for a second reason: that completion
branch in ``worker_agent/agent.py`` never built a ``metadata`` dict at all, so
anything billed by call could not be metered through it. That is fixed — all
three branches now go through ``_adapter_metadata`` — but a JSON artifact is
still the right shape for a face list someone has to fetch later.)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from runtimes.common import check_service_health, detect_gpu, engine_auth_headers
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.vision")

MODEL_CLASS = "vlm"
CAPABILITIES = [MODEL_CLASS]

# Sub-operations this adapter actually implements against a real endpoint.
SUPPORTED_OPERATIONS = ("faces",)
# Sub-operations the Hub-side contract names but that have no wan2gp REST
# endpoint yet (see module docstring) — kept explicit so a job requesting one
# fails with a clear message instead of an AttributeError deep in httpx.
KNOWN_UNIMPLEMENTED_OPERATIONS = ("critique", "label-masks", "label_masks")

DEFAULT_PORT = int(
    os.getenv("NAL_NET_VISION_PORT", os.getenv("NAL_NET_T2I_PORT", "8050"))
)
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")


def _pick_image_b64(params: dict) -> str:
    for key in _IMAGE_PARAM_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        f"vlm job has no input image — expected one of {_IMAGE_PARAM_KEYS} in params"
    )


def _resolve_operation(params: dict) -> str:
    op = params.get("operation") or params.get("op") or params.get("task") or "faces"
    op = str(op).lower()
    if op in KNOWN_UNIMPLEMENTED_OPERATIONS:
        raise ValueError(
            f"vlm operation {op!r} has no corresponding wan2gp REST endpoint "
            "(checked app/api/vision.py — only /api/vision/faces exists for "
            "single-image VLM work). Not routing this job — see "
            "runtimes/vision_runtime.py module docstring."
        )
    if op not in SUPPORTED_OPERATIONS:
        raise ValueError(
            f"vlm operation {op!r} is not implemented by runtimes/vision_runtime.py "
            f"(supported: {SUPPORTED_OPERATIONS})"
        )
    return op


class VisionAdapter:
    """HTTP adapter for the wan2gp ``/api/vision/faces`` endpoint."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 120.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        # runtime_job_id -> FaceDetectionResponse payload from the service
        self._jobs: dict[str, dict] = {}

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        _ = job_type  # single-purpose runtime; alias routing already happened
        p = params or {}
        _resolve_operation(p)  # raises for critique/label-masks/unknown ops
        image_b64 = _pick_image_b64(p)

        body: dict = {"image": image_b64}
        if p.get("min_confidence") is not None:
            body["min_confidence"] = p["min_confidence"]
        if p.get("max_faces") is not None:
            body["max_faces"] = p["max_faces"]

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.post("/api/vision/faces", json=body)
            r.raise_for_status()
            data = r.json()

        job_id = uuid.uuid4().hex
        self._jobs[job_id] = data
        return job_id

    async def status(self, job_id: str) -> JobStatus:
        if job_id in self._jobs:
            return JobStatus(state="completed", progress=1.0)
        return JobStatus(state="failed", error=f"unknown vision job {job_id}")

    async def cancel(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _record(self, job_id: str) -> dict:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown vision job {job_id}")
        return record

    async def result_path(self, job_id: str) -> Path:
        """The job's deliverable is the structured face list, not an image —
        upload it as a small JSON artifact (see module docstring for why this
        is preferred over re-uploading the source photo or using result_text)."""
        record = self._record(job_id)
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"vision_faces_{job_id[:8]}_",
            suffix=".json",
            delete=False,
        )
        json.dump(record, tmp)
        tmp.close()
        return Path(tmp.name)

    async def result_metadata(self, job_id: str) -> dict:
        record = self._record(job_id)
        return {
            "faces": record.get("faces"),
            "image_width": record.get("image_width"),
            "image_height": record.get("image_height"),
            "processing_time": record.get("processing_time"),
            "model": "molmo2-4b",
            # gpu.vlm only whitelists call|input_tokens|output_tokens on the
            # Hub side; the default content-type inference for a json/image
            # artifact would produce {"image": 1}, which the Hub would drop.
            "output_metrics": {"call": 1},
        }

    def capabilities(self) -> list[str]:
        return list(CAPABILITIES)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Vision runs inside the main wan2gp service — installed iff the app's
    vision module is present (models themselves lazy-load in the service)."""
    return (Path(__file__).resolve().parent.parent / "app" / "vision" / "manager.py").exists()


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    """The same question `create_vision_runtime` asked to set `enabled`.

    Named and reused rather than re-spelled at the call site: this is the
    predicate `worker_agent.liveness` re-asks every minute, and a second
    spelling of it would let advertising and serving drift apart silently.
    """
    return check_service_health(port, require_gpu=True)


def create_vision_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = VisionAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    running = installed and is_service_running()

    return RuntimeInfo(
        id="vision",
        name="Vision Analysis — faces (wan2gp)",
        description=(
            "Face/character detection in a single photo via wan2gp Molmo2 "
            "(POST /api/vision/faces). Serves 'vlm' Hub jobs with "
            "operation='faces'; 'critique' and 'label-masks' are NOT served "
            "(no matching wan2gp REST endpoint — see module docstring)."
        ),
        category="inference",
        installed=installed,
        enabled=running,
        adapter=adapter,
        health=is_service_running if installed else None,
        capabilities=list(CAPABILITIES) if running else [],
        gpu_info=gpu,
    )
