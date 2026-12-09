"""Pose-extract runtime plugin — DWPose keypoints via the wan2gp service.

Serves nal-net Hub jobs submitted with model alias ``dwpose-extract``
(studioagent sends ``params = {"task": "pose_extract", "image_b64": ...}``;
the input image is also accepted under the standard t2i reference fields
``reference_image_b64`` / ``reference_image`` / ``image``).

Job result contract (what the worker reports back to the Hub):
  - main R2 artifact: ``skeleton_*.png`` — OpenPose-style visualization of the
    detected pose (image/png, so billing meters ``output_metrics = {"image": 1}``).
  - ``/complete`` ``metadata``:
      keypoints         [[x, y, confidence] x 17] — COCO-17 order, x/y 0..1
      keypoints_format  "coco17-xyc-normalized"
      keypoint_names    the 17 COCO joint names (self-describing payload)
      width / height    source image size in pixels
      model             "dwpose"
  - sidecar R2 artifact: ``keypoints.json`` (same payload as metadata) uploaded
    next to the main artifact — the Hub's ``GET /api/jobs/{id}`` response does
    NOT expose metadata, so polling consumers fetch the sidecar (its URL is
    ``metadata["extra_files"]["keypoints.json"]`` and is also derivable from
    the main ``result_url`` sibling path ``results/{job_id}/keypoints.json``).

The heavy lifting (DWPose model) lives in the wan2gp FastAPI service — this
adapter just calls ``POST /api/pose/extract`` and renders/normalizes locally
(PIL-only, no GPU in this process).

Enablement (config-driven, default ON when pose is served for real):
  - ``NAL_NET_POSE_EXTRACT=0``       force-disable the capability
  - ``NAL_NET_POSE_ALLOW_STUB=1``    advertise even when the service reports
                                     ``stub_mode`` (dev only — stub keypoints
                                     are fake and must not be billed)
  - ``NAL_NET_POSE_PORT``            engine port (falls back to
                                     ``NAL_NET_T2I_PORT``, then 8050)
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

logger = logging.getLogger("runtime.pose")

MODEL_ALIAS = "dwpose-extract"
CAPABILITIES = [MODEL_ALIAS, "pose_extract"]

DEFAULT_PORT = int(
    os.getenv("NAL_NET_POSE_PORT", os.getenv("NAL_NET_T2I_PORT", "8050"))
)
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

# Param keys we accept for the input image, in priority order. studioagent
# submits image_b64; the t2i-style reference fields are accepted too so the
# consumer can reuse its standard image-carrying field.
_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")


def _pick_image_b64(params: dict) -> str:
    for key in _IMAGE_PARAM_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        "pose_extract job has no input image — expected one of "
        f"{_IMAGE_PARAM_KEYS} in params"
    )


class PoseExtractAdapter:
    """HTTP adapter for the wan2gp /api/pose/extract endpoint.

    ``/api/pose/extract`` is synchronous at the HTTP layer (the service queues
    it on SmartQueue internally), so ``submit`` completes the job inline and
    ``status`` immediately reports completed.
    """

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 300.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        # runtime_job_id -> extraction result from the service
        self._jobs: dict[str, dict] = {}

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        _ = job_type  # single-purpose runtime; alias routing already happened
        image_b64 = _pick_image_b64(params or {})

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.post("/api/pose/extract", json={"image": image_b64})
            r.raise_for_status()
            data = r.json()

        job_id = uuid.uuid4().hex
        self._jobs[job_id] = data
        return job_id

    async def status(self, job_id: str) -> JobStatus:
        if job_id in self._jobs:
            return JobStatus(state="completed", progress=1.0)
        return JobStatus(state="failed", error=f"unknown pose job {job_id}")

    async def cancel(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _record(self, job_id: str) -> dict:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown pose job {job_id}")
        return record

    async def result_path(self, job_id: str) -> Path:
        """Render the skeleton visualization PNG — the job's main artifact."""
        from app.pose.render import render_skeleton

        record = self._record(job_id)
        img = render_skeleton(
            record.get("keypoints", []),
            int(record.get("width", 0) or 1),
            int(record.get("height", 0) or 1),
        )
        tmp = tempfile.NamedTemporaryFile(
            prefix=f"skeleton_{job_id[:8]}_", suffix=".png", delete=False
        )
        img.save(tmp, format="PNG")
        tmp.close()
        return Path(tmp.name)

    def _keypoints_payload(self, job_id: str) -> dict:
        from app.pose.manager import COCO_KEYPOINT_NAMES
        from app.pose.render import normalize_keypoints

        record = self._record(job_id)
        width = int(record.get("width", 0) or 1)
        height = int(record.get("height", 0) or 1)
        return {
            "keypoints": normalize_keypoints(
                record.get("keypoints", []), width, height
            ),
            "keypoints_format": "coco17-xyc-normalized",
            "keypoint_names": list(COCO_KEYPOINT_NAMES),
            "width": width,
            "height": height,
            "model": record.get("model", "dwpose"),
            "processing_time": record.get("processing_time"),
        }

    async def result_metadata(self, job_id: str) -> dict:
        """Keypoints ride the Hub /complete ``metadata`` field (persisted into
        Job.extra and fired on the job_complete callback event)."""
        return self._keypoints_payload(job_id)

    async def extra_result_files(self, job_id: str) -> list[tuple[str, Path, str]]:
        """Sidecar keypoints.json for consumers that only see result_url."""
        payload = self._keypoints_payload(job_id)
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"keypoints_{job_id[:8]}_",
            suffix=".json",
            delete=False,
        )
        json.dump(payload, tmp)
        tmp.close()
        return [("keypoints.json", Path(tmp.name), "application/json")]

    def capabilities(self) -> list[str]:
        return list(CAPABILITIES)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Pose extraction runs inside the main wan2gp service — installed iff the
    app's pose module is present (DWPose itself lazy-loads in the service)."""
    return (Path(__file__).resolve().parent.parent / "app" / "pose" / "manager.py").exists()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _fetch_pose_status(port: int) -> dict | None:
    """GET /api/pose/status from the local service; None if unreachable."""
    import httpx

    try:
        with httpx.Client(timeout=8, headers=engine_auth_headers()) as c:
            r = c.get(f"http://localhost:{port}/api/pose/status")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


def _should_enable(status: dict | None) -> bool:
    """Decide whether to advertise dwpose-extract given the service's pose
    status. Default ON when the service serves real pose; stub mode is only
    advertised with NAL_NET_POSE_ALLOW_STUB=1 (stub keypoints are fake — a
    billed job must not return them)."""
    if not _env_flag("NAL_NET_POSE_EXTRACT", True):
        logger.info("Pose-extract runtime disabled via NAL_NET_POSE_EXTRACT")
        return False
    if not status or not status.get("available"):
        return False
    if status.get("stub_mode") and not _env_flag("NAL_NET_POSE_ALLOW_STUB", False):
        logger.warning(
            "wan2gp pose module is in stub mode — NOT advertising %s "
            "(set NAL_NET_POSE_ALLOW_STUB=1 to allow stub keypoints in dev)",
            MODEL_ALIAS,
        )
        return False
    return True


def is_ready(port: int = DEFAULT_PORT) -> bool:
    """The same question `create_pose_runtime` asked to set `enabled`.

    Named and reused rather than re-spelled at the call site: this is the
    predicate `worker_agent.liveness` re-asks every minute, and a second
    spelling of it would let advertising and serving drift apart silently.
    """
    return check_service_health(port, require_gpu=True) and _should_enable(
        _fetch_pose_status(port)
    )


def create_pose_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = PoseExtractAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    enabled = installed and is_ready()

    return RuntimeInfo(
        id="pose",
        name="Pose Extraction (DWPose)",
        description=(
            "COCO-17 human pose keypoint extraction via wan2gp DWPose. "
            "Serves 'dwpose-extract' Hub jobs for Comic Studio pose workflows."
        ),
        category="inference",
        installed=installed,
        enabled=enabled,
        adapter=adapter,
        health=is_ready if installed else None,
        capabilities=list(CAPABILITIES) if enabled else [],
        gpu_info=gpu,
    )
