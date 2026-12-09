"""Enhance runtime plugin — Real-ESRGAN single-image upscaling via wan2gp.

Serves nal-net Hub jobs submitted with ``model_class="enhance"``. Calls the
real ``POST /api/enhance/image`` endpoint (added alongside this adapter —
see ``app/api/enhance.py``), which reuses the exact same lazily-loaded
``ESRGANModel`` instance as the pre-existing video upscale path
(``/api/enhance/upscale``) — no second model load, no double VRAM cost.

``POST /api/enhance/image`` is synchronous at the HTTP layer (queued on
SmartQueue internally, response only sent once the upscale is done), so
``submit`` completes the job inline and ``status`` immediately reports
completed — mirroring ``runtimes/segment_runtime.py`` / ``runtimes/inpaint_runtime.py``.

Billing: the Hub's ``gpu.enhance`` meter accepts ``megapixel|megapixels|image``
but NOT a flat per-job count — an upscale's cost scales with the RESULT
resolution, so this adapter always overrides
``metadata["output_metrics"] = {"megapixel": <result width*height/1e6>}``
computed from the endpoint's own reported post-upscale width/height (never
re-derived from content-type, which would default to the wrong
``{"image": 1}``).

Refusal is a feature here, and it is fast on purpose. Real-ESRGAN weights are
not in ``worker-models.curated.json`` and ``realesrgan``/``basicsr`` are in
neither ``pyproject.toml`` nor ``Dockerfile.worker``, so a stock worker cannot
really upscale — and ``ESRGANModel.load()`` answers that by quietly resizing
with PIL instead. Three gates, in order of how early they can say no:

  1. ``create_enhance_runtime`` -> ``_should_enable``: do not advertise
     ``enhance`` at all unless the engine reports a real model.
  2. ``EnhanceAdapter.submit`` -> ``_refuse_if_unavailable``: ask again per
     job, because the hub caches capabilities and a package can disappear
     after we last said yes. Raises ``EnhanceUnavailable`` before the upscale
     is attempted.
  3. ``EnhanceAdapter.submit``, after the POST: the response's own ``model``
     label. Packages can be importable and the load still fail.

A refusal that arrives after a timeout is not a refusal — the caller cannot
tell it from a hang while it waits, and studioagent's ``nal_net.timeout_seconds``
is 100. Hence a separate, small connect budget (``_timeouts``): the generous
one belongs to a real upscale, not to discovering that nothing is listening.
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

logger = logging.getLogger("runtime.enhance")

MODEL_CLASS = "enhance"
CAPABILITIES = [MODEL_CLASS]

DEFAULT_PORT = int(
    os.getenv("NAL_NET_ENHANCE_PORT", os.getenv("NAL_NET_T2I_PORT", "8050"))
)
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

# Seconds. Both deliberately small: they bound how long a MISSING engine takes
# to say it is missing, not how long a real upscale may take.
_CONNECT_TIMEOUT = 5.0
_PREFLIGHT_TIMEOUT = 8.0

_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")


def _pick_image_b64(params: dict) -> str:
    for key in _IMAGE_PARAM_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        f"enhance job has no input image — expected one of {_IMAGE_PARAM_KEYS} in params"
    )


def _pick_scale_factor(params: dict) -> int:
    value = params.get("scale_factor")
    if value is None:
        value = params.get("scale")
    return int(value) if value is not None else 2


class EnhanceUnavailable(RuntimeError):
    """This worker cannot serve a real Real-ESRGAN upscale right now.

    Raised from ``submit()`` — before any upscale is attempted — so the job
    fails in seconds with a reason a human can read, instead of the caller
    sitting out a timeout. Refusing slowly is the defect this class exists to
    prevent: a hung request and a refused one look identical from the outside
    for as long as the wait lasts, and the wait is where the user gives up.

    It also protects the bill. ``ESRGANModel.load()`` falls back to a PIL
    LANCZOS resize when ``realesrgan``/``basicsr`` are missing, and that resize
    is metered at full post-upscale megapixel price. Better to fail the job
    than to charge for a resize that was never an upscale.
    """


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _unavailable_reason(status: dict | None) -> str | None:
    """Why a real Real-ESRGAN upscale is not on offer — or None if it is.

    One predicate, two callers, deliberately: ``_should_enable`` asks it at
    registration time (do we advertise ``enhance`` at all) and
    ``EnhanceAdapter.submit`` asks it again per job (is the answer still yes).
    The second is not redundant. Registration happens once, capabilities are
    cached hub-side, and a package can be removed or the engine restarted in
    stub mode long after we last said we could do this. Whoever routes a job
    here on stale information must get an immediate refusal, not a 300-second
    upscale that returns a resize.

    ``/api/enhance/status`` -> ``EnhanceManager.list_capabilities()`` exposes
    both signals, and neither requires the model to have been loaded first:
    ``stub_mode`` (the constructor flag) and ``real_model_available``
    (``esrgan_model.packages_installed()``, an ``importlib.util.find_spec``
    check with no import and no side effects).

    ``realesrgan``/``basicsr`` are NOT in pyproject.toml, poetry.lock or
    Dockerfile.worker, so on a stock deploy the fallback path is the LIKELY
    one, not an edge case. That is why the answer here is a refusal and not a
    warning.
    """
    if not status:
        return (
            "the wan2gp engine did not answer GET /api/enhance/status "
            f"on port {DEFAULT_PORT} — it is not running, or not ours"
        )
    if status.get("status") != "ready":
        return (
            "the wan2gp enhance module reports "
            f"status={status.get('status')!r}, not 'ready'"
        )
    caps = {c.get("name"): c for c in status.get("capabilities", [])}
    esrgan = caps.get("realesrgan")
    if not esrgan:
        return (
            "the wan2gp enhance module lists no 'realesrgan' capability "
            "(GET /api/enhance/status)"
        )
    if _env_flag("NAL_NET_ENHANCE_ALLOW_STUB", False):
        return None
    if esrgan.get("stub_mode"):
        return (
            "the wan2gp enhance module is in stub mode, so an upscale here "
            "would be a PIL LANCZOS resize billed at full ESRGAN megapixel "
            "price (set NAL_NET_ENHANCE_ALLOW_STUB=1 to allow this in dev)"
        )
    if not esrgan.get("real_model_available", True):
        return (
            "realesrgan/basicsr are not installed on this wan2gp host, so "
            "upscale_image() would silently fall back to a PIL LANCZOS resize "
            "billed at full ESRGAN megapixel price (set "
            "NAL_NET_ENHANCE_ALLOW_STUB=1 to allow this in dev)"
        )
    return None


class EnhanceAdapter:
    """HTTP adapter for the wan2gp ``/api/enhance/image`` endpoint.

    ``submit()`` blocks for the FULL round trip — SmartQueue wait plus the
    actual upscale — inside one HTTP call (``/api/enhance/image`` only
    responds once the job is done; see module docstring). Because
    ``status()`` therefore always reports "completed" immediately,
    ``worker_agent.agent``'s progress-poll loop never runs for this adapter
    and ``JOB_TIMEOUT`` never applies — this client-side httpx timeout is
    the ONLY ceiling on a slow/queued upscale. 300s matches
    ``runtimes/pose_runtime.py``'s default, set for the identical reason.
    """

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 300.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        # runtime_job_id -> ImageUpscaleResponse payload from the service
        self._jobs: dict[str, dict] = {}

    def _timeouts(self):
        """Long read, short connect.

        ``self._timeout`` has to be generous because it is the only ceiling on
        a queued upscale (see the class docstring). Applying that same number
        to the CONNECT phase would mean an engine that is simply not there
        takes five minutes to say so — a refusal indistinguishable from a hang
        for the whole five minutes. The connect phase has no legitimate reason
        to be slow against localhost, so it gets its own small budget.
        """
        import httpx

        return httpx.Timeout(self._timeout, connect=_CONNECT_TIMEOUT)

    async def _refuse_if_unavailable(self) -> None:
        """Fail now, with a reason, rather than upscale into a refusal later.

        ``GET /api/enhance/status`` builds a dict from flags already in memory
        — no model load, no GPU, no disk — so this costs a localhost round trip
        against a job that is about to spend GPU-minutes. See
        ``_unavailable_reason`` for why the registration-time gate is not
        enough on its own.
        """
        import httpx

        try:
            async with httpx.AsyncClient(
                base_url=self._base,
                timeout=httpx.Timeout(_PREFLIGHT_TIMEOUT, connect=_CONNECT_TIMEOUT),
                headers=engine_auth_headers(),
            ) as c:
                r = await c.get("/api/enhance/status")
                r.raise_for_status()
                status = r.json()
        except Exception as e:
            raise EnhanceUnavailable(
                f"cannot reach the wan2gp enhance module at {self._base}: {e}"
            ) from e

        reason = _unavailable_reason(status)
        if reason:
            raise EnhanceUnavailable(f"refusing this enhance job — {reason}")

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        _ = job_type  # single-purpose runtime; alias routing already happened
        p = params or {}
        image_b64 = _pick_image_b64(p)
        scale_factor = _pick_scale_factor(p)

        await self._refuse_if_unavailable()

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeouts(), headers=engine_auth_headers()
        ) as c:
            r = await c.post(
                "/api/enhance/image",
                json={"image": image_b64, "scale_factor": scale_factor},
            )
            r.raise_for_status()
            data = r.json()

        # Last line of defence, and the only one that reads the artifact that
        # was actually produced. The pre-flight above answers "can the engine
        # do this"; `model` answers "did it". They can disagree — the packages
        # can be importable while the load still failed — and the megapixel
        # meter cannot tell an upscale from a resize.
        model = data.get("model")
        if model != "realesrgan" and not _env_flag("NAL_NET_ENHANCE_ALLOW_STUB", False):
            raise EnhanceUnavailable(
                f"/api/enhance/image returned model={model!r}, not 'realesrgan' — "
                "the result is a PIL LANCZOS resize, and metering it by output "
                "megapixels would charge ESRGAN price for it. Failing the job "
                "instead (set NAL_NET_ENHANCE_ALLOW_STUB=1 to allow this in dev)"
            )

        job_id = uuid.uuid4().hex
        self._jobs[job_id] = data
        return job_id

    async def status(self, job_id: str) -> JobStatus:
        if job_id in self._jobs:
            return JobStatus(state="completed", progress=1.0)
        return JobStatus(state="failed", error=f"unknown enhance job {job_id}")

    async def cancel(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _record(self, job_id: str) -> dict:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown enhance job {job_id}")
        return record

    async def result_path(self, job_id: str) -> Path:
        record = self._record(job_id)
        b64 = record.get("image")
        if not b64:
            # An empty Path() here would silently become
            # filename="" or "result.mp4" -> content_type=video/mp4 in
            # worker_agent/agent.py, and the R2 upload would then fail with
            # a confusing error far from this job's actual cause. Fail
            # loudly here instead, at the point where the real problem is
            # known.
            raise RuntimeError(
                f"enhance job {job_id} completed with no 'image' in the "
                "/api/enhance/image response — nothing to upload"
            )
        raw = base64.b64decode(b64)
        tmp = tempfile.NamedTemporaryFile(
            suffix=".png", prefix=f"enhance_{job_id[:8]}_", delete=False
        )
        tmp.write(raw)
        tmp.close()
        return Path(tmp.name)

    async def result_metadata(self, job_id: str) -> dict:
        record = self._record(job_id)
        width = record.get("width") or 0
        height = record.get("height") or 0
        metadata = {
            "model": record.get("model", "realesrgan"),
            "original_width": record.get("original_width"),
            "original_height": record.get("original_height"),
            "width": width,
            "height": height,
            "scale_factor": record.get("scale_factor"),
            "processing_time": record.get("processing_time"),
        }
        if width and height:
            # gpu.enhance bills by output megapixels, not a flat per-job
            # count — content-type inference would otherwise yield the
            # wrong {"image": 1} for an image/png artifact.
            metadata["output_metrics"] = {
                "megapixel": round((width * height) / 1_000_000, 3)
            }
        else:
            # Currently unreachable — ImageUpscaleResponse.width/height are
            # required fields — but if a future response ever omits them,
            # omitting the key here (rather than emitting a fake
            # {"megapixel": 0.0}) lets measure_output_metrics() fall back to
            # its content-type heuristic ({"image": 1} for image/png) instead
            # of silently zero-billing the job.
            logger.warning(
                "enhance job %s has no width/height — omitting output_metrics "
                "override; nal-net will fall back to content-type metering",
                job_id,
            )
        return metadata

    def capabilities(self) -> list[str]:
        return list(CAPABILITIES)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Enhance runs inside the main wan2gp service — installed iff the app's
    enhance module is present (Real-ESRGAN itself lazy-loads in the service)."""
    return (Path(__file__).resolve().parent.parent / "app" / "enhance" / "manager.py").exists()


def _fetch_enhance_status(port: int) -> dict | None:
    """GET /api/enhance/status from the local service; None if unreachable."""
    import httpx

    try:
        with httpx.Client(
            timeout=_PREFLIGHT_TIMEOUT, headers=engine_auth_headers()
        ) as c:
            r = c.get(f"http://localhost:{port}/api/enhance/status")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


def _should_enable(status: dict | None) -> bool:
    """Whether to advertise ``enhance`` at all — the registration-time gate.

    Same predicate the per-job refusal uses (``_unavailable_reason``), so the
    two can never drift into advertising something ``submit()`` would refuse.
    Here an unavailable engine is merely a reason not to offer the capability;
    there it is a reason to fail a job that was routed anyway.
    """
    if not _env_flag("NAL_NET_ENHANCE_ENABLE", True):
        logger.info("Enhance runtime disabled via NAL_NET_ENHANCE_ENABLE")
        return False
    reason = _unavailable_reason(status)
    if reason:
        logger.warning("NOT advertising %s: %s", MODEL_CLASS, reason)
        return False
    return True


def is_ready(port: int = DEFAULT_PORT) -> bool:
    """The same question `create_enhance_runtime` asked to set `enabled`.

    Named and reused rather than re-spelled at the call site: this is the
    predicate `worker_agent.liveness` re-asks every minute, and a second
    spelling of it would let advertising and serving drift apart silently.
    """
    return check_service_health(port, require_gpu=True) and _should_enable(
        _fetch_enhance_status(port)
    )


def create_enhance_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = EnhanceAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    enabled = installed and is_ready()

    return RuntimeInfo(
        id="enhance",
        name="Image Upscale (Real-ESRGAN)",
        description=(
            "Single-image super-resolution via wan2gp Real-ESRGAN. "
            "Serves 'enhance' Hub jobs for photo upscale workflows."
        ),
        category="inference",
        installed=installed,
        enabled=enabled,
        adapter=adapter,
        health=is_ready if installed else None,
        capabilities=list(CAPABILITIES) if enabled else [],
        gpu_info=gpu,
    )
