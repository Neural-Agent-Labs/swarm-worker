"""T2I runtime plugin — text-to-image via the wan2gp FastAPI service.

HTTP wrapper over POST /api/t2i/generate etc. Capabilities exposed to the
worker_agent dispatch loop: t2i, image_gen, image_edit. The "image_edit"
capability covers qwen-image-edit i2i + inpaint workflows.
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile
from pathlib import Path

from runtimes.common import check_service_health, detect_gpu, engine_auth_headers
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus, RuntimeAdapter  # noqa: F401

logger = logging.getLogger("runtime.t2i")

ENGINE_DIR = Path(__file__).resolve().parent.parent / "Wan2GP"
# Port is env-overridable so multiple workers on one host can each target their
# own wan2gp engine (e.g. one engine per GPU). Defaults to the legacy 8050.
DEFAULT_PORT = int(os.getenv("NAL_NET_T2I_PORT", "8050"))
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

# Every spelling a submitter may use for "the picture to work on".
#
# Identical to the lists in inpaint_runtime, enhance_runtime, pose_runtime and
# segment_runtime — this runtime was the only one of the five that read just
# `reference_image*`, and it is the one an edit job actually lands on.
#
# The gap was not cosmetic. `image_b64` is the name nal-net's own catalog
# requires (`model_routing._IMAGE_TO_EDIT` = image_url | image_b64), the name
# its cloud bridge reads, and the name the Photo Lab batch path has always
# sent. A job carrying only that key reached this adapter, found no reference
# image, and was submitted to the engine as a plain text-to-image — a full
# repaint of the frame, returned as a success with no warning anywhere. Silence
# is the whole problem: an edit that quietly becomes a generation looks like a
# model that ignored its instructions.
#
# `image_url` is deliberately absent: this adapter posts base64 to a localhost
# engine and has no fetcher. A URL-only job is a job for the hub's cloud
# bridge, and pretending to accept one here would fail later and further away.
_IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")
_MASK_PARAM_KEYS = ("mask_b64", "mask")


def _pick(params: dict, keys: tuple[str, ...]) -> str | None:
    """First key that carries something. None when the job has none of them.

    Absence is legal here, unlike in inpaint_runtime: this endpoint serves
    text-to-image too, and a t2i job has no image by definition. A key that is
    present but EMPTY is treated as absent — the engine would take `""` for a
    reference image and silently produce a t2i result, which is the failure
    this list exists to prevent, arriving one step later.
    """
    for key in keys:
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    return None


class T2IAdapter:
    """HTTP adapter for wan2gp text-to-image endpoints."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 60.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        # job_type is ignored here — t2i has a single endpoint that branches
        # on whether reference_image/mask is present.
        _ = job_type
        # Accept BOTH the wan2gp-engine param names AND the NalNetClient contract
        # that studioagent / nal-music submit (steps, guidance, *_b64). The hub
        # passes whatever the consumer sent straight through, so the adapter is
        # the single place that reconciles the two vocabularies.
        payload: dict = {
            "model": params.get("model") or params.get("alias") or "z-image-turbo",
            "prompt": params.get("prompt", ""),
            "negative_prompt": params.get("negative_prompt", ""),
            "width": int(params.get("width", 1024)),
            "height": int(params.get("height", 1024)),
        }
        steps = params.get("num_inference_steps")
        if steps is None:
            steps = params.get("steps")
        if steps is not None:
            payload["num_inference_steps"] = steps
        guidance = params.get("guidance_scale")
        if guidance is None:
            guidance = params.get("guidance")
        if guidance is not None:
            payload["guidance_scale"] = guidance
        if params.get("seed") is not None:
            payload["seed"] = params["seed"]
        ref = _pick(params, _IMAGE_PARAM_KEYS)
        if ref is not None:
            payload["reference_image"] = ref
        mask = _pick(params, _MASK_PARAM_KEYS)
        if mask is not None:
            payload["mask"] = mask
        # Pass-through extras the consumer may add (character_ids, control_*).
        for key in ("character_ids", "control_mode", "control_strength", "control_image_b64"):
            if params.get(key) is not None:
                payload[key] = params[key]
        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.post("/api/t2i/generate", json=payload)
            r.raise_for_status()
            return r.json()["job_id"]

    async def status(self, job_id: str) -> JobStatus:
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.get(f"/api/t2i/status/{job_id}")
            r.raise_for_status()
            data = r.json()
            return JobStatus(
                state=data.get("state", "pending"),
                progress=data.get("progress", 0.0),
                step=None,
                total_steps=None,
                error=data.get("error"),
            )

    async def cancel(self, job_id: str) -> None:
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            await c.post(f"/api/t2i/cancel/{job_id}")

    async def required_vram_gb(self, model: str) -> float | None:
        """VRAM (GB) the engine reports a t2i model needs, for the worker's
        pre-dispatch VRAM gate. Returns None when the model is unknown or the
        engine can't be reached so the gate fails OPEN (lets the job run) rather
        than wrongly declining it."""
        import httpx

        try:
            async with httpx.AsyncClient(
                base_url=self._base, timeout=10, headers=engine_auth_headers()
            ) as c:
                r = await c.get("/api/t2i/models")
                r.raise_for_status()
                for m in r.json().get("models", []):
                    if m.get("alias") == model:
                        v = m.get("vram_gb")
                        return float(v) if v is not None else None
        except Exception:
            return None
        return None

    async def result_path(self, job_id: str) -> Path:
        """Materialize the image output to a file path.

        The wan2gp t2i endpoint returns the image inline as base64. We decode
        it to a temp file so the worker_agent uploader can stream it like any
        other artifact. If image_url ever lands on the response (future work),
        prefer that path.
        """
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.get(f"/api/t2i/status/{job_id}")
            r.raise_for_status()
            data = r.json()
        url = data.get("image_url")
        if url:
            return Path(url)
        b64 = data.get("image_b64")
        if not b64:
            return Path()
        raw = base64.b64decode(b64)
        tmp = tempfile.NamedTemporaryFile(
            suffix=".png",
            prefix=f"t2i_{job_id}_",
            delete=False,
        )
        tmp.write(raw)
        tmp.close()
        return Path(tmp.name)

    async def result_metadata(self, job_id: str) -> dict:
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            r = await c.get(f"/api/t2i/status/{job_id}")
            r.raise_for_status()
            data = r.json()
        return {
            "model": data.get("model"),
            "seed_used": data.get("seed_used"),
            "processing_time": data.get("processing_time"),
        }

    def capabilities(self) -> list[str]:
        return ["t2i", "image_gen", "image_edit"]

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """T2I runs inside the main wan2gp service — installed iff the engine is."""
    return (ENGINE_DIR / "wgp.py").exists()


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    return check_service_health(port, require_gpu=True)


def _weights_on_disk(model_type: str) -> bool | None:
    """True/False when the engine's checkpoints for `model_type` can be checked.

    None means "unknowable" (no launcher in this checkout, or the engine tree is
    not where we expect) and the caller then advertises the alias anyway -- a
    worker that cannot introspect its own disk must not silently drop off the
    network.

    The video runtime already gates on this; t2i did not, so a fresh install
    advertised `z-image-turbo` with no weights, won an image job in under a
    second, and then downloaded 4.4 GB *inside* the job while the consumer
    watched a render that had not started. Measured 2026-08-22.

    The check reads `engine-model-files.json`, the engine's own enumeration.
    It used to read `_engine_urls`, i.e. `defaults/<model_type>.json`, which
    names the transformer and nothing else -- so z-image passed this gate with
    its Qwen3 text encoder (`ckpts/Qwen3/`, ~9 GB) entirely absent, and every
    z-image alias was advertised on a machine that had none of it. None here
    means the snapshot has no fresh entry for `model_type`, and the caller
    advertises the alias rather than dropping a model it cannot reason about.
    """
    try:
        import model_manager
    except Exception:  # noqa: BLE001 - a models-only checkout has no launcher
        return None
    try:
        required = model_manager._engine_required_files(model_type)
        if not required:
            return None
        return all(
            model_manager._entry_is_present(ENGINE_DIR, entry) for entry in required
        )
    except Exception as exc:  # noqa: BLE001 - never let this stop registration
        logger.warning("could not check weights for %s (%s) — advertising it", model_type, exc)
        return None


def _fitting_model_aliases(port: int, gpu_vram_mb: int) -> list[str]:
    """Engine t2i model aliases whose VRAM need fits this GPU.

    Advertising the concrete aliases (z-image-turbo, flux-schnell, ...) in
    ADDITION to the coarse caps is what lets the hub route a real consumer job
    to a capable worker: studioagent / nal-music submit `model=<alias>`, so the
    queue key is `nal_net:jobs:{ws}:{alias}` — a worker that only advertises
    "image_gen" never polls it. VRAM-filtering here also stops a small GPU from
    advertising a model it would OOM on. Fails OPEN (unknown VRAM -> advertise;
    engine unreachable -> empty, falls back to coarse caps only)."""
    import httpx

    if gpu_vram_mb <= 0:
        return []
    have_gb = gpu_vram_mb / 1024
    try:
        with httpx.Client(timeout=8, headers=engine_auth_headers()) as c:
            r = c.get(f"http://localhost:{port}/api/t2i/models")
            r.raise_for_status()
            models = r.json().get("models", [])
    except Exception:
        return []
    out: list[str] = []
    for m in models:
        alias = m.get("alias")
        vram = m.get("vram_gb")
        if not alias:
            continue
        if vram is not None and float(vram) > have_gb:
            continue
        if _weights_on_disk(m.get("model_type") or "") is False:
            logger.info("not advertising %s — its checkpoints are not on disk", alias)
            continue
        out.append(alias)
    return out


def create_t2i_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = T2IAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    running = installed and is_service_running()
    caps: list[str] = []
    if adapter and running:
        # Concrete, VRAM-fit model aliases so alias-keyed consumer jobs route here.
        fitting = _fitting_model_aliases(DEFAULT_PORT, gpu.vram_mb)
        # The coarse classes ride along ONLY when at least one real model backs
        # them. They were advertised unconditionally, so a fresh worker with no
        # image weights still claimed `image_gen` -- and `image_gen` is exactly
        # what studioagent submits. The hub saw a capable worker, skipped the
        # nal-media cloud fallback (which only fires when *no* worker advertises
        # the model) and queued the job here, where the engine has nothing to
        # load it from. A worker with no weights must be invisible for that
        # class so the fallback does its job.
        if fitting:
            caps = list(dict.fromkeys(adapter.capabilities() + fitting))

    return RuntimeInfo(
        id="t2i",
        name="Text-to-Image (Wan2GP)",
        description=(
            "Text-to-image generation via wan2gp (z-image, qwen-image-edit, "
            "flux-schnell, hidream). Powers Comic Studio image rendering."
        ),
        category="inference",
        installed=installed,
        enabled=running,
        adapter=adapter,
        health=is_service_running if installed else None,
        capabilities=caps,
        gpu_info=gpu,
    )
