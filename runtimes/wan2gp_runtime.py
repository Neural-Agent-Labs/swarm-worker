"""Wan2GP runtime plugin — GPU video generation."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from app.services import video_models
from runtimes.common import check_service_health, detect_gpu, engine_auth_headers
from runtimes.registry import RuntimeInfo
from worker_agent.gpu import selected_gpus
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.wan2gp")

ENGINE_DIR = Path(__file__).resolve().parent.parent / "Wan2GP"
DEFAULT_PORT = 8050

# Non-model capabilities this runtime also serves. Kept separate from the video
# aliases so `app/services/video_models.py` stays purely a model catalog.
#
# EMPTY, deliberately. It used to read ("enhance", "segment", "inpaint",
# "vision") -- four capabilities this adapter cannot actually serve. `submit()`
# ignores `job_type` and posts every job to the engine's `/api/generate`, and
# the engine keeps those pipelines on entirely separate routers (`/api/enhance`,
# `/api/segment`, `/api/inpaint`, `/api/vision`). So an enhance job routed here
# was submitted as a VIDEO generation with an empty prompt -- and the hub then
# metered it as `gpu.enhance` (api/jobs.py::_OPERATION_BY_MODEL_CLASS), i.e.
# charged the customer for an upscale and handed them a video.
#
# Re-add an entry only together with a branch in `submit()` that posts to that
# capability's endpoint and a `status()` that reads its result shape.
_NON_MODEL_CAPABILITIES: tuple[str, ...] = ()

# Extra GB an operator can demand on top of a model's card-class floor --
# e.g. a card that also drives displays. Defaults to 0: `min_vram_gb` is
# already "the card size you need" (it is `weights_gb` rounded up to the
# next real card size, activations included), so a non-zero default was
# double-counting and pushed every model one card class out of reach.
VRAM_HEADROOM_GB = float(os.environ.get("NAL_NET_VRAM_HEADROOM_GB", "0"))



# Escape hatch for the per-alias unknowable case: advertise an alias whose file
# list we could not verify. Off by default, and read at call time so an operator
# can flip it without a rebuild.
_ADVERTISE_UNVERIFIED_ENV = "NAL_NET_ADVERTISE_UNVERIFIED"


def _installed_aliases() -> set[str] | None:
    """Aliases whose checkpoints are actually present, or None if unknowable.

    There are two different kinds of "cannot check", and they get opposite
    answers.

    *Globally* unknowable -- no catalog module in this checkout, or a manifest
    with no video entries in it at all -- returns None, and the caller then
    advertises everything. A worker that cannot introspect its disk should not
    silently drop off the network; the no-video-entries arm is new, because that
    path used to return an empty set, i.e. advertise nothing at all.

    *Per-alias* unknowable -- no snapshot entry for that model_type, or a stale
    one -- drops the alias and logs why. It fails CLOSED on purpose: dropping
    costs this worker some jobs, which is recoverable, loud, and leaves another
    worker to take them, while advertising costs the client a job that stalls
    for the whole timeout, which is not recoverable inside that job. That is the
    exact trade the 3h04m `t2v` failure paid on the wrong side.
    """
    try:
        import model_manager
    except Exception:  # noqa: BLE001 - a models-only checkout has no launcher
        return None
    try:
        by_id = {m.id: m for m in model_manager.load_manifest()}
        catalog = {s.alias: s for s in video_models.all_specs()}
        entries = {alias: by_id[alias] for alias in catalog if alias in by_id}
        if not entries:
            # A manifest that names no video model at all says nothing about
            # this disk -- the remote R2 one, for instance, carries none.
            return None
        unverified_ok = os.environ.get(_ADVERTISE_UNVERIFIED_ENV, "") == "1"
        ready: set[str] = set()
        for alias, model in entries.items():
            status = model_manager.check_model_status(model)
            if status == "ok":
                ready.add(alias)
            elif status == "unknown":
                logger.warning(
                    "%s (%s): no fresh entry in engine-model-files.json, so its "
                    "full file list is unknown — %s. Run "
                    "scripts/refresh_engine_files.py to regenerate it.",
                    alias,
                    catalog[alias].model_type,
                    f"advertising anyway ({_ADVERTISE_UNVERIFIED_ENV}=1)"
                    if unverified_ok
                    else "not advertising it",
                )
                if unverified_ok:
                    ready.add(alias)
    except Exception as exc:  # noqa: BLE001 - never let this stop registration
        logger.warning("could not check installed weights (%s) — advertising all", exc)
        return None
    # `t2v` and `i2v` share one checkpoint, listed in the catalog under `t2v`.
    if "t2v" in ready:
        ready.add("i2v")
    return ready


class Wan2GPAdapter:
    """HTTP adapter for wan2gp video generation service."""

    def __init__(self, base_url: str = f"http://localhost:{DEFAULT_PORT}", timeout: float = 30.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        # Map the NalNetClient video contract (studioagent submit_video_job)
        # onto the engine's GenerateRequest. The consumer sends width/height +
        # duration_seconds/fps + first_frame_b64/last_frame_b64; the engine wants
        # resolution + video_length(frames) + image_start/image_end + model_type.
        # Raw pass-through previously dropped ALL of these (unknown fields are
        # ignored) so every video used the engine defaults — wrong size, wrong
        # length, and i2v silently degraded to t2v (the conditioning frame lost).
        _ = job_type  # t2v/i2v is inferred by the engine from image_start presence
        p = params or {}
        body: dict = {
            "prompt": p.get("prompt", ""),
            "negative_prompt": p.get("negative_prompt", ""),
        }
        w, h = p.get("width"), p.get("height")
        if w and h:
            body["resolution"] = f"{int(w)}x{int(h)}"
        elif p.get("resolution"):
            body["resolution"] = p["resolution"]
        fps = p.get("fps")
        if fps is not None:
            body["fps"] = int(fps)
        if p.get("video_length") is not None:
            body["video_length"] = int(p["video_length"])
        elif p.get("duration_seconds") is not None:
            body["video_length"] = max(1, round(float(p["duration_seconds"]) * float(fps or 16)))
        start = p.get("image_start") or p.get("first_frame_b64") or p.get("image_path")
        if start:
            body["image_start"] = start
        end = p.get("image_end") or p.get("last_frame_b64")
        if end:
            body["image_end"] = end
        if p.get("seed") is not None:
            body["seed"] = p["seed"]
        steps = p.get("num_inference_steps")
        if steps is None:
            steps = p.get("steps")
        if steps is not None:
            body["num_inference_steps"] = steps
        guidance = p.get("guidance_scale")
        if guidance is None:
            guidance = p.get("guidance")
        if guidance is not None:
            body["guidance_scale"] = guidance
        # Which checkpoint actually runs, strongest signal first:
        #
        #  1. NAL_NET_VIDEO_MODEL_TYPE — an operator pinning this worker to one
        #     engine model_type, which also keeps it warm in VRAM.
        #  2. The curated alias the job was queued under. nal-net keys its queue
        #     on the `model` string, and this runtime advertises the aliases in
        #     `app/services/video_models.py` as capabilities, so a job that
        #     reached us under `ltx2.5` is a job a client asked LTX-2.5 for.
        #     Before this, EVERY video job — whatever the client chose — ran on
        #     whatever the worker's env var or the engine default happened to be.
        #  3. An explicit params.model_type, for callers driving the engine
        #     directly. Deliberately last: it is an un-curated engine string, so
        #     it must not silently override a client's catalogued choice.
        #  4. Nothing — the engine default.
        alias = p.get("model") or ""
        model_type = (
            os.environ.get("NAL_NET_VIDEO_MODEL_TYPE")
            or video_models.model_type_for(alias)
            or p.get("model_type")
        )
        if model_type:
            body["model_type"] = model_type
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            resp = await c.post("/api/generate", json=body)
            resp.raise_for_status()
            return resp.json()["id"]

    async def status(self, job_id: str) -> JobStatus:
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            resp = await c.get(f"/api/status/{job_id}")
            resp.raise_for_status()
            data = resp.json()
            return JobStatus(
                state=data.get("status", "pending"),
                progress=data.get("progress", 0.0),
                step=data.get("step"),
                total_steps=data.get("total_steps"),
                error=data.get("error"),
            )

    async def cancel(self, job_id: str) -> None:
        import httpx

        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            await c.post(f"/api/cancel/{job_id}")

    async def result_path(self, job_id: str) -> Path:
        import tempfile

        import httpx

        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, headers=engine_auth_headers()
        ) as c:
            resp = await c.get(f"/api/status/{job_id}")
            resp.raise_for_status()
            data = resp.json()
        videos = data.get("videos") or []
        url = videos[0].get("url", "") if videos else ""
        if not url:
            return Path()
        # The engine returns a SERVE url (/api/videos/<name with spaces + prompt>.mp4),
        # NOT a local path. Download it to a temp file with a SAFE basename so:
        #  (a) the uploader streams a real local file (Path(url) was a dead path), and
        #  (b) the hub's upload-url filename validator ([A-Za-z0-9._-]) accepts it —
        #      the engine's raw filename has spaces and is rejected (400 -> job fails).
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=600, headers=engine_auth_headers()
        ) as dc:
            # `job_id` is mandatory on this route: the engine ties every served
            # file to an owning job so one tenant cannot read another's output.
            # Without it the engine answers 400 and the job fails AFTER a
            # successful render -- the most expensive possible place to fail.
            r = await dc.get(url, params={"job_id": job_id})
            r.raise_for_status()
            content = r.content
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", prefix=f"ltx_{job_id}_", delete=False)
        tmp.write(content)
        tmp.close()
        return Path(tmp.name)

    async def required_vram_gb(self, model: str) -> float | None:
        """VRAM floor for a curated video alias, for the worker's preflight.

        Video had NO preflight at all before this: `worker_agent/agent.py` only
        calls this hook when the adapter defines it, and only `t2i_runtime` did.
        So the decline-and-requeue path — the one that exists precisely to stop
        a job OOMing on an undersized card — was dead for the single job class
        most likely to OOM.

        Returns None for anything not in the catalog (non-model capabilities
        like `enhance`, or an unknown alias) so the gate fails OPEN: an unknown
        model runs as it always did rather than being wrongly declined.
        """
        spec = video_models.resolve(model)
        if spec is None:
            return None
        return float(spec.min_vram_gb) + VRAM_HEADROOM_GB

    def capabilities(self) -> list[str]:
        """Everything this runtime will accept a job for.

        The curated video aliases come first so a client can request a specific
        model (`ltx2.5`) instead of only the generic `t2v`/`i2v` — nal-net keys
        its queue on this string, so advertising the alias is what makes the hub
        route that model's jobs here and nowhere else.

        NVFP4 checkpoints are dropped unless the GPU is Blackwell: the format is
        unsupported below compute capability 10.0, so advertising it on an older
        card would take jobs this worker can only fail.

        An alias whose weights are not on disk is dropped too. nal-net routes on
        the alias, so advertising one we have not fetched wins us a job we then
        spend the whole job timeout cold-downloading 11-32 GB for -- from the
        client's side an accepted job that simply stalls, which is worse than
        never having taken it. `worker-models.curated.json` has said these are
        opt-in downloads since the 12.53 revendor; this is what makes that true.

        "On disk" is answered against `engine-model-files.json`, not against the
        model's `defaults/*.json`, because the latter names the transformer and
        omits the text encoder -- the asterisk this docstring used to carry
        without saying so. When even the snapshot cannot answer for an alias,
        the alias is dropped rather than advertised; `_installed_aliases`
        explains why that direction.
        """
        installed = _installed_aliases()
        caps = [
            s.alias
            for s in video_models.all_specs()
            if (not s.requires_blackwell or self._supports_nvfp4())
            and (installed is None or s.alias in installed)
        ]
        return caps + list(_NON_MODEL_CAPABILITIES)

    def _supports_nvfp4(self) -> bool:
        """True when ANY card this worker may use can execute NVFP4 weights.

        Mirrors Wan2GP's own gate (`shared/qtypes/nvfp4.py`), but asks about
        every selected card — not torch's default device, and not the largest
        one either.

        Two separate wrong answers are being avoided here.

        `torch.cuda.get_device_capability()` with no argument answers for
        `cuda:0`, which is whichever card the driver enumerated first. On this
        machine that is a laptop RTX 3070 at compute 8.6 sitting beside the
        RTX 5060 Ti at 12.0 that actually renders. So a genuinely Blackwell
        worker denied NVFP4 and dropped every Blackwell-only alias — including
        `ltx2.5-nvfp4`, the ONLY video slug this worker and the hub's catalog
        have in common. The machine therefore advertised no routable video
        model at all, and a submitted video job sat `pending` with no worker
        while both the engine and the GPU were idle and healthy.

        Asking `best_gpu` instead would fix that case and quietly reintroduce
        it on the next machine: `best_gpu` ranks by VRAM, and a 24 GB Ada card
        beside a 16 GB Blackwell ranks the card that CANNOT run NVFP4 first.
        Capability is not a property of the biggest card, it is a property of
        the set — a capability is offered if the machine can honour it on
        something, and which card that is belongs to the scheduler.

        `selected_gpus(compute_cap=True)` reads `nvidia-smi`'s own
        `compute_cap` per card, so this never crosses between the nvidia-smi
        and CUDA index namespaces — the note atop `worker_agent/gpu.py`
        explains why that mapping is not safe to assume. It also honours
        `NAL_NET_GPUS`: a card the operator excluded must not win us a job.

        Falls back to torch's highest capability across all visible devices —
        wrong-in-principle for the same reason, but it cannot pick the weaker
        card — and then fails CLOSED: wrongly claiming NVFP4 costs real jobs,
        wrongly denying it costs only that variant.
        """
        try:
            caps = [
                (int(major), int(minor or 0))
                for major, _, minor in (
                    gpu.compute_cap.partition(".")
                    for gpu in selected_gpus(compute_cap=True)
                    if gpu.compute_cap
                )
                if major.isdigit()
            ]
            if caps:
                return max(caps) >= video_models.NVFP4_MIN_COMPUTE_CAPABILITY
        except Exception:
            logger.debug("nvidia-smi NVFP4 probe failed; trying torch", exc_info=True)
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            best = max(
                torch.cuda.get_device_capability(i)
                for i in range(torch.cuda.device_count())
            )
            return best >= video_models.NVFP4_MIN_COMPUTE_CAPABILITY
        except Exception:
            logger.debug("NVFP4 capability probe failed; assuming unsupported", exc_info=True)
            return False

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Check if Wan2GP engine is available."""
    return (ENGINE_DIR / "wgp.py").exists()


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    return check_service_health(port, require_gpu=True)


def create_wan2gp_runtime() -> RuntimeInfo:
    """Create Wan2GP runtime info.

    `enabled` asks whether the engine ANSWERS, not merely whether wgp.py is on
    disk. It used to be `installed`, so the agent registered with the hub and
    started polling the moment the files existed -- while the engine was still
    importing. Measured on a clean Windows box: the agent registered and began
    polling at 19:52:04, the engine finished importing at 19:58:18. For those
    six minutes the worker advertised video models it could not have rendered.
    The t2i runtime in this same package already gated on service health; this
    brings the video runtime in line.
    """
    installed = is_installed()
    running = installed and is_service_running()
    adapter = Wan2GPAdapter() if installed else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    caps = adapter.capabilities() if (adapter and running) else []

    return RuntimeInfo(
        id="wan2gp",
        name="Video Generation (Wan2GP)",
        description="GPU video generation, vision, inpaint, segmentation, enhancement",
        category="inference",
        installed=installed,
        enabled=running,
        adapter=adapter,
        health=is_service_running if installed else None,
        capabilities=caps,
        gpu_info=gpu,
    )
