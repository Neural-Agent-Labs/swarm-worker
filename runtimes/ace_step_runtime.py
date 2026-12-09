"""ACE-Step runtime plugin — community music inference via local FastAPI service."""
from __future__ import annotations

import logging
import os as _os
import subprocess
import sys
import time
from pathlib import Path

from runtimes.common import check_service_health, detect_gpu
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus, RuntimeAdapter  # noqa: F401

logger = logging.getLogger("runtime.ace_step")

DEFAULT_PORT = 8051
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"

_ROOT = Path(__file__).resolve().parent.parent
# The ACE-Step 1.5 engine is cloned here with its own Python 3.12 venv
# (`uv sync`). ACE-Step downloads DiT/LM weights into its own checkpoints/
# dir on first run - wan2gp's model_manager does not manage them.
_ACE_STEP_VENV = _ROOT / "thirdparty" / "ACE-Step-1.5" / ".venv"


class ACEStepAdapter:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None

    _PASSTHROUGH_KEYS = (
        "mode",
        "bpm",
        "keyscale",
        "instrumental",
        "inference_steps",
        "guidance_scale",
        "src_audio_path",
        "ref_audio_input",
        "ref_audio_strength",
        "repaint_start",
        "repaint_end",
    )

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx
        payload: dict = {
            "caption": params.get("caption", ""),
            "lyrics": params.get("lyrics", ""),
            "duration_secs": float(params.get("duration_secs", 120.0)),
            "seed": int(params.get("seed", -1)),
        }
        for key in self._PASSTHROUGH_KEYS:
            if key in params and params[key] is not None:
                payload[key] = params[key]
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as c:
            r = await c.post("/generate", json=payload)
            r.raise_for_status()
            return r.json()["job_id"]

    async def status(self, job_id: str) -> JobStatus:
        import httpx
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as c:
            r = await c.get(f"/status/{job_id}")
            r.raise_for_status()
            data = r.json()
            return JobStatus(
                state=data["state"],
                progress=data.get("progress", 0.0),
                step=None,
                total_steps=None,
                error=data.get("error"),
            )

    async def cancel(self, job_id: str) -> None:
        import httpx
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as c:
            await c.post(f"/cancel/{job_id}")

    async def result_path(self, job_id: str) -> Path:
        import httpx
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as c:
            r = await c.get(f"/status/{job_id}")
            r.raise_for_status()
            data = r.json()
            return Path(data.get("output_path") or "")

    async def result_metadata(self, job_id: str) -> dict:
        import httpx
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as c:
            r = await c.get(f"/status/{job_id}")
            r.raise_for_status()
            return r.json().get("sidecar") or {}

    def capabilities(self) -> list[str]:
        # Three strings, and none of them is decoration. A capability is what a
        # client puts in a nal-net job's `model` field and what the hub matches
        # against in `RuntimeRegistry.find_runtime_for_model`, so it is a wire
        # contract -- `app/services/video_models.py` states the rule for the
        # video aliases and it is the same rule here: never rename one in
        # place, add and deprecate.
        #
        # This migration replaces the ACE-Step v1 engine with 1.5-XL, so the
        # NEW name is `acestep-v15-xl-turbo`. But `ace-step-1.5` is what this
        # worker has been advertising, and dropping it would silently stop
        # routing every job already submitting that name -- silently because a
        # model no runtime claims is not an error anywhere: the hub simply
        # never offers the job, and the worker never learns it was passed over.
        # `music` is the model CLASS the hub meters on (scripts/test_e2e.py
        # registers with `music` and never with either alias), so it must
        # outlive both.
        return ["music", "acestep-v15-xl-turbo", "ace-step-1.5"]

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """The music runtime is set up once the dedicated ACE-Step 1.5 venv
    exists (created by `uv sync`). DiT/LM weights auto-download from
    HuggingFace into the engine's own checkpoints/ on the first generation."""
    return ((_ACE_STEP_VENV / "Scripts" / "python.exe").exists()
            or (_ACE_STEP_VENV / "bin" / "python").exists())


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    return check_service_health(port)


def _ace_step_python() -> str:
    """Interpreter that runs acestep_service.

    acestep_service imports the ACE-Step 1.5 engine, which requires Python
    3.11/3.12 and pins torch==2.7.1 - it CANNOT share the worker's 3.13
    environment. The service runs under a dedicated venv. ACE_STEP_PYTHON
    overrides; default is the venv `uv sync` builds in thirdparty/ACE-Step-1.5.
    """
    explicit = _os.environ.get("ACE_STEP_PYTHON")
    if explicit:
        return explicit
    for candidate in (_ACE_STEP_VENV / "Scripts" / "python.exe",
                      _ACE_STEP_VENV / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    # No dedicated venv found - fall back to the current interpreter. On
    # Python 3.13 the service will fail loudly on the acestep import, which
    # is the correct signal that the venv was never created.
    return sys.executable


def start_service(port: int = DEFAULT_PORT) -> subprocess.Popen | None:
    """Spawn acestep_service under the dedicated ACE-Step venv. Non-blocking:
    the service loads the model in the background (the first run can take many
    minutes via torch.compile). Waits only long enough to catch an immediate
    crash - a bad venv or a failed `acestep` import."""
    if is_service_running(port):
        logger.info("ACE-Step service already running on :%d", port)
        return None
    cmd = [
        _ace_step_python(), "-m", "uvicorn",
        "services.acestep_service:app",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    logger.info("Starting ACE-Step service: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=str(_ROOT))
    for _ in range(10):
        if proc.poll() is not None:
            raise RuntimeError(
                f"ACE-Step service exited immediately (exit {proc.returncode}); "
                f"check the dedicated venv at {_ACE_STEP_VENV}"
            )
        if is_service_running(port):
            break
        time.sleep(1)
    return proc


def create_ace_step_runtime(start_services: bool = False) -> RuntimeInfo:
    """Describe the music runtime, and -- only when asked -- start it.

    Nothing on `main` ever called `start_service`, so `enabled` (which is
    `installed and is_service_running()`) could not become true and the worker
    never advertised `music` at all. That gap is real and this closes it.

    What it does NOT do is close it from inside discovery. `discover_runtimes`
    is called by the panel's status screen, by `launcher_ui`, and by six test
    modules; every one of those would otherwise spawn a uvicorn process that
    loads a multi-gigabyte model onto the GPU, as a side effect of *asking what
    runtimes exist*. Discovery answers a question; it does not start a service
    because it was asked one. So the spawn is opt-in, and the only caller that
    opts in is `worker_agent.agent`, which is the process that actually needs
    the service to exist.
    """
    installed = is_installed()
    # Non-blocking - the model loads in the background; the worker may
    # advertise `music` before the first cold load finishes.
    if start_services and installed and not is_service_running():
        try:
            start_service()
        except Exception as exc:
            logger.warning("ACE-Step service failed to start: %s", exc)
    adapter = ACEStepAdapter() if installed else None
    return RuntimeInfo(
        id="ace_step",
        name="Music Generation (ACE-Step 1.5-XL)",
        description=(
            "Community music inference on ACE-Step 1.5-XL. Earn credits by "
            "generating music tracks for NAL listeners. Requires 16 GB VRAM."
        ),
        category="inference",
        installed=installed,
        enabled=installed and is_service_running(),
        health=is_service_running if installed else None,
        adapter=adapter,
        capabilities=adapter.capabilities() if adapter else [],
        gpu_info=adapter.gpu_info() if adapter else GPUInfo(),
    )
