"""UE Worlds runtime plugin — 3D mesh generation via worlds-gen-service."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from runtimes.common import check_service_health, detect_gpu
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.ue_worlds")

# 8160 is the hub's own port, and it answers `/health`. With that as the
# default, every machine running a local hub -- the documented dev setup --
# saw this runtime "installed", advertised the nine 3D models below, and
# failed every 3D job the hub then sent it against a service that was never
# there. Failing is the only thing that moves reputation DOWN.
#
# So: a port of its own, overridable, and a health check that has to see the
# 3D service name rather than merely a 200 from whatever is listening.
DEFAULT_PORT = int(os.environ.get("NAL_NET_UE_WORLDS_PORT", "8062"))
DEFAULT_URL = os.environ.get("NAL_NET_UE_WORLDS_URL", f"http://localhost:{DEFAULT_PORT}")
SERVICE_NAME = "worlds-gen"

# Capabilities = model names that this runtime handles
CAPABILITIES = [
    "trellis2", "hunyuan3d_mini", "sf3d", "partcrafter",
    "text-to-3d", "image-to-3d", "decimate", "lod", "partcraft",
]


class UEWorldsAdapter:
    """HTTP adapter for worlds-gen-service (3D mesh generation)."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 120.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None

    async def submit(self, job_type: str, params: dict) -> str:
        """Submit a 3D generation job. Returns job_id."""
        import httpx

        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as c:
            # Route to correct endpoint based on job_type
            if job_type in ("text-to-3d", "hunyuan3d_mini") and "prompt" in params:
                resp = await c.post("/api/v1/generate/text-to-3d", json={
                    "prompt": params.get("prompt", ""),
                    "model": params.get("model", "hunyuan3d_mini"),
                    "resolution": params.get("resolution", 512),
                    "output_format": params.get("output_format", "glb"),
                    "seed": params.get("seed"),
                })
            elif job_type == "partcraft":
                # PartCrafter pipeline needs multipart form
                files = {}
                if "image_path" in params:
                    files["image"] = open(params["image_path"], "rb")
                data = {
                    "num_parts": str(params.get("num_parts", 4)),
                    "output_format": params.get("output_format", "glb"),
                }
                if params.get("material_prompts"):
                    data["material_prompts"] = params["material_prompts"]
                resp = await c.post("/api/v1/pipeline/partcraft", data=data, files=files)
            else:
                # Default: image-to-3d
                if "image_path" in params:
                    files = {"image": open(params["image_path"], "rb")}
                    data = {
                        "model": params.get("model", "hunyuan3d_mini"),
                        "resolution": str(params.get("resolution", 512)),
                        "output_format": params.get("output_format", "glb"),
                    }
                    resp = await c.post("/api/v1/generate/image-to-3d", data=data, files=files)
                else:
                    # Fallback to text-to-3d with model name as prompt
                    resp = await c.post("/api/v1/generate/text-to-3d", json={
                        "prompt": params.get("prompt", "a 3D object"),
                        "model": params.get("model", "hunyuan3d_mini"),
                    })

            resp.raise_for_status()
            return resp.json()["job_id"]

    async def status(self, job_id: str) -> JobStatus:
        import httpx
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as c:
            # Try generation status first, then pipeline status
            resp = await c.get(f"/api/v1/generate/status/{job_id}")
            if resp.status_code == 404:
                resp = await c.get(f"/api/v1/pipeline/status/{job_id}")

            if resp.status_code != 200:
                return JobStatus(state="pending", progress=0.0)

            data = resp.json()
            # Map worlds-gen status to our standard
            state_map = {
                "pending": "pending",
                "processing": "running",
                "completed": "completed",
                "failed": "failed",
            }
            return JobStatus(
                state=state_map.get(data.get("status", "pending"), "pending"),
                progress=data.get("progress", 0.0),
                error=data.get("error"),
            )

    async def cancel(self, job_id: str) -> None:
        """Worlds-gen-service doesn't have a cancel endpoint yet."""
        logger.warning("Cancel not supported for worlds-gen job %s", job_id)

    async def result_path(self, job_id: str) -> Path:
        """Get result URL. For 3D, this is an S3 presigned URL (not local path).

        Returns the URL as a Path — the agent will detect it's a URL and handle
        accordingly (can pass directly to Hub as result_url).
        """
        import httpx
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as c:
            resp = await c.get(f"/api/v1/generate/result/{job_id}")
            if resp.status_code == 200:
                url = resp.json().get("result_url", "")
                return Path(url) if url else Path()
            # Try pipeline
            resp = await c.get(f"/api/v1/pipeline/status/{job_id}")
            if resp.status_code == 200:
                url = resp.json().get("result_url", "")
                return Path(url) if url else Path()
        return Path()

    async def result_url(self, job_id: str) -> str:
        """Get the S3 presigned URL directly (preferred for 3D results)."""
        import httpx
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as c:
            resp = await c.get(f"/api/v1/generate/result/{job_id}")
            if resp.status_code == 200:
                return resp.json().get("result_url", "")
            resp = await c.get(f"/api/v1/pipeline/status/{job_id}")
            if resp.status_code == 200:
                return resp.json().get("result_url", "")
        return ""

    def capabilities(self) -> list[str]:
        """Return available model/pipeline names."""
        try:
            import httpx
            resp = httpx.get(f"{self._base_url}/api/v1/models", timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                names = [m["name"] for m in models]
                # Also add pipeline capabilities
                names.extend(["text-to-3d", "image-to-3d", "partcraft", "decimate", "lod"])
                return names
        except Exception:
            pass
        return CAPABILITIES  # fallback to static list

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        # Try service health endpoint first (has GPU info)
        try:
            import httpx
            resp = httpx.get(f"{self._base_url}/health", timeout=5)
            if resp.status_code == 200:
                gpu_data = resp.json().get("gpu", {})
                vram_gb = gpu_data.get("total_memory_gb", 0)
                self._gpu_cache = GPUInfo(
                    model=gpu_data.get("name", "Unknown"),
                    vram_mb=int(vram_gb * 1024) if vram_gb else 0,
                )
                return self._gpu_cache
        except Exception:
            pass
        # Fallback to nvidia-smi
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Check if worlds-gen-service is available (can be remote, so just check config)."""
    # The service could be running locally or remotely
    # For now, check if it's reachable
    return is_service_running()


def is_service_running(port: int = DEFAULT_PORT) -> bool:
    return check_service_health(port, expect=SERVICE_NAME)


def create_ue_worlds_runtime() -> RuntimeInfo:
    """Create UE Worlds runtime info."""
    running = is_service_running()
    adapter = UEWorldsAdapter() if running else None
    gpu = adapter.gpu_info() if adapter else GPUInfo()
    # Empty when the service is not answering. It used to fall back to the
    # full list, so a worker with no 3D service advertised nine models it
    # could not serve -- and the hub skips its cloud fallback whenever a
    # worker claims a model, so those jobs came here to die rather than going
    # somewhere that could run them.
    caps = adapter.capabilities() if adapter else []

    return RuntimeInfo(
        id="ue_worlds",
        name="3D Generation (UE Worlds)",
        description="Text/image to 3D mesh, texturing, PBR, optimization, PartCrafter pipeline",
        category="3d",
        installed=running,  # Service-based, "installed" means running
        enabled=running,
        adapter=adapter,
        health=is_service_running,
        capabilities=caps,
        gpu_info=gpu,
    )
