"""Health check endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# Why `gpus: []` was not enough, and what each reason means.
#
# `_get_gpus_info` used to return a bare list, and an empty one meant four
# different things at once: torch is not installed, CUDA is not available, the
# driver reports zero devices, or every per-device query raised and was
# swallowed. Only the last is a fault; the first three are configurations.
#
# Measured on the owner's machine 09.09.2026, and this is why the distinction
# is worth code. The engine started 08.09 at 14:11:30 with `--gpu cuda:1`. At
# 08:56:42 the next morning the card behind `cuda:1` left the bus (the RTX
# 5060 Ti reads `Present: False` in Windows) and every poll since has raised
# `torch.AcceleratorError: CUDA error: unknown error` -- including for index 0,
# because the CUDA context in that process is poisoned once it faults. For
# fourteen hours `/health` answered `200 {"status":"ok", ..., "gpus":[]}`,
# `check_service_health` returned True on the 200, `liveness.py` never counted
# a miss, and the worker went on advertising seven GPU-backed capabilities on a
# machine with no card it could reach.
#
# The status stays a 200 on purpose: `launcher.py` waits on this route to
# decide the engine has finished importing, and a non-2xx would turn a card
# fault into "the engine never started".
_GPU_OK = None
_GPU_NO_TORCH = "no_torch"
_GPU_NO_CUDA = "no_cuda"
_GPU_NO_DEVICES = "no_devices"
_GPU_QUERY_FAILED = "query_failed"


def _get_vision_info(request: Request) -> list:
    """Extract vision model info from app state, returning [] if unavailable."""
    mgr = getattr(request.app.state, "vision_manager", None)
    return mgr.list_models() if mgr else []


def _get_gpus_info() -> tuple[list[dict], str | None]:
    """Per-GPU VRAM, and — when the list is empty — why.

    Returns `(gpus, reason)`. `reason` is None exactly when at least one device
    answered; otherwise it names which of the four empty cases this is, so a
    reader can tell a CPU-only box from a card that stopped answering.
    """
    try:
        import torch
    except ImportError:
        return [], _GPU_NO_TORCH

    try:
        if not torch.cuda.is_available():
            return [], _GPU_NO_CUDA
        count = torch.cuda.device_count()
    except Exception:
        # `is_available()` and `device_count()` are themselves CUDA calls and
        # raise on a poisoned context. Swallowing that into "no cuda" is the
        # very conflation this function exists to undo.
        logger.exception("Failed to enumerate GPUs")
        return [], _GPU_QUERY_FAILED

    if count <= 0:
        return [], _GPU_NO_DEVICES

    gpus: list[dict] = []
    for i in range(count):
        try:
            props = torch.cuda.get_device_properties(i)
            total_bytes = props.total_memory
            free_bytes, _ = torch.cuda.mem_get_info(i)
            gpus.append({
                "device": f"cuda:{i}",
                "name": props.name,
                "vram_total_gb": round(total_bytes / (1024 ** 3), 1),
                "vram_free_gb": round(free_bytes / (1024 ** 3), 1),
            })
        except Exception:
            logger.exception("Failed to query GPU %d", i)
    if not gpus:
        return [], _GPU_QUERY_FAILED
    return gpus, _GPU_OK


@router.get("/health")
async def health_check(request: Request) -> dict:
    """Return service health status with per-GPU VRAM info.

    `status` is "degraded" — never a non-200 — when the engine cannot see a
    card. `gpu_ok` is the machine-readable half; `check_service_health(...,
    require_gpu=True)` reads it, and reads nothing else, so an older engine
    that does not send the field keeps its old meaning instead of being
    declared dead by a client that is newer than it.
    """
    gpu_queue = getattr(request.app.state, "gpu_queue", None)
    gpus, gpu_reason = _get_gpus_info()
    gpu_ok = not gpu_reason
    return {
        "status": "ok" if gpu_ok else "degraded",
        "service": "wan2gp",
        "version": "0.3.0",
        "gpu": settings.gpu,
        "gpu_ok": gpu_ok,
        "gpu_reason": gpu_reason,
        "gpus": gpus,
        "vision_models": _get_vision_info(request),
        "gpu_queue": gpu_queue.get_status() if gpu_queue else None,
    }
