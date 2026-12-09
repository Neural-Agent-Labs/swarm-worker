"""VRAM optimization configuration endpoints."""
from __future__ import annotations

import logging

import torch
from fastapi import APIRouter, Request

from app.services.vram_optimizer import VramConfig

logger = logging.getLogger("wan2gp.vram")

router = APIRouter(prefix="/api/vram", tags=["vram"])


def _get_vram_config(request: Request) -> VramConfig:
    """Return the current VramConfig from app state, creating a default if absent."""
    config = getattr(request.app.state, "vram_config", None)
    if config is None:
        config = VramConfig()
        request.app.state.vram_config = config
    return config


# ---------------------------------------------------------------------------
# GET /api/vram/info
# ---------------------------------------------------------------------------


@router.get("/info")
async def get_vram_info() -> dict:
    """Return current GPU VRAM usage statistics.

    Returns:
        Dict with allocated, reserved, and total VRAM in gigabytes.
        Returns zeros when no CUDA device is available.
    """
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "total_gb": 0.0,
            "free_gb": 0.0,
        }

    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    free = total - reserved

    return {
        "cuda_available": True,
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "total_gb": round(total, 2),
        "free_gb": round(free, 2),
    }


# ---------------------------------------------------------------------------
# GET /api/vram/config
# ---------------------------------------------------------------------------


@router.get("/config")
async def get_vram_config(request: Request) -> dict:
    """Return current VRAM optimization settings.

    Returns:
        Dict representation of the active VramConfig.
    """
    config = _get_vram_config(request)
    return {
        "block_swap_enabled": config.block_swap_enabled,
        "blocks_on_gpu": config.blocks_on_gpu,
        "attention_tiling_enabled": config.attention_tiling_enabled,
        "attention_tile_size": config.attention_tile_size,
        "extended_video_enabled": config.extended_video_enabled,
        "max_frames": config.max_frames,
    }


# ---------------------------------------------------------------------------
# GET /api/vram/profile
# ---------------------------------------------------------------------------


@router.get("/profile")
def get_gpu_profile() -> dict:
    """Return optimal GPU profile for this machine.

    Runs nvidia-smi to detect the primary GPU and returns recommended
    quantization, resolution, memory profile tier, and capability flags.
    Returns an error dict when no NVIDIA GPU is detected.
    """
    from app.services.gpu_detector import detect_gpu  # local import — heavy subprocess

    profile = detect_gpu()
    if profile is None:
        return {"error": "No NVIDIA GPU detected"}

    return {
        "name": profile.name,
        "vram_mb": profile.vram_mb,
        "vram_gb": profile.vram_gb,
        "cuda_compute": profile.cuda_compute,
        "cuda_arch": profile.cuda_arch,
        "recommended_quantization": profile.recommended_quantization,
        "recommended_resolution": profile.recommended_resolution,
        "max_video_length": profile.max_video_length,
        "memory_profile": profile.memory_profile,
        "supports_fp8": profile.supports_fp8,
        "supports_sage_attention": profile.supports_sage_attention,
    }


# ---------------------------------------------------------------------------
# POST /api/vram/config
# ---------------------------------------------------------------------------


class VramConfigUpdate(VramConfig):
    """Request body for updating VRAM configuration."""


@router.post("/config")
async def update_vram_config(request: Request, body: VramConfigUpdate) -> dict:
    """Update VRAM optimization settings.

    Changes take effect on the **next model load**.  Running inference jobs
    are not affected.  Reload the service (or trigger a model reload) to
    apply block-swap and attention-tiling patches.

    Args:
        body: New VRAM configuration values.

    Returns:
        Acknowledgement with the updated config.
    """
    new_config = VramConfig(
        block_swap_enabled=body.block_swap_enabled,
        blocks_on_gpu=body.blocks_on_gpu,
        attention_tiling_enabled=body.attention_tiling_enabled,
        attention_tile_size=body.attention_tile_size,
        extended_video_enabled=body.extended_video_enabled,
        max_frames=body.max_frames,
    )
    request.app.state.vram_config = new_config
    logger.info(
        "VRAM config updated: block_swap=%s (%d blocks on GPU), "
        "attention_tiling=%s (tile=%d), extended_video=%s (max_frames=%d)",
        new_config.block_swap_enabled,
        new_config.blocks_on_gpu,
        new_config.attention_tiling_enabled,
        new_config.attention_tile_size,
        new_config.extended_video_enabled,
        new_config.max_frames,
    )
    return {
        "status": "updated",
        "note": "Changes apply on next model load",
        "config": {
            "block_swap_enabled": new_config.block_swap_enabled,
            "blocks_on_gpu": new_config.blocks_on_gpu,
            "attention_tiling_enabled": new_config.attention_tiling_enabled,
            "attention_tile_size": new_config.attention_tile_size,
            "extended_video_enabled": new_config.extended_video_enabled,
            "max_frames": new_config.max_frames,
        },
    }
