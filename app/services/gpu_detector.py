"""Advanced GPU detection — determines optimal CUDA arch, memory profile, and quantization.

Inspired by WanGP-Portable's hardware detection but adapted for our service architecture.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass

logger = logging.getLogger("wan2gp.gpu")


@dataclass
class GpuProfile:
    name: str
    vram_mb: int
    vram_gb: int
    cuda_compute: str           # e.g., "8.6", "8.9", "9.0"
    cuda_arch: str              # e.g., "sm_86"
    recommended_quantization: str  # "fp16" | "fp8" | "int8" | "gguf_q4" | "gguf_q2"
    recommended_resolution: str    # "832x480" | "1280x720" | "1920x1080"
    max_video_length: int       # frames
    # NOT the mmgp profile the engine runs with. That one is decided by
    # `launcher.engine_profile()` from RAM *and* VRAM, can be pinned in the
    # panel or by NAL_WAN2GP_PROFILE, and is the only one that reaches wgp.
    # This field is advisory output of `GET /api/vram/profile` and is read by
    # nothing else; the two disagree by construction (a 24 GB card with 32 GB
    # of RAM is 1 here and 3 there) because this one never sees system RAM.
    memory_profile: int         # advisory only -- see above
    supports_fp8: bool
    supports_sage_attention: bool


# GPU model substring -> CUDA compute capability mapping
GPU_COMPUTE_MAP: dict[str, str] = {
    # Blackwell (sm_100)
    "5090": "10.0", "5080": "10.0", "5070": "10.0", "5060": "10.0",
    # Ada Lovelace (sm_89)
    "4090": "8.9", "4080": "8.9", "4070": "8.9", "4060": "8.9",
    # Ampere (sm_86)
    "3090": "8.6", "3080": "8.6", "3070": "8.6", "3060": "8.6",
    # Turing (sm_75)
    "2080": "7.5", "2070": "7.5", "2060": "7.5",
    # Data center
    "H100": "9.0", "H800": "9.0", "A100": "8.0", "A800": "8.0",
    "L40": "8.9", "L4": "8.9", "A6000": "8.6", "A5000": "8.6",
}


def _compute_for_name(name: str) -> str:
    """Return CUDA compute capability string for a GPU name, defaulting to '8.6'."""
    for key, compute in GPU_COMPUTE_MAP.items():
        if key in name:
            return compute
    return "8.6"


def _profile_from_vram(vram_gb: int) -> tuple[str, str, int, int]:
    """Return (quantization, resolution, max_frames, memory_profile) for VRAM amount.

    `memory_profile` here is advisory and VRAM-only -- see the field comment on
    `GpuProfile`. Do not wire it into engine configuration.
    """
    if vram_gb >= 24:
        return "fp16", "1920x1080", 161, 1
    if vram_gb >= 16:
        return "fp8", "1280x720", 121, 2
    if vram_gb >= 12:
        return "int8", "832x480", 81, 3
    if vram_gb >= 8:
        return "gguf_q4", "832x480", 61, 4
    return "gguf_q2", "512x320", 41, 5


def _build_profile(name: str, vram_mb: int) -> GpuProfile:
    """Construct a GpuProfile from raw nvidia-smi fields."""
    vram_gb = vram_mb // 1024
    cuda_compute = _compute_for_name(name)
    quant, res, frames, mem_profile = _profile_from_vram(vram_gb)
    major = int(cuda_compute.split(".")[0])
    arch = "sm_" + cuda_compute.replace(".", "")

    return GpuProfile(
        name=name,
        vram_mb=vram_mb,
        vram_gb=vram_gb,
        cuda_compute=cuda_compute,
        cuda_arch=arch,
        recommended_quantization=quant,
        recommended_resolution=res,
        max_video_length=frames,
        memory_profile=mem_profile,
        supports_fp8=major >= 8,
        supports_sage_attention=major >= 8,
    )


def _query_nvidia_smi() -> list[tuple[str, int]] | None:
    """nvidia-smi's GPUs as (name, vram_mb), largest first, or None on failure.

    Both callers take `gpus[0]`, and until this was sorted that meant driver
    enumeration order -- so on a machine with two cards the engine could build
    its whole profile (quantisation, resolution ceiling, frame budget, mmgp
    memory profile) from the smaller one and then load onto the larger.

    The worker side of the repo shares one probe for this
    (`worker_agent.gpu.probe_gpu`). This stays separate on purpose: the engine
    is a different deployable with its own environment and its own
    `GpuProfile` type, and coupling the two across that boundary to save a
    twenty-line query would be the more expensive mistake. The ordering rule is
    what had to be the same, and now is.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except FileNotFoundError:
        logger.warning("nvidia-smi not found — no NVIDIA driver installed")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi timed out")
        return None

    if result.returncode != 0:
        logger.warning("nvidia-smi returned non-zero: %s", result.stderr.strip())
        return None

    gpus: list[tuple[str, int]] = []
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue
        try:
            name = parts[0].strip()
            vram_mb = int(parts[1].strip())
            gpus.append((name, vram_mb))
        except ValueError:
            logger.debug("Could not parse nvidia-smi line: %r", line)
    gpus.sort(key=lambda gpu: gpu[1], reverse=True)
    return gpus or None


def detect_gpu() -> GpuProfile | None:
    """Detect the primary GPU and return its optimal profile.

    Returns None when no NVIDIA GPU is present or nvidia-smi fails.
    """
    gpus = _query_nvidia_smi()
    if not gpus:
        return None
    name, vram_mb = gpus[0]
    profile = _build_profile(name, vram_mb)
    logger.info(
        "Detected GPU: %s  VRAM: %d MB  arch: %s  profile: %d  quant: %s",
        profile.name,
        profile.vram_mb,
        profile.cuda_arch,
        profile.memory_profile,
        profile.recommended_quantization,
    )
    return profile


def detect_all_gpus() -> list[GpuProfile]:
    """Detect all NVIDIA GPUs in the system and return their profiles.

    Returns an empty list when no NVIDIA GPU is present or nvidia-smi fails.
    """
    gpus = _query_nvidia_smi()
    if not gpus:
        return []
    profiles = [_build_profile(name, vram_mb) for name, vram_mb in gpus]
    logger.info("Detected %d GPU(s): %s", len(profiles), [p.name for p in profiles])
    return profiles
