"""Novel view synthesis orchestration.

Translates a continuous camera pose from the frontend into a Qwen-Image-Edit
generation request with the Multiple-Angles LoRA attached, then delegates to
the existing JobManager pipeline.
"""
from __future__ import annotations

import logging
from pathlib import Path

from app.models.schemas import GenerateRequest
from app.photo3d.camera_pose import (
    CameraPose,
    DiscretePose,
    build_novel_view_prompt,
    snap_to_discrete,
)

logger = logging.getLogger(__name__)

# Default LoRA filename in Wan2GP/loras/qwen/ (downloadable from
# https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles)
DEFAULT_LORA_FILENAME_2509 = "Qwen-Edit-2509-Multiple-angles.safetensors"
# Matches qwen_image_edit_plus2_20B architecture (2511)
DEFAULT_LORA_FILENAME_2511 = "qwen-image-edit-2511-multiple-angles-lora.safetensors"

# Architecture → matching LoRA filename
_LORA_FOR_ARCHITECTURE: dict[str, str] = {
    "qwen_image_edit_plus_20B": DEFAULT_LORA_FILENAME_2509,
    "qwen_image_edit_20B": DEFAULT_LORA_FILENAME_2509,
    "qwen_image_edit_plus2_20B": DEFAULT_LORA_FILENAME_2511,
}


def lora_path_for_model(model_type: str, wan2gp_path: str | Path) -> Path:
    """Resolve the expected LoRA .safetensors path for a given model_type.

    The model_type may be a variant (e.g. nunchaku_r128_int4) whose base
    architecture is one of the keys in _LORA_FOR_ARCHITECTURE.
    """
    # Strip common variant suffixes to find the base architecture
    base = model_type
    for suffix in ("_nunchaku_r128_int4", "_nunchaku_r128_fp4", "_nunchaku_r128"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    lora_name = _LORA_FOR_ARCHITECTURE.get(base, DEFAULT_LORA_FILENAME_2509)
    return Path(wan2gp_path) / "loras" / "qwen" / lora_name


def build_generate_request(
    source_image_b64: str,
    pose: DiscretePose,
    source_caption: str | None,
    model_type: str,
    lora_relative_path: str,
    lora_strength: float = 1.0,
    resolution: str = "1024x1024",
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    seed: int = -1,
    trigger_word: str = "",
) -> GenerateRequest:
    """Build a GenerateRequest for the JobManager pipeline.

    Args:
        source_image_b64: The source image, base64-encoded PNG/JPEG.
        pose: Discretized camera pose (snap_to_discrete(continuous_pose)).
        source_caption: Optional caption from Molmo2 (adds context to prompt).
        model_type: Qwen-Image-Edit architecture name.
        lora_relative_path: Path relative to Wan2GP/loras/, e.g.
            "qwen/Qwen-Edit-2509-Multiple-angles.safetensors".
        lora_strength: LoRA multiplier, typically 1.0 for full effect.
        resolution: Output resolution (default 1024x1024 for Qwen).
        num_inference_steps: 4 for lightning-distilled INT4, ~20 for full model.
        guidance_scale: CFG scale, 1.0 for distilled variants.
        seed: Random seed (-1 for random).
        trigger_word: Optional LoRA trigger token.

    Returns:
        A GenerateRequest ready to submit to JobManager.
    """
    prompt = build_novel_view_prompt(pose, source_caption=source_caption, trigger_word=trigger_word)

    extra_params = {
        "activated_loras": [lora_relative_path],
        "loras_multipliers": f"{lora_strength:.3f}",
    }

    return GenerateRequest(
        prompt=prompt,
        model_type=model_type,
        image_start=source_image_b64,
        resolution=resolution,
        video_length=1,  # Single image
        fps=1,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        extra_params=extra_params,
    )


def orchestrate_novel_view(
    source_image_b64: str,
    raw_pose: CameraPose,
    source_caption: str | None,
    model_type: str,
    wan2gp_path: str | Path,
    lora_strength: float = 1.0,
    resolution: str = "1024x1024",
    seed: int = -1,
    trigger_word: str = "",
) -> tuple[GenerateRequest, DiscretePose, str | None]:
    """Full orchestration: snap pose, resolve LoRA, build GenerateRequest.

    Returns:
        (GenerateRequest, discrete_pose, warning_message)
        warning_message is non-None when the LoRA file is missing — the
        request is still returned so the caller can decide whether to fall
        back to the base model without the LoRA.
    """
    discrete = snap_to_discrete(raw_pose)
    lora_abs = lora_path_for_model(model_type, wan2gp_path)
    lora_rel = f"qwen/{lora_abs.name}"

    warning = None
    if not lora_abs.exists():
        warning = (
            f"Multiple-Angles LoRA not found at {lora_abs}. "
            f"Download from https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles "
            f"and place at {lora_abs}. Falling back to no-LoRA generation."
        )
        logger.warning(warning)

    request = build_generate_request(
        source_image_b64=source_image_b64,
        pose=discrete,
        source_caption=source_caption,
        model_type=model_type,
        lora_relative_path=lora_rel,
        lora_strength=lora_strength if warning is None else 0.0,
        resolution=resolution,
        seed=seed,
        trigger_word=trigger_word,
    )
    return request, discrete, warning


__all__ = [
    "build_generate_request",
    "orchestrate_novel_view",
    "lora_path_for_model",
    "DEFAULT_LORA_FILENAME_2509",
    "DEFAULT_LORA_FILENAME_2511",
]
