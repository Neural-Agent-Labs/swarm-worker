"""ACE-Step 1.5-XL pipeline - the only module that touches the model.

Holds the DiT (AceStepHandler) and LM planner (LLMHandler) as a lazy
singleton and translates the worker's flat request dict into ACE-Step 1.5
GenerationParams.

Model loading uses ACE-Step 1.5's own GPU auto-tiering: it detects VRAM and
picks the DiT/LM/quantization/offload config. On a 16 GB card (tier6a) that
is XL-turbo + 1.7B LM + nano-vLLM + INT8 + light CPU offload. ACE-Step also
downloads its own weights from HuggingFace; no separate mirror is needed.

This module runs under the dedicated ACE-Step 3.12 venv (see ACE_STEP_PYTHON
in runtimes/ace_step_runtime.py). acestep_service.py imports it but never
imports torch or acestep itself.
"""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

# Pick the strongest GPU before torch is imported anywhere downstream.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    try:
        import subprocess as _sp

        _r = _sp.run(
            ["nvidia-smi", "--query-gpu=index,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if _r.returncode == 0:
            _best_idx, _best_vram = 0, 0
            for _line in _r.stdout.strip().splitlines():
                _parts = [_p.strip() for _p in _line.split(",")]
                if len(_parts) >= 2 and _parts[1].isdigit():
                    _idx, _vram = int(_parts[0]), int(_parts[1])
                    if _vram > _best_vram:
                        _best_idx, _best_vram = _idx, _vram
            if _best_vram > 0:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(_best_idx)
                print(f"[pipeline_v15] CUDA device {_best_idx} "
                      f"({_best_vram} MB VRAM)", flush=True)
    except Exception as _exc:
        print(f"[pipeline_v15] GPU auto-select failed: {_exc}", flush=True)


_WAN2GP_ROOT = Path(__file__).resolve().parent.parent

# Persist the torch.compile / Inductor cache so the very long first-run
# kernel compilation (tens of minutes on a brand-new GPU architecture) is
# paid once per machine, not on every service restart.
os.environ.setdefault(
    "TORCHINDUCTOR_CACHE_DIR", str(_WAN2GP_ROOT / ".torch_compile_cache"))

# The cloned ACE-Step 1.5 repo. Its `checkpoints/` dir is where ACE-Step
# downloads DiT + LM weights.
ACE_STEP_PROJECT_ROOT = Path(os.environ.get(
    "ACE_STEP_PROJECT_ROOT",
    str(_WAN2GP_ROOT / "thirdparty" / "ACE-Step-1.5"),
))
# DiT variant. ACE-Step's gpu_config also auto-selects, but XL-turbo is the
# target for a 16 GB worker; override with ACE_STEP_DIT_MODEL if needed.
DIT_MODEL = os.environ.get("ACE_STEP_DIT_MODEL", "acestep-v15-xl-turbo")
DEFAULT_LM = "acestep-5Hz-lm-1.7B"
DEVICE = os.environ.get("ACE_STEP_DEVICE", "cuda")

# Worker mode -> ACE-Step 1.5 task_type. "retake" just re-renders text2music
# with a fresh seed - 1.5 has no separate retake task.
_MODE_TO_TASK = {
    "text2music": "text2music",
    "audio2audio": "cover",
    "edit": "cover",
    "repaint": "repaint",
    "retake": "text2music",
}

_pipeline: _Pipeline | None = None
# _load() is heavy and may be entered concurrently - the lifespan pre-warm
# task and the first /generate executor thread both call get_pipeline().
_load_lock = threading.Lock()


class _Pipeline:
    """Loaded DiT + LM handlers. Constructed once, reused for every job."""

    def __init__(self, dit_handler: object, llm_handler: object) -> None:
        self.dit = dit_handler
        self.llm = llm_handler


def _load() -> _Pipeline:
    """Download weights if missing and construct the handlers with ACE-Step's
    GPU auto-tiering. Heavy - call once."""
    import sys

    for p in (_WAN2GP_ROOT, _WAN2GP_ROOT / "Wan2GP"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from acestep.gpu_config import get_global_gpu_config
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    from acestep.model_downloader import ensure_dit_model, ensure_lm_model

    cfg = get_global_gpu_config()
    project_root = str(ACE_STEP_PROJECT_ROOT)
    checkpoints_dir = ACE_STEP_PROJECT_ROOT / "checkpoints"

    # ACE-Step's gpu_config picks INT8 + offload for tiers below 20 GB. The
    # quantization knob is a string ("int8_weight_only") or None.
    quantization = "int8_weight_only" if cfg.quantization_default else None

    # ACE-Step pulls its own weights from HuggingFace / ModelScope.
    dl_ok, dl_msg = ensure_dit_model(DIT_MODEL, checkpoints_dir)
    if not dl_ok:
        raise RuntimeError(f"ACE-Step DiT download failed: {dl_msg}")

    dit = AceStepHandler()
    dit_status, dit_ok = dit.initialize_service(
        project_root=project_root,
        config_path=DIT_MODEL,
        device=DEVICE,
        compile_model=cfg.compile_model_default,
        offload_to_cpu=cfg.offload_to_cpu_default,
        offload_dit_to_cpu=cfg.offload_dit_to_cpu_default,
        quantization=quantization,
        use_mlx_dit=False,  # MLX is Apple-Silicon only
    )
    if not dit_ok:
        raise RuntimeError(f"ACE-Step DiT init failed: {dit_status}")

    lm_model = getattr(cfg, "recommended_lm_model", None) or DEFAULT_LM
    lm_ok, lm_msg = ensure_lm_model(lm_model, checkpoints_dir)
    if not lm_ok:
        raise RuntimeError(f"ACE-Step LM download failed: {lm_msg}")

    # nano-vLLM needs Triton, which is unavailable on Windows. ACE-Step's
    # gpu_config still recommends "vllm" (a Linux assumption); its runtime
    # detects the missing Triton and tries to fall back to the PyTorch
    # backend mid-init - and that fallback segfaults. Pick "pt" up front on
    # Windows so the vLLM path is never entered. ACE_STEP_LM_BACKEND overrides.
    lm_backend = os.environ.get("ACE_STEP_LM_BACKEND") or (
        "pt" if sys.platform == "win32"
        else getattr(cfg, "recommended_backend", "vllm")
    )

    llm = LLMHandler()
    lm_status, lm_init_ok = llm.initialize(
        checkpoint_dir=str(checkpoints_dir),
        lm_model_path=lm_model,
        backend=lm_backend,
        device=DEVICE,
        offload_to_cpu=cfg.offload_to_cpu_default,
    )
    if not lm_init_ok:
        raise RuntimeError(f"ACE-Step LM init failed: {lm_status}")

    return _Pipeline(dit, llm)


def get_pipeline() -> _Pipeline:
    """Lazy singleton accessor. First call downloads (if needed) and loads
    the model. Thread-safe via double-checked locking - the pre-warm task
    and the first /generate executor can race here, and loading twice would
    OOM the GPU."""
    global _pipeline
    if _pipeline is None:
        with _load_lock:
            if _pipeline is None:
                _pipeline = _load()
    return _pipeline


def is_loaded() -> bool:
    """True once the model is resident on the GPU."""
    return _pipeline is not None


def _build_generation_params(req: dict):
    """Translate the worker's flat request dict into ACE-Step 1.5
    GenerationParams + GenerationConfig. Pure - safe to unit-test."""
    from acestep.inference import GenerationConfig, GenerationParams

    task_type = _MODE_TO_TASK.get(req.get("mode", "text2music"), "text2music")

    caption = str(req.get("caption", ""))[:512]
    lyrics = str(req.get("lyrics", ""))[:4096]
    # text2music drives the LM planner, whose generated duration is capped
    # per GPU tier (480 s on a 16 GB tier6a card); cover/repaint skip the LM.
    # Clamp conservatively so an oversized request never errors the LM.
    max_duration = 480.0 if task_type == "text2music" else 600.0
    duration = min(max_duration, max(10.0, float(req.get("duration_secs", 120.0))))
    seed = int(req.get("seed", -1))

    bpm = req.get("bpm")
    if bpm is not None:
        bpm = min(300, max(30, int(bpm)))

    params = GenerationParams(
        task_type=task_type,
        caption=caption,
        lyrics=lyrics,
        duration=duration,
        seed=seed,
        bpm=bpm,
        keyscale=str(req.get("keyscale", "")),
        instrumental=bool(req.get("instrumental", False)),
        inference_steps=int(req.get("inference_steps", 8)),
        guidance_scale=float(req.get("guidance_scale", 7.0)),
        # LM planning only matters for text2music; 1.5 auto-skips the LM for
        # cover/repaint anyway, so don't pay for reasoning there.
        thinking=task_type == "text2music",
        src_audio=req.get("src_audio_path"),
        reference_audio=req.get("ref_audio_input"),
        audio_cover_strength=float(req.get("ref_audio_strength", 1.0)),
        repainting_start=float(req.get("repaint_start", 0.0)),
        repainting_end=float(req.get("repaint_end", -1.0)),
    )
    # batch_size=1: ACE-Step's default of 2 renders two tracks per job and
    # doubles GPU time - the worker wants exactly one track.
    config = GenerationConfig(
        batch_size=1,
        audio_format="flac",
        use_random_seed=seed < 0,
    )
    return params, config


def generate(req: dict, out_path: Path) -> None:
    """Render one track to `out_path` (flac). Blocking - call in an executor.

    Raises RuntimeError on CUDA OOM or a failed generation; the caller
    (acestep_service._run_job) catches it and marks the job failed.
    """
    import torch
    from acestep.inference import generate_music

    pipe = get_pipeline()
    params, config = _build_generation_params(req)
    try:
        result = generate_music(
            pipe.dit, pipe.llm, params, config,
            save_dir=str(out_path.parent),
        )
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(f"GPU out of memory: {exc}") from exc

    if not getattr(result, "success", False):
        raise RuntimeError(getattr(result, "error", None) or "generation failed")

    # generate_music writes into save_dir under its own filename; move the
    # produced audio to the deterministic path the worker expects.
    audios = getattr(result, "audios", None) or []
    if not audios or not audios[0].get("path"):
        raise RuntimeError("generation succeeded but produced no audio file")
    produced = Path(audios[0]["path"])
    if produced.resolve() != out_path.resolve():
        # shutil.move (copy+delete fallback) survives a cross-volume move;
        # Path.replace / os.rename raises EXDEV across drives.
        out_path.unlink(missing_ok=True)
        shutil.move(str(produced), str(out_path))
