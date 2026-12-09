# ACE-Step 1.5 — verified API notes (migration plan Task 1)

Verified 2026-05-15 against ACE-Step 1.5.0 installed locally.

## Install (CONFIRMED)

- ACE-Step 1.5 requires **Python `>=3.11,<3.13`** — does NOT run on 3.13.
- Installed via `git clone` + `uv sync` into a **dedicated venv**:
  `thirdparty/ACE-Step-1.5/.venv` (Python 3.12.4), repo-relative.
- venv has `torch==2.7.1+cu128` (Windows pin), `transformers==4.57.6`,
  CUDA available. ~6.2 GB.
- `librosa` added for `beat_planner` (not an ACE-Step dep).
- `acestep_service` must run under this venv — see `ACE_STEP_PYTHON` in
  `runtimes/ace_step_runtime.py`.

## Imports (CONFIRMED — all OK on Windows)

```python
from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
from acestep.gpu_config import get_global_gpu_config
from acestep.model_downloader import ensure_dit_model, ensure_lm_model
```
All five import OK. `acestep.model_downloader.ensure_dit_model("acestep-v15-xl-turbo")`
and `ensure_lm_model("acestep-5Hz-lm-1.7B")` are exercised by the smoke test
(see below) — they download official weights from HuggingFace/ModelScope.
`nanovllm` (vendored nano-vLLM) imports, but its CUDA-graph path needs Triton
which is absent on Windows — see the backend note below.

## Signatures (CONFIRMED)

```
AceStepHandler.__init__(self)
AceStepHandler.initialize_service(self, project_root: str, config_path: str,
    device='auto', use_flash_attention=False, compile_model=False,
    offload_to_cpu=False, offload_dit_to_cpu=False, quantization=None,
    prefer_source=None, use_mlx_dit=True, vae_checkpoint=None) -> Tuple[str,bool]

LLMHandler.__init__(self, persistent_storage_path: Optional[str]=None)
LLMHandler.initialize(self, checkpoint_dir: str, lm_model_path: str,
    backend='vllm', device='auto', offload_to_cpu=False, dtype=None) -> Tuple[str,bool]

generate_music(dit_handler, llm_handler, params: GenerationParams,
    config: GenerationConfig, save_dir=None, progress=None) -> GenerationResult
```

`GenerationParams` — all 16 kwargs used by `pipeline_v15._build_generation_params`
are real fields (`task_type, caption, lyrics, duration, seed, bpm, keyscale,
instrumental, inference_steps, guidance_scale, thinking, src_audio,
reference_audio, audio_cover_strength, repainting_start, repainting_end`).
`GenerationConfig`: `batch_size` (default **2**), `audio_format`,
`use_random_seed` — all real. `GenerationResult`: `audios: List[Dict]`,
`success`, `error`, `status_message`, `extra_outputs`.

→ **`pipeline_v15._build_generation_params` and `generate()` are correct as
written.** No translation-layer changes needed.

## pipeline_v15._load() — verified settings

- `use_mlx_dit=True` is the default — MLX is Apple-Silicon only. On Windows
  CUDA pass **`use_mlx_dit=False`**.
- **LM backend: `"pt"` on Windows, NOT `"vllm"`.** `gpu_config` recommends
  `"vllm"` (a Linux assumption); nano-vLLM's CUDA-graph path needs Triton,
  which is unavailable on Windows. ACE-Step detects this and tries to fall
  back to PyTorch mid-init — and **that fallback segfaults** (smoke-test
  run 1, exit 139, crash immediately after the log line `vLLM backend is
  unavailable on Windows ... Falling back to the PyTorch backend`). Passing
  `backend="pt"` up front avoids the vLLM path entirely; smoke-test run 2
  rendered cleanly. `pipeline_v15` picks `"pt"` when `sys.platform=="win32"`.
- DiT INT8 quantization + light CPU offload come from `gpu_config` defaults
  (`quantization_default`, `offload_to_cpu_default`); `quantization` takes
  the string `"int8_weight_only"`.

## Smoke test — VERIFIED end-to-end (2026-05-15)

`pipeline_v15.get_pipeline()` + `generate()` ran on the RTX 5060 Ti 16 GB:
official `acestep-v15-xl-turbo` DiT + `acestep-5Hz-lm-1.7B` auto-downloaded
(~13 GB), DiT INT8-quantized, LM on the `pt` backend, a 30 s text2music
track rendered to FLAC in **65 s**, peak VRAM **13.0 / 16 GB**. The LM
planner expanded the caption into a full blueprint (bpm/keyscale/rich
caption). Cold pipeline load was slow (~tens of minutes) — first-run
torch.compile for the Blackwell sm_120 GPU; `TORCHINDUCTOR_CACHE_DIR` is
now persisted so it is paid once per machine.

## DF11 — DOES NOT APPLY (key finding)

- `grep -rn "df11|dfloat|DFloat"` over the whole `acestep/` package: **zero
  hits.** ACE-Step 1.5's handler cannot consume DF11 files. The `mingyi456`
  DF11 repo is ComfyUI-only.
- `dfloat11` itself needs `setuptools<81` (for `pkg_resources`) **and `cupy`**
  — extra fragile deps.
- ACE-Step 1.5's native VRAM strategy is **INT8 quantization + CPU offload**,
  auto-selected by `acestep/gpu_config.py`. No DF11 anywhere.

## GPU tiering (CONFIRMED via live probe)

This machine: RTX 3070 Laptop 8 GB (cuda:0) + **RTX 5060 Ti 16 GB (cuda:1)**.
With `CUDA_VISIBLE_DEVICES=1`, `acestep.gpu_config.get_global_gpu_config()`:

```
tier = tier6a              (16-20 GB)
recommended_lm_model = acestep-5Hz-lm-1.7B
recommended_backend  = vllm
quantization_default = True        # INT8
offload_to_cpu_default = True      # VAE + text encoder
offload_dit_to_cpu_default = False # DiT stays on GPU
max_duration_with_lm = 480 s
```

Per `docs/en/GPU_COMPATIBILITY.md`: XL (4B) DiT on 16 GB (tier6a) **requires
INT8 + offload**. Running XL bf16 with no quant / no offload needs **tier6b,
20 GB+**. ACE-Step auto-configures all of this from detected VRAM.

→ The original migration spec's "DF11 = lossless XL on 16 GB, no offload, no
quant" premise does not hold. The supported path on 16 GB is ACE-Step's own
auto-tier (XL-turbo + 1.7B LM + nano-vLLM + INT8 + light offload), and that is
what `pipeline_v15` does. The DF11 weight-mirror script written against the
original premise was added and removed inside the same branch; it is not part
of this change.

## Not done: there is no automated install path

`runtimes/ace_step_runtime.is_installed()` returns true once
`thirdparty/ACE-Step-1.5/.venv` exists, and **nothing in this repository
creates it** — not the launcher, not `scripts/build-portable.ps1`, not CI. The
clone and `uv sync` above are manual steps.

Until that is automated, the music runtime does not register on a fresh
machine: `is_installed()` is false, so `create_ace_step_runtime` builds no
adapter, so `enabled` is false and the worker never advertises `music`. No test
catches this, because a runtime that declines to register is indistinguishable
from one that is legitimately absent — which is the normal case for every
optional runtime here.

The `thirdparty/` tree is gitignored, so this cannot be fixed by committing the
engine. It needs an install step somebody runs, and a check that says so out
loud when it has not been run.
