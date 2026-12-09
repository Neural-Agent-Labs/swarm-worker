# Wan2GP Worker — Model Audit (2026-07-18)

> **The orphan findings in this document are retracted (2026-08-26). Do not
> reclaim anything on the strength of them.**
>
> The reachability pass read each model's `URLs`, `preload_URLs` and
> `VAE_URLs`. The engine declares its large text encoders in a different
> property, `text_encoder_URLs`, set inside `query_model_def` by 20 of 26
> handlers, and lists none of them in `query_model_files` either. So the
> ~102 GB counted as unreachable is largely the encoders and VAEs without
> which those models do not generate at all:
> `gemma-3-12b-it-qat-q4_0-unquantized` (LTX-2), `Qwen3` (flux2, z_image),
> `umt5-xxl` (wan), `Wan2.1_VAE.safetensors`.
>
> `scripts/reclaim_orphan_models.sh` has been disabled for the same reason,
> and the numbers in `worker-models.curated.json` are marked unverified. The
> enumeration that does follow the engine is `engine-model-files.json`
> (`scripts/refresh_engine_files.py`); rebuild the orphan set from it.
>
> Everything else here — the runtime inventory, the reachability method, the
> per-alias sizes — is unaffected.

Scope: `E:\nalservices\inference\wan2gp`. Read-only audit — nothing deleted or
modified. Goal: find exactly which downloaded model weights this worker
actually needs, vs. orphaned bloat from the upstream Wan2GP model zoo.

This worker instance (`.worker/config.json`) is registered on NAL NET as
`worker_type: "nal_net"`, `pricing_class: "image_gen"` — i.e. in prod this
specific box is sold to the hub as an **image-gen** worker, though the code
supports video/music/3D/LLM too.

## 1. Enabled runtimes & their required models

`runtimes/registry.py:71-115` (`discover_runtimes`) registers 5 runtime
plugins; each decides its own `enabled` flag:

| Runtime (`runtimes/*.py`) | `enabled` condition | What it actually talks to |
|---|---|---|
| `wan2gp` (`wan2gp_runtime.py:143-169`) | `Wan2GP/wgp.py` exists | HTTP → `app/main.py` FastAPI service on :8050, route `/api/generate` |
| `t2i` (`t2i_runtime.py:174-239`) | same engine dir check + service health on :8050 | HTTP → `/api/t2i/generate` (same process as wan2gp) |
| `ace_step` (`ace_step_runtime.py:123-164`) | `Wan2GP/ckpts/ace_step/**/*.safetensors` exists AND service healthy on :8051 | HTTP → `services/acestep_service.py` |
| `ollama` (`ollama_runtime.py:149-280`) | `ollama` binary on PATH + server reachable on :11434 | External Ollama daemon, **not** anything in `Wan2GP/ckpts` |
| `ue_worlds` (`ue_worlds_runtime.py:174-202`) | worlds-gen-service reachable on :8160 | External service, model dir `D:/Developer/AI/ML_Models/nalworlds-gen` (outside this repo) |

**Video** — `app/models/schemas.py:14,59` hard-codes the default:
`model_type: str = "ltx2_distilled_gguf_q4_k_m"`. `wan2gp_runtime.py`
submits raw `t2v/i2v` with no model override unless
`NAL_NET_VIDEO_MODEL_TYPE` env is set (it isn't, per `.worker/.env`).
→ **the wired video engine is LTX-2 distilled GGUF Q4_K_M**, not Wan2.2 or
Hunyuan-1.5. `Wan2GP/defaults/ltx2_distilled_gguf_q4_k_m.json` confirms the
single upstream URL is the GGUF file; `tests/test_wangp_session.py` is the
only test file referencing a model_type and it references `ltx2_distilled`.
No test, config, or app code references `Wan2_2_Fun_VACE` or
`hunyuan_video_1_5` as an active choice.

**Image** — `app/config.py:33` `t2i_default_model = "z-image-turbo"`;
`app/t2i/manager.py:79-137` declares the full alias table:
`z-image-turbo→z_image`, `z-image-control→z_image_control2_1`,
`z-image-base→z_image_base`, `qwen-image-edit→qwen_image_edit_20B`,
`flux-schnell→flux_schnell`, `hidream→hidream_o1`. `t2i_runtime.py:230`
description: "Powers Comic Studio image rendering" — `qwen-image-edit` is
the real i2i/inpaint alias used by Comic Studio, not vestigial.

**Music** — `ace_step_runtime.py:24-26`: `CKPT_DIR` defaults to
`Wan2GP/ckpts/ace_step` (ACE-Step **v1**, snake_case dir), overridable via
`ACE_STEP_CKPT_DIR` env for v1.5 — env is unset, so **v1 is what's wired
by default** even though both v1 and v1.5 weights are downloaded.

**LLM (ollama)** — reads/writes nothing under `Wan2GP/ckpts`; it manages its
own model store via the Ollama daemon (`ollama pull`, separate from this
worker's disk inventory). The `gemma-3-12b` and `Qwen3` checkpoints sitting
in `Wan2GP/ckpts/` are **not** what Ollama would use (Ollama keeps its own
blob store under `~/.ollama`), and no other app code loads them (see below —
zero grep hits in `app/`, `runtimes/`, `services/`, `worker_agent/`, and no
`Wan2GP/defaults/*.json` references `gemma-3` at all). They are orphaned.

**Photo Lab / photo3d extras (exposed via `app/api/*`, run inside the same
:8050 process, so technically part of the enabled `wan2gp`/`t2i` runtime's
surface)**:
- `app/photo3d/depth_manager.py` → depth-anything-v2 (`ckpts/depth/*.pth`) — real endpoint.
- `app/segment/manager.py`, `app/api/segment.py` → SAM (`ckpts/mask/sam_vit_h_4b8939_fp16.safetensors`) — real endpoint.
- `app/inpaint/pipeline.py` → SDXL-inpainting (HF repo `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`) — real endpoint, but **not currently downloaded** (no blob in `.hf_cache`).
- `app/vision/models/{molmo,videomind,florence}.py` → vision endpoints exist, but per `app/config.py:22` `vision_models = "molmo2-4b,videomind-2b,florence2"` these are configured — however **none of their weights are on disk** (`.hf_cache` only has a 0-byte `.no_exist` marker for Molmo2, i.e. a previous download attempt never completed).
- `app/gs/lgm_manager.py`, `app/api/gs.py` → LGM Gaussian-splatting (Photo3D Tier 3), weight present (`ckpts/lgm/model_fp16.safetensors`), but `app/config.py:64` `gs_stub_mode: bool = True` by default — stubbed off unless explicitly enabled.

## 2. Full inventory by family

All sizes decimal GB (`bytes/1e9`). `Wan2GP/models/` and `Wan2GP/finetunes/`
are empty. `.hf_cache` (top-level and under `Wan2GP/`) contains no real
blobs (only a 0-byte HF "no_exist" marker for Molmo2-4B).

| Family | Files | GB | Location |
|---|--:|--:|---|
| LTX-2 core (gguf + vae + text-proj + connector) | 4 | 17.960 | `ckpts/ltx-2-19b-distilled_Q4_K_M.gguf`, `ckpts/ltx-2-19b_vae.safetensors`, `ckpts/ltx-2-19b_text_embedding_projection.safetensors`, `ckpts/ltx-2-19b-distilled_embeddings_connector.safetensors` |
| LTX-2 optional (upscalers, ControlNet LoRAs, audio codec) | 6 | 3.439 | `ckpts/ltx-2-spatial-upscaler-x2-1.0.safetensors`, `ltx-2-temporal-upscaler-x2-1.0.safetensors`, `ltx-2-19b-ic-lora-{pose,depth,canny}-control.safetensors` (3×0.654), `ltx-2-19b_vocoder.safetensors`, `ltx-2-19b_audio_vae.safetensors` |
| **Wan2.2-Fun-VACE-A14B** (LOW+HIGH) | 2 | 37.336 | `ckpts/Wan2_2_Fun_VACE_A14B_{LOW,HIGH}_quanto_mbf16_int8.safetensors` |
| **Hunyuan-Video-1.5** (i2v-480 + VAE) | 2 | 13.546 | `ckpts/hunyuan_video_1.5_i2v_480_quanto_bf16_int8.safetensors`, `ckpts/hunyuan_video_1_5_VAE_fp32.safetensors` |
| Z-Image-Turbo core (transformer + VAE) | 2 | 7.055 | `ckpts/ZImageTurbo_quanto_bf16_int8.safetensors`, `ckpts/ZImageTurbo_VAE_bf16.safetensors` |
| Z-Image ControlNet (Fun-Controlnet-Union2.1) | 1 | 3.765 | `ckpts/Z-Image-Turbo-Fun-Controlnet-Union2.1_quanto_bf16_int8.safetensors` |
| Qwen2.5-VL-7B-Instruct (text encoder for qwen-image-edit) | 1 | 9.433 | `ckpts/Qwen2.5-VL-7B-Instruct/...` |
| qwen_vae (qwen-image-edit VAE) | 1 | 0.254 | `ckpts/qwen_vae.safetensors` |
| **Gemma-3-12b** (unquantized-then-quanto) | 1 | 13.211 | `ckpts/gemma-3-12b-it-qat-q4_0-unquantized/...` |
| **Qwen3** (4.4B LLM) + Qwen3-Embedding-0.6B | 2 | 5.606 | `ckpts/Qwen3/qwen3_quanto_bf16_int8.safetensors`, `ckpts/Qwen3-Embedding-0.6B/model.safetensors` |
| **umt5** text encoders (xxl + base) | 2 | 7.297 | `ckpts/umt5-xxl/...`, `ckpts/umt5_base/umt5_base_bf16.safetensors` |
| ACE-Step v1 (transformer + dcae + vocoder) | 3 | 5.164 | `ckpts/ace_step_v1_transformer_quanto_bf16_int8.safetensors`, `ckpts/ace_step/ace_step_v1_music_{dcae_f8c8,vocoder}_bf16.safetensors` |
| ACE-Step v1.5 (transformer + audio_vae + silence latent) | 3 | 2.739 | `ckpts/ace_step_v1_5_transformer_quanto_bf16_int8.safetensors`, `ckpts/ace_step15/ace_step_v1_5_audio_vae_bf16.safetensors`, `ckpts/ace_step15/silence_latent.pt` |
| Depth-Anything-v2 (vitl + vitb) | 2 | 1.731 | `ckpts/depth/depth_anything_v2_{vitl,vitb}.pth` |
| Mask/SAM (`sam_vit_h`) + matanyone | 2 | 1.423 | `ckpts/mask/sam_vit_h_4b8939_fp16.safetensors` (1.282), `ckpts/mask/matanyone.safetensors` (0.141) |
| **Wan2.1_VAE** (+ upscale2x variant) | 2 | 1.015 | `ckpts/Wan2.1_VAE.safetensors`, `ckpts/Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors` |
| **InstantDrag** (flowdiffusion unet/vae/safety-checker/flowgen×2) | 5 | 5.424 | `ckpts/instantdrag/**` |
| **xlm-roberta-large** (open-clip) | 1 | 2.386 | `ckpts/xlm-roberta-large/models_clip_open-clip-xlm-roberta-large-vit-huge-14-bf16.safetensors` |
| **siglip** vision model | 1 | 0.857 | `ckpts/siglip_vision_model/model.safetensors` |
| **roformer** (vocal separation) | 1 | 0.639 | `ckpts/roformer/model_bs_roformer_ep_317_sdr_12.9755.ckpt` |
| **wav2vec** (chinese-wav2vec2-base + generic) | 2 | 0.758 | `ckpts/chinese-wav2vec2-base/pytorch_model.bin`, `ckpts/wav2vec/model.safetensors` |
| **pyannote** (diarization + segmentation) | 2 | 0.033 | `ckpts/pyannote/*.bin` |
| **Glyph-SDXL-v2** (byt5-small ×2) | 2 | 2.080 | `ckpts/Glyph-SDXL-v2/byt5-small/{model,byt5_model}.safetensors` |
| **det_align** (face detection) | 1 | 0.187 | `ckpts/det_align/detface.pt` |
| **RAFT** (optical flow) | 1 | 0.021 | `ckpts/flow/raft-things.pth` |
| **scribble** ControlNet preprocessor | 1 | 0.017 | `ckpts/scribble/netG_A_latest.pth` |
| LGM (Gaussian Splatting, Photo3D Tier 3) | 1 | 0.830 | `ckpts/lgm/model_fp16.safetensors` |
| **loras/wan_i2v** (29 community Wan2.1 I2V LoRAs) | 29 | 10.418 | `loras/wan_i2v/*.safetensors` |
| **loras/wan** (4 Wan2.1 T2V LoRAs: MoviiGen, AccVid, DetailEnhancer, CausVid) | 4 | 1.145 | `loras/wan/*.safetensors` |
| **Grand total** | 79 | **155.769 GB** | (145.07 GiB) |

## 3. Classification — REQUIRED / AMBIGUOUS / UNUSED

**Method**: a family is REQUIRED if a file/dir it needs is grepped from
inside `app/`, `runtimes/`, or `services/` (the code this worker actually
executes), and that code path is reachable from an *enabled* runtime per
§1. AMBIGUOUS = code path exists and is reachable, but is optional /
non-default / gated behind a stub flag. UNUSED = zero references anywhere
in `app/`, `runtimes/`, `services/`, `worker_agent/`, and not the selected
default for its category.

### REQUIRED — 43.02 GB

| Family | GB | Why |
|---|--:|---|
| LTX-2 core | 17.960 | Default + only video `model_type` ever submitted (`schemas.py:14,59`) |
| Z-Image-Turbo core | 7.055 | `t2i_default_model="z-image-turbo"` (`app/config.py:33`); this is NAL NET's actual prod image path |
| Qwen2.5-VL-7B-Instruct | 9.433 | Text encoder for `qwen-image-edit` alias (Comic Studio image-edit, a declared t2i spec) |
| qwen_vae | 0.254 | VAE paired with the above |
| ACE-Step v1 | 5.164 | `ace_step_runtime.py` default `CKPT_DIR` — this is what NAL music actually loads |
| Depth-Anything-v2 | 1.731 | `app/photo3d/depth_manager.py`, live `app/api/depth.py` endpoint |
| SAM (`sam_vit_h`) | 1.282 | `app/segment/manager.py` / `sam2_model.py`, live `app/api/segment.py` endpoint |

### AMBIGUOUS — 10.77 GB

| Family | GB | Why ambiguous |
|---|--:|---|
| LTX-2 optional (upscalers, control LoRAs, audio codec) | 3.439 | Real LTX-2 sub-features, but only invoked if a job explicitly requests upscale/control/audio — not the default `t2v/i2v` path from `wan2gp_runtime.py` |
| Z-Image ControlNet | 3.765 | `z-image-control` is a declared alias, but only used when a caller passes `control_mode`/`controlnet_input` |
| ACE-Step v1.5 | 2.739 | Real, downloaded, but only reachable via `ACE_STEP_CKPT_DIR` env override, which is unset in `.worker/.env` — v1 is what actually loads |
| LGM (Gaussian Splatting) | 0.830 | Code + weight present, but `gs_stub_mode: bool = True` by default (`app/config.py`) — real inference is off unless an operator flips the flag |
| matanyone | 0.141 | Sits in the `mask/` dir SAM lives in, but no grep hit in `app/` — likely dead weight riding along with SAM, folded here rather than UNUSED for conservatism |

### UNUSED / ORPHANED — 101.98 GB (**~65% of total disk**)

| Family | GB | Why unused |
|---|--:|---|
| **Wan2.2-Fun-VACE-A14B** (LOW+HIGH) | 37.336 | Not the wired video model_type; zero app/test references |
| **Hunyuan-Video-1.5** | 13.546 | Same — LTX-2 is the selected default, not Hunyuan |
| **Gemma-3-12b** | 13.211 | Zero references anywhere in `app/`/`runtimes/`/`services/`/`worker_agent/`, zero references in any `Wan2GP/defaults/*.json`; Ollama (the only LLM runtime) uses its own separate blob store, not this file |
| **Qwen3 + Qwen3-Embedding-0.6B** | 5.606 | Zero references; `qwen_layered` (the one Qwen3-adjacent feature, `app/qwen_layered/manager.py`) actually wants a *different*, undownloaded file: `ckpts/qwen_image_layered_20B_quanto_bf16_int8.safetensors` (not present at all) |
| **umt5-xxl + umt5_base** | 7.297 | Text encoders for the Wan-family (Wan2.1/2.2); orphaned because no Wan model is the active video pipeline |
| **Wan2.1_VAE** (+upscale2x) | 1.015 | Same reason |
| **InstantDrag** | 5.424 | Zero references in `app/` |
| **xlm-roberta-large** | 2.386 | Zero references |
| **siglip** | 0.857 | Zero references |
| **roformer** | 0.639 | Zero references (vocal-separation preprocessing, not exposed) |
| **wav2vec** (×2) | 0.758 | Zero references |
| **pyannote** (×2) | 0.033 | Zero references |
| **Glyph-SDXL-v2** | 2.080 | Zero references |
| **det_align** | 0.187 | Zero references |
| **RAFT** | 0.021 | Zero references |
| **scribble** | 0.017 | Zero references |
| **loras/wan_i2v** (29 files) | 10.418 | Community LoRAs for base Wan2.1/2.2 — no compatible base checkpoint is even installed (only the VACE-Fun variant, itself unused) |
| **loras/wan** (4 files) | 1.145 | Same reason |

All of the "zero references" families above are upstream Wan2GP engine
assets for model types/pipelines (multitalk, InstantDrag point-editing,
Glyph text-in-image, audio-diarization-driven avatar videos, etc.) that
`app/main.py`'s FastAPI wrapper never exposes as an endpoint and that no
NAL runtime ever requests — they were pulled in by a broader
`model_manager.py`/manual `snapshot_download` pass but never wired to this
service.

**Reclaimable by deleting UNUSED: ~101.98 GB** (from 155.77 GB total, i.e.
this worker could run its real NAL workload on **~53.8 GB** of REQUIRED +
AMBIGUOUS weights).

## 4. Recommended curated worker model set

Per the platform's actual usage (verified in this pass, not assumed):
image = z-image-turbo (NAL NET prod path), music = ACE-Step, video =
**LTX-2** (not Wan2.2/Hunyuan — this worker's own code confirms it, contrary
to the initial video assumption in the task brief).

| Capability | Keep | GB | Approx. VRAM (per `app/config.py` profile=4 LowRAM/LowVRAM + int8 quant) |
|---|---|--:|--:|
| Image (z-image-turbo, prod default) | ZImageTurbo transformer + VAE | 7.06 | ~8–10 GB |
| Image-edit (Comic Studio, `qwen-image-edit`) | Qwen2.5-VL-7B + qwen_vae | 9.69 | ~10–12 GB (loaded on demand, single-slot LRU per `t2i/manager.py` comment "z-image+qwen+flux+hidream together would OOM") |
| Video (LTX-2 distilled, wired default) | LTX-2 core 4 files | 17.96 | ~14–16 GB (19B, Q4_K_M gguf) |
| Music (ACE-Step v1, wired default) | ACE-Step v1 3 files | 5.16 | ~8 GB |
| Photo Lab (depth + segment, live endpoints) | Depth-Anything-v2 + SAM | 3.01 | ~2–4 GB |
| **Curated total** | | **~42.9 GB** | single job at a time (profile 4 offload; peak footprint = largest single model in flight, not the sum) |

Optional add-ons if the product wants them turned on (keep only if actually
enabling the feature, otherwise these stay in the AMBIGUOUS/delete pile):
- LTX-2 control/upscale add-ons (+3.44 GB) if video ControlNet/upscale is exposed to users.
- Z-Image ControlNet (+3.77 GB) if `z-image-control` is exposed.
- LGM (+0.83 GB) only if `gs_stub_mode` is flipped to real inference.

Everything in §3's UNUSED table (~101.98 GB: Wan2.2-Fun-VACE, Hunyuan-1.5,
Gemma-3-12b, Qwen3/Qwen3-Embedding, umt5, Wan2.1 VAE, InstantDrag,
xlm-roberta, siglip, roformer, wav2vec, pyannote, Glyph-SDXL, det_align,
RAFT, scribble, and both `loras/wan*` directories) is safe to drop from a
curated worker image — none of it is reachable from any enabled runtime in
this codebase today.

## Key wiring evidence (file:line index)

- Runtime registry / enable logic: `runtimes/registry.py:71-115`
- Video default model_type: `app/models/schemas.py:14`, `:59`
- Video adapter (no model override unless env set): `runtimes/wan2gp_runtime.py:77-79`
- Image default + t2i alias table: `app/config.py:33`; `app/t2i/manager.py:79-137`
- ACE-Step ckpt dir resolution (v1 default, v1.5 needs env): `runtimes/ace_step_runtime.py:20-26`
- ACE-Step install check (glob on `ckpts/ace_step/**/*.safetensors`): `runtimes/ace_step_runtime.py:123-124`
- Ollama is fully decoupled from `Wan2GP/ckpts` (own daemon/model store): `runtimes/ollama_runtime.py:149-280`
- Depth endpoint: `app/photo3d/depth_manager.py`, `app/api/depth.py`
- Segment endpoint: `app/segment/manager.py`, `app/api/segment.py`
- Inpaint endpoint (model not downloaded): `app/inpaint/pipeline.py`, `app/api/inpaint.py`
- Gaussian Splatting stub flag: `app/config.py` `gs_stub_mode: bool = True`
- qwen_layered wants an undownloaded file: `app/qwen_layered/manager.py:157-158`
- Test coverage only references LTX-2: `tests/test_wangp_session.py`
