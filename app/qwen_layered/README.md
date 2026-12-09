# Qwen-Image-Layered — Shared Service

Decomposes an image into N RGBA layers with honest background fill, in one pass.
Production-quality replacement for depth+slice+inpaint chains.

Spec: `B:/Developer/Games/VN/docs/superpowers/specs/2026-05-20-qwen-image-layered-shared-service.md`

## Architecture

```
                         POST /api/layers/decompose
   any client  ─────────────────────────────────────►   wan2gp/app
   (VN parallax,                                          QwenLayeredManager
    comic studio,                                         (stub OR Qwen-20B + mmgp)
    NAL NET worker)                                       ▼
                         layers[].rgba_base64           PNG response
```

## Endpoints

### `POST /api/layers/decompose`

Body:
```json
{
  "image": "<base64 PNG/JPG>",
  "strategy": "qwen_layered",
  "num_layers": 6,
  "guidance_scale": 4.0,
  "num_inference_steps": 50,
  "seed": 1337,
  "prompt": "optional generation hint"
}
```

Response:
```json
{
  "layers": [
    {
      "id": "layer_0",
      "label": "foreground",
      "z_order": 0,
      "bbox": [x1, y1, x2, y2],
      "rgba_base64": "...",
      "mask_base64": "..."
    },
    ...
  ],
  "processing_time": 142.3,
  "strategy_used": "qwen_layered",
  "model_id": "qwen_image_layered_20B_int8"
}
```

### `GET /api/layers/status`

Existing endpoint. Currently surfaces SeeThrough status; QwenLayered status is
attached separately on `app.state.qwen_layered_manager` for now.

## Running

### Standalone (development / testing)

```bash
cd B:/nalservices/inference/wan2gp

# Stub mode (no GPU, instant fake layers — good for client development)
python -m app.qwen_layered.standalone_server --port 8021 --stub

# Real mode (needs ~20 GB ckpt + 8.6+ GB VRAM with mmgp offload)
python -m app.qwen_layered.standalone_server --port 8021 --ckpt-dir ckpts
```

### Inside full wan2gp service

`app/main.py` initializes `QwenLayeredManager` and attaches it to `app.state`.
Defaults to stub mode; set `QWEN_LAYERED_STUB_MODE=false` (or update config) to
load the real model.

## Downloading weights

```bash
cd B:/nalservices/inference/wan2gp/Wan2GP/ckpts
huggingface-cli download DeepBeepMeep/Qwen_image \
    qwen_image_layered_20B_quanto_bf16_int8.safetensors \
    qwen_image_layered_vae_bf16.safetensors \
    --local-dir .
```

Sizes:
- `qwen_image_layered_20B_quanto_bf16_int8.safetensors` — 20.5 GB (int8 quantized)
- `qwen_image_layered_20B_bf16.safetensors` — 40.9 GB (full bf16)
- `qwen_image_layered_vae_bf16.safetensors` — 0.25 GB

Additional dependencies (already present if you have the rest of wan2gp):
- `Qwen2.5-VL-7B-Instruct/` (text encoder)
- `qwen_vae.safetensors` (fallback VAE; layered uses its own)

## VRAM requirements

| Mode | VRAM | Speed (1024x1024, 50 steps) |
|------|------|-------------------------------|
| bf16 native | 45 GB | ~120s on RTX Pro 6000 |
| int8 quanto + mmgp on 16 GB | 12-16 GB | ~2-4 min |
| int8 quanto + mmgp on 8 GB | 8 GB (paging-bound) | 10-30 min |

## Client integration

### VN parallax pipeline

Already wired. See:
- `B:/Developer/Games/VN/utils/parallax_pipeline/backends/wan2gp_layers_client.py`
- `B:/Developer/Games/VN/utils/parallax_pipeline/stages/s01b_layered.py`
- `B:/Developer/Games/VN/utils/parallax_pipeline/config/layered.yaml`

Run:
```bash
cd B:/Developer/Games/VN
python -m utils.parallax_pipeline run utils/parallax_pipeline/scenes/coffee_spill.yaml \
    --config layered
```

### Comic studio (playforge-generator)

```python
import sys
sys.path.insert(0, "B:/Developer/Games/VN")  # or vendor the client file
from utils.parallax_pipeline.backends.wan2gp_layers_client import LayersClient

client = LayersClient(base_url="http://localhost:8021")
result = client.decompose(pil_image, num_layers=6, seed=42)
for layer in result.layers:
    layer.rgba.save(f"comic_panel_L{layer.z_order}.png")
```

### NAL NET worker

`runtimes/wan2gp_runtime.py` routes incoming jobs to the engine. Exposing
layer decomposition as a marketplace service means BOTH halves: an entry in
`_NON_MODEL_CAPABILITIES` **and** a branch in `submit()` that posts to
`/api/layers/decompose`, plus a `status()` that reads its result shape. That
tuple is empty on purpose -- it once named four capabilities the adapter did
not actually serve, and since `submit()` posts everything to `/api/generate`,
each of those jobs ran as a video generation with an empty prompt and was
metered as the capability the customer asked for.

## Stub mode contract

When `stub_mode=True`:
- No GPU touched.
- No model checkpoints loaded.
- Returns deterministic procedurally-generated layers matching the canonical
  response schema.
- Use this for: client development, CI integration tests, sanity checks before
  paying for real inference.
