"""Qwen-Image-Layered manager.

Decomposes an image into N RGBA layers using wan2gp's Qwen-Image-Layered-20B
pipeline (model_factory). The model itself produces background-filled layers —
no post-hoc inpaint needed.

Lifecycle: lazy-load on first decompose() call. mmgp offload handles VRAM
constraints by streaming weights from disk to GPU as needed (works on 8.6 GB
VRAM, slowly; ~12-16 GB for usable speed; ~45 GB for max speed/quality).

Stub mode produces deterministic procedurally-generated layers so the rest of
the pipeline (HTTP + clients) can be developed and tested without the 20 GB
checkpoint."""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_stub_layer(
    width: int, height: int, idx: int, total: int, label: str,
) -> dict:
    """Build a procedurally-generated stub layer.

    Layer i covers a horizontal band of the image. RGB content is a gradient
    keyed to the layer index. Alpha is 255 inside the band and feathered at
    the edges.
    """
    band_height = max(8, height // total)
    band_top = idx * band_height
    band_bottom = min(height, band_top + band_height)

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    hue = (40 + idx * 35) % 256
    rgba[band_top:band_bottom, :, 0] = hue
    rgba[band_top:band_bottom, :, 1] = (hue * 2) % 256
    rgba[band_top:band_bottom, :, 2] = (hue * 3) % 256
    rgba[band_top:band_bottom, :, 3] = 255

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[band_top:band_bottom, :] = 255

    rgba_pil = Image.fromarray(rgba, "RGBA")
    mask_pil = Image.fromarray(mask, "L")

    return {
        "id": f"layer_{idx}",
        "label": label,
        "z_order": idx,
        "bbox": [0.0, band_top / height, 1.0, band_bottom / height],
        "rgba_base64": _pil_to_b64_png(rgba_pil),
        "mask_base64": _pil_to_b64_png(mask_pil),
    }


class QwenLayeredManager:
    """Lazy-loaded Qwen-Image-Layered-20B wrapper.

    Two modes:
    - stub_mode=True (default until weights are present): returns
      procedurally-generated layers so clients can be developed/tested.
    - stub_mode=False: loads the real model via wan2gp's qwen_main.model_factory
      and runs full inference.

    Usage:
        mgr = QwenLayeredManager(device="cuda", stub_mode=True)
        await mgr.ensure_loaded()
        result = await mgr.decompose(image=pil_image, num_layers=6)
    """

    DEFAULT_NUM_LAYERS = 6
    MIN_LAYERS = 1
    MAX_LAYERS = 12

    DEFAULT_LABELS = [
        "foreground",
        "near_midground",
        "midground",
        "far_midground",
        "near_background",
        "background",
        "deep_background",
        "extra_1",
        "extra_2",
        "extra_3",
        "extra_4",
        "extra_5",
    ]

    def __init__(
        self,
        device: str = "cuda",
        ckpt_dir: str | Path = "",
        stub_mode: bool = True,
        base_model_type: str = "qwen_image_layered_20B",
        dtype: str = "bfloat16",
    ) -> None:
        self._device = device
        self._ckpt_dir = Path(ckpt_dir).resolve() if ckpt_dir else None
        self._stub_mode = stub_mode
        self._base_model_type = base_model_type
        self._dtype = dtype
        self._pipe_processor: Any | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_id(self) -> str:
        if self._stub_mode:
            return "qwen_image_layered_stub"
        return f"{self._base_model_type}_int8"

    def get_status(self) -> dict:
        return {
            "available": self._loaded,
            "stub_mode": self._stub_mode,
            "model_id": self.model_id,
            "device": self._device,
        }

    async def ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._stub_mode:
            self._loaded = True
            logger.info("QwenLayeredManager loaded in STUB mode")
            return

        # Real load path. Heavy: loads ~20 GB int8 weights through mmgp offload.
        try:
            from models.qwen.qwen_main import model_factory  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "wan2gp models.qwen.qwen_main not importable. "
                "Ensure WAN2GP_ROOT is on sys.path."
            ) from e

        ckpt_dir = self._ckpt_dir or Path("ckpts")
        model_filename = ckpt_dir / "qwen_image_layered_20B_quanto_bf16_int8.safetensors"
        if not model_filename.exists():
            raise RuntimeError(
                f"Qwen-Image-Layered checkpoint missing: {model_filename}. "
                "Download from HuggingFace DeepBeepMeep/Qwen_image."
            )

        logger.info("QwenLayeredManager loading real model (this takes 30-60s)...")
        import torch
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}.get(self._dtype, torch.bfloat16)
        self._pipe_processor = model_factory(
            checkpoint_dir=str(ckpt_dir),
            model_filename=str(model_filename),
            model_type=self._base_model_type,
            model_def={},
            base_model_type=self._base_model_type,
            text_encoder_filename=None,
            quantizeTransformer=False,
            dtype=dtype,
            VAE_dtype=torch.float32,
            mixed_precision_transformer=False,
            save_quantized=False,
            VAE_upsampling=None,
        )
        self._loaded = True
        logger.info("QwenLayeredManager loaded real model")

    async def unload_all(self) -> None:
        if self._pipe_processor is not None:
            try:
                import torch
                del self._pipe_processor
                self._pipe_processor = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        self._loaded = False
        logger.info("QwenLayeredManager unloaded")

    async def decompose(
        self,
        image: Image.Image,
        num_layers: int = DEFAULT_NUM_LAYERS,
        guidance_scale: float = 4.0,
        num_inference_steps: int = 50,
        seed: int | None = None,
        prompt: str = "",
    ) -> dict:
        """Decompose an image into `num_layers` RGBA layers.

        Returns a dict with:
          - layers: list of layer dicts (id, label, z_order, bbox,
            rgba_base64, mask_base64)
          - processing_time: float seconds
          - strategy_used: "qwen_layered"
          - model_id: str
        """
        if not self._loaded:
            await self.ensure_loaded()

        if num_layers < self.MIN_LAYERS or num_layers > self.MAX_LAYERS:
            raise ValueError(
                f"num_layers must be in [{self.MIN_LAYERS}, {self.MAX_LAYERS}], "
                f"got {num_layers}"
            )

        t0 = time.monotonic()

        if self._stub_mode:
            w, h = image.size
            labels = (self.DEFAULT_LABELS + [f"layer_{i}" for i in range(num_layers)])[:num_layers]
            layers = [
                _make_stub_layer(w, h, i, num_layers, labels[i])
                for i in range(num_layers)
            ]
            return {
                "layers": layers,
                "processing_time": time.monotonic() - t0,
                "strategy_used": "qwen_layered",
                "model_id": self.model_id,
            }

        # Real inference path.
        # The wan2gp pipeline uses `batch_size` as the number of output layers
        # when base_model_type == "qwen_image_layered_20B".
        layers_rgba = self._run_inference(
            image, num_layers, guidance_scale, num_inference_steps, seed, prompt,
        )

        labels = (self.DEFAULT_LABELS + [f"layer_{i}" for i in range(num_layers)])[:num_layers]
        result_layers = []
        for idx, rgba_pil in enumerate(layers_rgba):
            arr = np.array(rgba_pil)
            alpha = arr[..., 3] if arr.shape[2] == 4 else np.full(arr.shape[:2], 255, dtype=np.uint8)
            mask_pil = Image.fromarray(alpha, "L")
            ys, xs = np.where(alpha > 0)
            if len(xs) > 0:
                bbox = [
                    float(xs.min() / arr.shape[1]),
                    float(ys.min() / arr.shape[0]),
                    float(xs.max() / arr.shape[1]),
                    float(ys.max() / arr.shape[0]),
                ]
            else:
                bbox = [0.0, 0.0, 1.0, 1.0]
            result_layers.append({
                "id": f"layer_{idx}",
                "label": labels[idx],
                "z_order": idx,
                "bbox": bbox,
                "rgba_base64": _pil_to_b64_png(rgba_pil),
                "mask_base64": _pil_to_b64_png(mask_pil),
            })

        return {
            "layers": result_layers,
            "processing_time": time.monotonic() - t0,
            "strategy_used": "qwen_layered",
            "model_id": self.model_id,
        }

    def _run_inference(
        self,
        image: Image.Image,
        num_layers: int,
        guidance_scale: float,
        num_inference_steps: int,
        seed: int | None,
        prompt: str,
    ) -> list[Image.Image]:
        """Call wan2gp's qwen pipeline. Returns list of PIL RGBA images."""
        if self._pipe_processor is None:
            raise RuntimeError("Real pipeline not loaded; check ensure_loaded()")

        # qwen_main.model_factory.generate signature follows wan2gp convention.
        # Layered mode interprets batch_size as number of layers.
        outputs = self._pipe_processor.generate(
            prompt=prompt or "Decompose into honest depth layers with proper background fill",
            image_guide=image,
            batch_size=num_layers,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=seed if seed is not None else -1,
        )

        # Outputs is expected to be a list of PIL images (one per layer).
        # If the API hands back a tensor, convert here.
        layers: list[Image.Image] = []
        for out in outputs:
            if isinstance(out, Image.Image):
                if out.mode != "RGBA":
                    out = out.convert("RGBA")
                layers.append(out)
            elif hasattr(out, "convert"):  # PIL-like
                layers.append(out.convert("RGBA"))
            else:
                arr = np.asarray(out)
                if arr.dtype != np.uint8:
                    arr = (arr.clip(0, 1) * 255).astype(np.uint8)
                if arr.shape[-1] == 3:
                    arr = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])
                layers.append(Image.fromarray(arr, "RGBA"))
        if len(layers) != num_layers:
            raise RuntimeError(
                f"Expected {num_layers} layers from Qwen, got {len(layers)}"
            )
        return layers
