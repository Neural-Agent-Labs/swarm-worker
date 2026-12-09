"""DepthAnythingV2 depth estimation manager with lazy loading.

Wraps Wan2GP/preprocessing/depth_anything_v2/DepthAnythingV2 to provide
affine-invariant relative depth from a single RGB image.

Shares GPU with other wan2gp workloads via SmartQueue.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# DepthAnythingV2 variant configurations (encoder, feature dim, out channels)
_MODEL_CONFIGS: dict[str, dict] = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class DepthManager:
    """Manages DepthAnythingV2 model lifecycle and depth inference."""

    def __init__(
        self,
        device: str,
        wan2gp_path: str,
        variant: str = "vitl",
        stub_mode: bool = False,
    ) -> None:
        self._device = device
        self._wan2gp_path = Path(wan2gp_path).resolve()
        if variant not in _MODEL_CONFIGS:
            raise ValueError(
                f"Invalid depth variant '{variant}'. Must be one of: {list(_MODEL_CONFIGS)}"
            )
        self._variant = variant
        self._stub_mode = stub_mode
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def model_id(self) -> str:
        return f"depth_anything_v2_{self._variant}"

    def _checkpoint_path(self) -> Path:
        return self._wan2gp_path / "ckpts" / "depth" / f"depth_anything_v2_{self._variant}.pth"

    async def ensure_loaded(self) -> None:
        """Load the DepthAnythingV2 model if not already loaded."""
        if self._loaded:
            return
        if self._stub_mode:
            self._loaded = True
            logger.info("DepthAnythingV2 loaded in STUB mode")
            return

        ckpt = self._checkpoint_path()
        if not ckpt.exists():
            raise FileNotFoundError(
                f"DepthAnythingV2 checkpoint not found at {ckpt}. "
                f"Download from https://huggingface.co/depth-anything/Depth-Anything-V2-{self._variant.capitalize()}"
            )

        # Ensure Wan2GP package is importable (it's already set up in engine bootstrap,
        # but we add defensively in case depth is called before engine init)
        wan2gp_str = str(self._wan2gp_path)
        if wan2gp_str not in sys.path:
            sys.path.insert(0, wan2gp_str)

        import torch
        from preprocessing.depth_anything_v2.dpt import DepthAnythingV2

        cfg = _MODEL_CONFIGS[self._variant]
        model = DepthAnythingV2(
            encoder=cfg["encoder"],
            features=cfg["features"],
            out_channels=cfg["out_channels"],
        )
        state_dict = torch.load(str(ckpt), map_location=self._device, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(self._device).eval()
        self._model = model
        self._loaded = True
        logger.info("DepthAnythingV2 %s loaded on %s", self._variant, self._device)

    async def unload(self) -> None:
        """Unload depth model to free GPU memory (SmartQueue-compatible name)."""
        if self._model is not None:
            try:
                self._model.cpu()
            except Exception:
                pass
            del self._model
            self._model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        self._loaded = False
        logger.info("DepthAnythingV2 unloaded")

    def estimate(
        self,
        image: Image.Image,
        input_size: int = 518,
    ) -> dict:
        """Run depth estimation on a single RGB image.

        Args:
            image: PIL RGB image.
            input_size: Model input resolution (multiples of 14 for DINOv2; 518 is default).

        Returns:
            Dict with keys:
              - depth: np.ndarray float32, shape (H, W), raw model output (affine-invariant)
              - depth_min: float, min value before normalization
              - depth_max: float, max value before normalization
              - width: int, output width (equals input)
              - height: int, output height (equals input)
              - processing_time: float, seconds
        """
        t0 = time.monotonic()

        if self._stub_mode:
            w, h = image.size
            # Radial gradient stub — center is near, edges are far
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = w / 2.0, h / 2.0
            depth = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            return {
                "depth": depth,
                "depth_min": float(depth.min()),
                "depth_max": float(depth.max()),
                "width": w,
                "height": h,
                "processing_time": time.monotonic() - t0,
            }

        if not self._loaded or self._model is None:
            raise RuntimeError("DepthManager.estimate called before ensure_loaded()")

        arr = np.array(image.convert("RGB"))  # (H, W, 3) uint8
        depth = self._model.infer_image(arr, input_size=input_size)  # (H, W) float32
        return {
            "depth": depth,
            "depth_min": float(depth.min()),
            "depth_max": float(depth.max()),
            "width": int(depth.shape[1]),
            "height": int(depth.shape[0]),
            "processing_time": time.monotonic() - t0,
        }
