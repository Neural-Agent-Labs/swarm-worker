"""Real-ESRGAN upscaling model wrapper.

Lazy-loads torch and model weights only when needed.
In stub mode, produces upscaled frames using PIL LANCZOS without any ML packages.
"""
from __future__ import annotations

import importlib.util
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

MODEL_NAME = "realesrgan"


def packages_installed() -> bool:
    """Whether ``realesrgan``+``basicsr`` are importable — i.e. whether
    ``load()`` below will use the REAL model instead of silently falling
    back to a PIL LANCZOS resize (the ``except ImportError`` branch).

    Checked via ``importlib.util.find_spec`` (no import, no side effects, no
    torch/CUDA init) so callers — e.g. ``runtimes/enhance_runtime.py`` at
    worker registration time — can query this cheaply *before* the model has
    ever been loaded, which a check of ``self._model is None`` cannot do
    (that's indistinguishable from "not loaded yet" until after a first
    ``load()`` call).
    """
    return (
        importlib.util.find_spec("realesrgan") is not None
        and importlib.util.find_spec("basicsr") is not None
    )


class ESRGANModel:
    """Real-ESRGAN image super-resolution model.

    Upscales images using the RealESRGAN_x4plus architecture with
    tile-based processing for memory efficiency.

    In stub mode, falls back to PIL LANCZOS resize.
    """

    def __init__(self, device: str = "cuda:0", cache_dir: str | None = None) -> None:
        self._device = device
        self._cache_dir = cache_dir
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device: str | None = None) -> None:
        """Load Real-ESRGAN model weights onto GPU.

        Args:
            device: Override device string. Uses init device if None.
        """
        if self._loaded:
            return

        dev = device or self._device

        try:
            # Imported to probe: an ImportError here is the whole point, and it
            # is caught below to fall back to the stub resize path.
            import torch  # noqa: F401
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer

            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4,
            )

            # Determine GPU id from device string
            gpu_id = None
            if "cuda" in dev:
                try:
                    gpu_id = int(dev.split(":")[-1])
                except (ValueError, IndexError):
                    gpu_id = 0

            self._model = RealESRGANer(
                scale=4,
                model_path=None,  # auto-download
                model=model,
                tile=256,
                tile_pad=10,
                pre_pad=0,
                half=True,
                gpu_id=gpu_id,
            )
            self._loaded = True
            logger.info("Real-ESRGAN model loaded on %s", dev)

        except ImportError:
            logger.warning(
                "realesrgan/basicsr not installed — upscaling will use stub resize. "
                "Install with: pip install realesrgan"
            )
            self._model = None
            self._loaded = True

    def unload(self) -> None:
        """Free GPU memory by unloading model weights."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("Real-ESRGAN model unloaded")
        self._loaded = False

    def upscale_image(self, image: Image.Image, scale: int = 2) -> Image.Image:
        """Upscale a single image.

        Args:
            image: Input PIL Image (RGB).
            scale: Target scale factor (2 or 4).

        Returns:
            Upscaled PIL Image.
        """
        from PIL import Image as PILImage

        if self._model is not None:
            return self._upscale_real(image, scale)

        # Stub mode: PIL LANCZOS resize
        w, h = image.size
        return image.resize((w * scale, h * scale), PILImage.LANCZOS)

    def _upscale_real(self, image: Image.Image, scale: int) -> Image.Image:
        """Real ESRGAN upscaling using the loaded model."""
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        # Convert PIL to cv2 BGR
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # Run upscaling
        output, _ = self._model.enhance(img_bgr, outscale=scale)

        # Convert back to PIL RGB
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return PILImage.fromarray(output_rgb)
