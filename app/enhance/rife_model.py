"""RIFE frame interpolation model wrapper.

Lazy-loads torch and model weights only when needed.
In stub mode, produces blended frames using PIL without any ML packages.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

MODEL_NAME = "rife"


class RIFEModel:
    """RIFE optical flow interpolation model.

    Generates intermediate frames between two input frames using
    real-time optical flow estimation.

    In stub mode, falls back to simple PIL alpha blending.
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
        """Load RIFE model weights onto GPU.

        Args:
            device: Override device string. Uses init device if None.
        """
        if self._loaded:
            return

        dev = device or self._device

        try:
            # Both imported to probe: the `except ImportError` below is what
            # puts RIFE into stub mode when there is no torch on the machine.
            import torch  # noqa: F401
            from torch.nn import functional as F  # noqa: F401,N812

            # Try to load RIFE via torch.hub or local weights
            # For now, we use a lightweight approach: check if rife_model is available
            try:
                from rife.RIFE_HDv3 import Model as RIFENet

                model = RIFENet()
                model.load_model(self._cache_dir or ".", -1)
                model.eval()
                self._model = model
            except ImportError:
                logger.warning(
                    "RIFE package not installed — interpolation will use stub blending. "
                    "Install with: pip install practical-rife"
                )
                self._model = None

            self._loaded = True
            logger.info("RIFE model loaded on %s (real=%s)", dev, self._model is not None)

        except ImportError:
            logger.warning("torch not available — RIFE loaded in stub mode")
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
            logger.info("RIFE model unloaded")
        self._loaded = False

    def interpolate_frames(
        self,
        frame1: Image.Image,
        frame2: Image.Image,
        num_mid: int = 1,
    ) -> list[Image.Image]:
        """Generate intermediate frames between frame1 and frame2.

        Args:
            frame1: First frame (PIL Image, RGB).
            frame2: Second frame (PIL Image, RGB).
            num_mid: Number of intermediate frames to generate.

        Returns:
            List of num_mid intermediate PIL Images.
        """
        from PIL import Image as PILImage

        if self._model is not None:
            return self._interpolate_real(frame1, frame2, num_mid)

        # Stub mode: simple alpha blending
        results = []
        for i in range(1, num_mid + 1):
            alpha = i / (num_mid + 1)
            blended = PILImage.blend(frame1, frame2, alpha)
            results.append(blended)
        return results

    def _interpolate_real(
        self,
        frame1: Image.Image,
        frame2: Image.Image,
        num_mid: int,
    ) -> list[Image.Image]:
        """Real RIFE interpolation using the loaded model."""
        import numpy as np
        import torch
        from PIL import Image as PILImage

        # Convert PIL to tensors
        img1 = torch.from_numpy(np.array(frame1)).permute(2, 0, 1).float() / 255.0
        img2 = torch.from_numpy(np.array(frame2)).permute(2, 0, 1).float() / 255.0

        img1 = img1.unsqueeze(0).to(self._device)
        img2 = img2.unsqueeze(0).to(self._device)

        results = []
        with torch.no_grad():
            for i in range(1, num_mid + 1):
                timestep = i / (num_mid + 1)
                mid = self._model.inference(img1, img2, timestep)
                # Convert back to PIL
                mid_np = (mid[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(
                    np.uint8
                )
                results.append(PILImage.fromarray(mid_np))

        return results
