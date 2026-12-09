"""SAM 2 video/image segmentation manager with lazy loading.

Shares GPU with Wan2GP generation via engine_lock.
Model is loaded lazily on first request, unloaded before generation.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class SegmentManager:
    """Manages SAM 2 model lifecycle and segmentation inference."""

    def __init__(self, device: str, cache_dir: str, stub_mode: bool = False):
        self._device = device
        # Resolve relative cache_dir against service root
        if cache_dir:
            resolved = Path(cache_dir)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent.parent / cache_dir
            self._cache_dir = str(resolved)
        else:
            self._cache_dir = None
        self._stub_mode = stub_mode
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    async def ensure_loaded(self) -> None:
        """Load the SAM 2 model if not already loaded."""
        if self._loaded:
            return
        if self._stub_mode:
            self._loaded = True
            logger.info("SAM 2 model loaded in STUB mode")
            return
        from app.segment.sam2_model import SAM2Model

        self._model = SAM2Model(device=self._device, cache_dir=self._cache_dir)
        try:
            await self._model.load()
        except ImportError:
            logger.warning(
                "SAM 2 package not installed — segmentation will use stub masks. "
                "Install with: pip install sam-2"
            )
            self._model = None
            self._stub_mode = True
        self._loaded = True
        logger.info("SAM 2 model loaded on %s (real=%s)", self._device, self._model is not None)

    async def unload_all(self) -> None:
        """Unload SAM 2 model to free GPU memory for generation."""
        if self._model is not None:
            await self._model.unload()
            self._model = None
        self._loaded = False
        logger.info("SAM 2 model unloaded")

    async def segment_image(
        self,
        image_b64: str,
        prompts: list[dict],
    ) -> dict:
        """Segment objects in a single image.

        Args:
            image_b64: Base64-encoded image (PNG/JPEG).
            prompts: List of prompt dicts with keys:
                - type: "point" or "box"
                - coords: [x, y] for point, [x1, y1, x2, y2] for box
                - label: 0 (background) or 1 (foreground), for points

        Returns:
            Dict with keys: masks (list[str] base64 PNGs), scores (list[float]),
            processing_time (float).
        """
        t0 = time.monotonic()
        await self.ensure_loaded()

        if self._stub_mode:
            return self._stub_image_result(t0)

        result = await self._model.predict_image(image_b64, prompts)
        result["processing_time"] = time.monotonic() - t0
        return result

    async def segment_video(
        self,
        video_path: str,
        prompts: list[dict],
        output_dir: str | None = None,
    ) -> dict:
        """Track and segment objects across video frames.

        Args:
            video_path: Path to video file on disk.
            prompts: Initial frame prompts (same format as segment_image).
            output_dir: Directory to write per-frame mask PNGs.

        Returns:
            Dict with keys: mask_dir (str), num_frames (int),
            processing_time (float).
        """
        t0 = time.monotonic()
        await self.ensure_loaded()

        if self._stub_mode:
            return self._stub_video_result(video_path, t0)

        result = await self._model.predict_video(video_path, prompts, output_dir)
        result["processing_time"] = time.monotonic() - t0
        return result

    def get_status(self) -> dict:
        """Return current model status."""
        return {
            "available": True,
            "loaded": self._loaded,
            "stub_mode": self._stub_mode,
            "model": "facebook/sam2.1-hiera-tiny",
        }

    def _stub_image_result(self, t0: float) -> dict:
        import base64

        # Minimal 1x1 black PNG as stub mask
        stub_png = base64.b64encode(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x00\x00\x00\x00:~\x9bU\x00\x00"
            b"\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        ).decode()
        return {
            "masks": [stub_png],
            "scores": [0.95],
            "processing_time": time.monotonic() - t0,
        }

    def _stub_video_result(self, video_path: str, t0: float) -> dict:
        return {
            "mask_dir": "",
            "num_frames": 0,
            "processing_time": time.monotonic() - t0,
        }
