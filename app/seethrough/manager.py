"""Layer decomposition manager with lazy loading.

Provides image layer decomposition via multiple strategies:
- "seethrough": Full LayerDiffuse + Marigold pipeline (deferred to GPU testing)
- "sam2": Uses existing SegmentManager for automatic segmentation
- "auto": Tries seethrough first, falls back to sam2

Currently only stub_mode and sam2 strategy are implemented.
Shares GPU with other wan2gp workloads via SmartQueue.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from app.segment.manager import SegmentManager

logger = logging.getLogger(__name__)


# Realistic stub layers for a typical scene decomposition
_STUB_LAYERS: list[dict] = [
    {
        "id": "layer_0_background",
        "label": "background",
        "bbox": [0, 0, 1.0, 1.0],
        "z_order": 0,
    },
    {
        "id": "layer_1_sky",
        "label": "sky",
        "bbox": [0, 0, 1.0, 0.4],
        "z_order": 1,
    },
    {
        "id": "layer_2_ground",
        "label": "ground",
        "bbox": [0, 0.5, 1.0, 1.0],
        "z_order": 2,
    },
    {
        "id": "layer_3_subject",
        "label": "main_subject",
        "bbox": [0.25, 0.1, 0.75, 0.95],
        "z_order": 3,
    },
    {
        "id": "layer_4_foreground_left",
        "label": "foreground_object",
        "bbox": [0.0, 0.6, 0.3, 1.0],
        "z_order": 4,
    },
    {
        "id": "layer_5_foreground_right",
        "label": "foreground_object",
        "bbox": [0.7, 0.55, 1.0, 1.0],
        "z_order": 5,
    },
]


def _make_stub_mask_b64(width: int, height: int) -> str:
    """Generate a minimal stub mask (solid white) as base64 PNG."""
    img = Image.new("L", (width, height), 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_stub_rgba_b64(width: int, height: int, shade: int) -> str:
    """Generate a minimal stub RGBA layer as base64 PNG."""
    img = Image.new("RGBA", (width, height), (shade, shade, shade, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SeeThroughManager:
    """Manages layer decomposition model lifecycle and inference."""

    def __init__(
        self,
        device: str,
        seethrough_path: str = "",
        stub_mode: bool = True,
    ) -> None:
        self._device = device
        self._seethrough_path = Path(seethrough_path).resolve() if seethrough_path else None
        self._stub_mode = stub_mode
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_id(self) -> str:
        return "layer_diffuse"

    async def ensure_loaded(self) -> None:
        """Load the layer decomposition models if not already loaded."""
        if self._loaded:
            return
        if self._stub_mode:
            self._loaded = True
            logger.info("SeeThroughManager loaded in STUB mode")
            return

        # Full seethrough pipeline loading — deferred to GPU testing
        # When implemented, this will:
        # 1. Add seethrough_path to sys.path
        # 2. Import the LayerDiffuse + Marigold pipeline
        # 3. Load model weights
        logger.warning(
            "SeeThroughManager real mode not yet implemented, falling back to stub"
        )
        self._stub_mode = True
        self._loaded = True

    async def unload_all(self) -> None:
        """Unload layer decomposition models to free GPU memory."""
        if self._model is not None:
            try:
                import torch

                if hasattr(self._model, "cpu"):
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
        logger.info("SeeThroughManager models unloaded")

    async def decompose(
        self,
        image: Image.Image,
        strategy: str = "auto",
        segment_manager: SegmentManager | None = None,
    ) -> dict:
        """Decompose an image into layers.

        Args:
            image: PIL RGB image.
            strategy: One of "seethrough", "sam2", "auto".
            segment_manager: Optional SegmentManager for sam2 strategy.

        Returns:
            Dict with keys:
              - layers: list of layer dicts (id, label, mask_base64, rgba_base64, bbox, z_order)
              - processing_time: float, seconds
              - strategy_used: str, which strategy was actually used
        """
        t0 = time.monotonic()
        w, h = image.size

        if strategy == "auto":
            # Try seethrough first if available, else fall back to sam2
            if not self._stub_mode and self._model is not None:
                strategy = "seethrough"
            elif segment_manager is not None:
                strategy = "sam2"
            else:
                strategy = "seethrough"  # Will use stub

        if strategy == "sam2":
            return await self._decompose_sam2(image, segment_manager, t0)
        elif strategy == "seethrough":
            return self._decompose_seethrough(image, t0)
        else:
            raise ValueError(f"Unknown decomposition strategy: {strategy}")

    def _decompose_seethrough(self, image: Image.Image, t0: float) -> dict:
        """Run full seethrough pipeline or return stub results."""
        w, h = image.size

        if self._stub_mode:
            layers = []
            for i, layer_def in enumerate(_STUB_LAYERS):
                layers.append({
                    "id": layer_def["id"],
                    "label": layer_def["label"],
                    "mask_base64": _make_stub_mask_b64(w, h),
                    "rgba_base64": _make_stub_rgba_b64(w, h, shade=40 + i * 40),
                    "bbox": layer_def["bbox"],
                    "z_order": layer_def["z_order"],
                })
            return {
                "layers": layers,
                "processing_time": time.monotonic() - t0,
                "strategy_used": "seethrough_stub",
            }

        if not self._loaded or self._model is None:
            raise RuntimeError(
                "SeeThroughManager._decompose_seethrough called before ensure_loaded()"
            )

        # Placeholder for real seethrough pipeline invocation
        # When implemented:
        # result = self._model.decompose(image)
        # return formatted layers from result
        raise NotImplementedError("Real seethrough pipeline not yet integrated")

    async def _decompose_sam2(
        self,
        image: Image.Image,
        segment_manager: SegmentManager | None,
        t0: float,
    ) -> dict:
        """Use SAM 2 auto-segmentation to produce layers.

        Segments the image using a grid of point prompts, then converts
        each mask into a layer with RGBA extraction.
        """
        w, h = image.size

        if segment_manager is None:
            raise RuntimeError(
                "SAM2 strategy requires SegmentManager but none was provided"
            )

        await segment_manager.ensure_loaded()

        # Generate a grid of foreground point prompts for auto-segmentation
        grid_prompts = []
        for gy in [0.25, 0.5, 0.75]:
            for gx in [0.25, 0.5, 0.75]:
                grid_prompts.append({
                    "type": "point",
                    "coords": [gx * w, gy * h],
                    "label": 1,
                })

        # Encode image to base64 for segment_manager
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        seg_result = await segment_manager.segment_image(image_b64, grid_prompts)

        masks_b64: list[str] = seg_result.get("masks", [])

        layers = []
        for i, mask_b64 in enumerate(masks_b64):
            # Decode mask to compute bounding box
            try:
                mask_data = base64.b64decode(mask_b64)
                mask_img = Image.open(io.BytesIO(mask_data)).convert("L")
            except Exception:
                continue

            # Compute bounding box from mask
            bbox = self._mask_bbox(mask_img, w, h)

            # Create RGBA layer by compositing image with mask alpha
            rgba = image.convert("RGBA").copy()
            # Resize mask if needed
            if mask_img.size != (w, h):
                mask_img = mask_img.resize((w, h), Image.NEAREST)
            rgba.putalpha(mask_img)

            rgba_buf = io.BytesIO()
            rgba.save(rgba_buf, format="PNG")
            rgba_b64 = base64.b64encode(rgba_buf.getvalue()).decode("ascii")

            layers.append({
                "id": f"layer_{i}_sam2",
                "label": f"segment_{i}",
                "mask_base64": mask_b64,
                "rgba_base64": rgba_b64,
                "bbox": bbox,
                "z_order": i,
            })

        return {
            "layers": layers,
            "processing_time": time.monotonic() - t0,
            "strategy_used": "sam2",
        }

    @staticmethod
    def _mask_bbox(mask: Image.Image, img_w: int, img_h: int) -> list[float]:
        """Compute normalized bounding box [x1, y1, x2, y2] from a mask image."""
        bbox = mask.getbbox()
        if bbox is None:
            return [0.0, 0.0, 1.0, 1.0]
        x1, y1, x2, y2 = bbox
        return [
            round(x1 / img_w, 4),
            round(y1 / img_h, 4),
            round(x2 / img_w, 4),
            round(y2 / img_h, 4),
        ]

    def get_status(self) -> dict:
        """Return current model status."""
        return {
            "available": True,
            "loaded": self._loaded,
            "stub_mode": self._stub_mode,
            "model": self.model_id,
            "seethrough_path": str(self._seethrough_path) if self._seethrough_path else None,
        }
