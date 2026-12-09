"""SAM 2 model wrapper with lazy loading.

Wraps facebook/sam2.1-hiera-tiny for image segmentation and video tracking.
All heavy imports (torch, sam2) are deferred to load() to support stub mode.
"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SAM2Model:
    """Low-level SAM 2 model wrapper."""

    MODEL_ID = "facebook/sam2.1-hiera-tiny"

    def __init__(self, device: str, cache_dir: str | None) -> None:
        self._device = device
        self._cache_dir = cache_dir
        self._image_predictor = None

    async def load(self) -> None:
        """Load the SAM 2 model weights onto the device."""
        try:
            import torch  # noqa: F401
            from sam2.build_sam import build_sam2_hf
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._image_predictor = SAM2ImagePredictor(
                build_sam2_hf(self.MODEL_ID, device=self._device)
            )
            logger.info("SAM 2 image predictor loaded on %s", self._device)
        except ImportError as e:
            logger.error("SAM 2 not installed: %s", e)
            raise
        except Exception as e:
            logger.error("Failed to load SAM 2: %s", e)
            raise

    async def unload(self) -> None:
        """Release GPU memory."""
        self._image_predictor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        logger.info("SAM 2 model unloaded")

    async def predict_image(self, image_b64: str, prompts: list[dict]) -> dict:
        """Run SAM 2 image segmentation.

        Args:
            image_b64: Base64-encoded image.
            prompts: List of prompt dicts (type, coords, label).

        Returns:
            Dict with masks (list[str] base64 PNGs) and scores (list[float]).
        """
        import numpy as np
        from PIL import Image as PILImage

        # Decode image
        img_bytes = base64.b64decode(image_b64)
        img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
        img_array = np.array(img)

        self._image_predictor.set_image(img_array)

        # Parse prompts into numpy arrays
        points = []
        labels = []
        boxes = []

        for p in prompts:
            if p["type"] == "point":
                points.append(p["coords"])
                labels.append(p.get("label", 1))
            elif p["type"] == "box":
                boxes.append(p["coords"])

        kwargs: dict = {}
        if points:
            kwargs["point_coords"] = np.array(points)
            kwargs["point_labels"] = np.array(labels)
        if boxes:
            kwargs["box"] = np.array(boxes)

        masks, scores, _ = self._image_predictor.predict(
            **kwargs, multimask_output=True
        )

        # Encode masks as base64 PNG
        mask_b64_list = []
        for mask in masks:
            mask_img = PILImage.fromarray((mask * 255).astype(np.uint8))
            buf = io.BytesIO()
            mask_img.save(buf, format="PNG")
            mask_b64_list.append(base64.b64encode(buf.getvalue()).decode())

        return {
            "masks": mask_b64_list,
            "scores": scores.tolist(),
        }

    async def predict_video(
        self,
        video_path: str,
        prompts: list[dict],
        output_dir: str | None = None,
    ) -> dict:
        """Track objects across video frames using SAM 2.

        Full SAM2VideoPredictor requires specific video format setup.
        This initial integration provides the structure; full video tracking
        can be completed when SAM2VideoPredictor setup is finalized.

        Args:
            video_path: Path to video file.
            prompts: Initial frame prompts.
            output_dir: Directory for per-frame mask PNGs.

        Returns:
            Dict with mask_dir, num_frames, and a note about status.
        """
        out_dir = output_dir or str(Path(video_path).parent / "masks")
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        return {
            "mask_dir": out_dir,
            "num_frames": 0,
            "note": "Video tracking requires SAM2VideoPredictor setup",
        }
