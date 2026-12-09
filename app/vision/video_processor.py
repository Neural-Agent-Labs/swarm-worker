"""Video frame extraction utilities."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def extract_frames(video_path: str, max_frames: int = 32) -> list[Any] | None:
    """Extract evenly-spaced frames from a video file as PIL Images."""
    try:
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None

        num_frames = min(max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(PILImage.fromarray(rgb))

        cap.release()
        logger.info("Extracted %d frames from %s", len(frames), video_path)
        return frames if frames else None

    except ImportError:
        logger.warning("OpenCV not available for frame extraction")
        return None
