"""GS training orchestration service.

Dispatches to the right backend (LGM / InstantSplat / 4DGS) based on
input mode, writes output .ply to OutputManager root, returns paths.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from app.gs.lgm_manager import LGMManager

logger = logging.getLogger(__name__)

GSMode = Literal["single_image", "multi_image", "video"]


@dataclass
class GSTrainResult:
    splat_relative_path: str  # relative to output root, for /api/videos serving
    splat_abs_path: str
    num_gaussians: int
    mode: GSMode
    model: str
    processing_time: float
    stub: bool = False


async def train_from_single_image(
    image: Image.Image,
    output_root: Path,
    output_name: str,
    lgm_manager: LGMManager,
) -> GSTrainResult:
    """Run LGM to produce a .ply from a single image.

    Args:
        image: Source RGB image.
        output_root: Base directory of OutputManager (where /api/videos serves from).
        output_name: Filename (without extension) for the .ply.
        lgm_manager: Loaded LGMManager.

    Returns:
        GSTrainResult with path + metadata.
    """
    t0 = time.monotonic()
    await lgm_manager.ensure_loaded()

    # Write to gs/ subdirectory under output root
    gs_dir = output_root / "gs"
    gs_dir.mkdir(parents=True, exist_ok=True)
    out_path = gs_dir / f"{output_name}.ply"

    result = lgm_manager.generate_splat(image=image, output_path=out_path)

    rel_path = f"gs/{out_path.name}"
    return GSTrainResult(
        splat_relative_path=rel_path,
        splat_abs_path=str(out_path),
        num_gaussians=result["num_gaussians"],
        mode="single_image",
        model=result["model"],
        processing_time=round(time.monotonic() - t0, 3),
        stub=bool(result.get("stub", False)),
    )
