"""ControlNet preprocessors for Z-Image Turbo ControlNet Union.

Z-Image Turbo Fun ControlNet Union v2.1 (`z_image_control2_1` in Wan2GP) is
a single ControlNet that accepts an already-preprocessed hint image
(skeleton, depth map, canny edge, lineart, scribble) and routes it via a
type-aware path inside the transformer. The job of this module is to turn
raw user input (a photo, a stick-figure scribble, or anything in between)
into the correct hint image for each mode.

Modes:
    "pose"     — DWPose skeleton render (uses app.pose.manager:PoseManager)
    "depth"    — DepthAnythingV2 normalized depth map (uses app.photo3d)
    "canny"    — OpenCV Canny edge detector (cheap, no model load)
    "lineart"  — Heuristic lineart: Gaussian-blur + Sobel + invert
    "scribble" — Lighter Canny variant (low/high thresholds)

The preprocessor returns a PIL.Image.Image sized to the user's requested
output dimensions (the ControlNet expects matching H x W between the hint
and the latent). All functions are synchronous — they're meant to run
inside the SmartQueue worker thread, same as the T2I generation itself.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from app.photo3d.depth_manager import DepthManager
    from app.pose.manager import PoseManager

logger = logging.getLogger(__name__)


# COCO-17 keypoint skeleton edges. DWPose returns COCO-17 keypoints; we render
# the standard OpenPose-style skeleton from them.
_COCO17_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    # (kp_a, kp_b, RGB color) — colors mimic OpenPose convention
    (0, 1, (255, 0, 85)),    # nose -> left_eye
    (0, 2, (255, 0, 0)),     # nose -> right_eye
    (1, 3, (255, 85, 0)),    # left_eye -> left_ear
    (2, 4, (255, 0, 170)),   # right_eye -> right_ear
    (5, 6, (255, 170, 0)),   # left_shoulder -> right_shoulder
    (5, 7, (170, 255, 0)),   # left_shoulder -> left_elbow
    (7, 9, (85, 255, 0)),    # left_elbow -> left_wrist
    (6, 8, (0, 255, 0)),     # right_shoulder -> right_elbow
    (8, 10, (0, 255, 85)),   # right_elbow -> right_wrist
    (5, 11, (0, 170, 255)),  # left_shoulder -> left_hip
    (6, 12, (0, 85, 255)),   # right_shoulder -> right_hip
    (11, 12, (0, 0, 255)),   # left_hip -> right_hip
    (11, 13, (85, 0, 255)),  # left_hip -> left_knee
    (13, 15, (170, 0, 255)), # left_knee -> left_ankle
    (12, 14, (255, 0, 255)), # right_hip -> right_knee
    (14, 16, (255, 0, 170)), # right_knee -> right_ankle
)


def _render_pose_skeleton(
    keypoints: list[dict],
    width: int,
    height: int,
) -> Image.Image:
    """Render an OpenPose-style skeleton image from COCO-17 keypoints.

    Returns a black PNG with colored joint dots and bone lines. Matches the
    DWPose detector's default visualization closely enough that the
    ControlNet sees it as a valid pose hint.
    """
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Build a quick lookup by COCO index, filtering out low-confidence points.
    by_index: dict[int, tuple[float, float]] = {}
    for i, kp in enumerate(keypoints[:17]):
        conf = float(kp.get("confidence", 0.0))
        if conf < 0.3:
            continue
        x = float(kp.get("x", 0.0))
        y = float(kp.get("y", 0.0))
        by_index[i] = (x, y)

    # Draw bones first so dots sit on top.
    for kp_a, kp_b, color in _COCO17_EDGES:
        if kp_a in by_index and kp_b in by_index:
            x1, y1 = by_index[kp_a]
            x2, y2 = by_index[kp_b]
            draw.line([(x1, y1), (x2, y2)], fill=color, width=4)

    # Draw joint dots.
    for x, y in by_index.values():
        r = 4
        draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=(255, 255, 255))

    return img


def extract_pose(
    image: Image.Image,
    *,
    pose_manager: PoseManager | None,
    target_width: int,
    target_height: int,
) -> Image.Image:
    """Extract pose skeleton from a photo.

    If `pose_manager` is unavailable we render the stick-figure as-is —
    callers can also pre-render a stick figure client-side and pass it
    through `extract_passthrough` to bypass DWPose entirely.
    """
    if pose_manager is None:
        logger.warning("pose preprocessor invoked without PoseManager — returning input unchanged")
        return image.convert("RGB").resize((target_width, target_height), Image.LANCZOS)

    # PoseManager keypoints are in INPUT image coordinates. Resize the result
    # of skeleton rendering to the target size so the ControlNet sees H x W
    # matching the latent.
    estimate = pose_manager.estimate_pose(image.convert("RGB"))
    keypoints = estimate.get("keypoints", [])
    in_w = int(estimate.get("width", image.width))
    in_h = int(estimate.get("height", image.height))

    skeleton = _render_pose_skeleton(keypoints, in_w, in_h)
    if (in_w, in_h) != (target_width, target_height):
        skeleton = skeleton.resize((target_width, target_height), Image.LANCZOS)
    return skeleton


def extract_depth(
    image: Image.Image,
    *,
    depth_manager: DepthManager | None,
    target_width: int,
    target_height: int,
) -> Image.Image:
    """Extract a normalized depth map (0=far, 255=near) from a photo."""
    if depth_manager is None:
        logger.warning("depth preprocessor invoked without DepthManager — returning grayscale input")
        return image.convert("L").convert("RGB").resize(
            (target_width, target_height), Image.LANCZOS
        )

    estimate = depth_manager.estimate(image.convert("RGB"))
    depth = estimate["depth"]
    dmin = float(estimate["depth_min"])
    dmax = float(estimate["depth_max"])
    if dmax - dmin < 1e-6:
        norm = np.zeros_like(depth, dtype=np.uint8)
    else:
        norm = ((depth - dmin) / (dmax - dmin) * 255.0).clip(0, 255).astype(np.uint8)
    # Convert to 3-channel for the ControlNet (it accepts grayscale internally
    # but downstream RGB conversion is cheaper to do once here).
    depth_img = Image.fromarray(norm, mode="L").convert("RGB")
    if depth_img.size != (target_width, target_height):
        depth_img = depth_img.resize((target_width, target_height), Image.LANCZOS)
    return depth_img


def extract_canny(
    image: Image.Image,
    *,
    target_width: int,
    target_height: int,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    """Run Canny edge detection on a photo or sketch.

    Uses OpenCV if available, else falls back to a pure-numpy Sobel pipeline.
    Output is a black-and-white edge map matching the target dimensions.
    """
    arr = np.asarray(image.convert("L"))

    try:
        import cv2  # type: ignore

        edges = cv2.Canny(arr, low_threshold, high_threshold)
    except ImportError:
        # Numpy Sobel fallback — coarser but works without cv2 installed.
        edges = _sobel_edges(arr)

    out = Image.fromarray(edges, mode="L").convert("RGB")
    if out.size != (target_width, target_height):
        out = out.resize((target_width, target_height), Image.LANCZOS)
    return out


def extract_lineart(
    image: Image.Image,
    *,
    target_width: int,
    target_height: int,
) -> Image.Image:
    """Extract a clean lineart-style edge map.

    Heuristic — blurs the image lightly, runs Sobel + Canny with low
    thresholds, then inverts so output is black lines on white background
    (matches the ControlNet training distribution for Lineart inputs).
    """
    try:
        import cv2  # type: ignore

        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 30, 90)
        # Invert: black lines on white background
        inverted = 255 - edges
    except ImportError:
        gray = np.asarray(image.convert("L"))
        edges = _sobel_edges(gray)
        inverted = 255 - edges

    out = Image.fromarray(inverted, mode="L").convert("RGB")
    if out.size != (target_width, target_height):
        out = out.resize((target_width, target_height), Image.LANCZOS)
    return out


def extract_passthrough(
    image: Image.Image,
    *,
    target_width: int,
    target_height: int,
) -> Image.Image:
    """Resize-only path. Used when the client already preprocessed the hint."""
    out = image.convert("RGB")
    if out.size != (target_width, target_height):
        out = out.resize((target_width, target_height), Image.LANCZOS)
    return out


def _sobel_edges(gray: np.ndarray) -> np.ndarray:
    """Pure-numpy Sobel edge detector — used when OpenCV is missing."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    g = gray.astype(np.float32)
    h, w = g.shape
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    # Manual convolution restricted to interior pixels.
    for dy in range(3):
        for dx in range(3):
            patch = g[dy : h - 2 + dy, dx : w - 2 + dx]
            gx[1:-1, 1:-1] += patch * kx[dy, dx]
            gy[1:-1, 1:-1] += patch * ky[dy, dx]
    mag = np.sqrt(gx * gx + gy * gy)
    if mag.max() > 0:
        mag = (mag / mag.max() * 255.0).clip(0, 255)
    return mag.astype(np.uint8)


# Wan2GP video_prompt_type letter codes for the z_image_control2_1 ControlNet.
# Mapping from our friendly mode -> wgp.py's process_map_video_guide letter.
# "P"=pose, "D"=depth, "E"=canny, "S"=scribble. We map "lineart" to "E"
# (canny is the closest training distribution for line drawings); the actual
# preprocessing we run is the lineart inversion above.
CONTROLNET_LETTER_BY_MODE: dict[str, str] = {
    "pose": "P",
    "depth": "D",
    "canny": "E",
    "lineart": "E",
    "scribble": "S",
}


def video_prompt_type_for_mode(mode: str) -> str:
    """Return the wgp.py video_prompt_type string for a given ControlNet mode.

    Z-Image Turbo Fun ControlNet v2.1 accepts the codes "PV", "DV", "EV",
    "SV" — letter for the control type plus "V" for "use control input".
    """
    letter = CONTROLNET_LETTER_BY_MODE.get(mode)
    if letter is None:
        raise ValueError(
            f"Unsupported ControlNet mode: {mode!r}. "
            f"Expected one of: {sorted(CONTROLNET_LETTER_BY_MODE)}"
        )
    return f"{letter}V"


__all__ = [
    "CONTROLNET_LETTER_BY_MODE",
    "extract_canny",
    "extract_depth",
    "extract_lineart",
    "extract_passthrough",
    "extract_pose",
    "video_prompt_type_for_mode",
]
