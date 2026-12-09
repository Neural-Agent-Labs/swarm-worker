"""Pose skeleton rendering + keypoint normalization helpers (PIL-only).

Used by the worker_agent's ``dwpose-extract`` runtime (``runtimes/pose_runtime.py``)
to turn the ``/api/pose/extract`` keypoint payload into:

  (a) an OpenPose-style skeleton PNG — the job's main R2 artifact, and
  (b) the normalized ``[[x, y, confidence] x 17]`` array the pose-extract job
      contract promises (COCO-17 order, coordinates normalized to 0..1).

Deliberately dependency-light (PIL only) so the worker agent can import it
without pulling in the GPU / cv2 / numpy stack. The edge table mirrors the
private renderer in ``app/t2i/preprocessors.py`` (which we must not modify).
"""
from __future__ import annotations

from PIL import Image, ImageDraw

# COCO-17 keypoint skeleton edges, OpenPose-style colors.
COCO17_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    # (kp_a, kp_b, RGB color)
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
    (13, 15, (170, 0, 255)),  # left_knee -> left_ankle
    (12, 14, (255, 0, 255)),  # right_hip -> right_knee
    (14, 16, (255, 0, 170)),  # right_knee -> right_ankle
)

NUM_COCO_KEYPOINTS = 17


def render_skeleton(
    keypoints: list[dict],
    width: int,
    height: int,
    min_confidence: float = 0.3,
) -> Image.Image:
    """Render an OpenPose-style skeleton image from COCO-17 keypoints.

    Args:
        keypoints: PoseManager-shaped keypoints — dicts with ``x``/``y`` in
            PIXEL coordinates and ``confidence`` 0..1, in COCO-17 order.
        width / height: output canvas size (source image dimensions).
        min_confidence: joints below this confidence are not drawn.

    Returns:
        Black RGB canvas with colored bone lines and white joint dots.
    """
    img = Image.new("RGB", (max(1, width), max(1, height)), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    by_index: dict[int, tuple[float, float]] = {}
    for i, kp in enumerate(keypoints[:NUM_COCO_KEYPOINTS]):
        conf = float(kp.get("confidence", 0.0))
        if conf < min_confidence:
            continue
        by_index[i] = (float(kp.get("x", 0.0)), float(kp.get("y", 0.0)))

    # Bones first so dots sit on top.
    for kp_a, kp_b, color in COCO17_EDGES:
        if kp_a in by_index and kp_b in by_index:
            draw.line([by_index[kp_a], by_index[kp_b]], fill=color, width=4)

    for x, y in by_index.values():
        r = 4
        draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=(255, 255, 255))

    return img


def normalize_keypoints(
    keypoints: list[dict],
    width: int,
    height: int,
) -> list[list[float]]:
    """Convert PoseManager pixel keypoints to the pose-extract wire format.

    Returns EXACTLY 17 entries of ``[x, y, confidence]`` in COCO-17 order,
    with x/y normalized to 0..1 (clamped) against the source image size.
    Missing trailing joints are padded with ``[0.0, 0.0, 0.0]`` so consumers
    can always index by COCO joint id.
    """
    w = float(width) if width else 1.0
    h = float(height) if height else 1.0
    out: list[list[float]] = []
    for kp in keypoints[:NUM_COCO_KEYPOINTS]:
        x = min(1.0, max(0.0, float(kp.get("x", 0.0)) / w))
        y = min(1.0, max(0.0, float(kp.get("y", 0.0)) / h))
        conf = min(1.0, max(0.0, float(kp.get("confidence", 0.0))))
        out.append([round(x, 4), round(y, 4), round(conf, 4)])
    while len(out) < NUM_COCO_KEYPOINTS:
        out.append([0.0, 0.0, 0.0])
    return out
