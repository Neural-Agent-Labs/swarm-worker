"""Camera pose discretization for Qwen Multiple-Angles LoRA.

The LoRA was trained on 96 discrete poses: 4 elevations x 8 azimuths x 3 distances.
A free-orbit camera from the frontend must be SNAPPED to the nearest discrete
pose before being expressed as a prompt, since interpolation between poses
degrades 3D consistency.

Pose → prompt format follows the Qwen Multi-Angle convention:
    "<direction> view <elevation> shot <distance>"
Example: "front-right quarter view low-angle shot close-up"
"""
from __future__ import annotations

from dataclasses import dataclass

# 8 azimuth directions (counter-clockwise from +Z forward axis, in degrees)
_AZIMUTH_LABELS: list[tuple[float, str]] = [
    (0.0, "front"),
    (45.0, "front-right quarter"),
    (90.0, "right-side"),
    (135.0, "back-right quarter"),
    (180.0, "back"),
    (-135.0, "back-left quarter"),
    (-90.0, "left-side"),
    (-45.0, "front-left quarter"),
]

# 4 elevation tiers (vertical angle in degrees; positive = looking down)
_ELEVATION_LABELS: list[tuple[float, str]] = [
    (-30.0, "low-angle"),    # camera below subject, looking up
    (0.0, "eye-level"),
    (30.0, "high-angle"),    # camera above subject, looking down
    (60.0, "top-down"),      # near-vertical view
]

# 3 distance tiers
_DISTANCE_LABELS: list[tuple[float, str]] = [
    (0.6, "close-up"),
    (1.0, "medium-shot"),
    (1.8, "long-shot"),
]


@dataclass(frozen=True)
class CameraPose:
    """Continuous camera pose from the frontend orbit controls."""

    azimuth_deg: float   # horizontal angle, -180..180, 0 = front
    elevation_deg: float  # vertical angle, -90..90, 0 = eye-level
    distance: float      # relative distance, 1.0 = default


@dataclass(frozen=True)
class DiscretePose:
    """A pose snapped to the nearest discrete label."""

    azimuth_label: str
    elevation_label: str
    distance_label: str
    azimuth_deg: float   # snapped discrete value (for diagnostics)
    elevation_deg: float
    distance: float

    def to_prompt_fragment(self) -> str:
        """Build the '<dir> view <elev> shot <dist>' suffix."""
        # Skip redundant "front" prefix for cleaner prompts when all neutral
        dir_phrase = f"{self.azimuth_label} view"
        return f"{dir_phrase} {self.elevation_label} shot {self.distance_label}"


def _wrap_azimuth(angle: float) -> float:
    """Wrap azimuth to [-180, 180)."""
    wrapped = ((angle + 180.0) % 360.0) - 180.0
    return wrapped


def _angular_distance(a: float, b: float) -> float:
    """Shortest angular distance between two angles in degrees."""
    diff = abs(_wrap_azimuth(a - b))
    return diff


def _snap(value: float, labels: list[tuple[float, str]]) -> tuple[float, str]:
    """Snap a value to the nearest labeled discrete value (linear distance)."""
    return min(labels, key=lambda lv: abs(lv[0] - value))


def _snap_azimuth(value: float) -> tuple[float, str]:
    """Snap azimuth using angular (wrap-aware) distance."""
    return min(_AZIMUTH_LABELS, key=lambda lv: _angular_distance(lv[0], value))


def snap_to_discrete(pose: CameraPose) -> DiscretePose:
    """Find the nearest discrete pose (from the 96 trained positions)."""
    azimuth = _wrap_azimuth(pose.azimuth_deg)
    elevation = max(-90.0, min(90.0, pose.elevation_deg))
    distance = max(0.3, min(3.0, pose.distance))

    az_val, az_label = _snap_azimuth(azimuth)
    el_val, el_label = _snap(elevation, _ELEVATION_LABELS)
    dist_val, dist_label = _snap(distance, _DISTANCE_LABELS)

    return DiscretePose(
        azimuth_label=az_label,
        elevation_label=el_label,
        distance_label=dist_label,
        azimuth_deg=az_val,
        elevation_deg=el_val,
        distance=dist_val,
    )


def build_novel_view_prompt(
    pose: DiscretePose,
    source_caption: str | None = None,
    trigger_word: str = "",
) -> str:
    """Build the full prompt for Qwen-Image-Edit Multiple-Angles LoRA.

    Args:
        pose: Snapped discrete camera pose.
        source_caption: Optional caption from Molmo2 describing the scene.
        trigger_word: Optional LoRA trigger word (empty by default; 2509 LoRA
            does not require a trigger, 2511 may).

    Returns:
        Full prompt string for the edit model.
    """
    pose_fragment = pose.to_prompt_fragment()
    parts = []
    if trigger_word:
        parts.append(trigger_word)
    parts.append(pose_fragment)
    if source_caption:
        parts.append(f"of {source_caption}")
    return ", ".join(parts)


def is_identity_pose(pose: DiscretePose) -> bool:
    """Return True when the pose is the original neutral view (no change needed)."""
    return (
        pose.azimuth_label == "front"
        and pose.elevation_label == "eye-level"
        and pose.distance_label == "medium-shot"
    )


# Re-export for convenience
__all__ = [
    "CameraPose",
    "DiscretePose",
    "snap_to_discrete",
    "build_novel_view_prompt",
    "is_identity_pose",
]
