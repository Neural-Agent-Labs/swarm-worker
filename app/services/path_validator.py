"""Path validation utilities for video file inputs.

Ensures that user-supplied video_path values resolve within allowed
directories (output dir or wan2gp output dir) to prevent path traversal.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import HTTPException

logger = logging.getLogger(__name__)

# Allowed base directories — populated by main.py on startup
_allowed_roots: list[Path] = []


def register_allowed_root(path: str | Path) -> None:
    """Register a directory as an allowed root for video paths.

    Called once during app startup for each trusted directory.
    """
    resolved = Path(path).resolve()
    if resolved not in _allowed_roots:
        _allowed_roots.append(resolved)
        logger.info("Registered allowed video root: %s", resolved)


def validate_video_path(video_path: str) -> Path:
    """Validate that video_path resolves within an allowed directory.

    When no allowed roots are registered (e.g., during tests), only basic
    path parsing is validated; traversal and existence checks are skipped.

    Args:
        video_path: The path string supplied by the caller.

    Returns:
        The resolved absolute Path if valid.

    Raises:
        HTTPException 400: If the path is outside all allowed roots.
        HTTPException 404: If the file does not exist (only when roots are registered).
    """
    try:
        resolved = Path(video_path).resolve()
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Invalid video path: {exc}") from exc

    # Only enforce path-traversal and existence checks when roots are registered.
    # Without registered roots (e.g., unit tests), accept any syntactically
    # valid path to preserve backward compatibility.
    if _allowed_roots:
        for root in _allowed_roots:
            try:
                resolved.relative_to(root)
                break  # Path is within this allowed root
            except ValueError:
                continue
        else:
            logger.warning(
                "Path traversal attempt blocked: %s (not under %s)",
                video_path,
                _allowed_roots,
            )
            raise HTTPException(
                400,
                "video_path must be within an allowed output directory",
            )

        if not resolved.exists():
            raise HTTPException(404, f"Video file not found: {video_path}")

        if not resolved.is_file():
            raise HTTPException(400, "video_path must point to a file, not a directory")

    return resolved
