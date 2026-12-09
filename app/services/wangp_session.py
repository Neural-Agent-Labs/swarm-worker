"""Thin adapter between our FastAPI service and WanGP's official shared/api.py.

Provides:
- init_wangp_session() — singleton WanGPSession with lazy import
- build_generation_settings() — Pydantic model → flat dict
- map_progress_event() — ProgressUpdate → normalized dict
- run_generation_async() — executor-wrapped blocking run_task() (Critic C1/H1 fix)
"""
from __future__ import annotations

import asyncio
import base64
import functools
import inspect
import logging
import tempfile
from pathlib import Path
from typing import Any

from app.models.schemas import GenerateRequest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton session
# ---------------------------------------------------------------------------

_session: Any | None = None
_session_lock = asyncio.Lock()


def _ensure_wgp_path() -> None:
    """Ensure WanGP is on sys.path with gradio stub.

    Relies on bootstrap.init_wgp() having already run (called first in
    main.py lifespan). Falls back to bootstrap.ensure_wgp_path() if not.
    """
    import sys

    # Check if WanGP is already importable (init_wgp ran first)
    if "wgp" in sys.modules:
        return

    # Fallback: use bootstrap to set up path + gradio stub
    from app.config import settings
    from app.engine.bootstrap import ensure_wgp_path

    ensure_wgp_path(str(settings.wan2gp_path))


async def init_wangp_session() -> Any:
    """Create and cache a WanGPSession singleton.

    Returns:
        The WanGPSession instance.
    """
    global _session

    async with _session_lock:
        if _session is not None:
            return _session

        _ensure_wgp_path()

        from shared.api import WanGPSession  # type: ignore[import-untyped]

        loop = asyncio.get_running_loop()
        session = await loop.run_in_executor(None, WanGPSession)
        _session = session
        logger.info("WanGPSession initialized")
        return _session


async def close_session() -> None:
    """Close the cached WanGPSession, releasing GPU resources."""
    global _session

    async with _session_lock:
        if _session is None:
            return
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _session.close)
            logger.info("WanGPSession closed")
        except Exception:
            logger.warning("Error closing WanGPSession", exc_info=True)
        finally:
            _session = None


# ---------------------------------------------------------------------------
# Settings builder
# ---------------------------------------------------------------------------

def _resolve_image(image: str | None) -> str | None:
    """Resolve an image reference to a file path.

    WanGP accepts file paths natively via ATTACHMENT_KEYS.
    - File path → pass through
    - Base64 string → decode and save to temp file
    - URL → pass through (WanGP may handle URLs)

    Returns:
        Absolute file path or None.
    """
    if image is None:
        return None

    # Already a file path
    if Path(image).exists():
        return str(Path(image).resolve())

    # Base64-encoded image
    if image.startswith("data:image/") or _looks_like_base64(image):
        return _save_base64_image(image)

    # URL or other string — treat as path (may be a URL that WanGP handles)
    return image


def _looks_like_base64(s: str) -> bool:
    """Heuristic check for base64 content."""
    if len(s) < 100:
        return False
    try:
        # Try decoding a small prefix
        sample = s[:64].replace("\n", "").replace("\r", "")
        base64.b64decode(sample, validate=True)
        return True
    except Exception:
        return False


def _save_base64_image(data: str) -> str:
    """Decode base64 image data and save to a temp file."""
    # Strip data URI prefix if present
    if "," in data and data.index(",") < 100:
        data = data.split(",", 1)[1]

    raw = base64.b64decode(data)

    # Detect format from magic bytes
    ext = ".png"
    if raw[:2] == b"\xff\xd8":
        ext = ".jpg"
    elif raw[:4] == b"RIFF":
        ext = ".webp"

    tmp = tempfile.NamedTemporaryFile(suffix=ext, prefix="wan2gp_input_", delete=False)
    tmp.write(raw)
    tmp.close()
    logger.debug("Saved base64 image to %s (%d bytes)", tmp.name, len(raw))
    return tmp.name


def build_generation_settings(request: GenerateRequest) -> dict[str, Any]:
    """Convert a GenerateRequest Pydantic model to WanGP's flat settings dict.

    The resulting dict is passed to WanGPSession.run_task(settings).
    """
    settings: dict[str, Any] = {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "model_type": request.model_type,
        "resolution": request.resolution,
        "video_length": request.video_length,
        "force_fps": str(request.fps),  # WanGP expects string
        "seed": request.seed,
        "num_inference_steps": request.num_inference_steps,
        "guidance_scale": request.guidance_scale,
    }

    # Image-to-video: resolve image_start / image_end to file paths
    image_path = _resolve_image(request.image_start)
    if image_path is not None:
        settings["image_start"] = image_path

    image_end_path = _resolve_image(request.image_end)
    if image_end_path is not None:
        settings["image_end"] = image_end_path

    # Output filename hint
    if request.output_filename:
        settings["output_filename"] = request.output_filename

    # Scene ID for folder organization
    if request.scene_id:
        settings["scene_id"] = request.scene_id

    # Merge any extra_params (user overrides)
    if request.extra_params:
        settings.update(request.extra_params)

    return settings


# ---------------------------------------------------------------------------
# Progress mapping
# ---------------------------------------------------------------------------

def map_progress_event(event: Any) -> dict[str, Any]:
    """Map a WanGP ProgressUpdate to our normalized progress dict.

    Args:
        event: A ProgressUpdate instance with .phase, .status, .progress (0-100),
               .current_step, .total_steps.

    Returns:
        {"progress": 0.0-1.0, "progress_text": str, "phase": str}
    """
    progress_raw = getattr(event, "progress", 0) or 0
    progress = max(0.0, min(1.0, progress_raw / 100.0))

    phase = getattr(event, "phase", "unknown") or "unknown"
    status = getattr(event, "status", "") or ""

    current_step = getattr(event, "current_step", None)
    total_steps = getattr(event, "total_steps", None)

    # Build descriptive text
    if current_step is not None and total_steps is not None:
        progress_text = f"{phase}: {status} ({current_step}/{total_steps})"
    elif status:
        progress_text = f"{phase}: {status}"
    else:
        progress_text = phase

    return {
        "progress": round(progress, 4),
        "progress_text": progress_text,
        "phase": phase,
    }


# ---------------------------------------------------------------------------
# Async generation runner (Critic C1 + H1 fix)
# ---------------------------------------------------------------------------

def _accepts_callbacks(fn) -> bool:
    try:
        return "callbacks" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        # Un-introspectable (a C function, a wrapper). Assume not, and lose the
        # bar rather than the render.
        return False


class _ProgressBridge:
    """Adapts the engine's callback protocol to one plain function.

    `shared.api` dispatches by duck-typing: it looks for `on_progress` on
    whatever object it was handed and calls it with a `ProgressUpdate`. It has
    always done so — nothing downstream ever passed an object for it to call,
    which is why the step counters existed in the engine and nowhere else.

    Note this runs on the generation thread, not the event loop. The sink must
    therefore do nothing but assign; anything awaiting or locking here would
    block the render itself.
    """

    __slots__ = ("_sink",)

    def __init__(self, sink):
        self._sink = sink

    def on_progress(self, update: Any) -> None:
        try:
            self._sink(
                getattr(update, "current_step", None),
                getattr(update, "total_steps", None),
                getattr(update, "status", "") or "",
            )
        except Exception:  # noqa: BLE001
            # A progress bar must never be able to fail a render.
            logger.debug("progress callback raised", exc_info=True)


async def run_generation_async(settings: dict[str, Any], on_progress=None) -> Any:
    """Run a WanGP generation task asynchronously.

    Uses session.run_task() (blocking, synchronous — Critic H1 fix) wrapped in
    run_in_executor() (Critic C1 fix) because run_task() holds _GENERATION_LOCK
    RLock and blocks the thread until generation completes.

    `on_progress(step, total_steps, text)` is called from the generation thread
    on every step the pipeline reports.

    Returns:
        GenerationResult from WanGP.
    """
    session = await init_wangp_session()

    loop = asyncio.get_running_loop()
    callbacks = _ProgressBridge(on_progress) if on_progress is not None else None
    if callbacks is not None and not _accepts_callbacks(session.run_task):
        # An older bundled engine whose run_task takes settings only. Passing
        # the keyword would raise TypeError and fail the render — losing the
        # progress bar is the acceptable half of that trade, not the video.
        logger.warning("this Wan2GP build reports no progress callbacks — bar will not move")
        callbacks = None
    if callbacks is None:
        result = await loop.run_in_executor(None, session.run_task, settings)
    else:
        result = await loop.run_in_executor(
            None, functools.partial(session.run_task, settings, callbacks=callbacks)
        )

    logger.info(
        "Generation complete: success=%s, files=%d",
        result.success,
        len(result.generated_files) if result.generated_files else 0,
    )
    return result


def collect_output_files(result: Any) -> list[dict[str, str]]:
    """Map GenerationResult.generated_files to our output format.

    Args:
        result: A GenerationResult with .generated_files (list of absolute paths).

    Returns:
        List of dicts with "path" and "filename" keys.
    """
    files: list[dict[str, str]] = []
    generated = getattr(result, "generated_files", None) or []

    for filepath in generated:
        p = Path(filepath)
        files.append({
            "path": str(p.resolve()),
            "filename": p.name,
        })

    return files
