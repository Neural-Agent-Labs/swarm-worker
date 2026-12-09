"""Structured output metering for completed GPU jobs (billing Plan 3 Task 1.13).

nal-net prices a finished job from ``metadata["output_metrics"]``, keyed by the
*output* dimension the user actually receives:

  video / music -> ``{"output_second": <duration in seconds>}``
  image         -> ``{"image": <count of images produced>}``

This module measures the REAL produced artifact. It NEVER reports compute time,
wall-clock time or GPU-seconds. If a job's output genuinely cannot be measured
the helper returns ``None``; the worker then omits ``output_metrics`` entirely
and nal-net skips metering that job (logged) - which is preferable to guessing
a value and mischarging the user.

Some runtimes bill on a dimension the content-type heuristic below cannot
infer (e.g. the vision/VLM adapter bills ``{"call": 1}`` per model
invocation, not ``{"image": 1}``, even though its uploaded artifact is an
image file). Those adapters compute their own ``output_metrics`` dict in
``result_metadata()`` and place it directly under the
``metadata["output_metrics"]`` key; this module then passes that dict through
unchanged instead of re-deriving one from content_type. This keeps the
billing-unit decision with the adapter that actually knows what was billed,
while still funneling every job through the same completion path.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import wave
from pathlib import Path

logger = logging.getLogger("worker-agent.output-metrics")

# Duration keys a runtime may already have placed in its result metadata.
# ACE-Step's sidecar reports the MEASURED render length under "duration_secs".
_DURATION_KEYS = ("duration_secs", "duration", "output_second")


def _duration_from_metadata(metadata: dict) -> float | None:
    """Return a positive duration already present in the runtime metadata."""
    for key in _DURATION_KEYS:
        value = metadata.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _mp4_duration(file_path: Path) -> float | None:
    """Read a duration out of an ISO-BMFF (MP4/MOV/M4A) container header.

    This exists because ffprobe is NOT part of the packaged worker: a customer
    who installs the .zip has no ffmpeg on PATH, so every finished video job
    reported no duration, nal-net skipped metering it, and the work was
    delivered for free. The duration is right there in the `mvhd` box, so
    measuring it needs no external binary at all -- and unlike the requested
    frame count, it describes the file that was actually produced.

    Walks only the top-level boxes and then `moov`'s children; `mvhd` is always
    the first child of `moov`, so this reads a few hundred bytes.
    """
    try:
        with file_path.open("rb") as fh:
            moov = _seek_box(fh, b"moov", os.path.getsize(file_path))
            if moov is None:
                return None
            moov_end = fh.tell() + moov
            if _seek_box(fh, b"mvhd", moov_end) is None:
                return None
            version = _read_exact(fh, 1)[0]
            _read_exact(fh, 3)  # flags
            if version == 1:
                _read_exact(fh, 16)  # creation + modification time (64-bit each)
                timescale = int.from_bytes(_read_exact(fh, 4), "big")
                duration = int.from_bytes(_read_exact(fh, 8), "big")
            else:
                _read_exact(fh, 8)  # creation + modification time (32-bit each)
                timescale = int.from_bytes(_read_exact(fh, 4), "big")
                duration = int.from_bytes(_read_exact(fh, 4), "big")
        if timescale <= 0 or duration in _UNKNOWN_DURATION or duration <= 0:
            return None
        seconds = duration / float(timescale)
        if seconds > _IMPLAUSIBLE_SECONDS:
            logger.warning(
                "%s claims a duration of %.0f s; refusing to meter it",
                file_path.name,
                seconds,
            )
            return None
        return seconds
    except (OSError, IndexError, ValueError) as exc:
        logger.debug("mp4 header probe failed for %s: %s", file_path, exc)
    return None


# "I do not know" written as all ones, at both widths. A muxer that streams
# output and never seeks back to rewrite the header leaves this behind, and it
# is not a duration: at the usual timescale of 1000 it reads as 4 294 967
# seconds. `0 < duration < 2**63 - 1` let the 32-bit spelling straight through,
# so a five-second render measured as fifty days -- and because this number is
# what rides the /complete payload as `output_second`, the hub would clamp it
# from above and bill the ceiling. movie-studio's copy of this parser found and
# fixed exactly this; ours did not have it, months later.
_UNKNOWN_DURATION = frozenset({0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF})

# Nothing this worker produces runs for a day. A header that says otherwise is
# damaged rather than long, and "measure nothing" is the safe answer: the hub
# skips metering a job it was given no duration for, which costs us one job's
# revenue, where an inflated number costs a customer real money.
_IMPLAUSIBLE_SECONDS = 24 * 60 * 60


def _read_exact(fh, n: int) -> bytes:
    """Read exactly `n` bytes or raise.

    `fh.read(4)` on a truncated file returns two bytes, and `int.from_bytes`
    turns those into a perfectly plausible smaller number -- a wrong duration
    that looks like a right one, which is the worst failure available here. A
    file cut short is a file we cannot measure.
    """
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"wanted {n} bytes, got {len(data)}")
    return data


def _seek_box(fh, wanted: bytes, end: int) -> int | None:
    """Position `fh` past the header of the first `wanted` box before `end`.

    Returns that box's payload size, or None if it is not there. The size used
    to be handed back through a module-level list, which is a shared mutable
    across every thread that measures a file -- and these run in
    `asyncio.to_thread`, so two finished jobs measured at once could read each
    other's box bounds.
    """
    while fh.tell() + 8 <= end:
        header = fh.read(8)
        if len(header) < 8:
            return None
        size = int.from_bytes(header[:4], "big")
        name = header[4:8]
        if size == 1:  # 64-bit extended size
            size = int.from_bytes(_read_exact(fh, 8), "big")
            header_len = 16
        elif size == 0:  # box runs to end of file
            size = end - (fh.tell() - 8)
            header_len = 8
        else:
            header_len = 8
        if size < header_len:
            return None
        if name == wanted:
            return size - header_len
        fh.seek(fh.tell() - header_len + size)
    return None


def _find_ffprobe() -> str | None:
    """Locate an ffprobe binary. Mirrors acestep_service's ffmpeg lookup."""
    explicit = os.environ.get("FFPROBE_BIN")
    if explicit and Path(explicit).exists():
        return explicit
    found = shutil.which("ffprobe")
    if found:
        return found
    for candidate in (r"B:\Soft\ffprobe.exe", "/usr/bin/ffprobe", "/usr/local/bin/ffprobe"):
        if Path(candidate).exists():
            return candidate
    return None


def _probe_duration(file_path: Path) -> float | None:
    """Measure media duration in seconds. WAV is read with the stdlib (no
    external dependency); everything else falls back to ffprobe. Returns None
    if neither path can measure the file."""
    if not file_path or not file_path.exists():
        return None

    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                if rate > 0 and frames > 0:
                    return frames / float(rate)
        except (wave.Error, EOFError, OSError) as exc:
            logger.debug("wave probe failed for %s: %s", file_path, exc)

    if file_path.suffix.lower() in (".mp4", ".m4a", ".mov", ".m4v"):
        duration = _mp4_duration(file_path)
        if duration is not None and duration > 0:
            return duration

    ffprobe = _find_ffprobe()
    if ffprobe is None:
        logger.debug("ffprobe not available; cannot measure %s", file_path)
        return None
    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            text = result.stdout.strip()
            if text and text.lower() != "n/a":
                duration = float(text)
                if duration > 0:
                    return duration
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        logger.debug("ffprobe failed for %s: %s", file_path, exc)
    return None


def measure_output_metrics(
    result_path: Path | None,
    content_type: str,
    metadata: dict | None,
) -> dict | None:
    """Build the ``output_metrics`` dict nal-net prices a finished job from.

    Args:
        result_path: Local path to the produced artifact (already exists on
            disk when the worker is about to POST /complete).
        content_type: MIME type the worker resolved for the upload.
        metadata: Structured metadata the runtime already reported, if any.
            ACE-Step's sidecar carries the measured ``duration_secs`` here.

    Returns:
        ``{"output_second": <float>}`` for video/audio, ``{"image": <int>}``
        for images, whatever dict the runtime already placed under
        ``metadata["output_metrics"]`` (adapter-owned billing unit), or
        ``None`` when the output cannot be measured (nal-net then skips
        metering the job).
    """
    metadata = metadata or {}

    # Adapter-owned override: some jobs (e.g. vision/VLM calls) bill on a
    # unit the content-type heuristic below has no way to derive. If the
    # runtime already computed its output_metrics, trust it verbatim.
    override = metadata.get("output_metrics")
    if isinstance(override, dict) and override:
        return override

    ctype = (content_type or "").lower()

    if ctype.startswith("image/"):
        # One generation job produces one image artifact.
        return {"image": 1}

    if ctype.startswith(("video/", "audio/")):
        duration = _duration_from_metadata(metadata)
        if duration is None:
            duration = _probe_duration(result_path)
        if duration is not None and duration > 0:
            # Round to milliseconds - avoids float noise in the billing record.
            return {"output_second": round(duration, 3)}
        logger.warning(
            "Could not measure duration for %s (%s); omitting output_metrics",
            result_path,
            content_type,
        )
        return None

    # Unknown / non-billable container - let nal-net skip metering.
    logger.debug("No output metric for content_type=%s", content_type)
    return None
