"""Tests for worker_agent.output_metrics — billing Plan 3 Task 1.13.

nal-net meters a completed GPU job by reading metadata["output_metrics"].
The worker must emit that dict, priced by OUTPUT dimension:
  video / music -> {"output_second": <duration in seconds>}
  image         -> {"image": <count>}
Never compute time, never GPU seconds. If a job cannot be measured the
helper returns None and nal-net skips metering it (acceptable).
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path

from worker_agent.output_metrics import measure_output_metrics


def _write_wav(path: Path, seconds: float, rate: int = 8000) -> None:
    """Write a tiny silent WAV of a known duration."""
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{frames}h", *([0] * frames)))


def test_music_job_emits_output_second_from_metadata(tmp_path: Path) -> None:
    """Music: prefer the measured duration the runtime already reported."""
    audio = tmp_path / "track.flac"
    audio.write_bytes(b"FLACfake")
    metrics = measure_output_metrics(audio, "audio/flac", {"duration_secs": 27.5, "bpm": 90.0})
    assert metrics == {"output_second": 27.5}


def test_audio_job_falls_back_to_file_probe(tmp_path: Path) -> None:
    """Audio with no duration in metadata: probe the real file."""
    audio = tmp_path / "track.wav"
    _write_wav(audio, seconds=3.0)
    metrics = measure_output_metrics(audio, "audio/wav", {})
    assert metrics is not None
    assert "output_second" in metrics
    assert abs(metrics["output_second"] - 3.0) < 0.2


def test_image_job_emits_image_count(tmp_path: Path) -> None:
    """Image job: one produced file -> {"image": 1}."""
    img = tmp_path / "render.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    metrics = measure_output_metrics(img, "image/png", {"model": "z-image-turbo"})
    assert metrics == {"image": 1}


def test_video_job_emits_output_second(tmp_path: Path) -> None:
    """Video job: duration carried in metadata is used as output_second."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    metrics = measure_output_metrics(video, "video/mp4", {"duration_secs": 5.0})
    assert metrics == {"output_second": 5.0}


def test_unmeasurable_output_returns_none(tmp_path: Path) -> None:
    """No duration in metadata and an unprobeable container -> None.

    nal-net then skips metering this job (logged). That is acceptable;
    guessing a number would mischarge the user.
    """
    blob = tmp_path / "thing.bin"
    blob.write_bytes(b"not-a-real-media-file")
    metrics = measure_output_metrics(blob, "application/octet-stream", {})
    assert metrics is None


def _write_mp4(path: Path, seconds: float, timescale: int = 1000, version: int = 0) -> None:
    """Write the smallest ISO-BMFF file that carries a readable duration.

    ftyp + moov>mvhd is enough: the probe only reads the movie header.
    """
    duration = int(round(seconds * timescale))
    if version == 1:
        mvhd_body = (
            bytes([1]) + b"\x00\x00\x00"          # version + flags
            + b"\x00" * 16                        # creation + modification (64-bit)
            + struct.pack(">I", timescale)
            + struct.pack(">Q", duration)
        )
    else:
        mvhd_body = (
            bytes([0]) + b"\x00\x00\x00"          # version + flags
            + b"\x00" * 8                         # creation + modification (32-bit)
            + struct.pack(">I", timescale)
            + struct.pack(">I", duration)
        )
    mvhd = struct.pack(">I", 8 + len(mvhd_body)) + b"mvhd" + mvhd_body
    moov = struct.pack(">I", 8 + len(mvhd)) + b"moov" + mvhd
    ftyp = struct.pack(">I", 16) + b"ftyp" + b"isom" + b"\x00\x00\x00\x00"
    path.write_bytes(ftyp + moov)


def test_video_duration_read_from_the_container(tmp_path: Path) -> None:
    """No metadata, no ffprobe: the duration comes out of the mvhd box.

    This is the packaged worker's real situation -- a customer's install has no
    ffmpeg on PATH, and before this every finished video job reported nothing,
    so nal-net skipped metering and the render was delivered unpaid.
    """
    video = tmp_path / "clip.mp4"
    _write_mp4(video, seconds=4.563)
    metrics = measure_output_metrics(video, "video/mp4", {})
    assert metrics is not None
    assert abs(metrics["output_second"] - 4.563) < 0.01


def test_video_duration_reads_64_bit_movie_header(tmp_path: Path) -> None:
    """Version-1 `mvhd` stores 64-bit times; the layout differs, not just the width."""
    video = tmp_path / "long.mp4"
    _write_mp4(video, seconds=12.25, version=1)
    metrics = measure_output_metrics(video, "video/mp4", {})
    assert metrics is not None
    assert abs(metrics["output_second"] - 12.25) < 0.01


def test_metadata_duration_beats_the_container(tmp_path: Path) -> None:
    """A runtime that measured its own output stays authoritative."""
    video = tmp_path / "clip.mp4"
    _write_mp4(video, seconds=4.0)
    metrics = measure_output_metrics(video, "video/mp4", {"duration_secs": 9.5})
    assert metrics == {"output_second": 9.5}


def test_truncated_container_is_not_guessed(tmp_path: Path) -> None:
    """A file with no readable movie header must not invent a duration."""
    video = tmp_path / "broken.mp4"
    video.write_bytes(b"\x00\x00\x00\x10ftypisom\x00\x00\x00\x00")
    assert measure_output_metrics(video, "video/mp4", {}) is None
