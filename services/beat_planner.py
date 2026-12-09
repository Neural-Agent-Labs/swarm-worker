"""Beat-aware splice point detection using librosa."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np


@dataclass
class SpliceInfo:
    bpm: float
    # Measured duration of the rendered audio in seconds. ACE-Step does not
    # guarantee the output is exactly the requested length, and the worker
    # clamps the request - so the sidecar must carry the real length, which
    # the frontend uses to schedule crossfades.
    duration: float = 0.0
    splice_in_candidates: list[float] = field(default_factory=list)
    splice_out_candidates: list[float] = field(default_factory=list)
    key: str | None = None


def detect_splice_points(wav: Path) -> SpliceInfo:
    """Detect BPM and beat-aligned splice points for audio crossfade.

    Returns splice_in candidates (3–8 s from start) and splice_out
    candidates (1–8 s from end), both on beat boundaries.
    """
    y, sr = librosa.load(str(wav), sr=44100, mono=True)
    duration = len(y) / sr

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

    # beat_track may return a 1-element array or a scalar depending on librosa version
    bpm: float = float(np.atleast_1d(tempo)[0])

    beat_times: list[float] = librosa.frames_to_time(beats, sr=sr).tolist()

    splice_in = [b for b in beat_times if 3.0 <= b <= 8.0]
    splice_out = [b for b in beat_times if (duration - 8.0) <= b <= (duration - 1.0)]

    return SpliceInfo(
        bpm=bpm,
        duration=duration,
        splice_in_candidates=splice_in,
        splice_out_candidates=splice_out,
    )
