"""Tests for beat-aware splice point detection (no GPU required)."""
from pathlib import Path

import numpy as np
import soundfile as sf

from services.beat_planner import detect_splice_points


def make_click_wav(tmp_path: Path, duration_s: float, bpm: int) -> Path:
    sr = 44100
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    signal = 0.3 * np.sin(2 * np.pi * 440 * t)
    period = 60.0 / bpm
    for i in np.arange(0, duration_s, period):
        idx = int(i * sr)
        if idx + 200 < len(signal):
            signal[idx : idx + 200] += 0.7
    out = tmp_path / "test.wav"
    sf.write(out, signal, sr)
    return out


def test_detect_splice_points(tmp_path):
    wav = make_click_wav(tmp_path, 10.0, 120)
    info = detect_splice_points(wav)
    assert 110 <= info.bpm <= 130
    assert any(3.0 <= b <= 8.0 for b in info.splice_in_candidates)
    assert any((10 - 8.0) <= b <= (10 - 1.0) for b in info.splice_out_candidates)
