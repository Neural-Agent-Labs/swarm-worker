"""Downloading a weight file: our mirror first, the origin as fallback.

172 of the 183 file entries in `engine-model-files.json` resolve to a single
third-party HuggingFace account. That account rate-limiting, disappearing, or
rewriting a file in place were all outside our control, and the third was not
even detectable -- every entry carries `"sha256": ""`.

So two changes, and these tests are about the seam between them: prefer
`models.nal.digital` (our own bucket, already serving the ue-worlds tarballs),
and verify against digests we computed ourselves while mirroring. The rule that
matters is that neither may make things worse for a file we have not mirrored:
those must download exactly as they did before.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

import model_manager as mm


@pytest.fixture(autouse=True)
def _clear_caches():
    mm._checksums.cache_clear()
    yield
    mm._checksums.cache_clear()


def _engine_dest(tmp_path, monkeypatch, rel="ckpts/w.safetensors") -> Path:
    monkeypatch.setattr(mm, "ENGINE_DIR", tmp_path)
    dest = tmp_path / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _checksums(monkeypatch, mapping):
    monkeypatch.setattr(mm, "_checksums", lambda: mapping)


# ------------------------------------------------------------------ ordering


def test_our_mirror_is_tried_before_the_origin(tmp_path, monkeypatch):
    dest = _engine_dest(tmp_path, monkeypatch)
    got = mm._download_sources("https://huggingface.co/A/resolve/main/w.safetensors", dest)
    assert [w for _, w in got] == ["mirror", "origin"]
    assert got[0][0] == f"{mm.MIRROR_BASE_URL}/ckpts/w.safetensors"


def test_a_file_outside_the_engine_tree_has_no_mirror_form(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "ENGINE_DIR", tmp_path / "engine")
    got = mm._download_sources("https://example/x.bin", tmp_path / "elsewhere" / "x.bin")
    assert [w for _, w in got] == ["origin"]


def test_an_hf_repo_reference_is_passed_straight_through(tmp_path, monkeypatch):
    """`hf://` is a repo handled by huggingface_hub, not a file fetch."""
    dest = _engine_dest(tmp_path, monkeypatch)
    assert mm._download_sources("hf://org/repo", dest) == [("hf://org/repo", "origin")]


def test_the_mirror_can_be_turned_off(tmp_path, monkeypatch):
    dest = _engine_dest(tmp_path, monkeypatch)
    monkeypatch.setattr(mm, "MIRROR_BASE_URL", "")
    assert [w for _, w in mm._download_sources("https://hf/x", dest)] == ["origin"]


# ------------------------------------------------------------------ fallback


def test_the_origin_is_used_when_the_mirror_has_nothing(tmp_path, monkeypatch):
    """Most of the catalogue is not mirrored yet. Those files must still work."""
    dest = _engine_dest(tmp_path, monkeypatch)
    _checksums(monkeypatch, {})
    tried = []

    def fake(url, d, expected_size=0, label=""):
        tried.append(url)
        if "models.nal.digital" in url:
            return False
        d.write_bytes(b"weights")
        return True

    with patch.object(mm, "_download_one", fake):
        assert mm.download_file("https://hf/w.safetensors", dest) is True
    assert len(tried) == 2
    assert "models.nal.digital" in tried[0]
    assert dest.read_bytes() == b"weights"


def test_with_no_recorded_digest_the_behaviour_is_unchanged(tmp_path, monkeypatch):
    """Presence at the final path is the whole check, as before. Inventing a
    hash for the 100+ files we have not mirrored would be an assurance we do
    not have."""
    dest = _engine_dest(tmp_path, monkeypatch)
    _checksums(monkeypatch, {})
    with patch.object(mm, "_download_one", lambda u, d, size=0, label='': (d.write_bytes(b"any"), True)[1]):
        assert mm.download_file("https://hf/w.safetensors", dest) is True
    assert dest.exists()


# ------------------------------------------------------------------ verifying


def test_a_file_matching_its_recorded_digest_is_accepted(tmp_path, monkeypatch):
    dest = _engine_dest(tmp_path, monkeypatch)
    payload = b"the real weights"
    _checksums(monkeypatch, {"ckpts/w.safetensors": {"sha256": hashlib.sha256(payload).hexdigest()}})
    with patch.object(mm, "_download_one", lambda u, d, size=0, label='': (d.write_bytes(payload), True)[1]):
        assert mm.download_file("https://hf/w.safetensors", dest) is True


def test_a_corrupt_mirror_copy_falls_through_to_the_origin(tmp_path, monkeypatch):
    """The case the digest exists for.

    A mirror object that is wrong -- a bad upload, a truncated object, a
    tampered bucket -- must not be handed to the engine. Before this it would
    have been: the file was at its final path, so it was 'downloaded'.
    """
    dest = _engine_dest(tmp_path, monkeypatch)
    good = b"the real weights"
    _checksums(monkeypatch, {"ckpts/w.safetensors": {"sha256": hashlib.sha256(good).hexdigest()}})

    def fake(url, d, expected_size=0, label=""):
        d.write_bytes(b"CORRUPT" if "models.nal.digital" in url else good)
        return True

    with patch.object(mm, "_download_one", fake):
        assert mm.download_file("https://hf/w.safetensors", dest) is True
    assert dest.read_bytes() == good


def test_when_no_source_is_right_the_bad_file_is_not_left_behind(tmp_path, monkeypatch):
    dest = _engine_dest(tmp_path, monkeypatch)
    _checksums(monkeypatch, {"ckpts/w.safetensors": {"sha256": "0" * 64}})
    with patch.object(mm, "_download_one", lambda u, d, size=0, label='': (d.write_bytes(b"bad"), True)[1]):
        assert mm.download_file("https://hf/w.safetensors", dest) is False
    assert not dest.exists(), "a file that failed its digest must not be left for the engine"


def test_a_partial_from_one_source_is_not_resumed_against_another(tmp_path, monkeypatch):
    """Resume is per-source. `.part` survives across attempts at the SAME url so
    a dropped connection picks up where it stopped -- but carrying it to a
    different origin would splice two files together, and the digest check
    would then fail with nothing to point at."""
    dest = _engine_dest(tmp_path, monkeypatch)
    _checksums(monkeypatch, {})
    part = dest.with_suffix(dest.suffix + ".part")
    seen = []

    def fake(url, d, expected_size=0, label=""):
        seen.append(part.exists())
        if "models.nal.digital" in url:
            part.write_bytes(b"half")   # a stalled mirror fetch
            return False
        d.write_bytes(b"whole")
        return True

    with patch.object(mm, "_download_one", fake):
        assert mm.download_file("https://hf/w.safetensors", dest) is True
    assert seen == [False, False], "the origin attempt saw a leftover .part"


# ------------------------------------------------------------------ the file


def test_a_missing_or_broken_checksum_file_is_not_fatal(tmp_path, monkeypatch):
    """It is absent on every install until the mirror has been run."""
    monkeypatch.setattr(mm, "CHECKSUMS_FILE", tmp_path / "nope.json")
    mm._checksums.cache_clear()
    assert mm._checksums() == {}

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(mm, "CHECKSUMS_FILE", bad)
    mm._checksums.cache_clear()
    assert mm._checksums() == {}


def test_the_checksum_file_written_by_the_mirror_is_readable_here(tmp_path, monkeypatch):
    """Pins the contract between `scripts/mirror_models_to_r2.py` and this."""
    import json

    f = tmp_path / "model-checksums.json"
    f.write_text(
        json.dumps({"engine_version": "12.53",
                    "files": {"ckpts/w.safetensors": {"sha256": "ab" * 32, "size": 12}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mm, "CHECKSUMS_FILE", f)
    mm._checksums.cache_clear()
    dest = _engine_dest(tmp_path, monkeypatch)
    assert mm._expected_sha256(dest) == "ab" * 32
