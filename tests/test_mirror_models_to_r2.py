"""Mirroring the engine's weights to R2, and the digests that come out of it.

The script this covers replaces `sync_to_r2.py`, which carried its own
hand-written list of ten models: only two of its eleven HuggingFace repos
overlapped the ones the engine actually loads, so it would have mirrored the
wrong weights very carefully. Everything here is therefore about the mirror
agreeing with `engine-model-files.json` rather than with a second list.

The other half is the digest. `model_manager` records `"sha256": ""` for every
file and says why: there is nothing to check against, and a fabricated hash
would imply an assurance we do not have. A digest taken from the bytes we
ourselves pushed to our own bucket is a different thing -- but only if it is
impossible for a short read to produce one, which is what most of these tests
are about.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "mirror_models_to_r2", ROOT / "scripts" / "mirror_models_to_r2.py"
)
mirror = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mirror)


# ------------------------------------------------------------ HashingReader


def test_the_digest_is_of_exactly_the_bytes_that_passed_through():
    payload = b"".join(bytes([i % 251]) * 977 for i in range(64))
    reader = mirror.HashingReader(io.BytesIO(payload))
    out = b""
    while True:
        chunk = reader.read(4096)
        if not chunk:
            break
        out += chunk
    assert out == payload
    assert reader.read_bytes == len(payload)
    assert reader.sha256 == hashlib.sha256(payload).hexdigest()


def test_the_reader_reports_progress_as_it_goes():
    seen: list[int] = []
    reader = mirror.HashingReader(io.BytesIO(b"x" * 10_000), seen.append)
    while reader.read(1000):
        pass
    assert seen == [1000 * i for i in range(1, 11)]


# ------------------------------------------------------------ selection


@pytest.fixture
def manifest():
    return json.loads((ROOT / "engine-model-files.json").read_text(encoding="utf-8"))


def test_the_selection_comes_from_the_engine_manifest(manifest):
    files = mirror.wanted_files(manifest, None)
    assert files, "the manifest must drive the mirror"
    for path, entry in files.items():
        assert entry["url"].startswith("http")
        assert entry.get("path") == path


def test_superseded_groups_are_left_out_by_default(manifest):
    """Not mirroring them is what removes them from the offering: the runtime
    advertises an alias only when its weights are on disk.

    What is excluded is a superseded group's OWN files, not every file it
    happens to name. `flux_dev_kontext` was added 09.09.2026 and is the whole
    flux_schnell file set with a different transformer, so the T5, the CLIP and
    the flux VAE are now wanted by a live alias -- and mirroring them once is
    the dedupe working, not the exclusion failing. Asserting over the raw file
    list instead would have said the exclusion broke, on a change that only
    added a model.
    """
    default = mirror.wanted_files(manifest, None)
    everything = mirror.wanted_files(manifest, list(manifest["models"]))
    assert set(default) < set(everything)
    dropped = set(everything) - set(default)
    assert dropped, "flux_schnell and hidream_o1 should have been excluded"

    shared_elsewhere = {
        f["path"]
        for name, group in manifest["models"].items()
        if name not in mirror.SUPERSEDED
        for f in group.get("files", [])
        if f.get("path")
    }
    exclusive = 0
    for group in mirror.SUPERSEDED:
        for f in manifest["models"][group]["files"]:
            if f.get("path") and f.get("url") and f["path"] not in shared_elsewhere:
                exclusive += 1
                assert f["path"] not in default
    assert exclusive, "both superseded groups now share every file: nothing is excluded"


def test_an_explicit_group_list_overrides_the_exclusion(manifest):
    files = mirror.wanted_files(manifest, ["flux_schnell"])
    assert files, "--groups must be able to ask for a superseded model"


def test_alternate_quantisations_are_not_mirrored_twice(manifest):
    """`any_of` is the same weights in another quantisation. The engine loads
    one or the other, so mirroring both doubles the bill for nothing."""
    files = mirror.wanted_files(manifest, None)
    alternates = {
        alt
        for g in manifest["models"].values()
        for f in g.get("files", [])
        for alt in (f.get("any_of") or ())
    }
    assert not (alternates & set(files)), "an any_of alternate was selected"


def test_a_file_shared_by_two_models_is_mirrored_once(manifest):
    """The manifest's 13 groups name 320 GiB of files but only 262 GiB of
    distinct ones; counting a shared text encoder per group would be wrong."""
    files = mirror.wanted_files(manifest, list(manifest["models"]))
    naive = sum(
        1
        for g in manifest["models"].values()
        for f in g.get("files", [])
        if f.get("path") and f.get("url") and f.get("kind", "file") == "file"
    )
    assert len(files) < naive


def test_an_unknown_group_stops_the_run(manifest):
    with pytest.raises(SystemExit):
        mirror.wanted_files(manifest, ["not_a_model"])


# ------------------------------------------------------------ the upload


def _s3(existing=None):
    s3 = MagicMock()
    if existing is None:
        s3.head_object.side_effect = Exception("404")
    else:
        s3.head_object.return_value = existing
    return s3


def _serve(monkeypatch, payload: bytes, declared: int | None = None):
    """Stand in for HuggingFace: one response of `payload`, declaring `declared`."""
    monkeypatch.setattr(mirror, "hf_size", lambda url: len(payload) if declared is None else declared)
    stream = io.BytesIO(payload)
    monkeypatch.setattr(
        mirror.urllib.request,
        "urlopen",
        lambda *a, **k: MagicMock(
            __enter__=MagicMock(return_value=stream), __exit__=MagicMock(return_value=False)
        ),
    )


def test_a_mirrored_file_reports_the_digest_of_what_was_uploaded(monkeypatch):
    payload = b"weights" * 5000
    _serve(monkeypatch, payload)
    s3 = _s3()
    s3.upload_fileobj.side_effect = lambda fh, *a, **k: [None for _ in iter(lambda: fh.read(4096), b"")]

    rec = mirror.mirror_one(s3, "ckpts/model.safetensors", "https://hf/x", force=False)

    assert rec["sha256"] == hashlib.sha256(payload).hexdigest()
    assert rec["size"] == len(payload)
    assert rec["skipped"] is False
    # the digest is stamped on the object so a later run need not re-read 30 GB
    assert s3.copy_object.call_args.kwargs["Metadata"]["sha256"] == rec["sha256"]


def test_a_truncated_download_refuses_to_produce_a_digest(monkeypatch):
    """The failure this exists for.

    A dropped connection ends the read with an empty chunk and no exception, so
    "the upload finished" is not "we got the file". Recording a digest of a
    short read would mint a confident, permanent, wrong checksum -- worse than
    the empty string it replaced, because every later worker would then reject
    the real file.
    """
    payload = b"half a file"
    _serve(monkeypatch, payload, declared=len(payload) * 4)
    s3 = _s3()
    s3.upload_fileobj.side_effect = lambda fh, *a, **k: [None for _ in iter(lambda: fh.read(4096), b"")]

    with pytest.raises(RuntimeError, match="refusing to record a digest"):
        mirror.mirror_one(s3, "ckpts/model.safetensors", "https://hf/x", force=False)
    s3.copy_object.assert_not_called()


def test_a_file_already_in_r2_is_not_downloaded_again(monkeypatch):
    called = []
    monkeypatch.setattr(mirror.urllib.request, "urlopen", lambda *a, **k: called.append(1))
    s3 = _s3({"ContentLength": 4096, "Metadata": {"sha256": "abc"}})

    rec = mirror.mirror_one(s3, "ckpts/model.safetensors", "https://hf/x", force=False)

    assert rec["skipped"] is True
    assert rec["sha256"] == "abc"
    assert not called, "an already-mirrored file must not be re-fetched"
    s3.upload_fileobj.assert_not_called()


def test_force_re_uploads_a_file_that_is_already_there(monkeypatch):
    payload = b"fresh"
    _serve(monkeypatch, payload)
    s3 = _s3({"ContentLength": 5, "Metadata": {"sha256": "stale"}})
    s3.upload_fileobj.side_effect = lambda fh, *a, **k: [None for _ in iter(lambda: fh.read(4096), b"")]

    rec = mirror.mirror_one(s3, "ckpts/model.safetensors", "https://hf/x", force=True)

    assert rec["skipped"] is False
    assert rec["sha256"] == hashlib.sha256(payload).hexdigest()


def test_the_r2_key_mirrors_the_engines_own_layout(monkeypatch):
    """A worker asks for `ckpts/foo.safetensors`; the bucket must answer at the
    same path, or the mirror needs a translation table nobody would maintain."""
    payload = b"x"
    _serve(monkeypatch, payload)
    s3 = _s3()
    s3.upload_fileobj.side_effect = lambda fh, *a, **k: [None for _ in iter(lambda: fh.read(4096), b"")]

    mirror.mirror_one(s3, "ckpts/sub/dir/model.safetensors", "https://hf/x", force=False)

    assert s3.upload_fileobj.call_args.args[2] == "ckpts/sub/dir/model.safetensors"
