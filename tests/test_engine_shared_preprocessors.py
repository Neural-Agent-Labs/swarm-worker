"""The twenty-one files we were leaving for the engine to fetch itself.

WanGP 21.01 UPDATE: upstream removed the unconditional block quoted below.
Preprocessors are now "optional assets ... never a generation prerequisite"
(`shared/utils/optional_assets.py`), fetched by the feature that uses them, so
on a 21.01 tree `refresh_engine_files.py` records no `__shared__` group and no
"engine-shared" entry is offered (`test_a_tree_that_fetches_nothing_up_front_*`).
The entry-building logic below still serves older trees, and is exercised
against the frozen 12.53 group in `fixtures/engine-shared-group-v12.53.json`
rather than against the committed snapshot, which no longer has one.

`download_models` opens with

    if file_type == 0:
        process_files_def(**query_core_shared_model_files())
        process_files_def(**query_matanyone_download_def(server_config))

(wgp.py:3585-3587) -- before it has looked at which model was asked for. So
pose, depth, optical flow, scribble, face detection, wav2vec, roformer and
pyannote are not a per-feature extra: they are fetched on the way to *any*
generation, on every machine, once.

`model_manager` did not know that. `_engine_required_files` reads
`snapshot["models"][model_type]["files"]`, and the shared group is recorded
under the key `__shared__`, which is not a model_type and which nothing ever
asked for. So we pre-fetched each model's own weights and left the engine
twenty-one files to go and get for itself, which cost the mirror (ours tries
R2 before HuggingFace; the engine only knows HuggingFace), cost the timing
(ours runs at setup, where a slow fetch is a slow setup; the engine's runs
inside a job that is already being timed), and made "download everything you
need in order to earn" quietly untrue.

What it did *not* cost is a restart from zero, and the first version of this
module said otherwise. There are two unrelated download functions in
`Wan2GP/shared/utils/download.py` and only one is the notorious one:
`download_file` (line 212) stages under `_temp{time.time()}`, a fresh directory
per call, so its resume state can never be found twice -- that is the
*checkpoint* path, and the measured 3h04m LTX-2 text-encoder failure was on it.
These files go through `process_files_def` (line 111), which hands
`hf_hub_download` a stable `local_dir` and resumes normally. The distinction is
pinned below, because conflating the two is what produced the wrong reason the
first time.

The tests that assert against the real vendored `wgp.py` are the load-bearing
ones: the whole change rests on that opening block being unconditional, and the
engine is a vendored tree that moves under us and is not in git. They skip
rather than fail where it is not checked out.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import model_manager as mm

# Asked of `model_manager` rather than recomputed here. The two agreeing is not
# something a test should assume about the module it is testing.
ENGINE = mm.ENGINE_DIR

# The shared group as WanGP 12.53 fetched it, frozen when 21.01 stopped
# fetching anything up front. See the module docstring.
_FROZEN_SHARED = json.loads(
    (Path(__file__).parent / "fixtures" / "engine-shared-group-v12.53.json").read_text("utf-8")
)


@pytest.fixture
def vouched_snapshot(monkeypatch):
    """Treat the committed snapshot as current, without needing the engine.

    `_snapshot_is_fresh` hashes the engine files an entry was derived from, and
    CI has no engine tree -- `Wan2GP/` is gitignored -- so every entry reads
    stale there and `_engine_shared_entry` returns None. Skipping on that would
    move all of this logic off CI and onto whichever laptop happens to hold a
    13 GB checkout.

    So freshness is granted here and tested on its own by
    `test_the_committed_snapshot_still_matches_the_vendored_engine`, which does
    need the engine and says so. What these tests are about is the other half:
    given a snapshot that vouches for the list, is the entry built correctly.
    """
    monkeypatch.setattr(mm, "_snapshot_is_fresh", lambda _entry: True)
    snapshot = json.loads(mm.SNAPSHOT_FILE.read_text("utf-8"))
    snapshot["models"]["__shared__"] = _FROZEN_SHARED["__shared__"]
    monkeypatch.setattr(mm, "_snapshot_cache", snapshot)
    mm._freshness_cache.clear()
    yield
    mm._freshness_cache.clear()


@pytest.fixture(autouse=True)
def _fresh_caches():
    mm._gpu_profile.cache_clear()
    mm._freshness_cache.clear()
    yield
    mm._gpu_profile.cache_clear()
    mm._freshness_cache.clear()


# ------------------------------------------------------------- the entry


def test_the_shared_group_becomes_a_downloadable_entry(vouched_snapshot):
    entry = mm._engine_shared_entry(needed=True)
    assert entry is not None, "the committed snapshot no longer yields a shared group"
    assert entry["id"] == "engine-shared"
    assert entry["files"], "an entry with no files is worse than no entry"
    assert entry["files_exhaustive"] is True


def test_every_file_the_snapshot_records_is_carried_over(vouched_snapshot):
    """No filtering, no sampling — the engine wants all of them."""
    recorded = {f["path"] for f in mm._engine_snapshot()["models"]["__shared__"]["files"]}

    entry = mm._engine_shared_entry(needed=True)
    assert {f["path"] for f in entry["files"]} == recorded


def test_every_file_carries_somewhere_to_get_it_from(vouched_snapshot):
    entry = mm._engine_shared_entry(needed=True)
    for fdef in entry["files"]:
        assert fdef.get("url"), f"{fdef.get('path')} has no url to download from"
        assert fdef.get("kind") == "file"


def test_required_follows_whether_any_video_model_is_required(vouched_snapshot):
    """A card that fits no video model has nothing to preprocess for, and
    several gigabytes is a lot to spend on a capability it cannot offer."""
    assert mm._engine_shared_entry(needed=True)["required"] is True
    assert mm._engine_shared_entry(needed=False)["required"] is False


def test_an_unvouched_snapshot_yields_no_entry_at_all(monkeypatch):
    """Not a partial one. `_engine_required_files` returns None both when the
    group is missing and when it is stale, and a short list presented as
    complete would be worse than the list we already fail to have."""
    monkeypatch.setattr(mm, "_engine_required_files", lambda _: None)
    assert mm._engine_shared_entry(needed=True) is None

    monkeypatch.setattr(mm, "_engine_required_files", lambda _: [])
    assert mm._engine_shared_entry(needed=True) is None


def test_the_size_is_reported_as_unknown_rather_than_guessed(vouched_snapshot):
    """The snapshot records `size: 0` for all of these — it enumerates paths,
    not bytes. `size_display` renders 0 as "unknown", which is the true
    answer; an estimate would read as a measurement."""
    assert mm._engine_shared_entry(needed=True)["size_bytes"] == 0


# ---------------------------------------------------------- in the manifest


def test_it_reaches_the_manifest_exactly_once(vouched_snapshot):
    ids = [m.id for m in mm.load_manifest()]
    assert ids.count("engine-shared") == 1


def test_it_is_not_also_duplicated_into_each_video_model(vouched_snapshot):
    """Shared means shared. Seven copies of the same twenty-one files would
    download the same bytes under seven names and misreport every model's
    size."""
    shared = {f["path"] for f in mm._engine_shared_entry(needed=True)["files"]}

    for model in mm.load_manifest():
        if model.id == "engine-shared":
            continue
        overlap = {f.get("path") for f in model.files} & shared
        assert not overlap, f"{model.id} also claims {sorted(overlap)}"


def test_download_required_would_now_include_it(vouched_snapshot, monkeypatch):
    """The point of the whole change: the existing required-download flow
    picks it up with no special-casing anywhere."""
    monkeypatch.setattr(mm, "_gpu_profile", lambda: (24.0, False))
    required = [m.id for m in mm.load_manifest() if m.required]
    assert "engine-shared" in required


# ------------------------------------------------- against the real engine


def _wgp_source() -> str:
    wgp = ENGINE / "wgp.py"
    if not wgp.is_file():
        pytest.skip("the Wan2GP engine is not vendored in this checkout")
    return wgp.read_text(encoding="utf-8", errors="replace")


def _engine_fetches_shared_up_front(source: str) -> bool:
    start = source.index("def download_models(")
    return "query_core_shared_model_files()" in source[start:start + 1400]


def test_the_engine_still_fetches_these_before_looking_at_the_model():
    """The premise on <= 12.53. If upstream ever makes this conditional,
    pre-fetching all of it stops being free and this test says so -- which is
    what happened in 21.01; that tree is covered by the test below."""
    source = _wgp_source()
    if not _engine_fetches_shared_up_front(source):
        pytest.skip("this engine fetches no shared group up front (WanGP >= 21.01)")
    start = source.index("def download_models(")
    opening = source[start:start + 1400]

    assert "if file_type == 0:" in opening
    body = opening[opening.index("if file_type == 0:"):]
    assert "query_core_shared_model_files()" in body
    assert "query_matanyone_download_def(" in body
    # And nothing about which model was asked for stands between them.
    assert body.index("query_core_shared_model_files()") < body.index("model_filename is None")


def test_a_tree_that_fetches_nothing_up_front_gets_no_shared_entry():
    """WanGP 21.01: `download_models` no longer touches the preprocessors.
    Offering them as a required download would spend gigabytes on files no
    generation waits for, so the committed snapshot must carry no group and
    the manifest no entry."""
    source = _wgp_source()
    if _engine_fetches_shared_up_front(source):
        pytest.skip("this engine still fetches the shared group up front")
    snapshot = json.loads(mm.SNAPSHOT_FILE.read_text("utf-8"))
    assert "__shared__" not in snapshot["models"]
    assert mm._engine_shared_entry(needed=True) is None
    assert "engine-shared" not in [m.id for m in mm.load_manifest()]


def test_the_two_downloaders_are_still_two_different_things():
    """The correction, pinned so it cannot quietly revert.

    `download_file` is the one that cannot resume. `process_files_def` is the
    one these files use, and it does. An earlier version of this change cited
    the first while fixing a path that runs through the second; if upstream
    ever routes the shared definitions through `download_file`, the reasoning
    here changes completely and this test is where that surfaces.
    """
    download = ENGINE / "shared" / "utils" / "download.py"
    if not download.is_file():
        pytest.skip("the Wan2GP engine is not vendored in this checkout")
    source = download.read_text(encoding="utf-8", errors="replace")

    # <= 12.53 staged every checkpoint under `_temp{time.time()}`; 21.01 stages
    # only files from a repo subfolder, in a `TemporaryDirectory(prefix="_temp")`
    # (cleaned up, still not resumable) and writes root files straight to
    # their folder.
    forms = ("_temp{time.time()}", 'TemporaryDirectory(prefix="_temp"')
    per_call = [f for f in forms if f in source]
    assert per_call, "the checkpoint path changed — recheck which is which"
    per_call_temp = per_call[0]

    body = source[source.index("def process_files_def("):source.index("def _download_relpath(")]
    assert per_call_temp not in body, (
        "the shared path now stages per call too — it no longer resumes, and the "
        "rationale for pre-fetching these gets much stronger"
    )
    assert "local_dir=local_dir" in body, "the stable local_dir is what makes it resumable"


def test_the_committed_snapshot_still_matches_the_vendored_engine():
    """`_snapshot_is_fresh` silently drops the group when it does not, and a
    silently absent entry is exactly the failure this change is fixing."""
    if not _engine_fetches_shared_up_front(_wgp_source()):
        pytest.skip("no shared group on this engine (WanGP >= 21.01)")
    assert mm._engine_required_files("__shared__") is not None, (
        "the shared group has gone stale — regenerate with scripts/refresh_engine_files.py"
    )


def test_the_snapshot_script_records_both_definitions():
    """Asserted against the source because regenerating needs torch, a GPU and
    the engine booted. The committed snapshot predates this and carries only
    the core group; it gains matanyone at the next regeneration."""
    script = (Path(mm.__file__).parent / "scripts" / "refresh_engine_files.py").read_text("utf-8")
    helper = script[script.index("def _up_front_shared_defs("):script.index("def _boot_engine(")]
    assert "query_core_shared_model_files()" in helper
    assert "query_matanyone_download_def(" in helper
    block = script[script.index("models[_SHARED_KEY]") - 2000:]
    assert "_up_front_shared_defs(wgp)" in block
    # Freshness has to cover both, or editing the matanyone definition leaves
    # the group looking current.
    assert "model_assets.py" in block


def test_the_configurable_depth_checkpoint_accepts_any_variant():
    """`query_core_shared_model_files` picks the depth file from
    `server_config["depth_anything_v2_variant"]` (wgp.py:3548), so a snapshot
    records whichever variant the machine that generated it was set to.

    Nothing else in the shared list is configurable. Left as one hardcoded
    name, a worker configured for another variant holds the file its engine
    actually wants, is told a required model is missing, and is asked to
    download 1.3 GB it has no use for.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_refresh", Path(mm.__file__).parent / "scripts" / "refresh_engine_files.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    entries = [
        {"path": "ckpts/depth/depth_anything_v2_vitl.pth", "kind": "file"},
        {"path": "ckpts/pose/yolox_l.onnx", "kind": "file"},
    ]
    module._widen_depth_variant(entries)

    # Alternates *to* the path, never including it. `_entry_is_present` only
    # consults `any_of` when `path` is absent, and
    # `mirror_models_to_r2.wanted_files` subtracts it -- so a self-referencing
    # entry would quietly drop the depth checkpoint out of the R2 mirror.
    assert set(entries[0]["any_of"]) == {
        "ckpts/depth/" + name
        for name in module._DEPTH_VARIANTS
        if name != "depth_anything_v2_vitl.pth"
    }
    assert entries[0]["path"] not in entries[0]["any_of"]
    assert "any_of" not in entries[1], "only the configurable entry gets alternates"


def test_the_snapshot_now_carries_matanyone_too(vouched_snapshot):
    """The gap the first version of this change disclosed and did not close.

    `wgp.py:3587` fetches matanyone from the same unconditional block as the
    core group, but `refresh_engine_files.py` only enumerated the core one, so
    three files stayed on the engine's own path. Closed by regenerating against
    a booted engine; asserted against the artifact rather than the generator,
    because the generator was already right when the artifact was not.
    """
    paths = {f["path"] for f in mm._engine_shared_entry(needed=True)["files"]}
    assert {p for p in paths if p.startswith("ckpts/mask/")}, (
        "the shared group has lost matanyone — regenerate with scripts/refresh_engine_files.py"
    )
