"""The file list for a model must be the list the engine actually loads.

`runtimes/wan2gp_runtime.capabilities()` promises it drops any alias whose
weights are not on disk. That promise was false, and the way it was false cost a
real job: `_installed_aliases()` reported `{'t2v', 'i2v'}` from a manifest built
out of `Wan2GP/defaults/<model_type>.json`, the worker accepted a `t2v` job, and
the engine then spent 3h04m downloading a 13.2 GB gemma-3-12b text encoder
before ending `success=False, files=0`. The manifest declared 12.65 GB; the real
cold-start footprint is about 32 GB.

The defaults file never names the encoder. Every family handler declares it in
`query_model_def` as `text_encoder_URLs` + `text_encoder_folder` (20 of 26
handlers do, and none of them list encoder weights in `query_model_files`), and
`wgp.py` only resolves it at load time. So the enumeration has to come from the
engine — `scripts/refresh_engine_files.py` boots it and writes
`engine-model-files.json`, and these tests pin both that the snapshot is
complete and that a stale one degrades to "unknown" rather than to "ok".
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

import model_manager as mm
from app.services import video_models
from app.t2i import manager as t2i_manager

# The alias the incident was reported against.
T2V = "ltx2_distilled_gguf_q4_k_m"

_IGNORABLE = ("_temp1787685813.6614444", ".cache")


def _snapshot() -> dict:
    return json.loads(mm.SNAPSHOT_FILE.read_text(encoding="utf-8"))


def _paths(model_type: str) -> list[str]:
    files = mm._engine_required_files(model_type)
    assert files is not None, f"no fresh snapshot entry for {model_type}"
    return [f["path"] for f in files]


def _fake_engine(monkeypatch, tmp_path: Path) -> Path:
    """Point the wan2gp runtime tree at `tmp_path`.

    Deliberately not the real disk: `tests/test_model_catalog.py` self-skips
    when real weights are present, which means the interesting case — a machine
    that has some of the files — is the one that never gets tested.
    """
    monkeypatch.setitem(mm.RUNTIME_DIRS, "wan2gp", tmp_path)
    return tmp_path


def _model(files: list[dict], *, exhaustive: bool = True) -> mm.ModelDef:
    return mm.ModelDef(
        id="under-test",
        name="under test",
        category="generation",
        files=files,
        files_exhaustive=exhaustive,
    )


@pytest.mark.needs_engine_tree
def test_t2v_manifest_includes_its_text_encoder():
    """The 13.2 GB file the worker downloaded inside a claimed job."""
    encoder = [
        p
        for p in _paths(T2V)
        if p.startswith("ckpts/gemma-3-12b-it-qat-q4_0-unquantized/")
        and p.endswith(".safetensors")
    ]
    assert encoder, "t2v's gemma-3-12b text encoder is missing from the file list"


@pytest.mark.needs_engine_tree
def test_t2v_manifest_includes_the_vae_and_upscalers():
    """`query_model_files` fetches ~8.7 GB the defaults file never names."""
    names = {p.rsplit("/", 1)[-1] for p in _paths(T2V)}
    assert "ltx-2-19b_vae.safetensors" in names
    assert "ltx-2-spatial-upscaler-x2-1.0.safetensors" in names


@pytest.mark.needs_engine_tree
def test_tokenizer_only_encoder_folder_is_not_ok(monkeypatch, tmp_path):
    """39 MB of tokenizer JSON is not a text encoder.

    On the machine that lost the job, `ckpts/gemma-3-12b-it-qat-q4_0-unquantized/`
    held 11 GB — of which the only real content was the tokenizer, the rest being
    two abandoned `_temp<timestamp>/` download attempts. A rule that accepts a
    non-empty directory read that as installed.
    """
    root = _fake_engine(monkeypatch, tmp_path)
    files = mm._engine_required_files(T2V)
    assert files is not None
    for entry in files:
        if entry["path"].endswith(".json") or entry["path"].endswith("tokenizer.model"):
            path = root / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
    transformer = root / "ckpts" / "ltx-2-19b-distilled_Q4_K_M.gguf"
    transformer.parent.mkdir(parents=True, exist_ok=True)
    transformer.write_bytes(b"x")

    assert mm.check_model_status(_model(files)) == "partial"


def test_abandoned_temp_download_is_partial(monkeypatch, tmp_path):
    """`_temp<ts>/` is what `shared/utils/download.py` stages into.

    It only becomes real content on the `shutil.move` at the end, so a folder
    holding nothing else is a download that died, not a model.
    """
    root = _fake_engine(monkeypatch, tmp_path)
    folder = root / "ckpts" / "gemma-3-12b-it-qat-q4_0-unquantized"
    (folder / _IGNORABLE[0]).mkdir(parents=True)
    (folder / _IGNORABLE[0] / "shard-00001.safetensors").write_bytes(b"x" * 16)

    model = _model([{"path": "ckpts/gemma-3-12b-it-qat-q4_0-unquantized",
                     "url": "https://example.invalid/gemma", "kind": "dir"}])
    assert mm.check_model_status(model) == "partial"


def test_populated_snapshot_directory_is_still_ok(monkeypatch, tmp_path):
    """The ignorable-entries rule must not condemn a finished download."""
    root = _fake_engine(monkeypatch, tmp_path)
    folder = root / "ckpts" / "gemma-3-12b-it-qat-q4_0-unquantized"
    folder.mkdir(parents=True)
    (folder / "model-00001-of-00005.safetensors").write_bytes(b"x" * 16)
    (folder / ".cache").mkdir()

    model = _model([{"path": "ckpts/gemma-3-12b-it-qat-q4_0-unquantized",
                     "url": "https://example.invalid/gemma", "kind": "dir"}])
    assert mm.check_model_status(model) == "ok"


def test_every_curated_model_type_has_a_snapshot_entry():
    """Adding a family must fail here, not silently reintroduce the bug.

    Without this the next alias added to `video_models` or `app/t2i/manager`
    simply has no snapshot entry, `_engine_required_files` returns None, and the
    alias quietly stops being advertised — a regression that looks like nothing.
    """
    models = _snapshot()["models"]
    wanted: set[str] = {s.model_type for s in video_models.all_specs()}
    for spec in t2i_manager._SPECS:
        wanted.add(spec.model_type)
        if spec.controlnet_model_type:
            wanted.add(spec.controlnet_model_type)
    missing = sorted(wanted - set(models))
    assert not missing, (
        f"no entry for {missing} — run scripts/refresh_engine_files.py"
    )


@pytest.mark.needs_engine_tree
def test_snapshot_matches_the_vendored_engine_hashes():
    """The revendor guard. Pure stdlib, so it never skips.

    Every entry records the sha256 of the engine files it was derived from. If a
    Wan2GP bump changes a handler or a defaults file, this goes red before the
    worker gets a chance to advertise an alias whose file list no longer
    describes what the engine loads.
    """
    stale: list[str] = []
    for model_type, entry in _snapshot()["models"].items():
        if entry.get("origin") == "external":
            # Not enumerated from the engine, so there is nothing to fingerprint
            # — the BitNet embedding weights come straight from HuggingFace and
            # have no model_type in Wan2GP at all. `sources` is still required
            # of everything else, so a group that loses its hashes fails here
            # rather than passing on an empty loop.
            continue
        assert "sources" in entry, (
            f"{model_type} has neither `sources` nor `origin: external` — "
            "an engine-derived group without hashes is unguarded"
        )
        for rel_path, expected in entry["sources"].items():
            path = mm.ENGINE_DIR / rel_path
            if not path.is_file():
                stale.append(f"{model_type}: {rel_path} is gone")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                stale.append(f"{model_type}: {rel_path} changed")
    assert not stale, (
        f"engine-model-files.json is out of date: {stale} "
        "— run scripts/refresh_engine_files.py"
    )


def _refresh_module():
    """The regenerator, imported without booting anything."""
    script = mm.ROOT / "scripts" / "refresh_engine_files.py"
    spec = importlib.util.spec_from_file_location("refresh_engine_files", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_revendor_does_not_drop_externally_sourced_groups():
    """`build_snapshot` rebuilds `models` from the booted engine. Anything the
    engine has never heard of — the BitNet embedding weights have no model_type
    in Wan2GP — would be dropped on the next revendor, and the only symptom
    would be a model that stops being fetchable with no error anywhere.

    This pins the mechanism that carries them across.
    """
    carried = _refresh_module().external_groups()
    assert "bitnet_embed" in carried
    assert carried["bitnet_embed"]["files"][0]["path"].endswith(".gguf")


def test_only_groups_marked_external_are_carried_across():
    """The marker has to mean something in both directions: an engine-derived
    group carried through a revendor would go stale invisibly, since it is
    exactly the ones with `sources` that the hash guard checks."""
    carried = _refresh_module().external_groups()
    engine_derived = {
        name for name, entry in _snapshot()["models"].items()
        if entry.get("origin") != "external"
    }
    assert engine_derived, "sanity: the snapshot should have engine-derived groups"
    assert not (set(carried) & engine_derived)


def test_an_external_group_resolves_without_a_freshness_check():
    """`_snapshot_is_fresh` refuses an entry with no `sources`, on the grounds
    that it cannot be checked. That reasoning does not reach a group which was
    never derived from the engine — and if it did, the weights would be listed
    in the manifest and still unfetchable, which is the worst of both.
    """
    files = mm._engine_required_files("bitnet_embed")
    assert files is not None
    assert files[0]["path"] == "ckpts/bitnet/bitnet-embeddings-0.6b-bf16-i2_s.gguf"


def test_every_external_group_has_a_url_to_fetch_from():
    """An engine-derived group can be regenerated if its files go wrong. An
    external one is only ever what is written here, so it has to be complete."""
    for name, entry in _snapshot()["models"].items():
        if entry.get("origin") != "external":
            continue
        assert entry["files"], f"{name} has no files"
        for f in entry["files"]:
            assert f.get("url", "").startswith("https://"), f"{name}: {f} has no source"
            assert f.get("path"), f"{name}: {f} has no destination"


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="regenerating the snapshot boots the engine, which needs torch",
)
def test_snapshot_matches_a_live_regeneration():
    """The hashes only prove the inputs are unchanged; this proves the output."""
    script = mm.ROOT / "scripts" / "refresh_engine_files.py"
    spec = importlib.util.spec_from_file_location("refresh_engine_files", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fresh = json.loads(json.dumps(module.build_snapshot(), sort_keys=True))
    committed = json.loads(json.dumps(_snapshot(), sort_keys=True))
    assert fresh == committed, "run scripts/refresh_engine_files.py"


def test_unenumerable_model_is_unknown_not_ok(monkeypatch, tmp_path):
    """A list we cannot vouch for is not evidence of a complete install.

    The remote R2 manifest carries no `files_exhaustive` flag, so its entries
    default to False. Reading "every declared file is present" as "installed"
    there is exactly the mistake that shipped: the declaration was short.
    """
    root = _fake_engine(monkeypatch, tmp_path)
    files = [{"path": "ckpts/one.safetensors", "url": "https://example.invalid/one"}]
    (root / "ckpts").mkdir(parents=True)
    (root / "ckpts" / "one.safetensors").write_bytes(b"x")

    assert mm.check_model_status(_model(files, exhaustive=True)) == "ok"
    assert mm.check_model_status(_model(files, exhaustive=False)) == "unknown"


class TestStaleSnapshotFailsClosed:
    """Dropping an alias is recoverable; advertising a missing one is not.

    A dropped alias costs this worker some jobs — loudly, and another worker
    takes them. An advertised alias with no weights costs the client a job that
    stalls for the whole timeout, inside a job it has already been billed for.
    So per-alias uncertainty drops the alias.
    """

    @staticmethod
    def _use_builtin_manifest(monkeypatch, tmp_path):
        """Pin `load_manifest` to the generated entries.

        Left alone it reaches for the R2 manifest over the network, so the test
        would be asserting against whatever that bucket happens to hold.
        """
        monkeypatch.setattr(mm, "REMOTE_MANIFEST_URL", "")
        monkeypatch.setattr(mm, "MANIFEST_FILE", tmp_path / "absent.json")

    @pytest.mark.needs_engine_tree
    def test_stale_snapshot_drops_the_alias(self, monkeypatch, tmp_path):
        import runtimes.wan2gp_runtime as rt

        self._use_builtin_manifest(monkeypatch, tmp_path)
        monkeypatch.setattr(mm, "_engine_required_files", lambda _mt: None)
        monkeypatch.delenv("NAL_NET_ADVERTISE_UNVERIFIED", raising=False)
        installed = rt._installed_aliases()

        assert installed is not None, "one stale entry must not blind the whole worker"
        assert "t2v" not in installed
        assert "ltx2.5" not in installed

    def test_missing_catalog_module_still_advertises_everything(self, monkeypatch):
        """A worker that cannot introspect its disk must stay on the network."""
        import sys

        import runtimes.wan2gp_runtime as rt

        monkeypatch.setitem(sys.modules, "model_manager", None)
        assert rt._installed_aliases() is None

    @pytest.mark.needs_engine_tree
    def test_escape_hatch_reopens_the_unverified_alias(self, monkeypatch, tmp_path):
        import runtimes.wan2gp_runtime as rt

        self._use_builtin_manifest(monkeypatch, tmp_path)
        monkeypatch.setattr(mm, "_engine_required_files", lambda _mt: None)
        monkeypatch.setenv("NAL_NET_ADVERTISE_UNVERIFIED", "1")
        installed = rt._installed_aliases()

        assert installed is not None
        assert "t2v" in installed


@pytest.mark.needs_engine_tree
def test_t2i_weights_gate_uses_the_exhaustive_list():
    """z-image's text encoder lives at `ckpts/Qwen3/`, which is not on disk.

    `_weights_on_disk` used `_engine_urls`, which sees only the transformer, so
    the gate said True and `z-image-turbo` / `z-image-control` / `z-image-base`
    were advertised — the first image job then cold-downloads about 9 GB.
    """
    import runtimes.t2i_runtime as t2i

    qwen3 = mm.ENGINE_DIR / "ckpts" / "Qwen3" / "qwen3_quanto_bf16_int8.safetensors"
    if qwen3.is_file():
        pytest.skip("the Qwen3 text encoder is installed on this machine")
    assert t2i._weights_on_disk("z_image") is False


class TestBuildChoiceMatchesTheCard:
    """`_pick_main_url` picks one build out of a model_type's `URLs`, and NVFP4
    was first in that preference unconditionally.

    NVFP4 needs a Blackwell card (compute capability 10.0+). Choosing it on an
    older GPU downloads weights that GPU will refuse to load — the same class of
    failure as advertising a model whose files are missing, only it surfaces
    hours later and after the bandwidth is spent.
    """

    @staticmethod
    def _card(monkeypatch, *, blackwell: bool) -> None:
        mm._gpu_profile.cache_clear()
        monkeypatch.setattr(mm, "_gpu_profile", lambda: (24.0, blackwell))

    def test_an_older_card_is_given_the_build_it_can_run(self, monkeypatch):
        self._card(monkeypatch, blackwell=False)
        urls = [
            "https://example/model_quanto_bf16_int8.safetensors",
            "https://example/model_nvfp4.safetensors",
        ]
        assert mm._pick_main_url(urls) == [urls[0]]

    def test_a_blackwell_card_still_prefers_nvfp4(self, monkeypatch):
        self._card(monkeypatch, blackwell=True)
        urls = [
            "https://example/model_quanto_bf16_int8.safetensors",
            "https://example/model_nvfp4.safetensors",
        ]
        assert mm._pick_main_url(urls) == [urls[1]]

    def test_an_unmarked_build_is_preferred_over_an_unrunnable_one(self, monkeypatch):
        """No quantisation marker matches, so the old code took `urls[0]`. If
        `urls[0]` is the NVFP4 build, that is the one URL this card cannot use."""
        self._card(monkeypatch, blackwell=False)
        urls = [
            "https://example/model_nvfp4.safetensors",
            "https://example/model.safetensors",
        ]
        assert mm._pick_main_url(urls) == [urls[1]]

    def test_nvfp4_only_still_yields_a_download(self, monkeypatch):
        """"Download nothing" is not an answer the panel can act on, and the
        entry carries the Blackwell warning in its description already."""
        self._card(monkeypatch, blackwell=False)
        urls = [
            "https://example/a_nvfp4.safetensors",
            "https://example/b_nvfp4.safetensors",
        ]
        assert mm._pick_main_url(urls) == [urls[0]]

    @pytest.mark.needs_engine_tree
    def test_no_shipped_model_type_actually_mixes_the_two(self):
        """Pins the claim in the comment above `_PREFERRED_BUILD_MARKERS`: the
        gate changes no download today because upstream ships NVFP4 as separate
        model_types (`i2v_nvfp4`, `ltx2_19B_nvfp4`), whose Blackwell requirement
        `_default_video_alias` already honours.

        When this fails, the gate above stopped being theoretical — which is the
        point of having written it.
        """
        mixed = []
        for path in sorted((mm.ENGINE_DIR / "defaults").glob("*.json")):
            try:
                model = json.loads(path.read_text(encoding="utf-8")).get("model") or {}
            except (OSError, ValueError):
                continue
            urls = model.get("URLs")
            if not isinstance(urls, list) or len(urls) < 2:
                continue
            if any("_nvfp4" in u for u in urls) and not all("_nvfp4" in u for u in urls):
                mixed.append(path.stem)
        assert mixed == []

    def test_the_card_is_probed_once_not_once_per_model(self, monkeypatch):
        """`nvidia-smi` with a ten-second timeout, now asked from inside a loop
        over every model_type. Without the cache that is forty-odd subprocesses
        to answer a question whose answer cannot change inside one process.

        The spawn now lives in `worker_agent.gpu`, which is what this patches;
        `model_manager` no longer shells out to anything. One spawn, not two:
        a machine that cannot run `nvidia-smi` at all is not retried.
        """
        from worker_agent import gpu as gpu_mod

        calls = []

        def _fake_run(*args, **kwargs):
            calls.append(args)
            raise OSError("no nvidia-smi here")

        mm._gpu_profile.cache_clear()
        # `gpu` caches too, and its cache is process-wide: a test file that ran
        # earlier and probed a card leaves this one counting ZERO spawns, which
        # reads as "the cache works" and is actually "we never asked". Ordering
        # is not hypothetical here -- the suite runs under pytest-randomly.
        gpu_mod.reset_probe_cache()
        monkeypatch.setattr(gpu_mod.subprocess, "run", _fake_run)
        for _ in range(5):
            assert mm._gpu_profile() == (0.0, False)
        assert len(calls) == 1
        mm._gpu_profile.cache_clear()


class TestTheRemoteManifestIsNotAnAuthority:
    """`load_manifest` fetched `https://models.nal.digital/manifest.json` and,
    if it answered, used it *instead of* everything local.

    The URL 403s today, so none of this has bitten yet. Both halves would have:
    a remote entry is believed about `files_exhaustive`, which is a fact about
    this checkout's engine that no bucket can know; and a remote list displaces
    the engine-derived video entries wholesale, which turns one stale file into
    a fleet-wide "advertise no video at all".
    """

    @staticmethod
    def _remote(monkeypatch, models: list[dict]) -> None:
        payload = json.dumps({"models": models}).encode("utf-8")

        class _Response:
            def read(self):
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(mm.urllib.request, "urlopen", lambda *a, **k: _Response())

    def test_a_remote_claim_of_exhaustive_is_not_believed(self, monkeypatch):
        self._remote(
            monkeypatch,
            [
                {
                    "id": "brand-new-model",
                    "name": "Brand New",
                    "files_exhaustive": True,
                    "files": [{"path": "ckpts/new.safetensors", "url": "https://x/new"}],
                }
            ],
        )
        monkeypatch.setattr(mm, "MANIFEST_FILE", Path("does-not-exist.json"))

        entry = next(m for m in mm.load_manifest() if m.id == "brand-new-model")
        assert entry.files_exhaustive is False

    def test_a_remote_manifest_still_adds_models(self, monkeypatch):
        """The point of having one: ship a model without shipping a worker."""
        self._remote(monkeypatch, [{"id": "brand-new-model", "name": "Brand New"}])
        monkeypatch.setattr(mm, "MANIFEST_FILE", Path("does-not-exist.json"))

        assert any(m.id == "brand-new-model" for m in mm.load_manifest())

    def test_it_cannot_displace_what_the_engine_enumerated_here(self, monkeypatch):
        """One stale bucket file used to take every worker off video work."""
        # Establish the baseline offline too. Otherwise this one line reaches
        # models.nal.digital for real, and the test's result depends on what a
        # bucket answered.
        self._remote(monkeypatch, [])
        monkeypatch.setattr(mm, "MANIFEST_FILE", Path("does-not-exist.json"))
        engine_side = [m for m in mm.load_manifest() if m.files_exhaustive]
        assert engine_side, "nothing was exhaustive to begin with — test proves nothing"
        target = engine_side[0]

        self._remote(
            monkeypatch,
            [{"id": target.id, "name": "stale", "files": [], "size_bytes": 1}],
        )
        monkeypatch.setattr(mm, "MANIFEST_FILE", Path("does-not-exist.json"))

        after = next(m for m in mm.load_manifest() if m.id == target.id)
        assert after.files_exhaustive is True
        assert after.files == target.files
        assert after.name == target.name

    def test_an_unreachable_manifest_is_a_normal_offline_case(self, monkeypatch):
        """It 403s right now, and a worker with no internet must still enumerate."""

        def _boom(*a, **k):
            raise OSError("403")

        monkeypatch.setattr(mm.urllib.request, "urlopen", _boom)
        monkeypatch.setattr(mm, "MANIFEST_FILE", Path("does-not-exist.json"))

        assert mm.load_manifest(), "an offline worker got an empty catalog"
