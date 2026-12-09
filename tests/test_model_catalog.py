"""The panel's download catalog must agree with the engine and with the GPU.

Three separate defects motivated these tests, all found by installing the
worker on a second machine:

1. The catalog was hand-written and had drifted. The one model marked
   `required` pointed at `hf://Lightricks/LTX-Video-0.9.7-distilled` and
   unpacked under `models/ltx2/...`, while Wan2GP loads checkpoints from
   `ckpts/` and wanted Kijai's LTX-2 GGUF. Every install spent 4.2 GB on
   weights the engine never opens.
2. `required` was a fixed flag, so a card that cannot run the model was still
   told to download it — and the best model a card *could* run was hidden.
3. `min_vram_gb` is a card class ("needs a 16 GB card") but was compared
   against `vram_mb / 1024`, which is 15.93 for a 16 GB card. Every card
   failed its own class.
"""

from __future__ import annotations

import pytest

import model_manager as mm
from app.services import video_models


@pytest.mark.needs_engine_tree
def test_video_entries_are_generated_for_every_advertised_alias():
    """The download list and the capability list come from one table.

    `runtimes/wan2gp_runtime.py` advertises `video_models` aliases to nal-net,
    and the hub routes on that string. A model the worker advertises but has no
    way to download is a job it will accept and stall on.
    """
    entries = mm._video_model_entries()
    listed_types = {
        video_models.model_type_for(e["id"])
        for e in entries
        if video_models.model_type_for(e["id"])
    }

    # Stated per CHECKPOINT, not per alias. `t2v`, `i2v` and `ltx2.5` are three
    # names for one file since t2v was moved off LTX-2 (2026-09-06), and this
    # used to assert one entry per alias with `i2v` subtracted by hand -- a
    # shape that quietly encoded "exactly two aliases may share a checkpoint".
    # What actually matters is that nothing the runtime advertises is
    # undownloadable, and that is a statement about files.
    for spec in video_models.all_specs():
        assert spec.model_type in listed_types, (
            f"{spec.alias} is advertised but no catalog entry downloads "
            f"{spec.model_type}; the hub would route jobs the worker stalls on"
        )

    # And the entry representing a shared checkpoint must be one the download
    # preference can name, or `required` is False everywhere and the worker is
    # told to fetch nothing at all.
    ids = {e["id"] for e in entries}
    preferred = [a for a in video_models.DEFAULT_DOWNLOAD_PREFERENCE if a in ids]
    assert preferred, (
        f"no entry is named by DEFAULT_DOWNLOAD_PREFERENCE "
        f"{video_models.DEFAULT_DOWNLOAD_PREFERENCE}; entries are {sorted(ids)}"
    )


def test_files_resolve_to_the_engine_checkpoint_directory():
    """Downloads must land where Wan2GP looks, or they are fetched twice."""
    for entry in mm._video_model_entries():
        assert entry["files"], f"{entry['id']} has no files"
        for f in entry["files"]:
            assert f["path"].startswith("ckpts/"), f"{entry['id']} -> {f['path']}"
            assert f["url"].startswith("http"), f"{entry['id']} -> {f['url']}"


@pytest.mark.needs_engine_tree
def test_ltx25_matches_the_curated_manifest():
    """Independent check of the URL resolver against the hand-audited set.

    `worker-models.curated.json` lists LTX-2.5's transformer builds from a
    separate audit; if the resolver walked `preload_URLs` wrongly (e.g. by
    treating a model_type reference as that model's main `URLs`) it would pull
    an extra, unquantised copy of the transformer and this would catch it.

    The audit only ever covered the transformer, which is exactly why the
    catalog entry must be *longer* than it: the text encoder is declared by the
    handler, never by `defaults/*.json`, and leaving it out is what let a worker
    accept a job it then cold-downloaded 13.2 GB inside.
    """
    builds = {
        mm._engine_local_path(u) for u in mm._engine_urls("ltx2_25_22B_distilled")
    }
    assert builds == {
        "ckpts/ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
        "ckpts/ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors",
    }

    entry = next(e for e in mm._video_model_entries() if e["id"] == "ltx2.5")
    paths = {f["path"] for f in entry["files"]}
    assert builds <= paths
    assert "ckpts/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors" in paths


@pytest.mark.needs_engine_tree
def test_one_build_per_model_not_both_precisions():
    """A model_type offering bf16 *and* int8 must download one, not both."""
    entry = next(e for e in mm._video_model_entries() if e["id"] == "ltx2.5")
    mains = [f for f in entry["files"] if "diffusion_model" in f["path"]]
    assert len(mains) == 1, mains


class TestRequiredModelFollowsTheCard:
    """`required` is resolved per GPU, and a card must satisfy its own class."""

    specs = tuple(video_models.all_specs())
    preference = video_models.DEFAULT_DOWNLOAD_PREFERENCE

    def _pick(self, vram_gb: float, blackwell: bool) -> str | None:
        return mm._default_video_alias(self.specs, self.preference, vram_gb, blackwell)

    def test_blackwell_16gb_gets_ltx25(self):
        """The NVFP4 build is the whole reason a 16 GB Blackwell card is useful
        for LTX-2.5 — it must not be passed over for the older default."""
        assert self._pick(16, True) == "ltx2.5-nvfp4"

    def test_non_blackwell_16gb_gets_int4_not_nvfp4(self):
        """NVFP4 does not merely run slowly below Blackwell — it does not run.

        This expected `t2v` while `t2v` meant LTX-2 19B GGUF, and briefly
        expected None: retiring LTX-2 left this card class with no video model,
        because `DeepBeepMeep/LTX-2` — the repo the engine's own configs point
        at — publishes 2.5 only as bf16, int8 (a 24 GB class) and NVFP4
        (Blackwell only).

        That was the wrong conclusion from the right repository. The wider Hub
        carries plenty of 2.5 quantisations, and one of them is native to this
        engine rather than to ComfyUI: `tsolful/LTX_2.5_INT4_W4A8_ConvRot`, an
        asymmetric W4A8 INT4 build at 14.4 GB, which `shared/qtypes/asym_w4a8_int8.py`
        detects from the tensors themselves. So the fallback is a current
        checkpoint after all, and no card class has to go back to LTX-2.
        """
        assert self._pick(16, False) == "ltx2.5-int4"

    def test_a_blackwell_card_still_prefers_nvfp4_over_int4(self):
        """The control on the entry above.

        Adding a build that fits everywhere is exactly how a fallback quietly
        becomes the default. INT4 is last in the preference list on purpose:
        4-bit is what you run when nothing better fits, not when something does.
        """
        assert self._pick(16, True) == "ltx2.5-nvfp4"
        assert self._pick(24, True) == "ltx2.5"

    def test_24gb_prefers_the_int8_build_over_the_4bit_one(self):
        assert self._pick(24, True) == "ltx2.5"

    def test_small_card_is_told_to_download_nothing(self):
        """Better no required model than a 13 GB download it will decline."""
        assert self._pick(8, False) is None

    def test_specialists_are_never_the_default(self):
        """`wan-animate2` needs a control video and `minimax-h3` a reference
        image; neither is a general text-to-video default, and the largest
        checkpoint that fits happens to be one of them."""
        for vram, blackwell in ((16, True), (24, True), (48, True)):
            assert self._pick(vram, blackwell) not in {"wan-animate2", "minimax-h3"}


def test_nominal_card_size_is_not_the_raw_quotient():
    """16311 MiB is a 16 GB card. Reading it as 15.93 put every model out of
    reach of the card class it was written for."""
    assert mm._nominal_vram_gb(16311) == 16
    assert mm._nominal_vram_gb(8192) == 8
    assert mm._nominal_vram_gb(24564) == 24
    assert mm._nominal_vram_gb(0) == 0


@pytest.mark.needs_engine_tree
def test_partial_download_is_not_reported_as_installed():
    """`.part` is the in-flight name; the panel said "required model installed"
    while the progress bar was still moving."""
    entry = next(e for e in mm._video_model_entries() if e["id"] == "ltx2.5")
    model = mm.ModelDef(
        id=entry["id"],
        name=entry["name"],
        category=entry["category"],
        files=entry["files"],
        files_exhaustive=entry["files_exhaustive"],
    )
    base = mm.RUNTIME_DIRS["wan2gp"]
    paths = [base / f["path"] for f in model.files]
    created: list = []
    try:
        for p in paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            part = p.with_suffix(p.suffix + ".part")
            if p.exists() or part.exists():
                return  # a real download is present; don't disturb it
            part.write_bytes(b"x")
            created.append(part)
        assert mm.check_model_status(model) == "partial"
    finally:
        for p in created:
            p.unlink(missing_ok=True)


def test_directory_entries_declare_kind_dir():
    """A directory never satisfies a file entry, and the kind must be declared.

    Inferring it from the path does not work: `Path("ace-step-v1-3.5b").suffix`
    is `".5b"`, so a suffix test calls the one bare-name directory in the
    catalog a file. Every hand-written entry unpacks a repo or a tarball into a
    folder; every generated video entry is a single `ckpts/<basename>` file.
    """
    for model in mm.DEFAULT_MODELS:
        for f in model["files"]:
            url = f.get("url", "")
            if url.startswith("hf://") or url.endswith(".tar"):
                assert f.get("kind") == "dir", f"{model['id']} -> {f['path']}"

    for entry in mm._video_model_entries():
        for f in entry["files"]:
            assert f.get("kind", "file") != "dir", f"{entry['id']} -> {f['path']}"


def test_unservable_capabilities_are_not_advertised():
    """`submit()` posts every job to /api/generate, so advertising `enhance`
    (a separate engine router) meant answering an upscale with a video -- billed
    as `gpu.enhance`. Nothing may be advertised without a submit branch."""
    import runtimes.wan2gp_runtime as rt

    assert rt._NON_MODEL_CAPABILITIES == ()


class TestAdvertisementFollowsTheDisk:
    """A worker must not offer a model whose weights it has not fetched.

    nal-net routes on the alias, so advertising an un-fetched one wins a job the
    worker then spends the entire job timeout cold-downloading 11-18 GB for. The
    client sees an accepted job that never progresses, which is strictly worse
    than the job going to a worker that has the weights.
    """

    def test_unknowable_disk_advertises_everything(self, monkeypatch):
        """A worker that cannot introspect its disk stays on the network."""
        import runtimes.wan2gp_runtime as rt

        monkeypatch.setattr(rt, "_installed_aliases", lambda: None)
        adapter = rt.Wan2GPAdapter.__new__(rt.Wan2GPAdapter)
        monkeypatch.setattr(adapter, "_supports_nvfp4", lambda: True, raising=False)
        caps = rt.Wan2GPAdapter.capabilities(adapter)
        assert "ltx2.5" in caps and "minimax-h3" in caps

    def test_only_installed_aliases_are_offered(self, monkeypatch):
        import runtimes.wan2gp_runtime as rt

        monkeypatch.setattr(rt, "_installed_aliases", lambda: {"ltx2.5-nvfp4"})
        adapter = rt.Wan2GPAdapter.__new__(rt.Wan2GPAdapter)
        monkeypatch.setattr(adapter, "_supports_nvfp4", lambda: True, raising=False)
        caps = rt.Wan2GPAdapter.capabilities(adapter)
        assert "ltx2.5-nvfp4" in caps
        assert "ltx2.5" not in caps
        assert "minimax-h3" not in caps

    def test_nvfp4_still_gated_on_blackwell_even_when_present(self, monkeypatch):
        """Having the file is not permission to run it: below compute 10.0 the
        format does not execute at all."""
        import runtimes.wan2gp_runtime as rt

        monkeypatch.setattr(rt, "_installed_aliases", lambda: {"ltx2.5-nvfp4", "t2v", "i2v"})
        adapter = rt.Wan2GPAdapter.__new__(rt.Wan2GPAdapter)
        monkeypatch.setattr(adapter, "_supports_nvfp4", lambda: False, raising=False)
        caps = rt.Wan2GPAdapter.capabilities(adapter)
        assert "ltx2.5-nvfp4" not in caps
        assert "t2v" in caps


class TestImagePathAdvertisement:
    """Same rule on the image path, which is the one studioagent actually uses.

    `image_gen` has a cloud fallback (nal-media -> Runware), but the hub only
    dispatches to it when NO worker advertises the model. A worker with no image
    weights that still claimed `image_gen` therefore did more than fail the job
    — it suppressed the fallback that would have served it.
    """

    def _runtime(self, monkeypatch, *, running: bool, fitting: list[str]):
        import runtimes.t2i_runtime as t2i

        monkeypatch.setattr(t2i, "is_installed", lambda: True)
        monkeypatch.setattr(t2i, "is_service_running", lambda port=None: running)
        monkeypatch.setattr(t2i, "_fitting_model_aliases", lambda port, vram: list(fitting))
        return t2i.create_t2i_runtime()

    def test_no_models_means_no_image_capabilities(self, monkeypatch):
        info = self._runtime(monkeypatch, running=True, fitting=[])
        assert info.capabilities == []

    def test_service_down_means_no_image_capabilities(self, monkeypatch):
        info = self._runtime(monkeypatch, running=False, fitting=["z-image-turbo"])
        assert info.capabilities == []

    def test_a_real_model_brings_the_coarse_classes_with_it(self, monkeypatch):
        info = self._runtime(monkeypatch, running=True, fitting=["z-image-turbo"])
        assert "z-image-turbo" in info.capabilities
        assert "image_gen" in info.capabilities
        assert "image_edit" in info.capabilities


class TestImageWeightsGate:
    """An image alias is only advertised when its checkpoint is on disk.

    Measured 2026-08-22: a fresh worker advertised `z-image-turbo` with nothing
    fetched, the hub routed an image job to it in under a second, and the engine
    spent the job downloading 4.4 GB. `_fitting_model_aliases` filtered on VRAM
    alone; the video path had this gate and the image path did not.
    """

    def _aliases(self, monkeypatch, models, present):
        import runtimes.t2i_runtime as t2i

        class _Resp:
            @staticmethod
            def raise_for_status():
                return None

            @staticmethod
            def json():
                return {"models": models}

        class _Client:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get(self, url):
                return _Resp()

        import httpx

        monkeypatch.setattr(httpx, "Client", _Client)
        monkeypatch.setattr(t2i, "_weights_on_disk", lambda mt: present.get(mt))
        return t2i._fitting_model_aliases(8050, 16384)

    def test_alias_without_weights_is_dropped(self, monkeypatch):
        models = [
            {"alias": "z-image-turbo", "model_type": "z_image", "vram_gb": 13},
            {"alias": "flux-schnell", "model_type": "flux_schnell", "vram_gb": 12},
        ]
        got = self._aliases(monkeypatch, models, {"z_image": True, "flux_schnell": False})
        assert got == ["z-image-turbo"]

    def test_unknowable_weights_still_advertise(self, monkeypatch):
        """A worker that cannot read its own disk must not vanish from the network."""
        models = [{"alias": "z-image-turbo", "model_type": "z_image", "vram_gb": 13}]
        got = self._aliases(monkeypatch, models, {"z_image": None})
        assert got == ["z-image-turbo"]

    def test_vram_still_filters_before_the_disk_check(self, monkeypatch):
        models = [{"alias": "hidream", "model_type": "hidream_i1", "vram_gb": 40}]
        got = self._aliases(monkeypatch, models, {"hidream_i1": True})
        assert got == []


class TestRuntimeReadiness:
    """A worker must not call itself ready before its engine answers.

    `create_wan2gp_runtime` set `enabled=installed` -- true as soon as wgp.py is
    on disk. On a clean Windows box the first `import wgp` took 9m05s (2600
    modules, cold file cache, antivirus reading each one) while the agent
    registered at 19:52:04 and began polling -- six minutes of advertising video
    jobs it could not have rendered.
    """

    def test_engine_down_means_no_video_capabilities(self, monkeypatch):
        import runtimes.wan2gp_runtime as rt

        monkeypatch.setattr(rt, "is_installed", lambda: True)
        monkeypatch.setattr(rt, "is_service_running", lambda port=None: False)
        info = rt.create_wan2gp_runtime()
        assert info.installed is True, "the files are there; that is not the question"
        assert info.enabled is False
        assert info.capabilities == []

    def test_engine_up_enables_the_runtime(self, monkeypatch):
        import runtimes.wan2gp_runtime as rt

        monkeypatch.setattr(rt, "is_installed", lambda: True)
        monkeypatch.setattr(rt, "is_service_running", lambda port=None: True)
        monkeypatch.setattr(rt, "_installed_aliases", lambda: {"ltx2.5-nvfp4"})
        monkeypatch.setattr(rt.Wan2GPAdapter, "_supports_nvfp4", lambda self: True)
        info = rt.create_wan2gp_runtime()
        assert info.enabled is True
        assert "ltx2.5-nvfp4" in info.capabilities


class TestEngineAuth:
    """The agent must authenticate to its own engine.

    `app/middleware/auth.py` guards every non-health route and accepts either a
    Kong `X-User-ID` or a Bearer JWT it verifies with `jwt_sign_key`. The agent
    sent neither, so once the launcher started minting a real key every job died
    on 401 from localhost. Seen end to end: the hub dispatched to this worker in
    under a second and the worker failed the job 0.3s later.
    """

    def test_no_key_means_no_header(self, monkeypatch):
        from runtimes.common import engine_auth_headers

        monkeypatch.delenv("NAL_WAN2GP_JWT_SIGN_KEY", raising=False)
        assert engine_auth_headers() == {}

    def test_token_verifies_with_the_install_key_and_carries_the_owner(self, monkeypatch):
        import jwt

        from runtimes.common import engine_auth_headers

        key = "a" * 48
        monkeypatch.setenv("NAL_WAN2GP_JWT_SIGN_KEY", key)
        monkeypatch.setenv("NAL_NET_USER_ID", "87")
        headers = engine_auth_headers()
        token = headers["Authorization"].removeprefix("Bearer ")
        # Decoded the way the engine decodes it — a wrong algorithm or claim
        # name would pass a shape check here but 401 in production.
        payload = jwt.decode(token, key, algorithms=["HS256"])
        assert str(payload.get("user_id") or payload.get("sub")) == "87"

    def test_a_different_key_is_rejected(self, monkeypatch):
        import jwt
        import pytest

        from runtimes.common import engine_auth_headers

        monkeypatch.setenv("NAL_WAN2GP_JWT_SIGN_KEY", "a" * 48)
        monkeypatch.setenv("NAL_NET_USER_ID", "87")
        token = engine_auth_headers()["Authorization"].removeprefix("Bearer ")
        with pytest.raises(jwt.InvalidSignatureError):
            jwt.decode(token, "b" * 48, algorithms=["HS256"])


class TestMemoryProfile:
    """The mmgp profile has to come from the machine, not from a constant.

    The service defaults to 4 (LowRAM_LowVRAM). Measured on the second test
    machine — a 16 GB Blackwell card with 13.7 GB of system RAM — LTX-2.5 died
    with `CUDA error: out of memory` after thirteen minutes of loading: a
    14.7 GB transformer plus a 12.9 GB text encoder do not stream through that
    budget at profile 4. Profile 5 exists for exactly that machine and nothing
    was looking at the hardware to choose it.
    """

    def _pick(self, monkeypatch, ram, vram):
        import launcher

        monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
        monkeypatch.setattr(launcher, "_total_ram_gb", lambda: ram)
        monkeypatch.setattr(launcher, "_total_vram_gb", lambda: vram)
        return launcher.engine_profile()

    def test_small_ram_gets_the_most_aggressive_offload(self, monkeypatch):
        assert self._pick(monkeypatch, 13.7, 16.0) == "5"

    def test_big_ram_small_card(self, monkeypatch):
        assert self._pick(monkeypatch, 63.7, 8.0) == "2"

    def test_big_ram_big_card(self, monkeypatch):
        assert self._pick(monkeypatch, 128.0, 48.0) == "1"

    def test_modest_ram_big_card(self, monkeypatch):
        assert self._pick(monkeypatch, 32.0, 24.0) == "3"

    def test_unknown_hardware_keeps_the_old_default(self, monkeypatch):
        """nvidia-smi missing and RAM unreadable must not select an exotic
        profile on a machine we know nothing about."""
        assert self._pick(monkeypatch, 0.0, 0.0) == "4"

    def test_an_operator_can_pin_it(self, monkeypatch):
        import launcher

        monkeypatch.setenv("NAL_WAN2GP_PROFILE", "3")
        monkeypatch.setattr(launcher, "_total_ram_gb", lambda: 13.7)
        assert launcher.engine_profile() == "3"
