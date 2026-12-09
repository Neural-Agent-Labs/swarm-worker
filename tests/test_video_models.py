"""The curated video model catalog and how the wan2gp runtime uses it.

These tests guard a wire contract, not an implementation detail. nal-net keys
its Redis job queue on the `model` string a client submits, and this worker
advertises `video_models.aliases()` as its `available_models`; the hub only
routes a job to a worker that declared that exact string. So an alias rename is
a breaking change for every job already queued under the old name, and an alias
whose `model_type` does not exist in the engine is a job that dequeues and then
fails on the GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services import video_models
from runtimes.wan2gp_runtime import ENGINE_DIR, Wan2GPAdapter

DEFAULTS_DIR = ENGINE_DIR / "defaults"


def test_aliases_are_unique():
    aliases = video_models.aliases()
    assert len(aliases) == len(set(aliases))


def test_generic_aliases_are_first_and_present():
    """`t2v` / `i2v` predate this catalog.

    studioagent has submitted them since before the table existed
    (`s04b_video_generation.py`: `self.config.model_type or "t2v"`), so jobs are
    already queued under those strings. Dropping or reordering them silently
    strands that work.
    """
    assert video_models.aliases()[:2] == ["t2v", "i2v"]


@pytest.mark.parametrize("spec", video_models.all_specs(), ids=lambda s: s.alias)
def test_every_alias_resolves_to_a_real_engine_config(spec):
    """`model_type` must name an actual `Wan2GP/defaults/<stem>.json`.

    A typo here is invisible until a job has already been dequeued, charged to
    the queue and handed to the GPU.
    """
    if not DEFAULTS_DIR.is_dir():
        pytest.skip(f"vendored engine tree not present at {DEFAULTS_DIR}")
    assert (DEFAULTS_DIR / f"{spec.model_type}.json").is_file(), (
        f"alias {spec.alias!r} -> model_type {spec.model_type!r} has no config"
    )


@pytest.mark.parametrize("spec", video_models.all_specs(), ids=lambda s: s.alias)
def test_audio_capable_flag_matches_the_engine_config(spec):
    """`supports_audio_output` is published to clients, so it must not drift.

    LTX-2.5 and MiniMax H3 generate a synchronized soundtrack; the older LTX-2
    distilled default does not. The signal we can check without a loaded engine
    is the upstream description, which states it explicitly.
    """
    if not DEFAULTS_DIR.is_dir():
        pytest.skip(f"vendored engine tree not present at {DEFAULTS_DIR}")
    cfg = json.loads((DEFAULTS_DIR / f"{spec.model_type}.json").read_text(encoding="utf-8"))
    description = cfg.get("model", {}).get("description", "").lower()
    mentions_audio = any(
        token in description for token in ("sound", "audio", "soundtrack")
    )
    assert spec.supports_audio_output == mentions_audio, (
        f"{spec.alias}: supports_audio_output={spec.supports_audio_output} but the "
        f"engine description {'does' if mentions_audio else 'does not'} mention audio"
    )


def test_nvfp4_aliases_are_flagged_as_blackwell_only():
    """An NVFP4 checkpoint is the SMALLEST file but the LEAST portable.

    Wan2GP gates the format on compute capability >= 10.0 (`shared/qtypes/
    nvfp4.py`), i.e. Blackwell. Treating "smaller weights" as "runs on a smaller
    card" is exactly backwards here, so the flag has to track the filename.
    """
    for spec in video_models.all_specs():
        assert spec.requires_blackwell == ("nvfp4" in spec.model_type), spec.alias


def test_nvfp4_alias_is_not_advertised_without_blackwell(monkeypatch):
    """A non-Blackwell worker must not claim the NVFP4 alias.

    If it did, the hub would route those jobs to it and every one would fail —
    the worker cannot execute the format at all, so this is not a "slow but
    works" case the VRAM preflight could rescue.
    """
    import runtimes.wan2gp_runtime as rt

    # Pin the disk so this test measures the Blackwell gate alone — advertising
    # is also gated on the weights being present, which they are not on CI.
    monkeypatch.setattr(rt, "_installed_aliases", lambda: {"ltx2.5", "ltx2.5-nvfp4"})
    adapter = Wan2GPAdapter()
    monkeypatch.setattr(adapter, "_supports_nvfp4", lambda: False)
    caps = adapter.capabilities()
    assert "ltx2.5-nvfp4" not in caps
    assert "ltx2.5" in caps, "only the NVFP4 variant is gated, not LTX-2.5 itself"

    monkeypatch.setattr(adapter, "_supports_nvfp4", lambda: True)
    assert "ltx2.5-nvfp4" in adapter.capabilities()


def test_photo_lab_capabilities_are_not_claimed():
    """The runtime does NOT serve photo-lab work, so it must not claim it.

    This test used to assert the opposite. `submit()` ignores `job_type` and
    posts everything to /api/generate, while the engine serves enhance, segment,
    inpaint and vision from separate routers — so an enhance job answered here
    came back as a video, and the hub billed it as `gpu.enhance`. Advertising
    them made the hub route jobs into that hole.
    """
    adapter = Wan2GPAdapter()
    caps = adapter.capabilities()
    for cap in ("enhance", "segment", "inpaint", "vision"):
        assert cap not in caps


@pytest.mark.asyncio
async def test_required_vram_gb_returns_none_for_unknown_models():
    """The preflight must fail OPEN.

    `worker_agent.agent` declines and re-queues a job when this returns a value
    above the GPU's VRAM. Returning a number for something we do not actually
    know about would bounce jobs around the pool until `max_declines` fails them.
    """
    adapter = Wan2GPAdapter()
    assert await adapter.required_vram_gb("enhance") is None
    assert await adapter.required_vram_gb("not-a-model") is None


@pytest.mark.asyncio
async def test_required_vram_gb_adds_headroom():
    adapter = Wan2GPAdapter()
    from runtimes import wan2gp_runtime

    need = await adapter.required_vram_gb("ltx2.5")
    spec = video_models.resolve("ltx2.5")
    assert need == pytest.approx(spec.min_vram_gb + wan2gp_runtime.VRAM_HEADROOM_GB)


@pytest.mark.asyncio
async def test_submit_resolves_the_alias_to_an_engine_model_type(monkeypatch):
    """The whole point of the catalog: the client's choice must reach the engine.

    Before this, every video job ran on whatever `NAL_NET_VIDEO_MODEL_TYPE` or
    the engine default happened to be — a client asking for LTX-2.5 silently got
    LTX-2 19B and was billed at the same rate.
    """
    monkeypatch.delenv("NAL_NET_VIDEO_MODEL_TYPE", raising=False)
    captured = {}

    class _FakeResponse:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"id": "job-1"}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, _path, json=None):
            captured.update(json or {})
            return _FakeResponse()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    adapter = Wan2GPAdapter()
    await adapter.submit("video_gen", {"prompt": "a cat", "model": "ltx2.5"})
    assert captured["model_type"] == "ltx2_25_22B_distilled"


@pytest.mark.asyncio
async def test_env_pin_outranks_the_job_alias(monkeypatch):
    """A specialised worker stays specialised.

    An operator pinning `NAL_NET_VIDEO_MODEL_TYPE` is keeping one checkpoint warm
    in VRAM; honouring a per-job alias over it would evict and reload the model
    on every job, which is the exact thrash the pin exists to prevent. The
    worker should instead not advertise aliases it will not honour — see the
    follow-up note in docs/REVENDOR_2026-08-17-v12.53.md.
    """
    monkeypatch.setenv("NAL_NET_VIDEO_MODEL_TYPE", "ltx2_distilled_gguf_q4_k_m")
    captured = {}

    class _FakeResponse:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"id": "job-1"}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, _path, json=None):
            captured.update(json or {})
            return _FakeResponse()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    adapter = Wan2GPAdapter()
    await adapter.submit("video_gen", {"prompt": "a cat", "model": "ltx2.5"})
    assert captured["model_type"] == "ltx2_distilled_gguf_q4_k_m"


def test_curated_manifest_covers_every_advertised_alias():
    """`worker-models.curated.json` is what an operator actually downloads.

    An alias advertised to the hub whose weights are not in the manifest means
    the worker takes the job and then blocks on a multi-GB cold download inside
    the job timeout.
    """
    manifest_path = Path(__file__).resolve().parent.parent / "worker-models.curated.json"
    if not manifest_path.is_file():
        pytest.skip("curated manifest not present")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    covered = json.dumps(manifest)
    missing = [
        s.alias
        for s in video_models.all_specs()
        if s.model_type not in covered and s.alias not in covered
    ]
    assert not missing, (
        f"aliases advertised but absent from worker-models.curated.json: {missing}"
    )
