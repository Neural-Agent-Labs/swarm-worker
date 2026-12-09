"""Tests for the ACE-Step 1.5 runtime adapter (mocked via respx)."""
from pathlib import Path

import httpx
import pytest
import respx

from runtimes.ace_step_runtime import ACEStepAdapter


def test_passthrough_keys_cover_v15_params():
    keys = set(ACEStepAdapter._PASSTHROUGH_KEYS)
    for k in ("mode", "bpm", "keyscale", "instrumental", "inference_steps",
              "guidance_scale", "src_audio_path", "ref_audio_input",
              "ref_audio_strength", "repaint_start", "repaint_end"):
        assert k in keys, f"missing passthrough key: {k}"


def test_capabilities_includes_music_and_model():
    caps = ACEStepAdapter().capabilities()
    assert "music" in caps
    assert "acestep-v15-xl-turbo" in caps


def test_the_v1_alias_is_still_advertised_after_the_1_5_migration():
    """`ace-step-1.5` is what this worker advertised before the migration, so
    it is what anything already submitting music jobs still names in the `model`
    field. A capability is a wire contract (see `app/services/video_models.py`:
    never rename one in place, add and deprecate), and dropping this one fails
    silently in the worst way -- `find_runtime_for_model` simply returns None,
    the hub never offers the job to this worker, and nothing anywhere logs that
    a route disappeared. Retire it only once the hub is known to have stopped
    sending it.
    """
    assert "ace-step-1.5" in ACEStepAdapter().capabilities()


def test_adapter_default_url():
    assert ACEStepAdapter()._base == "http://localhost:8051"


def test_adapter_custom_url():
    assert ACEStepAdapter(base_url="http://localhost:9999/")._base \
        == "http://localhost:9999"


@pytest.mark.asyncio
@respx.mock
async def test_submit_sends_caption_and_passthrough_payload():
    route = respx.post("http://localhost:8051/generate").mock(
        return_value=httpx.Response(200, json={"job_id": "j_y"}))
    jid = await ACEStepAdapter().submit("music", {
        "caption": "calm jazz", "lyrics": "", "duration_secs": 120.0,
        "seed": 7, "bpm": 90, "instrumental": True, "mode": "text2music"})
    assert jid == "j_y"
    import json
    body = json.loads(route.calls[0].request.content)
    assert body["caption"] == "calm jazz"
    assert body["duration_secs"] == 120.0
    assert body["seed"] == 7
    assert body["bpm"] == 90
    assert body["instrumental"] is True
    assert body["mode"] == "text2music"


@pytest.mark.asyncio
@respx.mock
async def test_submit_skips_none_passthrough_keys():
    route = respx.post("http://localhost:8051/generate").mock(
        return_value=httpx.Response(200, json={"job_id": "j_n"}))
    await ACEStepAdapter().submit("music", {"caption": "x", "bpm": None,
                                            "src_audio_path": None})
    import json
    body = json.loads(route.calls[0].request.content)
    assert "bpm" not in body
    assert "src_audio_path" not in body


@pytest.mark.asyncio
@respx.mock
async def test_submit_then_status_then_result():
    respx.post("http://localhost:8051/generate").mock(
        return_value=httpx.Response(200, json={"job_id": "j_x"}))
    respx.get("http://localhost:8051/status/j_x").mock(
        return_value=httpx.Response(200, json={
            "state": "completed", "progress": 1.0,
            "output_path": "/tmp/out.ogg",
            "sidecar": {"bpm": 90.0}, "error": None,
        }))
    adapter = ACEStepAdapter()
    jid = await adapter.submit("music", {"caption": "x", "duration_secs": 60.0})
    assert jid == "j_x"
    st = await adapter.status(jid)
    assert st.state == "completed"
    assert await adapter.result_path(jid) == Path("/tmp/out.ogg")


@pytest.mark.asyncio
@respx.mock
async def test_cancel_posts_to_correct_url():
    route = respx.post("http://localhost:8051/cancel/j_x").mock(
        return_value=httpx.Response(200))
    await ACEStepAdapter().cancel("j_x")
    assert route.called


def test_is_installed_returns_bool():
    from runtimes.ace_step_runtime import is_installed
    assert isinstance(is_installed(), bool)


def test_create_ace_step_runtime_structure():
    from runtimes.ace_step_runtime import create_ace_step_runtime
    from runtimes.registry import RuntimeInfo
    info = create_ace_step_runtime()
    assert isinstance(info, RuntimeInfo)
    assert info.id == "ace_step"
    assert info.category == "inference"
    assert "ace" in info.name.lower()
