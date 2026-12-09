import sys
import types
from unittest.mock import MagicMock


def _install_fake_acestep():
    """ACE-Step 1.5 is not pip-installed in CI. Inject fakes so pipeline_v15
    imports and its translation logic can be exercised without the model."""
    handler = types.ModuleType("acestep.handler")
    handler.AceStepHandler = MagicMock
    llm = types.ModuleType("acestep.llm_inference")
    llm.LLMHandler = MagicMock
    inference = types.ModuleType("acestep.inference")
    inference.GenerationParams = lambda **kw: dict(kw)
    inference.GenerationConfig = lambda **kw: dict(kw)
    inference.generate_music = MagicMock()
    sys.modules.update({
        "acestep": types.ModuleType("acestep"),
        "acestep.handler": handler,
        "acestep.llm_inference": llm,
        "acestep.inference": inference,
    })


def _params(req: dict):
    _install_fake_acestep()
    sys.modules.pop("services.pipeline_v15", None)
    from services import pipeline_v15
    return pipeline_v15._build_generation_params(req)


def test_text2music_mode_maps_to_text2music_task():
    params, _ = _params({"caption": "jazz", "mode": "text2music"})
    assert params["task_type"] == "text2music"
    assert params["thinking"] is True


def test_audio2audio_mode_maps_to_cover_task():
    params, _ = _params({"caption": "jazz", "mode": "audio2audio",
                          "src_audio_path": "/x.wav"})
    assert params["task_type"] == "cover"
    assert params["thinking"] is False


def test_retake_mode_maps_to_text2music_task():
    params, _ = _params({"caption": "jazz", "mode": "retake"})
    assert params["task_type"] == "text2music"


def test_duration_clamped_text2music_to_480():
    # text2music drives the LM, capped at 480 s on a 16 GB tier.
    hi, _ = _params({"caption": "x", "duration_secs": 5000})
    lo, _ = _params({"caption": "x", "duration_secs": 2})
    assert hi["duration"] == 480.0
    assert lo["duration"] == 10.0


def test_duration_clamped_cover_to_600():
    # cover/repaint skip the LM -> the 600 s ceiling applies.
    hi, _ = _params({"caption": "x", "mode": "audio2audio",
                     "src_audio_path": "/a.wav", "duration_secs": 5000})
    assert hi["duration"] == 600.0


def test_bpm_clamped_30_300_and_optional():
    hi, _ = _params({"caption": "x", "bpm": 999})
    assert hi["bpm"] == 300
    none, _ = _params({"caption": "x"})
    assert none["bpm"] is None


def test_caption_and_lyrics_clamped():
    params, _ = _params({"caption": "a" * 999, "lyrics": "b" * 9999})
    assert len(params["caption"]) == 512
    assert len(params["lyrics"]) == 4096


def test_config_batch_size_is_one():
    _, config = _params({"caption": "x"})
    assert config["batch_size"] == 1
    assert config["audio_format"] == "flac"


def test_random_seed_flag_follows_negative_seed():
    _, cfg_neg = _params({"caption": "x", "seed": -1})
    assert cfg_neg["use_random_seed"] is True
    _, cfg_pos = _params({"caption": "x", "seed": 42})
    assert cfg_pos["use_random_seed"] is False


# --------------------------------------------------- the v1 -> 1.5 renames
#
# Four request fields keep the name the worker and the hub have always used
# and are handed to ACE-Step 1.5 under a DIFFERENT name. A rename is exactly
# the class of change a migration's tests exist to catch, and it is the class
# that fails silently: `GenerationParams` is a plain dataclass, so spelling
# `repaint_start` where it wants `repainting_start` does not raise -- the value
# simply never arrives, and the render succeeds at the wrong offset. The v1
# suite pinned every one of these under its old name; that file was rewritten
# and the assertions went with it.


def test_repaint_bounds_reach_the_engine_under_its_own_names():
    params, _ = _params({
        "caption": "x", "mode": "repaint", "src_audio_path": "/a.wav",
        "repaint_start": 12.5, "repaint_end": 40.0,
    })
    assert params["repainting_start"] == 12.5
    assert params["repainting_end"] == 40.0
    # The old spelling must not ALSO be present: two fields carrying one value
    # is how a half-finished rename survives review.
    assert "repaint_start" not in params
    assert "repaint_end" not in params


def test_cover_strength_reaches_the_engine_as_audio_cover_strength():
    params, _ = _params({
        "caption": "x", "mode": "audio2audio", "src_audio_path": "/a.wav",
        "ref_audio_strength": 0.25,
    })
    assert params["audio_cover_strength"] == 0.25
    assert "ref_audio_strength" not in params


def test_the_two_audio_inputs_reach_the_engine_under_their_new_names():
    params, _ = _params({
        "caption": "x", "mode": "audio2audio",
        "src_audio_path": "/src.wav", "ref_audio_input": "/ref.wav",
    })
    assert params["src_audio"] == "/src.wav"
    assert params["reference_audio"] == "/ref.wav"
    assert "src_audio_path" not in params
    assert "ref_audio_input" not in params


def test_the_plain_fields_arrive_unchanged():
    """The negative control for the four tests above.

    Without it they would all still pass if `_build_generation_params` returned
    a dict that happened to contain the new keys and nothing else useful -- and
    more practically, the clamping tests above only ever assert on values they
    force out of range, so nothing else says an ordinary request survives.
    """
    params, _ = _params({
        "caption": "lo-fi hip-hop", "lyrics": "moon over the city",
        "seed": 7, "duration_secs": 90.0, "keyscale": "C minor",
        "instrumental": True, "inference_steps": 12, "guidance_scale": 3.5,
    })
    assert params["caption"] == "lo-fi hip-hop"
    assert params["lyrics"] == "moon over the city"
    assert params["seed"] == 7
    assert params["duration"] == 90.0
    assert params["keyscale"] == "C minor"
    assert params["instrumental"] is True
    assert params["inference_steps"] == 12
    assert params["guidance_scale"] == 3.5
