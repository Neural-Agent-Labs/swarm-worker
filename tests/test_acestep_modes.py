"""Mode -> ACE-Step 1.5 task_type mapping (no model load)."""
import sys
import types
from unittest.mock import MagicMock

import pytest


def _install_fake_acestep():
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


@pytest.mark.parametrize("mode,task", [
    ("text2music", "text2music"),
    ("audio2audio", "cover"),
    ("edit", "cover"),
    ("repaint", "repaint"),
    ("retake", "text2music"),
])
def test_mode_maps_to_task_type(mode, task):
    _install_fake_acestep()
    sys.modules.pop("services.pipeline_v15", None)
    from services import pipeline_v15
    params, _ = pipeline_v15._build_generation_params(
        {"caption": "x", "mode": mode, "src_audio_path": "/a.wav"})
    assert params["task_type"] == task
