"""A local edit must hand the engine its picture under a key the engine keeps.

`T2IManager._build_wangp_settings` used to put the picture in `image_start`.
That is a video start frame: `wgp.py` keeps it only when `image_prompt_type`
carries "S", and sets `image_start = None` otherwise. The mask went the same
way — `image_mask` survives only when `video_prompt_type` carries "V" and "A".
No edit model sets either, so every local edit ran as text-to-image, completed,
and returned a new picture "inspired by" the prompt. The HTTP-level gates
(`test_an_edit_job_keeps_its_picture.py`) were green throughout: the picture
reached the manager and was lost one step later, in the dict handed to the
engine. That dict is what this file asserts on.

The engine's rules are written out below as `_what_the_engine_keeps`, from
`wgp.py`'s settings validation. When the vendored engine tree is present (it is
gitignored, so not on CI), the last test checks those rules against its source.

Controls: putting the picture back in `image_start`, dropping "I" from the
letters, or dropping "A" from the mask letters each fail a test here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from app.t2i.manager import _SPECS, T2IManager

EDIT_SPECS = [s for s in _SPECS if s.supports_inpaint]
ENGINE = Path(__file__).resolve().parents[1] / "Wan2GP" / "wgp.py"


def _settings(spec, *, picture: bool, mask: bool) -> dict:
    manager = T2IManager(device="cpu", stub_mode=True)
    return manager._build_wangp_settings(
        spec=spec,
        prompt="make the shirt red",
        negative_prompt="",
        width=512,
        height=512,
        num_inference_steps=4,
        guidance_scale=1.0,
        seed=7,
        reference_image=Image.new("RGB", (64, 64), (10, 20, 30)) if picture else None,
        mask=Image.new("L", (64, 64), 255) if mask else None,
    )


def _what_the_engine_keeps(settings: dict) -> dict:
    """The attachments that survive `wgp.py`'s validation of an image job."""
    video_letters = settings.get("video_prompt_type", "") or ""
    image_letters = settings.get("image_prompt_type", "") or ""
    kept = {}
    if "S" in image_letters and settings.get("image_start"):
        kept["image_start"] = settings["image_start"]
    if "I" in video_letters and settings.get("image_refs"):
        kept["image_refs"] = settings["image_refs"]
    if "V" in video_letters and settings.get("image_guide"):
        kept["image_guide"] = settings["image_guide"]
        if "A" in video_letters and "U" not in video_letters and settings.get("image_mask"):
            kept["image_mask"] = settings["image_mask"]
    return kept


def test_every_inpaint_capable_alias_is_checked():
    assert EDIT_SPECS, "no alias claims supports_inpaint — this file tests nothing"


@pytest.mark.parametrize("spec", EDIT_SPECS, ids=lambda s: s.alias)
def test_an_edit_keeps_its_picture(spec):
    settings = _settings(spec, picture=True, mask=False)
    kept = _what_the_engine_keeps(settings)

    assert "image_refs" in kept, (
        f"{spec.alias}: the picture is not in any key the engine keeps "
        f"({sorted(k for k in settings if k.startswith('image'))}) — the edit "
        f"runs as text-to-image"
    )
    (path,) = kept["image_refs"]
    assert Path(path).is_file()
    assert settings["image_mode"] == 1
    assert settings["video_prompt_type"].startswith("K"), (
        "without K the picture is a person/object reference, not the image being edited"
    )
    assert "image_start" not in settings


@pytest.mark.parametrize("spec", EDIT_SPECS, ids=lambda s: s.alias)
def test_a_masked_edit_keeps_its_picture_and_its_mask(spec):
    settings = _settings(spec, picture=True, mask=True)
    kept = _what_the_engine_keeps(settings)

    assert set(kept) == {"image_guide", "image_mask"}, (
        f"{spec.alias}: the engine keeps {sorted(kept)} of "
        f"{sorted(k for k in settings if k.startswith('image'))}"
    )
    assert settings["image_mode"] == 2
    assert Path(kept["image_guide"]).is_file()
    assert Image.open(kept["image_mask"]).mode == "L"
    assert settings["model_mode"] == 0
    assert settings["denoising_strength"] == 1.0


@pytest.mark.parametrize("spec", EDIT_SPECS, ids=lambda s: s.alias)
def test_a_mask_with_no_picture_is_refused(spec):
    with pytest.raises(ValueError, match="nothing to edit"):
        _settings(spec, picture=False, mask=True)


def test_a_generation_carries_no_edit_inputs():
    settings = _settings(_SPECS[0], picture=False, mask=False)
    assert not {k for k in settings if k.startswith("image_")}
    assert "video_prompt_type" not in settings


@pytest.mark.skipif(not ENGINE.is_file(), reason="the vendored engine tree is gitignored")
def test_the_rules_above_are_the_engines():
    source = ENGINE.read_text(encoding="utf-8", errors="replace")
    for line in (
        'if "I" in video_prompt_type:',
        "        image_refs = None",
        'if "V" in video_prompt_type:',
        'if "A" in video_prompt_type and not "U" in video_prompt_type:',
        'if "S" in image_prompt_type:',
        "        image_start = None",
    ):
        assert line in source, f"wgp.py no longer says {line.strip()!r}; re-read its validation"
