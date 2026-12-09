"""What the panel is allowed to conclude from "no required model".

`required_total == 0` had three causes and the panel drew one conclusion from
all of them — "Ready to earn. Everything is set up.":

  1. every required model is present — genuinely ready;
  2. `nvidia-smi` could not be read, so `_gpu_profile` returns 0.0 GB and marks
     nothing required deliberately, rather than guessing wrong;
  3. the card is real and below every video model's floor.

Only (1) is readiness. (3) is a machine that polls forever and wins no video
job, and it is the case the README steered people into: it advertised "8GB+
VRAM (minimum for LTX-2 model)" while every video alias in the catalog declares
16 or 24. Nothing failed, nothing logged, and the operator's conclusion was
that the network had no work.

The scoping matters as much as the fix. An 8 GB card is not useless — the t2i
runtime advertises VRAM-fitting image aliases and the LLM/embedding runtimes are
CPU-side — so this reports "no video", never "cannot earn". Claiming the
stronger thing would be a second false alarm pointing the other way.
"""

from __future__ import annotations

import pytest

import model_manager as mm


@pytest.fixture(autouse=True)
def _fresh_gpu_probe():
    """`_gpu_profile` is cached; every test here is about a different card."""
    mm._gpu_profile.cache_clear()
    yield
    mm._gpu_profile.cache_clear()


def _card(monkeypatch, vram_gb: float, blackwell: bool = False):
    monkeypatch.setattr(mm, "_gpu_profile", lambda: (vram_gb, blackwell))


# ------------------------------------------------------------------ the cases


def test_an_8gb_card_is_reported_as_fitting_no_video_model(monkeypatch):
    """The case the README sold and the panel hid."""
    _card(monkeypatch, 8.0)
    r = mm.video_fit_report()
    assert r["known"] is True
    assert r["fits_any"] is False
    assert r["min_required_gb"] == 16


def test_a_16gb_card_fits_something(monkeypatch):
    """`t2v` and `i2v` declare 16, so this is the real entry point for video."""
    _card(monkeypatch, 16.0)
    assert mm.video_fit_report()["fits_any"] is True


def test_a_24gb_card_fits_something(monkeypatch):
    _card(monkeypatch, 24.0)
    assert mm.video_fit_report()["fits_any"] is True


def test_an_unreadable_gpu_is_reported_as_unknown_not_as_too_small(monkeypatch):
    """`_gpu_profile` returns 0.0 when nvidia-smi cannot be read. Treating that
    as a 0 GB card would tell a perfectly capable machine it cannot run video,
    which is the same lie in the opposite direction."""
    _card(monkeypatch, 0.0)
    r = mm.video_fit_report()
    assert r["known"] is False
    assert r["fits_any"] is False


def test_the_blackwell_only_alias_does_not_lower_the_floor_for_other_cards(monkeypatch):
    """`ltx2.5-nvfp4` declares 16 GB but requires Blackwell. A 16 GB
    non-Blackwell card must not be told that alias is within reach."""
    _card(monkeypatch, 8.0, blackwell=False)
    assert mm.video_fit_report()["min_required_gb"] == 16

    _card(monkeypatch, 8.0, blackwell=True)
    r = mm.video_fit_report()
    assert r["fits_any"] is False
    assert r["min_required_gb"] == 16


# ------------------------------------------------- it agrees with the catalog


def test_the_floor_matches_what_the_catalog_actually_declares(monkeypatch):
    """A guard against the numbers drifting apart again. The README quotes 16
    and 24; those come from here, and nothing but this test connects them."""
    from app.services import video_models

    _card(monkeypatch, 8.0)
    floors = {s.min_vram_gb for s in video_models.all_specs() if not s.requires_blackwell}
    assert mm.video_fit_report()["min_required_gb"] == min(floors)
    assert min(floors) > 8, "if a video model ever fits 8 GB, the README line changes too"


def test_no_video_model_is_reachable_on_the_vram_the_readme_used_to_advertise(monkeypatch):
    """The claim, stated as an assertion: 8 GB reaches nothing."""
    from app.services import video_models

    assert all(s.min_vram_gb > 8 for s in video_models.all_specs())


def test_the_required_download_is_far_larger_than_the_readme_used_to_say(monkeypatch):
    """The disk line said "the required one is ~3 GB". The model actually
    marked required on a 16 GB card is `t2v` at 11.78 GB."""
    from app.services import video_models

    by_alias = {s.alias: s for s in video_models.all_specs()}
    assert by_alias["t2v"].weights_gb > 10
    assert by_alias["ltx2.5"].weights_gb > 15
