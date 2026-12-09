"""Whether a card may take a job, when we are not sure how big the card is.

The preflight has always failed OPEN on an unknown *need*: a runtime with no
`required_vram_gb`, or a model nobody has sized, runs as it always did. That is
deliberate and stays.

It used to fail open on an unknown *card* too, and that was invisible because
an unknown card could not happen: `nvidia-smi` answers `[N/A]` or
`[Insufficient Permissions]` for a size it cannot read, and the old probe
dropped such a line entirely, so the machine simply had no GPU.

Keeping that card -- so the panel shows it instead of telling the operator to
install a driver they already have -- made `vram_mb == 0` reachable for the
first time, and `and have_gb` then read it as "no constraint". The worker would
accept a 24 GB job on a card it could not measure, OOM, and lose reputation
for it. Failing is the only thing that moves reputation down.
"""

from __future__ import annotations

import pytest

from worker_agent.agent import vram_decline_reason


def test_a_model_that_fits_is_taken():
    assert vram_decline_reason("ltx2.5", 8.0, 24564) == ""


def test_a_model_that_does_not_fit_is_declined_with_both_numbers():
    """The hub routes on this string and an operator reads it."""
    reason = vram_decline_reason("ltx2.5", 24.0, 8192)
    assert "ltx2.5" in reason
    assert "24GB" in reason
    assert "8GB" in reason


def test_an_exact_fit_is_taken():
    """`nominal_vram_gb` already rounds to the card class a model was written
    against, so equality is a fit rather than a near miss."""
    assert vram_decline_reason("ltx2.5", 24.0, 24564) == ""


# ------------------------------------------------- the two kinds of unknown


def test_an_unknown_need_still_runs():
    """Fails open, deliberately: a runtime that cannot size its models is not
    evidence that the job is too big."""
    assert vram_decline_reason("something-new", None, 8192) == ""


def test_an_unknown_need_runs_even_on_an_unmeasurable_card():
    """Two unknowns do not make a decline. Nothing here says it will not fit."""
    assert vram_decline_reason("something-new", None, 0) == ""


def test_a_card_we_could_not_measure_declines_a_sized_job():
    """The hole. `nominal_vram_gb(0)` is 0, which is falsy, and the old guard
    was `and have_gb` -- so this took the job and OOMed."""
    assert vram_decline_reason("ltx2.5", 24.0, 0) != ""


def test_it_says_the_size_could_not_be_read_rather_than_claiming_zero():
    """"worker GPU has 0GB" would send an operator looking for a broken card.
    The card is probably fine; we could not read it, usually a permissions
    problem, and the message has to say which."""
    reason = vram_decline_reason("ltx2.5", 24.0, 0)
    assert "could not be read" in reason
    assert "0GB" not in reason


@pytest.mark.parametrize("need", [0.5, 4.0, 24.0])
def test_no_sized_job_slips_past_an_unmeasurable_card(need):
    """Including a small one: the point is that the fit is unverifiable, not
    that the card is small."""
    assert vram_decline_reason("m", need, 0) != ""
