"""A video job's progress bar sat at 0% and then jumped to 100% (W5 #12).

Every piece of the chain existed except one link. The engine builds a
`ProgressUpdate` with `current_step`/`total_steps` and dispatches it to whatever
`callbacks` object it was handed; `worker_agent/agent.py` reads `step` and
`total_steps` off the runtime's status and POSTs them to the hub every poll. In
between, nothing ever passed a callbacks object, and `JobResponse` had nowhere
to put the numbers if it had — so the fields the worker read were always None
and `progress` moved exactly twice.

On a 26-minute LTX render that is indistinguishable from a hang. People kill
jobs that were working.
"""

from __future__ import annotations

import pytest

from app.models.schemas import JobResponse, JobStatus
from app.services.wangp_session import _accepts_callbacks, _ProgressBridge


class _Update:
    def __init__(self, step, total, status="Denoising"):
        self.current_step = step
        self.total_steps = total
        self.status = status


# ── the bridge ──────────────────────────────────────────────────────────────


def test_the_engine_s_update_reaches_the_sink():
    seen = []
    _ProgressBridge(lambda *a: seen.append(a)).on_progress(_Update(4, 8))
    assert seen == [(4, 8, "Denoising")]


def test_an_update_missing_its_fields_is_not_an_error():
    """The engine emits progress for phases that have no step count — model
    loading, VAE decode. Those must pass through as "no numbers", not raise
    inside the render thread."""
    seen = []
    _ProgressBridge(lambda *a: seen.append(a)).on_progress(object())
    assert seen == [(None, None, "")]


def test_a_failing_sink_cannot_take_down_the_render():
    """This runs on the generation thread. An exception here would surface
    somewhere inside the pipeline, and losing a 26-minute render to a progress
    bar is not a trade anyone would make."""

    def _boom(*_a):
        raise RuntimeError("sink exploded")

    _ProgressBridge(_boom).on_progress(_Update(1, 8))


def test_an_engine_without_callback_support_is_detected_not_crashed_into():
    """The bundled engine is vendored and versions drift. Passing `callbacks=`
    to a build that does not take it is a TypeError that fails the job."""

    def new_style(settings, callbacks=None):
        pass

    def old_style(settings):
        pass

    assert _accepts_callbacks(new_style) is True
    assert _accepts_callbacks(old_style) is False
    # Un-introspectable callables answer "no" rather than raising.
    assert _accepts_callbacks(len) is False


# ── the numbers survive the trip out ────────────────────────────────────────


def test_the_response_can_carry_step_counters():
    r = JobResponse(id="j1", status=JobStatus.running, progress=0.5, step=4, total_steps=8)
    assert r.step == 4
    assert r.total_steps == 8


def test_a_job_with_no_counters_still_validates():
    """Image jobs, postprocessing and older callers report no steps at all."""
    r = JobResponse(id="j1", status=JobStatus.running)
    assert r.step is None
    assert r.total_steps is None


# ── the fraction the callback computes ──────────────────────────────────────


def _fraction(step, total):
    """The arithmetic `_execute_generation`'s callback performs, isolated."""
    if not total:
        return None
    return max(0.0, min(1.0, float(step or 0) / float(total)))


@pytest.mark.parametrize(
    ("step", "total", "expected"),
    [
        (0, 8, 0.0),
        (4, 8, 0.5),
        (8, 8, 1.0),
        # A pipeline that reports one step past its own total must not produce a
        # progress value pydantic then rejects (JobResponse caps it at 1.0).
        (9, 8, 1.0),
        (None, 8, 0.0),
    ],
)
def test_the_fraction_stays_inside_the_field_s_bounds(step, total, expected):
    value = _fraction(step, total)
    assert value == expected
    JobResponse(id="j1", status=JobStatus.running, progress=value)


def test_a_phase_with_no_total_leaves_progress_alone():
    """Model loading reports text but no denominator. Dividing by it would be a
    crash; guessing a fraction would be a lie."""
    assert _fraction(3, 0) is None
    assert _fraction(3, None) is None
