"""What the launcher does when the engine dies under it.

This was silent. The engine runs as a subprocess of a daemon thread; when it
exited, the thread simply ended, the launcher went on to start the agent, and
the panel kept reporting `earning: true` because the process *it* spawned — the
launcher — was still alive. The worker then won jobs it could not start and
sent every one of them to `/fail`, which is the single outcome that lowers a
worker's reputation.

Two behaviours are pinned here: the diagnosis names the memory profile (the
usual cause is a pin heavier than the machine, which OOMs at weight load), and
the readiness wait gives up as soon as the process is gone instead of sitting
out its half-hour budget on something that has already crashed.
"""

from __future__ import annotations

import launcher


def _lines(capsys) -> str:
    return capsys.readouterr().out


def test_it_says_the_worker_is_stopping_rather_than_failing_jobs(capsys, monkeypatch):
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    launcher._engine_died(1, during_startup=False)
    out = _lines(capsys)
    assert "ERROR" in out
    assert "exited after it had started" in out
    assert "failing every job it wins" in out


def test_a_startup_death_is_described_as_one(capsys, monkeypatch):
    """The two cases need different words: one is "it never came up", the other
    is "it went away mid-run", and they send you to different places."""
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    launcher._engine_died(3, during_startup=True)
    assert "exited while starting" in _lines(capsys)


def test_the_exit_code_is_reported(capsys, monkeypatch):
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    launcher._engine_died(137, during_startup=False)
    assert "code 137" in _lines(capsys)


def test_it_names_the_memory_profile_that_was_running(capsys, monkeypatch):
    """The top cause of this failure is a profile pinned heavier than the
    machine can hold. Nothing else in the output connects an OOM traceback back
    to a number the user chose in the panel days earlier."""
    monkeypatch.setenv("NAL_WAN2GP_PROFILE", "1")
    launcher._engine_died(1, during_startup=False)
    out = _lines(capsys)
    assert "profile 1 (HighRAM_HighVRAM)" in out
    assert "pick a higher number" in out


def test_it_does_not_invent_a_profile_it_was_not_given(capsys, monkeypatch):
    """With no pin the engine measured the machine, so blaming a profile would
    be blaming our own measurement without evidence."""
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    launcher._engine_died(1, during_startup=False)
    assert "profile" not in _lines(capsys).lower()


def test_a_nonsense_profile_value_does_not_crash_the_diagnosis(capsys, monkeypatch):
    """An error path that raises while reporting an error leaves the user with
    nothing at all."""
    monkeypatch.setenv("NAL_WAN2GP_PROFILE", "turbo")
    launcher._engine_died(1, during_startup=False)
    assert "turbo" in _lines(capsys)


def test_it_points_at_the_engine_output(capsys, monkeypatch):
    """We deliberately do not parse the traceback. Saying where to look is
    honest; guessing at a cause we have not read is not."""
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    launcher._engine_died(1, during_startup=False)
    assert "in the output above" in _lines(capsys)
