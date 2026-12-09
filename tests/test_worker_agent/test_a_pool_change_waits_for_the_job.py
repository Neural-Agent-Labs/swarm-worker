"""Saving where the card works restarts the worker AFTER its job, not through it.

`_restart_worker` used to kill the worker the moment the choice was saved,
dropping a render in progress: the claim then sits on the hub until its
watchdog expires it, and the drop counts against this machine. Now the worker
is paused (no new jobs), the panel waits until the agent itself reports it is
idle, and restarts it then -- or after a bounded wait regardless.
"""

from __future__ import annotations

import time

import pytest

from worker_agent import drain, pool_status
from worker_gui import server


class _Proc:
    def __init__(self, pid=4242):
        self.pid = pid
        self.alive = True

    def poll(self):
        return None if self.alive else 0


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(drain, "FLAG_FILE", tmp_path / ".worker" / "drain.json")
    proc = _Proc()
    calls: list[str] = []
    monkeypatch.setattr(server, "_proc", proc)
    monkeypatch.setattr(server, "_proc_kind", "worker")
    monkeypatch.setattr(server, "_proc_started_at", time.time() - 60)
    monkeypatch.setattr(server, "_want_worker", True)
    monkeypatch.setattr(server, "_pending_restart", None)
    monkeypatch.setattr(server, "_replaced_on_purpose", set())
    monkeypatch.setattr(server, "log", lambda line: None)

    def stop():
        calls.append("stop")
        return True

    def spawn(kind, args):
        # The new worker must not start under the panel's own pause.
        calls.append("spawn:paused" if drain.read().get("purpose") == drain.PURPOSE_RESTART else "spawn")
        return True

    monkeypatch.setattr(server, "_stop_child", stop)
    monkeypatch.setattr(server, "_spawn", spawn)
    threads: list[tuple] = []
    monkeypatch.setattr(server, "_start_drain_thread", lambda p, owner: threads.append((p, owner)))
    return proc, calls, threads


def _report(*, busy: bool, draining: bool, at: float | None = None):
    board = pool_status.PoolBoard(clock=lambda: at if at is not None else time.time())
    board.declare("nal-net")
    if busy:
        board.job_started("job-1", "nal-net")
    if draining:
        board.set_readiness(False, drain.REASON, {"mode": "pause"})
    else:
        board.set_readiness(True, None)
    board.flush()


def _ticker(on_tick=None):
    """A fake sleep and clock: every sleep moves the clock by the poll step."""
    now = [time.time()]
    ticks = [0]

    def sleep(_):
        ticks[0] += 1
        now[0] += server._RESTART_POLL_SECONDS
        if on_tick:
            on_tick(ticks[0])

    return sleep, (lambda: now[0]), ticks


def _save(reason="the choice changed"):
    return server._restart_worker(reason)


def test_a_save_pauses_the_worker_and_does_not_kill_it(world):
    proc, calls, threads = world
    assert _save() is True
    assert calls == []  # nothing stopped yet
    assert drain.requested() == drain.MODE_PAUSE
    assert drain.read()["purpose"] == drain.PURPOSE_RESTART
    assert len(threads) == 1
    assert server._restart_view()["pending"] is True


def test_the_restart_waits_for_a_busy_worker(world):
    proc, calls, threads = world
    _save()
    _report(busy=True, draining=False)

    def on_tick(n):
        assert calls == [], "stopped a worker that was still running its job"
        if n == 3:
            # The job finished; the agent is back at the top of its loop, paused.
            _report(busy=False, draining=True)

    sleep, clock, ticks = _ticker(on_tick)
    outcome = server._drain_then_restart(proc, False, sleep=sleep, clock=clock)
    assert outcome == "idle"
    assert ticks[0] == 3
    assert calls == ["stop", "spawn"]
    assert drain.requested() == drain.MODE_NONE
    assert server._restart_view()["pending"] is False
    assert proc.pid in server._replaced_on_purpose


def test_an_idle_worker_restarts_straight_away(world):
    proc, calls, threads = world
    _save()
    _report(busy=False, draining=True)
    sleep, clock, ticks = _ticker()
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "idle"
    assert ticks[0] == 0
    assert calls == ["stop", "spawn"]


def test_not_busy_but_not_yet_paused_is_not_idle(world):
    # Between "job done" and "saw the pause" the agent may be in a poll that
    # is about to hand it a job. Only a report that shows the pause in effect
    # proves nothing can arrive.
    proc, calls, threads = world
    _save()
    _report(busy=False, draining=False)
    sleep, clock, ticks = _ticker(lambda n: _report(busy=False, draining=True) if n == 2 else None)
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "idle"
    assert ticks[0] == 2


def test_a_report_from_before_the_save_does_not_count(world):
    proc, calls, threads = world
    _report(busy=False, draining=True, at=time.time() - 5)
    _save()
    sleep, clock, ticks = _ticker(lambda n: _report(busy=False, draining=True) if n == 1 else None)
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "idle"
    assert ticks[0] == 1


def test_a_job_that_never_ends_is_restarted_through_after_the_bound(world):
    proc, calls, threads = world
    _save()
    _report(busy=True, draining=True)
    sleep, clock, ticks = _ticker()
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "timeout"
    assert ticks[0] == int(server.RESTART_DRAIN_MAX_SECONDS / server._RESTART_POLL_SECONDS)
    assert calls == ["stop", "spawn"]


def test_a_worker_that_cannot_be_heard_is_waited_for_not_assumed_idle(world):
    # No report at all: "could not find out" is not "nothing running".
    proc, calls, threads = world
    _save()
    sleep, clock, ticks = _ticker(lambda n: None)
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "timeout"
    assert ticks[0] > 1


def test_saving_twice_during_a_drain_restarts_once(world):
    proc, calls, threads = world
    assert _save("first") is True
    assert _save("second") is True
    assert len(threads) == 1
    assert server._restart_view()["reason"] == "second"
    _report(busy=False, draining=True)
    sleep, clock, _ = _ticker()
    server._drain_then_restart(proc, False, sleep=sleep, clock=clock)
    assert calls.count("spawn") == 1
    # And once it has happened, a new save starts a new wait.
    assert _save("third") is True
    assert len(threads) == 2


def test_the_owners_stop_during_the_wait_wins(world, monkeypatch):
    proc, calls, threads = world
    _save()
    _report(busy=True, draining=True)

    def on_tick(n):
        monkeypatch.setattr(server, "_want_worker", False)

    sleep, clock, _ = _ticker(on_tick)
    assert server._drain_then_restart(proc, False, sleep=sleep, clock=clock) == "cancelled"
    assert calls == []
    assert drain.requested() == drain.MODE_NONE


def test_the_owners_own_pause_survives_the_restart(world):
    proc, calls, threads = world
    drain.request(drain.MODE_PAUSE, note="my card back for an hour")
    _save()
    assert drain.read().get("purpose") is None  # not replaced by the panel's
    assert threads[0][1] is True
    _report(busy=False, draining=True)
    sleep, clock, _ = _ticker()
    server._drain_then_restart(proc, True, sleep=sleep, clock=clock)
    assert calls == ["stop", "spawn"]
    assert drain.requested() == drain.MODE_PAUSE


def test_the_panels_pause_expires_if_the_panel_dies(world, monkeypatch):
    _save()
    assert drain.requested() == drain.MODE_PAUSE
    real = time.time
    monkeypatch.setattr(drain.time, "time", lambda: real() + server._RESTART_PAUSE_TTL + 1)
    assert drain.requested() == drain.MODE_NONE


def test_no_worker_no_restart(world, monkeypatch):
    proc, calls, threads = world
    proc.alive = False
    assert _save() is False
    assert threads == []
    assert drain.requested() == drain.MODE_NONE
