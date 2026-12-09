"""Stopping a worker without dropping the job it is holding.

Before this the panel had one way to stop: `_stop_child()`, which is
`taskkill /PID <pid> /T /F` on Windows and a `SIGTERM` to the process group
elsewhere. On an idle machine that is correct. On a busy one it kills a render
in the middle, and the cost lands on three parties at once -- the consumer
waits out the entire claim window for a job that no longer exists, the hub's
watchdog has to expire the claim, and `note_abandoned_job` files the
disappearance against the worker's own suspicion count. An owner shutting down
politely to reboot was obliged to look like a worker that takes jobs and drops
them, which is the same shape of defect `readiness.py` was written to fix.

The tests below hold three things:

* the request is data on disk, and every way of reading it that could fail
  fails toward *taking work* -- a missing, unreadable, truncated or nonsense
  flag means no request. The opposite direction is a machine that silently
  refuses every job and looks broken;
* draining is reported through **readiness**, so it reaches the hub as a
  reason and the owner's phone can say "on, finishing up" rather than showing
  a card that is simply idle for no stated cause;
* the exit is taken at the top of the poll loop and after the readiness
  report, which is what makes "finish the job in hand" and "tell the hub
  before going quiet" true rather than hoped for.

Controls throughout: an implementation that drains whenever the file exists
regardless of content, one that never drains, one that exits without clearing
the flag, and one that exits before reporting each fail a test here.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pytest

from worker_agent import agent, drain, readiness


@pytest.fixture
def flag(tmp_path, monkeypatch):
    """Point the sentinel at a throwaway directory."""
    path = tmp_path / ".worker" / "drain.json"
    monkeypatch.setattr(drain, "FLAG_FILE", path)
    return path


# ── the request is data, and reading it never takes a worker down ──────────


def test_no_flag_is_no_request(flag):
    assert drain.requested() == drain.MODE_NONE
    assert drain.read() == {}
    assert drain.check() is None


def test_a_request_survives_being_written_and_read(flag):
    drain.request(drain.MODE_STOP, note="rebooting")
    assert drain.requested() == drain.MODE_STOP
    assert drain.read()["note"] == "rebooting"
    assert isinstance(drain.read()["requested_at"], float)


def test_the_flag_is_written_whole(flag):
    # Renamed into place, so a worker polling at the wrong microsecond reads
    # either the old state or the new one and never a half-written file --
    # which is the exact moment the button is pressed.
    drain.request(drain.MODE_PAUSE)
    leftovers = [p.name for p in flag.parent.iterdir() if p.name != flag.name]
    assert leftovers == []
    assert json.loads(flag.read_text(encoding="utf-8"))["mode"] == "pause"


def test_clearing_is_safe_when_there_is_nothing_to_clear(flag):
    drain.clear()
    drain.request(drain.MODE_STOP)
    drain.clear()
    assert drain.requested() == drain.MODE_NONE
    assert not flag.exists()


def test_an_unknown_mode_is_refused_at_the_door(flag):
    with pytest.raises(ValueError):
        drain.request("halt")
    assert not flag.exists()


@pytest.mark.parametrize(
    "content",
    [
        "",  # truncated to nothing
        "{",  # truncated mid-write
        "null",  # valid JSON, wrong shape
        '["stop"]',  # valid JSON, wrong shape
        '{"mode": "halt"}',  # a mode this version does not know
        '{"mode": ""}',  # explicitly cleared by hand
    ],
)
def test_a_flag_that_cannot_be_understood_means_take_work(flag, content):
    # The safe direction. An owner whose stop did not register presses the
    # button again and sees it work; an owner whose worker refuses every job
    # because of an unreadable byte on disk has a machine that looks broken
    # and no way to find out why.
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(content, encoding="utf-8")
    assert drain.requested() == drain.MODE_NONE
    assert drain.check() is None


def test_an_unreadable_flag_means_take_work(flag, monkeypatch):
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text('{"mode": "stop"}', encoding="utf-8")

    def boom(*a, **k):
        raise OSError("device not ready")

    monkeypatch.setattr(Path, "read_text", boom)
    assert drain.requested() == drain.MODE_NONE
    assert drain.check() is None


# ── it reaches the hub as a reason, not as silence ─────────────────────────


@pytest.mark.parametrize("mode", [drain.MODE_STOP, drain.MODE_PAUSE])
def test_draining_is_a_readiness_reason(flag, mode):
    drain.request(mode)
    state = drain.check()
    assert state is not None
    assert state.ready is False
    assert state.reason == drain.REASON
    assert state.evidence["mode"] == mode
    # The payload is what actually goes over the wire.
    assert state.payload()["reason"] == "draining"


def test_the_note_reaches_the_hub_but_cannot_flood_it(flag):
    drain.request(drain.MODE_PAUSE, note="x" * 500)
    assert len(drain.check().evidence["note"]) == 120


def test_a_drain_outranks_whatever_is_wrong_with_the_machine(flag, monkeypatch):
    # `readiness.check` returns the FIRST failure because the reason is a
    # label an owner reads and acts on. On a machine that is both low on disk
    # and leaving at its owner's request, "disk_full" is the wrong label
    # twice: it sends somebody to clear a drive to fix a worker that is doing
    # what they asked, and it hides the one fact that explains why the card is
    # about to go quiet.
    #
    # The first CI run of this branch is the proof it matters. The runner had
    # 11.4 GB free against a 20 GB floor, so every drain there reported
    # `disk_full`. On a developer's roomy laptop the wrong order is invisible,
    # which is why this test refuses to depend on how much room the machine
    # running it happens to have.
    full = readiness.Readiness(ready=False, reason="disk_full", evidence={})
    monkeypatch.setattr(readiness, "check", lambda *a, **k: full)
    assert agent._readiness_now([], None).reason == "disk_full"
    drain.request(drain.MODE_STOP)
    assert agent._readiness_now([], None).reason == drain.REASON


def test_a_healthy_machine_with_no_request_is_ready(flag, monkeypatch):
    # The negative control. Without it, a `_readiness_now` that answered
    # "draining" unconditionally would pass the test above.
    ready = readiness.Readiness(ready=True)
    monkeypatch.setattr(readiness, "check", lambda *a, **k: ready)
    assert agent._readiness_now([], None).ready is True


@pytest.mark.asyncio
async def test_the_agent_measures_the_drain_along_with_the_machine(flag, monkeypatch):
    # `_current_readiness` is what the poll loop actually calls. Wiring the
    # drain into `readiness.check` and forgetting to pass it here would leave
    # every test above passing and the button doing nothing.
    async def no_probe():
        return None

    monkeypatch.setattr(agent, "_gpu_probe", no_probe)
    # Not `is True`: this runs on whatever machine CI gave us, and a runner
    # low on disk is a legitimate not-ready that has nothing to do with the
    # question being asked here.
    assert (await agent._current_readiness()).reason != drain.REASON
    drain.request(drain.MODE_STOP)
    assert (await agent._current_readiness()).reason == drain.REASON


# ── where the exit happens, and why the position is the promise ────────────


def _not_ready_branch() -> ast.If:
    """The `if reporter.blocked:` branch of the poll loop."""
    tree = ast.parse(inspect.getsource(agent.run_worker))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Attribute)
            and node.test.attr == "blocked"
        ):
            return node
    raise AssertionError("the not-ready branch has moved or been renamed")


def test_the_cold_shutdown_exits_from_the_not_ready_branch():
    # Structural rather than behavioural, and deliberately so: the guarantee
    # is a POSITION. "Finish the job in hand" is true because this sits at the
    # top of the poll loop, where nothing is rendering -- there is no state to
    # observe that distinguishes it from an exit taken one branch later, only
    # a job that gets killed when it is wrong.
    branch = _not_ready_branch()
    breaks = [n for n in ast.walk(branch) if isinstance(n, ast.Break)]
    assert breaks, "nothing in the not-ready branch leaves the loop"


def test_the_flag_is_spent_by_the_process_that_honours_it():
    # Otherwise a cold shutdown on Monday drains the worker again on Tuesday:
    # the panel says running, the hub sees a machine that never asks for work,
    # and nothing anywhere names the file that is causing it.
    branch = _not_ready_branch()
    calls = [
        n
        for n in ast.walk(branch)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "clear"
    ]
    assert calls, "the cold shutdown does not clear the flag it acted on"


def test_the_hub_is_told_before_the_worker_goes_quiet():
    # The readiness report is above the not-ready branch in the loop body. A
    # worker that exited first would be indistinguishable from one that was
    # unplugged mid-claim, which is the state this whole module exists to stop
    # an honest machine from being mistaken for.
    src = inspect.getsource(agent.run_worker)
    body = ast.parse(src).body[0]
    lines = {}
    for node in ast.walk(body):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            lines.setdefault(node.func.id, node.lineno)
    report = lines.get("_report_readiness")
    assert report is not None
    branch = _not_ready_branch()
    assert report < branch.lineno
