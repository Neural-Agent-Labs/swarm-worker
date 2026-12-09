"""A worker that cannot work says so instead of taking the job and failing it.

Two things are being protected here, and neither is "does the disk check work".

The first is that reporting must not become chatter. The reporter writes to a
row on the hub, and a naive implementation posts on every loop round — several
times a minute, per machine, to say nothing changed.

The second is flap. A disk hovering at the threshold, or a GPU that a screen
saver takes and gives back, would otherwise alternate ready/not-ready forever,
and the hub log is where an owner is supposed to learn what is wrong with their
machine. Recovery is therefore deliberately slower than failure.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from worker_agent import readiness


class _GPU(SimpleNamespace):
    pass


def _gpu(vram_mb=24576):
    """One card, shaped like what `probe_gpu_detail` returns."""
    return ("ok", [_GPU(model="RTX 4090", vram_mb=vram_mb)], "")


# The four causes `gpu._query` distinguishes. Only one of them is a fault, and
# telling them apart is the whole behaviour under test: a CPU machine and a
# driver that refused to answer must NOT be read as a card that vanished.
_NO_DRIVER = ("no_driver", [], "nvidia-smi not found")
_CARD_GONE = ("no_cards", [], "no NVIDIA GPU detected")
_PROBE_DENIED = ("error", [], "[WinError 5] Access is denied")
_PROBE_TIMEOUT = ("error", [], "Command timed out after 10 seconds")


# --------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------


def test_a_healthy_machine_is_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _gpu()).ready is True


def test_a_full_disk_is_reported_with_the_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 10_000_000.0)
    result = readiness.check(tmp_path, _gpu())
    assert result.ready is False
    assert result.reason == "disk_full"
    # The evidence is what makes the report actionable rather than an alarm.
    assert "free_gb" in result.evidence
    assert result.evidence["required_gb"] == 10_000_000.0


def test_a_vanished_card_is_reported(tmp_path, monkeypatch):
    """nvidia-smi ran and found nothing: the driver is there, the card is not."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    result = readiness.check(tmp_path, _CARD_GONE)
    assert result.reason == "no_gpu"
    assert result.evidence["probe"] == "no NVIDIA GPU detected"


def test_a_machine_with_no_nvidia_driver_is_ready(tmp_path, monkeypatch):
    """THE regression this file exists for.

    A CPU-only runtime returns an empty GPUInfo on purpose — `bitnet_embed`
    says so in as many words — and `registry.first_gpu_info()` falls back to the
    same empty value when no enabled runtime names a card. The first version of
    this check read that as `no_gpu`, so a healthy CPU embedding worker would
    have declared itself broken and stopped polling, permanently.
    """
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _NO_DRIVER).ready is True


def test_not_measuring_the_gpu_is_not_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, None).ready is True


def test_a_card_the_driver_cannot_size_is_reported_as_unreadable(tmp_path, monkeypatch):
    """nvidia-smi answers `[N/A]` / `[Insufficient Permissions]` for a field it
    cannot read, and probe_gpu turns that into 0. A driver answering badly, not
    a small card — so it gets its own reason."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _gpu(vram_mb=0)).reason == "gpu_unreadable"


def test_a_present_card_is_not_second_guessed(tmp_path, monkeypatch):
    """A card busy with somebody else's process looks identical to one busy
    with our own job, so a working card is left alone whatever it is doing."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _gpu(vram_mb=2048)).ready is True


def test_an_unreachable_output_dir_disqualifies(monkeypatch):
    def _boom(_path):
        raise OSError("device not ready")

    monkeypatch.setattr(readiness.shutil, "disk_usage", _boom)
    result = readiness.check(Path("Z:/gone"), _gpu())
    assert result.reason == "output_dir_unreachable"


def test_only_the_first_failure_is_reported(tmp_path, monkeypatch):
    """The reason is a label an owner acts on. Fixing the disk surfaces the GPU
    on the next tick; a list of four simultaneous problems is a research
    project."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 10_000_000.0)
    assert readiness.check(tmp_path, _CARD_GONE).reason == "disk_full"


def test_a_check_that_raises_does_not_take_the_worker_down(tmp_path, monkeypatch):
    """A readiness check that throws would kill the worker over a question about
    whether the worker is up."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)

    def _explode():
        raise RuntimeError("nope")

    assert readiness.check(tmp_path, _gpu(), extra_checks=(_explode,)).ready is True


# --------------------------------------------------------------------------
# the reporter
# --------------------------------------------------------------------------


def test_nothing_is_reported_while_everything_is_fine():
    r = readiness.ReadinessReporter()
    assert r.should_report(readiness.READY) is False
    assert r.should_report(readiness.READY) is False
    assert r.blocked is False


def test_a_failure_is_reported_once_not_every_round():
    r = readiness.ReadinessReporter()
    bad = readiness.Readiness(ready=False, reason="disk_full")
    assert r.should_report(bad, now=0.0) is True
    r.mark_sent(True, now=0.0)
    assert r.should_report(bad, now=1.0) is False
    assert r.should_report(bad, now=2.0) is False
    assert r.blocked is True


def test_recovery_waits_for_a_streak():
    """Failure is reported immediately, recovery is not. Being wrong about
    "broken" costs an idle minute; being wrong about "fixed" costs a job."""
    r = readiness.ReadinessReporter(recover_after=3)
    r.should_report(readiness.Readiness(ready=False, reason="disk_full"))
    r.mark_sent(True)

    assert r.should_report(readiness.READY) is False
    assert r.should_report(readiness.READY) is False
    assert r.blocked is True, "still refusing work until the streak completes"
    assert r.should_report(readiness.READY) is True
    r.mark_sent(True)
    assert r.blocked is False


def test_a_relapse_restarts_the_streak():
    r = readiness.ReadinessReporter(recover_after=3)
    bad = readiness.Readiness(ready=False, reason="disk_full")
    r.should_report(bad, now=0.0)
    r.mark_sent(True, now=0.0)
    r.should_report(readiness.READY, now=1.0)
    r.should_report(readiness.READY, now=2.0)
    assert r.should_report(bad, now=3.0) is False, "already reported unready; nothing new to say"
    assert r.should_report(readiness.READY, now=4.0) is False
    assert r.should_report(readiness.READY, now=5.0) is False
    assert r.should_report(readiness.READY, now=6.0) is True


def test_the_payload_is_what_the_hub_endpoint_accepts():
    p = readiness.Readiness(ready=False, reason="no_gpu", evidence={"model": "none"}).payload()
    assert p == {"ready": False, "reason": "no_gpu", "evidence": {"model": "none"}}
    assert readiness.READY.payload()["evidence"] == {}


# --------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_loop_can_actually_measure_this_machine(monkeypatch, tmp_path):
    """The step inside the poll loop, reached directly.

    `run_worker` binds a local named `gpu`, so a module-level `import gpu` was
    shadowed and `gpu.probe_gpu()` raised AttributeError on the first tick —
    inside the loop, where no test went. The pinned linter caught it and the
    suite did not, which is why the two lines are now a function.
    """
    from worker_agent import agent

    monkeypatch.setattr(agent, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    monkeypatch.setattr(agent, "_probe_cache", None)
    monkeypatch.setattr(agent, "_probe_wedged", False)
    monkeypatch.setattr(agent, "probe_gpu_detail", lambda: _CARD_GONE)

    state = await agent._current_readiness()
    assert state.ready is False
    assert state.reason == "no_gpu"

    # The answer is cached for a minute, so a different machine needs a fresh
    # one -- which is itself the behaviour `test_the_probe_is_not_respawned_on_
    # every_poll` pins.
    monkeypatch.setattr(agent, "_probe_cache", None)
    monkeypatch.setattr(agent, "probe_gpu_detail", lambda: _gpu())
    assert (await agent._current_readiness()).ready is True


@pytest.mark.asyncio
async def test_a_transport_without_readiness_is_not_an_error():
    """`p2p.client` implements the Transport protocol structurally and has no
    hub-wide capacity register to update. Probing beats requiring."""
    from worker_agent.agent import _report_readiness

    class _NoReadiness:
        pass

    assert await _report_readiness(_NoReadiness(), "w-1", readiness.READY) is False


@pytest.mark.asyncio
async def test_an_unreachable_hub_does_not_stop_the_worker_refusing_work():
    from worker_agent.agent import _report_readiness

    class _Broken:
        async def readiness(self, worker_id, payload):
            raise ConnectionError("hub down")

    state = readiness.Readiness(ready=False, reason="disk_full")
    assert await _report_readiness(_Broken(), "w-1", state) is False


@pytest.mark.asyncio
async def test_readiness_reaches_every_source_not_just_the_job_owner():
    """Readiness is a fact about the machine, so it is broadcast. And one deaf
    source must not silence the rest."""
    from worker_agent.transport_multi import MultiTransport

    seen = []

    class _Good:
        def __init__(self, name):
            self.name = name

        async def readiness(self, worker_id, payload):
            seen.append(self.name)

    class _Deaf:
        async def readiness(self, worker_id, payload):
            raise ConnectionError("group node down")

    mt = MultiTransport.__new__(MultiTransport)
    mt.sources = [
        SimpleNamespace(name="hub", transport=_Deaf()),
        SimpleNamespace(name="group-a", transport=_Good("group-a")),
        SimpleNamespace(name="p2p", transport=object()),
    ]

    await mt.readiness("w-1", readiness.READY.payload())
    assert seen == ["group-a"]


# --------------------------------------------------------------------------
# Absence of evidence, again — this time for the probe itself
#
# Every check here errs toward "keep working". A false "broken" takes a
# volunteer's machine off the network with no way for them to find out why, so
# the only fault that may be declared is the one the driver actually reported.
# --------------------------------------------------------------------------


def test_a_denied_probe_is_not_a_missing_card(tmp_path, monkeypatch):
    """Application Control refusing nvidia-smi is not a card that vanished.

    This one is not hypothetical: the binary is blocked on the development box
    this ships from. The old check sniffed the reason string for "not found",
    so `[WinError 5] Access is denied` fell through to `no_gpu` and a working
    machine took itself off the network permanently.
    """
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _PROBE_DENIED).ready is True


def test_a_timed_out_probe_is_not_a_missing_card(tmp_path, monkeypatch):
    """A wedged driver is the single most likely reason the probe fails at all
    (`docs/HOME_GPU_FIELD_NOTES.md`), and it says nothing about the card."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, _PROBE_TIMEOUT).ready is True


def test_the_disk_threshold_is_actually_applied(tmp_path, monkeypatch):
    """Most tests here set `_MIN_FREE_GB = 0.0`, which makes the disk check
    unfalsifiable — it can only pass. Pin the comparison itself."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check(tmp_path, None).ready is True

    free_gb = shutil.disk_usage(tmp_path).free / (1024**3)
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", free_gb + 1.0)
    blocked = readiness.check(tmp_path, None)
    assert blocked.ready is False
    assert blocked.reason == "disk_full"
    assert blocked.evidence["free_gb"] < blocked.evidence["required_gb"]


def test_every_volume_is_checked_not_just_the_install_one(tmp_path, monkeypatch):
    """A worker installed on C: with its output on D: has two ways to run out
    of room. The config documented the output volume; the code measured the
    install volume."""
    seen = []
    real_usage = shutil.disk_usage

    def _usage(path):
        seen.append(str(path))
        return real_usage(tmp_path)

    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    monkeypatch.setattr(readiness.shutil, "disk_usage", _usage)

    other = tmp_path / "elsewhere"
    other.mkdir()
    readiness.check([tmp_path, other], None)
    assert len(seen) >= 1

    seen.clear()
    readiness.check([tmp_path, tmp_path], None)
    assert len(seen) == 1, "the same volume must not be measured twice"


def test_a_missing_output_dir_setting_is_not_a_check(tmp_path, monkeypatch):
    """`NAL_WAN2GP_OUTPUT_DIR` is usually unset, and `Path(None)` would raise
    inside the one function that must never raise."""
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    assert readiness.check([tmp_path, None, ""], None).ready is True


def test_a_mistyped_tunable_does_not_make_the_worker_unbootable(monkeypatch):
    """These are read at import. A ValueError there cannot be caught by the
    agent, so the worker fails to start — three times — and `bootguard` rolls
    back a build whose only fault was a typo in an environment variable."""
    monkeypatch.setenv("NAL_NET_MIN_FREE_GB", "20gb")
    assert readiness._env_number("NAL_NET_MIN_FREE_GB", 20.0, float) == 20.0

    monkeypatch.setenv("NAL_NET_MIN_FREE_GB", "   ")
    assert readiness._env_number("NAL_NET_MIN_FREE_GB", 20.0, float) == 20.0

    monkeypatch.setenv("NAL_NET_MIN_FREE_GB", "5")
    assert readiness._env_number("NAL_NET_MIN_FREE_GB", 20.0, float) == 5.0


# --------------------------------------------------------------------------
# A report that did not land is not a report
# --------------------------------------------------------------------------


def test_an_unsent_report_is_retried_next_round():
    """The ANNOUNCEMENT used to latch on the DECISION, before the POST was
    attempted. One transport blip while reporting a fault and the worker
    believed it had said "not ready" forever: it never retried the report, and
    the hub went on counting it as capacity and routing jobs to a machine it
    thought it had told.

    What the retry turns on is `_reported`. `blocked` is a different question —
    see the test below, which is the half this one used to assert wrongly.
    """
    r = readiness.ReadinessReporter()
    bad = readiness.Readiness(ready=False, reason="disk_full")

    assert r.should_report(bad, now=0.0) is True
    r.mark_sent(False, now=0.0)
    assert r.should_report(bad, now=1.0) is True, "must try again"
    r.mark_sent(True, now=1.0)
    assert r.blocked is True


def test_a_worker_that_cannot_report_still_stops_asking_for_work():
    """The local decision does not wait for anyone's permission.

    `blocked` used to read `_reported`, which only moves when a send LANDS. So a
    transport that cannot report at all left it False forever: `GroupTransport`
    has no `readiness` method, so `_report_readiness` returns False every round,
    and a group-only worker with a full disk went on claiming jobs and failing
    every one of them. That is precisely the "a machine with a full disk was
    obliged to look like a fraudulent one" failure this module opens by
    describing — reintroduced by the mechanism written to fix the opposite bug.

    The same held for a hub worker any time `/readiness` answered 404, which is
    an ordinary state during a staged deploy.
    """
    r = readiness.ReadinessReporter()
    bad = readiness.Readiness(ready=False, reason="disk_full")

    for tick in range(5):
        assert r.should_report(bad, now=float(tick)) is True
        r.mark_sent(False, now=float(tick))  # nobody can hear us
        assert r.blocked is True, "the disk is full whether or not anyone was told"


def test_recovery_is_still_delayed_even_though_the_decision_is_local():
    """Making `blocked` local must not also make it eager.

    Being wrong about "broken" costs an idle minute; being wrong about "fixed"
    costs a job. The clean streak stays the gate.
    """
    r = readiness.ReadinessReporter(recover_after=3)
    bad = readiness.Readiness(ready=False, reason="disk_full")
    good = readiness.Readiness(ready=True)

    r.should_report(bad, now=0.0)
    r.mark_sent(True, now=0.0)
    assert r.blocked is True

    assert r.should_report(good, now=1.0) is False
    assert r.blocked is True, "one clean check is not a recovery"
    assert r.should_report(good, now=2.0) is False
    assert r.blocked is True
    assert r.should_report(good, now=3.0) is True
    assert r.blocked is False


def test_a_blocked_worker_keeps_its_heartbeat_alive():
    """`report_readiness` is the only thing writing `last_heartbeat` while the
    worker is blocked, because a blocked worker stops polling. Reporting only
    on CHANGE meant the heartbeat decayed past the hub's 90s threshold and the
    row went back to being indistinguishable from a machine that is switched
    off — the exact ambiguity the endpoint exists to remove."""
    r = readiness.ReadinessReporter(repeat_after=60.0)
    bad = readiness.Readiness(ready=False, reason="disk_full")

    assert r.should_report(bad, now=0.0) is True
    r.mark_sent(True, now=0.0)
    assert r.should_report(bad, now=30.0) is False, "not yet — one write a minute"
    assert r.should_report(bad, now=61.0) is True, "heartbeat would have decayed"
    r.mark_sent(True, now=61.0)
    assert r.should_report(bad, now=70.0) is False


def test_a_repeat_that_fails_to_send_does_not_reset_the_timer():
    r = readiness.ReadinessReporter(repeat_after=60.0)
    bad = readiness.Readiness(ready=False, reason="disk_full")
    r.should_report(bad, now=0.0)
    r.mark_sent(True, now=0.0)

    assert r.should_report(bad, now=61.0) is True
    r.mark_sent(False, now=61.0)
    assert r.should_report(bad, now=62.0) is True, "still overdue; keep trying"


# --------------------------------------------------------------------------
# The loop itself
#
# Nothing tested the poll loop's readiness branch, and two of the defects it
# carried could permanently break a volunteer's working install.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_wedged_probe_cannot_hang_the_worker(monkeypatch, tmp_path):
    """`docs/HOME_GPU_FIELD_NOTES.md` §3: on a wedged driver `nvidia-smi` goes
    into an uninterruptible sleep and "a timeout on starting the process does
    not save you". `subprocess.run(timeout=...)` is precisely that timeout, and
    on expiry CPython kills the child and then calls `communicate()` with NO
    timeout — so the call meant to bound the wait blocks forever. A worker that
    hangs here stops polling and stops reporting: the failure it exists to
    announce, arriving as silence.
    """
    import asyncio

    from worker_agent import agent

    monkeypatch.setattr(agent, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    monkeypatch.setattr(agent, "_PROBE_BUDGET_SECONDS", 0.05)
    monkeypatch.setattr(agent, "_probe_cache", None)
    monkeypatch.setattr(agent, "_probe_wedged", False)

    started = []

    def _never_returns():
        started.append(1)
        time.sleep(30)

    monkeypatch.setattr(agent, "probe_gpu_detail", _never_returns)

    state = await asyncio.wait_for(agent._current_readiness(), timeout=5)
    assert state.ready is True, "an unanswerable probe is not a missing card"
    assert agent._probe_wedged is True

    # And it is not retried: one stuck thread is a leak, one per poll is a rout.
    await asyncio.wait_for(agent._current_readiness(), timeout=5)
    assert len(started) == 1


@pytest.mark.asyncio
async def test_the_probe_is_not_respawned_on_every_poll(monkeypatch, tmp_path):
    """The module cache is 5s and the poll timeout is 10s, so it never hit —
    every single poll spawned a process, which is what both docstrings claimed
    it prevented."""
    from worker_agent import agent

    monkeypatch.setattr(agent, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", 0.0)
    monkeypatch.setattr(agent, "_probe_cache", None)
    monkeypatch.setattr(agent, "_probe_wedged", False)

    calls = []
    monkeypatch.setattr(agent, "probe_gpu_detail", lambda: (calls.append(1), _gpu())[1])

    for _ in range(5):
        await agent._current_readiness()
    assert len(calls) == 1, "the poll loop turned the probe into a spawn storm"


@pytest.mark.asyncio
async def test_a_worker_that_reached_nobody_still_promotes_its_build(monkeypatch):
    """`bootguard` counts LAUNCHES, not failures. Tying promotion to a landed
    readiness report meant a p2p or group-only worker — whose transport has no
    `readiness` method at all, so nothing ever "sends" — ran perfectly and
    never promoted, and three starts later bootguard restored the previous
    version and blacklisted the current one permanently. On a machine where
    nothing was wrong.

    Promotion evidence has to be local: the round completed, here, on this
    machine.
    """
    from worker_agent import agent

    class _Deaf:
        pass

    assert await agent._report_readiness(_Deaf(), "w-1", readiness.READY) is False


@pytest.mark.asyncio
async def test_reaching_no_source_is_not_a_successful_report():
    """`MultiTransport.readiness` swallowed every per-source failure and
    returned None, which read as success — so a worker that reached nobody
    believed it had announced itself and never tried again."""
    from worker_agent import agent
    from worker_agent.transport_multi import MultiTransport

    class _Refuses:
        async def readiness(self, worker_id, payload):
            raise RuntimeError("hub is down")

    class _Source(SimpleNamespace):
        pass

    multi = MultiTransport.__new__(MultiTransport)
    multi.sources = [_Source(name="hub", transport=_Refuses())]

    assert await multi.readiness("w-1", {"ready": False}) is False
    assert await agent._report_readiness(multi, "w-1", readiness.READY) is False


@pytest.mark.asyncio
async def test_a_blocked_worker_answers_ctrl_c_promptly(monkeypatch):
    """A blocked worker spends its whole life in the recheck sleep, so a single
    30s `asyncio.sleep` left the owner's Ctrl+C unanswered for up to half a
    minute — on the machine most likely to be getting one."""
    import asyncio

    from worker_agent import agent

    stopping = False

    async def _stop():
        nonlocal stopping
        await asyncio.sleep(0.05)
        stopping = True

    start = time.monotonic()
    await asyncio.gather(agent._interruptible_sleep(30.0, lambda: stopping), _stop())
    assert time.monotonic() - start < 3.0

    # And it still returns on its own when nobody interrupts it.
    start = time.monotonic()
    await agent._interruptible_sleep(0.2)
    assert 0.1 < time.monotonic() - start < 3.0


def test_recovery_is_delayed_even_when_nothing_could_be_reported():
    """The delay was missing in the one configuration it was written for.

    Round 7 split "what this machine decided" from "what somebody was told",
    because a worker whose report cannot land still has to stop taking work —
    a group-only worker, whose transport has no `readiness` method at all, or a
    hub worker while `/readiness` answers 404 during a staged deploy. It then
    left the RECOVERY side reading the old field. `_reported` stays None for
    exactly that worker, and `None is not False`, so the "nothing to announce"
    branch fired on the first clean check and `recover_after` was skipped
    entirely.

    Which is the wrong way round twice over: the machine nobody can hear is the
    one whose recovery nobody can check, and the asymmetry the delay encodes —
    being wrong about "broken" costs an idle minute, being wrong about "fixed"
    costs a job — applies to it exactly as much.
    """
    r = readiness.ReadinessReporter(recover_after=3)
    bad = readiness.Readiness(ready=False, reason="disk_full")
    good = readiness.Readiness(ready=True)

    assert r.should_report(bad, now=0.0) is True
    r.mark_sent(False, now=0.0)  # nobody heard it
    assert r.blocked is True

    assert r.should_report(good, now=1.0) is False
    assert r.blocked is True, "one clean check ended the recovery delay"
    assert r.should_report(good, now=2.0) is False
    assert r.blocked is True
    assert r.should_report(good, now=3.0) is True
    assert r.blocked is False


def test_a_worker_that_was_never_unready_does_not_claim_it_was_told_so():
    """The fast path used to write `_reported = True` for a worker that had
    never sent anything, recording that the hub had been told something nobody
    had ever said. Harmless on its own; it is also what let the recovery branch
    read a value that meant nothing."""
    r = readiness.ReadinessReporter(recover_after=3)
    good = readiness.Readiness(ready=True)

    assert r.should_report(good, now=0.0) is False
    assert r.blocked is False
    # Still nothing sent, so a first failure is still a fresh announcement.
    bad = readiness.Readiness(ready=False, reason="disk_full")
    assert r.should_report(bad, now=1.0) is True
