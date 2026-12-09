"""The worker's own half of telemetry: measuring, remembering, and when to send.

The hub treats a measured 0% across a long render as evidence of fraud
(`nal-net/src/services/antifraud.worked_without_the_card`). That single fact
decides almost every test here: this side must never turn "we could not look"
into "the card was idle", because the machines that cannot look are the honest
ones -- a CPU-only worker, an Apple-silicon box, a driver that refused the
field, a `nvidia-smi` that Application Control would not execute
(`.claude/rules`/memory: that happens on this very fleet).

So the probe's failure modes are tested one at a time and all of them assert
`None`, not `0`. The rest is arithmetic and a rate limiter.
"""

from __future__ import annotations

import subprocess

import pytest

from worker_agent import gpu as gpu_mod
from worker_agent import telemetry

TWO_CARDS_BUSY = "0, 97, 20000, 24564\n1, 3, 500, 4096\n"


@pytest.fixture(autouse=True)
def _clean():
    gpu_mod.reset_load_cache()
    telemetry.reset()
    yield
    gpu_mod.reset_load_cache()
    telemetry.reset()


def _smi(monkeypatch, stdout="", *, returncode=0, raises=None):
    def run(cmd, **_):
        if raises is not None:
            raise raises()
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    monkeypatch.setattr(gpu_mod, "_LOAD_CACHE_TTL", 0.0)


# --------------------------------------------------------------------------
# the probe never invents a reading
# --------------------------------------------------------------------------


def test_a_machine_with_no_driver_reports_nothing_not_zero(monkeypatch):
    """The honest CPU-only worker. Reporting 0% here would have the hub accuse
    it of billing for renders its card never did."""
    _smi(monkeypatch, raises=FileNotFoundError)
    assert gpu_mod.probe_load() == gpu_mod._EMPTY_LOAD
    assert gpu_mod.probe_load().util_pct is None


def test_a_driver_that_refuses_the_query_reports_nothing(monkeypatch):
    _smi(monkeypatch, returncode=6)
    assert gpu_mod.probe_load().util_pct is None


def test_a_driver_that_answers_with_nothing_reports_nothing(monkeypatch):
    _smi(monkeypatch, "")
    assert gpu_mod.probe_load().util_pct is None


def test_a_sentinel_where_a_number_belongs_is_not_a_number(monkeypatch):
    """`--format=nounits` strips the unit, not the sentinel: a field the driver
    cannot read comes back as `[N/A]` or `[Insufficient Permissions]`."""
    _smi(monkeypatch, "0, [N/A], [N/A], [N/A]\n")
    sample = gpu_mod.probe_load()
    assert sample.util_pct is None
    assert sample.used_mb is None


def test_a_card_reporting_memory_but_not_utilisation_still_contributes_memory(monkeypatch):
    """Each field is taken on its own, so a partial answer is not a lost one."""
    _smi(monkeypatch, "0, [N/A], 8000, 24564\n")
    sample = gpu_mod.probe_load()
    assert sample.util_pct is None
    assert (sample.used_mb, sample.total_mb) == (8000, 24564)


# --------------------------------------------------------------------------
# what it reports when it can read
# --------------------------------------------------------------------------


def test_utilisation_is_the_busiest_card_not_the_average(monkeypatch):
    """A two-card machine with one card saturated cannot take more work.

    Averaging would report it as half busy, which is the reading the hub's
    back-pressure gate would act on. PAIR's scanner takes the maximum for the
    same reason.
    """
    _smi(monkeypatch, TWO_CARDS_BUSY)
    assert gpu_mod.probe_load().util_pct == 97


def test_memory_is_summed_across_cards(monkeypatch):
    _smi(monkeypatch, TWO_CARDS_BUSY)
    sample = gpu_mod.probe_load()
    assert (sample.used_mb, sample.total_mb) == (20500, 28660)


def test_the_summed_total_is_not_the_number_that_decides_what_fits(monkeypatch):
    """Two correct answers to "how much VRAM", and nothing labels which is which.

    `probe_load().total_mb` describes the MACHINE: every card added together.
    That is the figure the fleet page shows. `best_gpu().vram_mb` describes the
    largest single CARD, and that is the one `_fitting_model_aliases` divides
    by 1024 and compares a model's `vram_gb` against.

    On a mixed machine they differ by the size of the smaller card, and reading
    the first as the second has already cost a merged change that advertised
    nothing: this fleet's 8192 + 16311 = 24503 was recorded as one card's
    capacity, so an entry at 16 GB looked like a fit on a 15.93 GB card.

    The two shapes below are the two queries the module actually issues --
    `_LOAD_FIELDS` and `_BASE_FIELDS` -- so the numbers cannot be made to agree
    by feeding one output to both parsers.
    """
    _smi(monkeypatch, "0, 40, 10151, 16311\n1, 3, 2501, 8192\n")  # _LOAD_FIELDS
    summed = gpu_mod.probe_load().total_mb

    gpu_mod.reset_probe_cache()
    _smi(monkeypatch, "0, RTX 5060 Ti, 16311, 581\n1, RTX 3070, 8192, 581\n")  # _BASE_FIELDS
    biggest = gpu_mod.best_gpu()

    assert summed == 24503
    assert biggest is not None
    assert biggest.vram_mb == 16311
    assert summed > biggest.vram_mb, "the sum must never be read as one card"


def test_an_impossible_utilisation_is_ignored(monkeypatch):
    """A card reporting 250% is a driver bug, not a card. The hub rejects it
    too; rejecting on both sides means neither has to trust the other."""
    _smi(monkeypatch, "0, 250, 100, 200\n")
    assert gpu_mod.probe_load().util_pct is None


def test_a_cached_reading_says_how_old_it_is(monkeypatch):
    """`sample_age_ms` is the whole reason the hub can trust a cached probe.

    The clock is driven by hand because real elapsed time inside a test is
    sub-millisecond, so `age_ms` is 0 whether the code computes it or not. A
    first draft of this test asserted `age_ms >= 0` and a mutant that returned
    the cached sample untouched -- claiming a second-old reading was current --
    survived it. The hub folds `sample_age_ms` into whether a sample may move
    the EWMA at all, so a probe that under-reports its own age is a probe that
    launders stale numbers into a live decision.
    """
    calls = []
    clock = [1000.0]

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, TWO_CARDS_BUSY, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    monkeypatch.setattr(gpu_mod.time, "monotonic", lambda: clock[0])
    gpu_mod.reset_load_cache()

    assert gpu_mod.probe_load().age_ms == 0

    # Still inside `_LOAD_CACHE_TTL`. A binary-exact step on purpose: 1.4 gives
    # 1.3999999999999773, which `int()` truncates to 1399 and which then reads
    # like a real defect rather than the float arithmetic it is.
    clock[0] += 1.5
    second = gpu_mod.probe_load()
    assert len(calls) == 1, "the second read should come from the cache"
    assert second.age_ms == 1500
    assert second.util_pct == 97

    clock[0] += 1.0  # now past it
    assert gpu_mod.probe_load().age_ms == 0
    assert len(calls) == 2


def test_a_failure_is_not_cached(monkeypatch):
    """A driver that is missing or refusing is worth re-testing at the caller's
    cadence; caching the failure would make a worker that recovers look broken
    for the life of the TTL."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 6, "", "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    gpu_mod.reset_load_cache()

    gpu_mod.probe_load()
    gpu_mod.probe_load()
    assert len(calls) == 2


def test_the_static_probe_still_works_through_the_shared_runner(monkeypatch):
    """`_run_smi` was extracted out of `_query`, so the identity probe has to
    keep answering exactly as it did -- including its no-driver cause."""
    _smi(monkeypatch, "0, NVIDIA GeForce RTX 4090, 24564, 580.00\n")
    gpu_mod.reset_probe_cache()
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    cards, reason = gpu_mod.probe_gpu()
    assert [c.vram_mb for c in cards] == [24564]
    assert reason == ""

    _smi(monkeypatch, raises=FileNotFoundError)
    gpu_mod.reset_probe_cache()
    cause, cards, reason = gpu_mod.probe_gpu_detail()
    assert (cause, cards, reason) == ("no_driver", [], "nvidia-smi not found")


# --------------------------------------------------------------------------
# residency, which is an inference and says so
# --------------------------------------------------------------------------


def test_a_model_just_run_is_reported_as_resident():
    telemetry.note_model_ran("qwen-image-edit", now=100.0)
    assert telemetry.resident_models(now=101.0) == ["qwen-image-edit"]


def test_a_model_run_long_ago_is_not():
    """The guess has to expire. A machine that switched tasks an hour ago is
    not still holding the old checkpoint, and claiming so would send it work it
    has to load anyway -- the exact cost the report exists to avoid."""
    telemetry.note_model_ran("wan2.2-t2v", now=100.0)
    assert telemetry.resident_models(now=100.0 + telemetry._RESIDENCY_TTL + 1) == []


def test_the_most_recent_model_is_reported_first():
    telemetry.note_model_ran("a", now=100.0)
    telemetry.note_model_ran("b", now=200.0)
    assert telemetry.resident_models(now=201.0) == ["b", "a"]


def test_the_table_is_bounded_and_drops_the_least_recent():
    """A worker that has genuinely run seventeen distinct models inside the TTL
    has certainly evicted the early ones, so the table's bound and the engine's
    eviction order are the same order."""
    for i in range(telemetry._RESIDENCY_MAX + 1):
        telemetry.note_model_ran(f"m{i}", now=100.0 + i)
    resident = telemetry.resident_models(now=200.0)
    assert len(resident) == telemetry._RESIDENCY_MAX
    assert "m0" not in resident


def test_an_empty_slug_is_not_a_model():
    telemetry.note_model_ran("", now=100.0)
    assert telemetry.resident_models(now=100.0) == []


# --------------------------------------------------------------------------
# the report body
# --------------------------------------------------------------------------


def test_an_unreadable_card_is_omitted_rather_than_sent_as_null(monkeypatch):
    """The hub accepts both, and leaving the key out is the clearer statement
    of "we did not measure" for anyone reading a request log."""
    _smi(monkeypatch, raises=FileNotFoundError)
    body = telemetry.build_report(now=100.0)
    assert "gpu_utilization_pct" not in body
    assert "vram_used_mb" not in body
    assert body["loaded_models"] == []


def test_a_readable_card_fills_the_body(monkeypatch):
    _smi(monkeypatch, TWO_CARDS_BUSY)
    telemetry.note_model_ran("wan2.2-t2v", now=100.0)
    body = telemetry.build_report(now=100.0)
    assert body["gpu_utilization_pct"] == 97
    assert body["vram_total_mb"] == 28660
    assert body["loaded_models"] == ["wan2.2-t2v"]


# --------------------------------------------------------------------------
# when to spend a round trip
# --------------------------------------------------------------------------


def test_the_first_report_always_goes():
    reporter = telemetry.TelemetryReporter(interval=30.0)
    assert reporter.should_report(10, now=100.0) is True


def test_a_quiet_card_reports_on_the_interval_and_not_between():
    reporter = telemetry.TelemetryReporter(interval=30.0)
    reporter.mark_sent(10, now=100.0)
    assert reporter.should_report(12, now=110.0) is False
    assert reporter.should_report(12, now=130.0) is True


def test_idle_to_saturated_does_not_wait_for_the_interval():
    """The one transition the hub acts on. Waiting a full interval to report it
    is waiting a full interval before back-pressure can see it."""
    reporter = telemetry.TelemetryReporter(interval=30.0)
    reporter.mark_sent(5, now=100.0)
    assert reporter.should_report(95, now=101.0) is True


def test_a_card_that_cannot_be_read_does_not_trigger_the_delta_path():
    """`None` is not a big change from anything; it is the absence of a change.
    Treating it as one would report on every loop iteration forever on a
    machine with no driver -- which is the machine least worth reporting."""
    reporter = telemetry.TelemetryReporter(interval=30.0)
    reporter.mark_sent(50, now=100.0)
    assert reporter.should_report(None, now=101.0) is False


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------


def test_the_agent_records_what_it_ran_and_reports_on_every_loop():
    from pathlib import Path

    source = Path("worker_agent/agent.py").read_text(encoding="utf-8")
    assert "telemetry.note_model_ran(model)" in source
    assert "await _report_telemetry(transport, worker_name, telemetry_reporter)" in source


def test_the_probe_runs_off_the_event_loop():
    """`nvidia-smi` is a subprocess spawn. The readiness path learned this the
    hard way; an `async def` that shells out on every loop iteration is the same
    defect written twice."""
    from pathlib import Path

    source = Path("worker_agent/agent.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread(telemetry.build_report)" in source
