"""Surviving a release that installs perfectly and then does not run.

This is the failure the updater's own backup never covered. It guards the copy,
and is deleted the moment the copy succeeds — so an import error, a crash on
the first poll, or a panel that cannot bind left the machine on the broken
build with nothing to go back to. `version.json` had already been bumped, so
`_is_newer` refused to re-apply, and the machine waited for a *newer* release
that only exists once somebody notices.

The tests that matter here are the ones about a guard that is itself failing:
it must never be the reason a worker will not start, and it must not loop —
rolling back, re-downloading the same bad build, and rolling back again.
"""

from __future__ import annotations

import json

import pytest

from worker_agent import bootguard


@pytest.fixture(autouse=True)
def elsewhere(tmp_path, monkeypatch):
    """Point every path in the module at a scratch tree.

    The module resolves them from `__file__` on purpose — it has to work when
    imports are broken — so they are patched rather than injected.
    """
    root = tmp_path / "install"
    (root / "worker_agent").mkdir(parents=True)
    (root / "worker_gui").mkdir(parents=True)
    monkeypatch.setattr(bootguard, "ROOT", root)
    monkeypatch.setattr(bootguard, "WORKER_DIR", root / ".worker")
    monkeypatch.setattr(bootguard, "VERSION_FILE", root / ".worker" / "version.json")
    monkeypatch.setattr(bootguard, "ROLLBACK_DIR", root / ".worker" / "rollback")
    return root


def _state() -> dict:
    return json.loads(bootguard.VERSION_FILE.read_text(encoding="utf-8-sig"))


def _install(root, version: str, content: str) -> None:
    (root / "worker_agent" / "agent.py").write_text(content, encoding="utf-8")
    (root / "worker_gui" / "server.py").write_text(content, encoding="utf-8")
    bootguard.VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    bootguard.VERSION_FILE.write_text(
        json.dumps({"version": version, "state": "good"}), encoding="utf-8-sig"
    )


# -- the ordinary case ------------------------------------------------------


def test_a_version_nobody_is_worried_about_is_left_alone(elsewhere):
    _install(elsewhere, "0.3.4", "works")
    assert bootguard.check() == 0
    assert _state() == {"version": "0.3.4", "state": "good"}


def test_a_working_update_promotes_itself_and_stops_counting(elsewhere):
    _install(elsewhere, "0.3.4", "works")
    bootguard.keep_as_good("0.3.4")
    _install(elsewhere, "0.3.5", "also works")
    bootguard.record_installed("0.3.5", "0.3.4")

    bootguard.check()
    assert _state()["attempts"] == 1
    assert bootguard.promote("ran for two minutes") is True

    for _ in range(10):
        bootguard.check()
    assert _state()["state"] == "good"
    assert _state()["version"] == "0.3.5"


def test_promoting_something_not_on_probation_changes_nothing(elsewhere):
    _install(elsewhere, "0.3.4", "works")
    assert bootguard.promote() is False


# -- the case it exists for -------------------------------------------------


def test_a_build_that_never_starts_is_rolled_back(elsewhere):
    _install(elsewhere, "0.3.4", "the good version")
    bootguard.keep_as_good("0.3.4")
    _install(elsewhere, "0.3.5", "the broken version")
    bootguard.record_installed("0.3.5", "0.3.4")

    # three launches that never reach the promotion point
    for _ in range(bootguard.MAX_ATTEMPTS + 1):
        bootguard.check()

    assert (elsewhere / "worker_agent" / "agent.py").read_text() == "the good version"
    assert (elsewhere / "worker_gui" / "server.py").read_text() == "the good version"
    assert _state()["version"] == "0.3.4"
    assert _state()["state"] == "good"


def test_the_bad_version_is_not_installed_a_second_time(elsewhere):
    """Without this the machine loops: roll back, find the same manifest, fetch
    the same broken build, roll back again, forever."""
    _install(elsewhere, "0.3.4", "good")
    bootguard.keep_as_good("0.3.4")
    _install(elsewhere, "0.3.5", "broken")
    bootguard.record_installed("0.3.5", "0.3.4")
    for _ in range(bootguard.MAX_ATTEMPTS + 1):
        bootguard.check()

    assert bootguard.blocked_versions() == ["0.3.5"]


def test_one_bad_launch_is_not_enough_to_roll_back(elsewhere):
    """A machine that lost power mid-start should not be told its software is
    broken."""
    _install(elsewhere, "0.3.4", "good")
    bootguard.keep_as_good("0.3.4")
    _install(elsewhere, "0.3.5", "new")
    bootguard.record_installed("0.3.5", "0.3.4")

    bootguard.check()
    assert (elsewhere / "worker_agent" / "agent.py").read_text() == "new"


def test_a_first_install_with_nothing_to_return_to_stops_complaining(elsewhere):
    _install(elsewhere, "0.3.5", "the only version there has ever been")
    bootguard.record_installed("0.3.5", "")
    for _ in range(bootguard.MAX_ATTEMPTS + 2):
        bootguard.check()
    assert _state()["state"] == "good"
    assert _state()["version"] == "0.3.5"


def test_a_kept_generation_is_replaced_not_accumulated(elsewhere):
    _install(elsewhere, "0.3.3", "three")
    bootguard.keep_as_good("0.3.3")
    _install(elsewhere, "0.3.4", "four")
    bootguard.keep_as_good("0.3.4")

    kept = sorted(p.name for p in bootguard.ROLLBACK_DIR.iterdir())
    assert kept == ["worker_agent-0.3.4", "worker_gui-0.3.4"]


# -- the guard failing ------------------------------------------------------


def test_an_unreadable_version_file_is_not_a_reason_to_refuse_to_start(elsewhere):
    bootguard.VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    bootguard.VERSION_FILE.write_text("{ not json", encoding="utf-8")
    assert bootguard.check() == 0


def test_no_version_file_at_all_is_fine(elsewhere):
    assert bootguard.check() == 0


def test_a_rollback_with_nothing_kept_leaves_the_machine_running(elsewhere):
    """Better a suspect version that starts than an empty package directory."""
    _install(elsewhere, "0.3.5", "suspect")
    bootguard.record_installed("0.3.5", "0.3.4")  # names a version never kept
    for _ in range(bootguard.MAX_ATTEMPTS + 1):
        assert bootguard.check() == 0
    assert (elsewhere / "worker_agent" / "agent.py").read_text() == "suspect"
    assert _state()["version"] == "0.3.5"


def test_keeping_a_generation_never_raises(elsewhere, monkeypatch):
    """It runs inside an update that has already succeeded. Failing here must
    not turn a good update into a failed one."""
    import shutil

    def boom(*_a, **_k):
        raise OSError("no space left on device")

    monkeypatch.setattr(shutil, "copytree", boom)
    bootguard.keep_as_good("0.3.4")  # must not raise


# -- staged rollout ---------------------------------------------------------


def test_a_machine_keeps_its_bucket_for_a_given_version():
    a = bootguard.rollout_bucket("0.3.5", "machine-one")
    assert a == bootguard.rollout_bucket("0.3.5", "machine-one")
    assert 0 <= a < 100


def test_raising_the_percentage_adds_machines_rather_than_reshuffling():
    """The property that makes 5 → 25 → 100 a rollout rather than a lottery
    run three times."""
    machines = [f"machine-{i}" for i in range(500)]
    at_25 = {m for m in machines if bootguard.rollout_bucket("0.3.5", m) < 25}
    at_50 = {m for m in machines if bootguard.rollout_bucket("0.3.5", m) < 50}
    assert at_25 < at_50


def test_two_versions_do_not_pick_the_same_machines():
    """Otherwise the same unlucky machines are the guinea pigs every release."""
    machines = [f"machine-{i}" for i in range(500)]
    first = {m for m in machines if bootguard.rollout_bucket("0.3.5", m) < 10}
    second = {m for m in machines if bootguard.rollout_bucket("0.3.6", m) < 10}
    assert first != second


def test_the_spread_is_roughly_even():
    machines = [f"machine-{i}" for i in range(2000)]
    inside = sum(1 for m in machines if bootguard.rollout_bucket("0.3.5", m) < 25)
    assert 400 < inside < 600  # 25% of 2000, with room for the hash
