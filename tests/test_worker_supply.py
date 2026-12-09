"""Three ways a worker quietly stops being supply (W5).

Each of these looked fine from the outside, which is what made them expensive:

  * the panel is the parent of the engine and the agent, so closing the window
    — or logging out of RDP, or dropping the SSH session — takes the worker off
    the network, and nothing anywhere records that it left;
  * the panel labelled the manifest's declared total "On disk" and showed
    12.7 GB beside a directory holding 40.35 GB, so nobody could reconcile the
    two and the number stopped being trusted;
  * a model that fits in VRAM but not in system RAM renders in twenty-six
    minutes instead of two. The job completes, so no error is raised anywhere
    along the path.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from worker_gui import autostart, server

# ── keeping the worker alive ────────────────────────────────────────────────


def test_the_task_definition_survives_a_crash_and_a_long_run():
    """Without RestartOnFailure this is just a launcher, and without an
    unlimited ExecutionTimeLimit Task Scheduler kills a healthy worker after
    its default 72 hours."""
    xml = autostart._task_xml(start_worker=True)
    assert "<RestartOnFailure>" in xml
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml
    assert "<LogonTrigger>" in xml


def test_the_task_does_not_stop_because_the_machine_is_on_battery():
    xml = autostart._task_xml(start_worker=True)
    assert "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>" in xml
    assert "<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>" in xml


def test_the_task_starts_the_panel_without_a_browser():
    """Nobody is at the keyboard when a logon task fires."""
    xml = autostart._task_xml(start_worker=True)
    assert "--no-browser" in xml
    assert "--autostart" in xml


def test_autostart_without_earning_is_a_different_task():
    xml = autostart._task_xml(start_worker=False)
    assert "--no-browser" in xml
    assert "--autostart" not in xml


def test_the_task_xml_is_well_formed():
    """schtasks /XML rejects the whole definition on any malformation, with a
    message that does not say what was wrong."""
    from xml.dom.minidom import parseString

    parseString(autostart._task_xml(start_worker=True))


def test_a_windows_path_with_an_ampersand_does_not_break_the_definition():
    from pathlib import Path
    from xml.dom.minidom import parseString

    with patch.object(autostart, "_entry_point", lambda: Path("C:/A & B/launcher_gui.py")):
        parseString(autostart._task_xml(start_worker=True))


@pytest.mark.skipif(os.name != "nt", reason="Task Scheduler and winreg are Windows-only")
def test_a_refused_task_falls_back_to_the_startup_registry():
    """A logon trigger needs elevation on a default install, and the panel is
    normally started by double-clicking. Failing outright would leave the very
    people who need this with nothing."""
    with patch.object(autostart, "_run", MagicMock(return_value=(1, "ERROR: Access is denied."))):
        try:
            result = autostart.install(start_worker=True)
            assert result["ok"] is True
            assert result["method"] == "registry"
            # And it is honest about what the fallback does not do.
            assert result["restarts_on_crash"] is False
            assert autostart.status()["method"] == "registry"
        finally:
            autostart._reg_delete()


@pytest.mark.skipif(os.name != "nt", reason="Task Scheduler and winreg are Windows-only")
def test_turning_it_off_removes_both_mechanisms():
    with patch.object(autostart, "_run", MagicMock(return_value=(1, "ERROR: Access is denied."))):
        autostart.install(start_worker=True)
    with patch.object(autostart, "_run", MagicMock(return_value=(0, ""))):
        assert autostart.uninstall()["ok"] is True
    assert autostart._reg_read() is None


# ── the supervisor ──────────────────────────────────────────────────────────


def test_a_users_stop_is_not_treated_as_a_crash(monkeypatch):
    """`_want_worker` is cleared before the kill for exactly this reason — a
    supervisor that restarts what the user just stopped is unusable."""
    monkeypatch.setattr(server, "_want_worker", True)
    spawned = []
    monkeypatch.setattr(server, "_spawn", lambda *a, **k: spawned.append(a))

    import asyncio

    asyncio.run(server.worker_stop())
    assert server._want_worker is False
    assert spawned == []


def test_the_restart_backoff_gives_up_rather_than_looping_forever():
    """A crash loop must not become a fork bomb against the GPU."""
    assert server._RESTART_BACKOFF[0] < server._RESTART_BACKOFF[-1]
    assert list(server._RESTART_BACKOFF) == sorted(server._RESTART_BACKOFF)
    assert len(server._RESTART_BACKOFF) <= 8


# ── what "on disk" means ────────────────────────────────────────────────────


def test_the_summary_separates_what_is_declared_from_what_is_there():
    """Two different questions with two different answers. Showing one under
    the other's label is how a 27 GB discrepancy went unexplained."""
    import model_manager as mm

    with patch.object(mm, "disk_usage", MagicMock(return_value=(43_000_000_000, ["C:/models"]))):
        summary = mm.get_models_summary()

    assert summary["on_disk_size"].endswith("GB")
    assert summary["measured_trees"] == ["C:/models"]
    assert "declared_size" in summary
    # The old key keeps its old meaning so an older panel is not silently
    # given a number that means something else.
    assert summary["installed_size"] == summary["declared_size"]


def test_a_hardlinked_file_is_counted_once(tmp_path, monkeypatch):
    """A shared HuggingFace cache is laid out with links. Counting one twice
    inflates the very number this change exists to make trustworthy."""
    import model_manager as mm

    tree = tmp_path / "ckpts"
    tree.mkdir()
    real = tree / "weights.bin"
    real.write_bytes(b"x" * 1024)
    try:
        os.link(real, tree / "alias.bin")
    except (OSError, AttributeError, NotImplementedError):
        pytest.skip("this filesystem does not support hard links")

    monkeypatch.setattr(mm, "_model_trees", lambda: [tree])
    total, counted = mm.disk_usage(force=True)
    assert total == 1024
    assert counted == [str(tree)]


def test_measuring_survives_a_file_that_vanishes(tmp_path, monkeypatch):
    """A download finishing mid-walk renames its `.part` file out from under
    us. A missing file is worth zero bytes, not a failed measurement."""
    import model_manager as mm

    tree = tmp_path / "ckpts"
    tree.mkdir()
    (tree / "a.bin").write_bytes(b"y" * 10)

    real_stat = os.stat
    calls = {"n": 0}

    def _flaky(path, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("gone")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(mm, "_model_trees", lambda: [tree])
    monkeypatch.setattr(os, "stat", _flaky)
    total, _ = mm.disk_usage(force=True)
    assert total == 0


def test_measuring_survives_a_tree_it_cannot_look_at(tmp_path, monkeypatch):
    """The tree itself, not a file inside it.

    `Path.is_dir()` is forgiving only about *absent* -- it swallows ENOENT,
    ENOTDIR, EBADF and ELOOP and re-raises everything else. `RUNTIME_DIRS`
    points at whole drives, so the errors it re-raises are the ordinary ones: a
    disconnected external disk, a dead network mount, a directory the service
    account cannot read. Any of those took `disk_usage` down, and the panel
    polls it for the status page.

    This went unnoticed because CPython's pathlib decides which errors to
    swallow differently across versions: the same `OSError` propagated on the
    3.11 CI image and did not on the 3.14 here. The test above was green on this
    machine and red in the pipeline for exactly that reason -- so this one
    raises from `is_dir` directly rather than through `os.stat`, and asks the
    same question on every version.
    """
    import model_manager as mm

    good = tmp_path / "reachable"
    good.mkdir()
    (good / "a.bin").write_bytes(b"y" * 10)
    dead = tmp_path / "dead-mount"

    real_is_dir = Path.is_dir

    def _is_dir(self, *a, **k):
        if self.name == "dead-mount":
            raise OSError(13, "Permission denied")
        return real_is_dir(self, *a, **k)

    monkeypatch.setattr(mm, "_model_trees", lambda: [dead, good])
    monkeypatch.setattr(Path, "is_dir", _is_dir)

    total, counted = mm.disk_usage(force=True)

    # The reachable tree is still measured; the unreachable one is skipped, not
    # counted as zero-and-present.
    assert total == 10
    assert counted == [str(good)]


# ── the RAM axis ────────────────────────────────────────────────────────────


def _catalog(*models):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"models": list(models)}
    return resp


class _Cfg:
    hub_url = "https://hub.example"
    api_key = "key-1"
    advertise_underpowered = False


@pytest.fixture(autouse=True)
def _clear_ram_cache():
    server._RAM_CACHE = None
    yield
    server._RAM_CACHE = None


def _patch_env(monkeypatch, *, ram, models, cfg=None):
    monkeypatch.setattr(server, "_system_ram_gb", lambda: ram)
    import worker_agent.config as wac

    monkeypatch.setattr(wac, "load_config", lambda *a, **k: cfg or _Cfg())
    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _catalog(*models))


def test_a_model_wanting_more_ram_than_the_box_has_is_held_back(monkeypatch):
    _patch_env(
        monkeypatch,
        ram=16.0,
        models=[
            {"slug": "ltx2.5-nvfp4", "min_ram_gb": 48},
            {"slug": "t2i", "min_ram_gb": 16},
        ],
    )
    check = server._ram_check(force=True)
    assert [m["slug"] for m in check["underpowered"]] == ["ltx2.5-nvfp4"]
    assert server._excluded_models() == "ltx2.5-nvfp4"


def test_exactly_enough_ram_is_enough(monkeypatch):
    _patch_env(monkeypatch, ram=48.0, models=[{"slug": "ltx2.5-nvfp4", "min_ram_gb": 48}])
    assert server._ram_check(force=True)["underpowered"] == []


def test_the_owner_can_overrule_it(monkeypatch):
    """Slow is not wrong, and only the machine's owner can decide whether slow
    is acceptable. The hub is not involved either way."""

    class _Yes(_Cfg):
        advertise_underpowered = True

    _patch_env(
        monkeypatch,
        ram=16.0,
        models=[{"slug": "ltx2.5-nvfp4", "min_ram_gb": 48}],
        cfg=_Yes(),
    )
    assert server._ram_check(force=True)["underpowered"]  # still reported...
    assert server._excluded_models() == ""  # ...but nothing is withheld


def test_an_uncheckable_catalogue_withholds_nothing(monkeypatch):
    """The gate failing closed would take a worker off the network because the
    hub had a bad minute. It fails open, and says why."""
    monkeypatch.setattr(server, "_system_ram_gb", lambda: 8.0)
    import worker_agent.config as wac

    monkeypatch.setattr(wac, "load_config", lambda *a, **k: _Cfg())
    import httpx

    def _boom(*a, **k):
        raise httpx.ConnectError("hub unreachable")

    monkeypatch.setattr(httpx, "get", _boom)
    check = server._ram_check(force=True)
    assert check["error"]
    assert check.get("checked") is not True
    assert server._excluded_models() == ""


def test_a_401_from_the_gateway_reads_as_sign_in_not_as_all_clear(monkeypatch):
    """Kong rejects unauthenticated requests to everything under /v1/net, so a
    logged-out panel gets a 401 for the catalogue. Reporting that as "nothing
    is under-provisioned" would be the wrong answer stated confidently."""
    monkeypatch.setattr(server, "_system_ram_gb", lambda: 8.0)
    import worker_agent.config as wac

    monkeypatch.setattr(wac, "load_config", lambda *a, **k: _Cfg())
    import httpx

    resp = MagicMock()
    resp.status_code = 401
    monkeypatch.setattr(httpx, "get", lambda *a, **k: resp)
    check = server._ram_check(force=True)
    assert "sign in" in check["error"].lower()
    assert check.get("checked") is not True


def test_a_machine_whose_ram_cannot_be_read_is_left_alone(monkeypatch):
    monkeypatch.setattr(server, "_system_ram_gb", lambda: 0.0)
    import worker_agent.config as wac

    monkeypatch.setattr(wac, "load_config", lambda *a, **k: _Cfg())
    assert server._ram_check(force=True)["underpowered"] == []
    assert server._excluded_models() == ""
