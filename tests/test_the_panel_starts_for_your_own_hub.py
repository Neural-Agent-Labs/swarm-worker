"""The panel's button works for a machine whose only hub is one you run.

`launcher.py start-earn` accepts a hub key with no NAL account. The panel did
not: its one big button said "Sign in", and `/api/worker/start` answered "Log
in, or create/join a local group first". So the way in that the SWARM Lite
README documents stopped at the first screen of the worker's own panel.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

import worker_agent.config as wc
import worker_agent.group_cli as group_cli
from worker_gui import server

PAGE = Path(server.__file__).parent / "static" / "index.html"


@pytest.fixture(autouse=True)
def nobody_signed_in(tmp_path, monkeypatch):
    for name in ("SWARM_HUB_URL", "SWARM_HUB_KEY", *(f"NAL_NET_{s}" for s in wc._ENV_OVERRIDABLE.values())):
        monkeypatch.delenv(name, raising=False)
    # `load_config`'s default path is bound when it is defined.
    monkeypatch.setattr(wc.load_config, "__defaults__", (tmp_path / "config.json",))
    monkeypatch.setattr(group_cli, "active_memberships", lambda: [])
    spawned: list[list[str]] = []
    monkeypatch.setattr(server, "_spawn", lambda kind, argv, **kw: spawned.append(argv) or True)
    monkeypatch.setattr(server.drain, "clear", lambda: None)
    monkeypatch.setattr(server, "_want_worker", False)
    return spawned


def test_a_hub_key_is_enough_to_press_start(nobody_signed_in, monkeypatch):
    monkeypatch.setenv("SWARM_HUB_URL", "http://hub.lan:8787")
    monkeypatch.setenv("SWARM_HUB_KEY", "nfp_x")
    assert asyncio.run(server.worker_start())["ok"] is True
    assert nobody_signed_in == [["launcher.py", "start-earn"]]


def test_a_machine_with_nowhere_to_work_is_still_refused(nobody_signed_in):
    answer = asyncio.run(server.worker_start())
    assert answer["ok"] is False and "SWARM_HUB_KEY" in answer["error"]
    assert nobody_signed_in == []


def test_a_key_for_a_hub_that_is_switched_off_is_nowhere_to_work(monkeypatch):
    monkeypatch.setenv("SWARM_HUB_URL", "off")
    monkeypatch.setenv("SWARM_HUB_KEY", "nfp_x")
    assert server._has_work_source() is False


@pytest.mark.parametrize("key,expected", [("nfp_x", True), ("", False)])
def test_the_page_is_told_whether_there_is_work_to_do(monkeypatch, key, expected):
    monkeypatch.setenv("SWARM_HUB_KEY", key)
    assert asyncio.run(server.state())["work_source"] is expected


def test_the_button_says_sign_in_only_when_there_is_no_work_source():
    page = PAGE.read_text(encoding="utf-8")
    branch = re.search(r"else if \(([^)]*)\) \{\s*setPill\(\"off\", \"Not signed in\"\)", page)
    assert branch and branch.group(1) == "!s.work_source"
