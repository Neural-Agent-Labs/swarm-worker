"""The README is read by people who have nothing else, so it is held to the code.

It used to promise "$5-20/month", a `launcher.py models` command that never
existed and an 8 GB card for video. Each of those was true to somebody once and
nothing compared it with the program afterwards.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import launcher
from app.services import video_models
from app.t2i import manager as t2i

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _commands() -> list[list[str]]:
    """Every `python launcher.py ...` in a code block or in the text."""
    return [m.split() for m in re.findall(r"python launcher\.py((?: +[a-z-]+)*)", README)]


def _parses(monkeypatch, argv: list[str]) -> bool:
    for name in ("cmd_install", "cmd_start", "cmd_start_earn", "cmd_join_net", "cmd_update", "cmd_rollback", "cmd_status"):
        monkeypatch.setattr(launcher, name, lambda *a, **k: True)
    monkeypatch.setattr("sys.argv", ["launcher.py", *argv])
    try:
        launcher.main()
    except SystemExit as e:
        return not e.code
    return True


def test_every_command_it_names_exists(monkeypatch, capsys):
    named = {c[0] for c in _commands() if c}
    assert {"install", "start-earn", "status"} <= named
    assert not {c for c in named if not _parses(monkeypatch, [c])}


def test_every_flag_in_the_command_table_exists(monkeypatch, capsys):
    values = {"--env": ["venv"], "--host": ["127.0.0.1"], "--port": ["8050"]}
    rows = re.findall(r"^\| `python launcher\.py ([a-z-]+)` \| (.*) \|$", README, re.M)
    assert len(rows) == 7
    bad = []
    for command, text in rows:
        # "Start with `--no-update` afterwards" is about another command.
        flags = [] if command == "rollback" else re.findall(r"`(--[a-z-]+)", text)
        bad += [(command, f) for f in flags if not _parses(monkeypatch, [command, f, *values.get(f, [])])]
    assert not bad


def _model_rows() -> dict[str, tuple[bool, int]]:
    out = {}
    for names, more, gb in re.findall(r"^\| [^|]+ \| (`[^|]+`) \| (more than )?(\d+) GB \|$", README, re.M):
        for name in re.findall(r"`([^`]+)`", names):
            out[name] = (bool(more), int(gb))
    return out


def test_the_memory_it_asks_for_is_the_memory_the_worker_asks_for():
    video = {m.alias: m.min_vram_gb for m in video_models._SPECS}
    image = {s.alias: s.vram_gb for s in t2i._SPECS}
    said = _model_rows()
    assert {k: gb for k, (_, gb) in said.items()} == {**video, **image}
    # A "24 GB" card reports 23.99, and image models are compared with that.
    assert {k for k, (more, _) in said.items() if more} == {k for k, gb in image.items() if gb in (16, 24, 32)}


def test_every_setting_it_names_is_a_setting():
    named = set(re.findall(r"\b((?:SWARM|NAL)_[A-Z_]*[A-Z])\b", README))
    assert "SWARM_HUB_URL" in named and len(named) > 6
    known = set(re.findall(r'"((?:SWARM|NAL)_[A-Z_0-9]+)"', json.dumps(json.loads(
        (ROOT / "worker-config.example.json").read_text(encoding="utf-8")))))
    assert not named - known


@pytest.mark.parametrize("promise", [r"\$\d", r"\bearn (NAL )?credits\b", r"\bper month\b|/month", r"marketplace", r"@todo"])
def test_it_promises_no_money(promise):
    assert not re.search(promise, README, re.I)
