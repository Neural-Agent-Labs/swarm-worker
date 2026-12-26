"""`launcher.py install` gives everybody the engine this worker was tested with.

`engine-pin.json` named an upstream commit and nothing read it: install cloned
the tip of upstream `main`, and `start` pulled that tip again on every launch.
So the version a new machine got depended on the day it was installed, it had
never been run by us, and the two files we add to the engine (`engine-overlay/`)
were missing from it although the model list refers to one of them.

Three more things stood between a fresh clone and a running worker, and each of
them is asserted here on the command the launcher really builds:

  * upstream's setup.py records its environment as `./env_venv`, relative to the
    ENGINE directory. The launcher looked for it in its own, did not find it,
    and fell back to the interpreter it was itself running on;
  * the check that the engine imports was run without saying where the engine is;
  * the start scripts only looked for an environment called `env`.

git is real here (a small upstream built in `tmp_path`); pip and the engine's
own setup are not.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import launcher

ROOT = Path(__file__).resolve().parent.parent
OVERLAY_FILE = "defaults/ours.json"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")

# What upstream's setup.py leaves behind, and nothing else: an environment next
# to it and an envs.json that names it relative to itself.
SETUP_PY = """
import json, os, pathlib
rel = os.path.join("env_venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join("env_venv", "bin", "python")
p = pathlib.Path(rel); p.parent.mkdir(parents=True); p.write_text("")
json.dump({"active": "env_venv", "envs": {"env_venv": {"type": "venv", "path": os.path.join(".", "env_venv")}}}, open("envs.json", "w"))
"""


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout.strip()


def _commit(repo: Path, version: str) -> str:
    (repo / "wgp.py").write_text(f"VERSION = {version!r}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", version)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A machine with this worker on it and no engine yet."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    (upstream / "setup.py").write_text(SETUP_PY, encoding="utf-8")
    (upstream / ".gitignore").write_text("env_venv\nenvs.json\n", encoding="utf-8")
    old = _commit(upstream, "old")
    pinned = _commit(upstream, "pinned")
    head = _commit(upstream, "head")

    root = tmp_path / "worker"
    overlay = root / "engine-overlay" / OVERLAY_FILE
    overlay.parent.mkdir(parents=True)
    overlay.write_text('{"ours": 1}', encoding="utf-8")

    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "ENGINE_DIR", root / "Wan2GP")
    monkeypatch.setattr(launcher, "WORKER_DIR", root / ".worker")
    monkeypatch.setattr(launcher, "SNAPSHOTS_DIR", root / ".worker" / "snapshots")
    monkeypatch.setattr(launcher, "VERSION_FILE", root / ".worker" / "version.json")
    monkeypatch.setattr(launcher, "UPDATE_LOG", root / ".worker" / "update.log")
    monkeypatch.setattr(launcher, "ENGINE_REPO", str(upstream))
    monkeypatch.setattr(launcher, "ENGINE_PIN_FILE", root / "engine-pin.json", raising=False)
    monkeypatch.setattr(launcher, "ENGINE_OVERLAY_DIR", root / "engine-overlay", raising=False)
    monkeypatch.setattr(launcher, "smoke_test", lambda: True)

    pip: list[str] = []
    real = launcher.run

    def run(cmd, *args, **kwargs):
        if isinstance(cmd, str):
            pip.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(launcher, "run", run)

    class Box:
        engine = root / "Wan2GP"
        commits = {"old": old, "pinned": pinned, "head": head}
        commands = pip

        @staticmethod
        def pin(commit: str) -> None:
            (root / "engine-pin.json").write_text(
                json.dumps({
                    "upstream_commit": commit,
                    "overlay": {OVERLAY_FILE: hashlib.sha256(overlay.read_bytes()).hexdigest()},
                }),
                encoding="utf-8",
            )

        @staticmethod
        def at() -> str:
            return _git(root / "Wan2GP", "rev-parse", "HEAD")

    Box.pin(pinned)
    return Box


def test_a_new_install_gets_the_pinned_commit_and_not_the_tip(box):
    launcher.cmd_install()
    assert box.at() == box.commits["pinned"]
    assert "pinned" in (box.engine / "wgp.py").read_text(encoding="utf-8")


def test_a_new_install_gets_the_files_we_add_to_the_engine(box):
    launcher.cmd_install()
    assert (box.engine / OVERLAY_FILE).read_text(encoding="utf-8") == '{"ours": 1}'


def test_a_start_does_not_move_a_pinned_engine_to_the_tip(box):
    """`start` and `start-earn` run `cmd_update` on every launch."""
    launcher.cmd_install()
    assert launcher.cmd_update() is True
    assert box.at() == box.commits["pinned"]


def test_an_update_follows_the_pin_when_the_pin_moves(box):
    box.pin(box.commits["old"])
    launcher.cmd_install()
    assert box.at() == box.commits["old"]
    box.pin(box.commits["pinned"])
    assert launcher.cmd_update() is True
    assert box.at() == box.commits["pinned"]


def test_the_tip_is_there_for_somebody_who_asks_for_it(box):
    launcher.cmd_install(latest_engine=True)
    assert box.at() == box.commits["head"]
    # ...and the next start leaves it alone rather than taking it back.
    assert launcher.cmd_update() is True
    assert box.at() == box.commits["head"]


def test_an_engine_with_our_own_merge_on_top_is_left_alone(box):
    """The development machine: the pin is an ancestor of a local commit that
    is on no remote. Checking the pin out would take that commit off the disk
    the engine is run from."""
    launcher.cmd_install()
    _git(box.engine, "add", "-A")
    _git(box.engine, "commit", "-q", "-m", "ours")
    ours = box.at()
    assert launcher.cmd_update() is True
    assert box.at() == ours


def test_an_engine_that_went_its_own_way_is_not_overwritten(box):
    """Local commits, and a pin they do not contain."""
    box.pin(box.commits["old"])
    launcher.cmd_install()
    _git(box.engine, "add", "-A")
    _git(box.engine, "commit", "-q", "-m", "ours")
    ours = box.at()
    box.pin(box.commits["pinned"])
    assert launcher.cmd_update() is False
    assert box.at() == ours


def test_an_install_that_was_cut_short_is_finished_at_the_pin(box):
    """The clone is there and its files are not."""
    subprocess.run(["git", "clone", "-q", "--no-checkout", launcher.ENGINE_REPO, str(box.engine)], check=True)
    launcher.cmd_install()
    assert box.at() == box.commits["pinned"]
    assert (box.engine / "wgp.py").exists()


def test_an_engine_that_is_already_there_and_older_is_brought_to_the_pin(box):
    subprocess.run(["git", "clone", "-q", launcher.ENGINE_REPO, str(box.engine)], check=True)
    _git(box.engine, "checkout", "-q", box.commits["old"])
    launcher.cmd_install()
    assert box.at() == box.commits["pinned"]


def test_an_owners_edit_to_one_of_our_files_survives_a_start(box):
    launcher.cmd_install()
    (box.engine / OVERLAY_FILE).write_text("edited", encoding="utf-8")
    launcher.cmd_update()
    assert (box.engine / OVERLAY_FILE).read_text(encoding="utf-8") == "edited"
    (box.engine / OVERLAY_FILE).unlink()
    launcher.cmd_update()
    assert (box.engine / OVERLAY_FILE).read_text(encoding="utf-8") == '{"ours": 1}'


def test_an_unknown_pin_stops_the_install_and_says_so(box, capsys):
    """Going on with whatever was cloned is how nobody noticed the first time."""
    box.pin("0" * 40)
    with pytest.raises(SystemExit):
        launcher.cmd_install()
    assert "0" * 12 in capsys.readouterr().out


def test_an_older_engine_is_not_set_up_when_the_pin_cannot_be_reached(box, capsys):
    """There is an engine to go on with here, which is what makes it tempting."""
    subprocess.run(["git", "clone", "-q", launcher.ENGINE_REPO, str(box.engine)], check=True)
    _git(box.engine, "checkout", "-q", box.commits["old"])
    box.pin("0" * 40)
    with pytest.raises(SystemExit):
        launcher.cmd_install()
    assert not (box.engine / "envs.json").exists()
    assert not box.commands


def test_status_does_not_call_a_missing_engine_up_to_date(box, capsys):
    launcher.cmd_status()
    line = next(x for x in capsys.readouterr().out.splitlines() if "Engine update:" in x)
    assert "Up to date" not in line and "not installed" in line


def _lose_git(monkeypatch):
    """The program is not there: subprocess raises before running anything."""
    def gone(cmd, *args, **kwargs):
        if not isinstance(cmd, str) and cmd[0] == "git":
            raise FileNotFoundError(2, "No such file or directory", "git")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(launcher, "run", gone)
    monkeypatch.setattr(launcher.shutil, "which", lambda *a, **k: None)


def test_a_worker_still_starts_when_git_has_gone_missing(box, monkeypatch, capsys):
    launcher.cmd_install()
    _lose_git(monkeypatch)
    assert launcher.cmd_update() is True
    launcher.cmd_status()


def test_an_install_without_git_says_that_git_is_what_is_missing(box, monkeypatch, capsys):
    """The source release is a zip, so a person can get this far without it."""
    _lose_git(monkeypatch)
    with pytest.raises(SystemExit):
        launcher.cmd_install()
    assert "git is not on this computer" in capsys.readouterr().out


def test_our_packages_go_into_the_environment_the_engine_setup_made(box):
    launcher.cmd_install()
    installs = [c for c in box.commands if "pip install" in c]
    assert installs, "the launcher never installed its own dependencies"
    for command in installs:
        assert str(box.engine / "env_venv") in command, command
        assert sys.executable not in command


@pytest.mark.parametrize("kind", ["venv", "uv", "conda"])
def test_an_environment_recorded_relative_to_the_engine_is_found(box, kind):
    env = box.engine / "env_x"
    rel = Path("Scripts/python.exe") if launcher.IS_WIN else Path("bin/python")
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_text("", encoding="utf-8")
    (box.engine / "envs.json").write_text(
        json.dumps({"active": "x", "envs": {"x": {"type": kind, "path": "./env_x"}}}), encoding="utf-8",
    )
    assert Path(launcher.resolve_python()) == env / rel


def test_an_absolute_environment_path_still_works(box, tmp_path):
    env = tmp_path / "elsewhere"
    rel = Path("Scripts/python.exe") if launcher.IS_WIN else Path("bin/python")
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_text("", encoding="utf-8")
    box.engine.mkdir()
    (box.engine / "envs.json").write_text(
        json.dumps({"active": "x", "envs": {"x": {"type": "venv", "path": str(env)}}}), encoding="utf-8",
    )
    assert Path(launcher.resolve_python()) == env / rel


def test_the_smoke_test_is_told_where_the_engine_is(monkeypatch):
    seen: dict = {}

    def run(cmd, **kwargs):
        seen.update(kwargs.get("env_vars") or {})
        return subprocess.CompletedProcess(cmd, 0, "SMOKE_OK", "")

    monkeypatch.setattr(launcher, "run", run)
    assert launcher.smoke_test() is True
    assert seen.get("NAL_WAN2GP_WAN2GP_PATH") == str(launcher.ENGINE_DIR)


@pytest.mark.parametrize("script", ["nal-worker.bat", "nal-worker.sh"])
def test_the_start_scripts_look_where_the_engine_setup_puts_its_environment(script):
    """`env_venv` and `env_uv` are the names upstream's setup.py proposes."""
    text = (ROOT / script).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().lower().startswith(("rem", "#"))
    )
    for name in ("env_venv", "env_uv"):
        assert name in code, f"{script} never looks in Wan2GP/{name}"
