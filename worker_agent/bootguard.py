"""Put the last working version back when the new one will not start.

## What this exists to survive

`self_update.py` takes a backup before it overlays, and that backup covers
exactly one failure: the *copy* going wrong. It is deleted the moment the copy
succeeds. So a release that unpacks perfectly and then does not run — an import
error, a crash on the first poll, a panel that cannot bind — leaves the machine
on the broken build with nothing to fall back to. Worse, `version.json` has
already been bumped, so `_is_newer` refuses to apply the same version again and
the machine sits there until a *newer* release exists. "Wait for us to notice
and ship a fix" is not a recovery story for software on somebody else's PC.

So an update lands on probation. It has three launches to prove it starts; the
worker itself promotes it once it has been up a while with a clean poll behind
it. If those launches are used up without a promotion, this puts the previous
version back and records the bad version so it is not downloaded again.

## Why it is a separate module, and why it imports nothing

This runs to rescue code that may be unimportable. `self_update.py` imports
`httpx` at module scope and reaches into `worker_agent.config`; a rollback that
does either is a rollback that fails for a reason unrelated to the thing it
came to fix — the failure mode where the safety net needs the safety net.

Nothing here imports outside the standard library, nothing imports from
`worker_agent`, and the module runs as a plain script:

    python worker_agent/bootguard.py

which works even when `worker_agent/__init__.py` is the file that is broken.
Keep it that way. A convenience import added here is a rollback that stops
working precisely when it is needed.

## What it does not catch

Anything that starts fine and then does the wrong thing — renders that come out
corrupt, a model that loads and produces noise. Probation proves a process
comes up; it does not prove the software is correct. `pull` in the manifest is
the answer for that case, and it is the only part of this that asks a server.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

# Resolved from this file, not from an import, for the reason in the docstring.
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
WORKER_DIR = ROOT / ".worker"
VERSION_FILE = WORKER_DIR / "version.json"
ROLLBACK_DIR = WORKER_DIR / "rollback"

# Launches a version on probation gets to prove itself. Three rather than one
# because a single failure is not always the build's fault -- a machine that
# lost power mid-start should not be told its software is broken.
MAX_ATTEMPTS = 3

# The directories an update replaces, and therefore the ones a rollback puts
# back. Kept in step with `self_update._GUI_DIR` by name, not by import.
_TRACKED = ("worker_agent", "worker_gui")


def _read() -> dict:
    try:
        return json.loads(VERSION_FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def _write(data: dict) -> None:
    try:
        VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        VERSION_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8-sig")
    except OSError as exc:
        _say(f"could not write {VERSION_FILE}: {exc}")


def _say(message: str) -> None:
    # print, not logging: this runs before anything has configured logging, and
    # its audience is whoever is looking at the console window that just opened.
    print(f"  [bootguard] {message}", file=sys.stderr)


def promote(reason: str = "ran cleanly") -> bool:
    """Mark the installed version good. Called by the worker once it is up.

    Deliberately requires no network success. A machine that only ever works
    for a peer group on a switch with nothing queued still has to be able to
    promote, or it would roll back perfectly good software for being idle.
    """
    data = _read()
    if data.get("state") != "probation":
        return False
    data["state"] = "good"
    data["attempts"] = 0
    data["promoted_because"] = reason
    _write(data)
    _say(f"version {data.get('version', '?')} promoted ({reason})")
    return True


def record_installed(version: str, previous: str) -> None:
    """Called by the updater after it applies. Starts the probation clock."""
    data = _read()
    data["version"] = version
    data["state"] = "probation"
    data["attempts"] = 0
    if previous and previous != "0.0.0":
        data["good"] = previous
    _write(data)


def blocked_versions() -> list[str]:
    """Versions this machine has already rolled back out of.

    Consulted before an update is applied. Without it, a machine that rolls
    back finds the same manifest on its next launch, downloads the same bad
    build, and loops -- rolling back forever and never running anything.
    """
    data = _read()
    blocked = data.get("blocked")
    return [str(v) for v in blocked] if isinstance(blocked, list) else []


def _restore_one(name: str, version: str) -> bool:
    source = ROLLBACK_DIR / f"{name}-{version}"
    target = ROOT / name
    if not source.is_dir():
        return False
    try:
        # Copied over rather than swapped, so a rollback interrupted half way
        # leaves a mixture of two versions rather than no code at all. The
        # mixture still starts; an empty package directory does not.
        for item in source.rglob("*"):
            if item.is_dir():
                continue
            dest = target / item.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
        return True
    except Exception as exc:  # noqa: BLE001 - a failed rollback must still return
        _say(f"could not restore {name}: {exc}")
        return False


def check(argv: list[str] | None = None) -> int:
    """Run one launch's worth of the guard. Returns a process exit code.

    Always 0. A guard that can refuse to let the worker start is a guard that
    can take a machine down over a bug in itself, which is a worse failure than
    the one it is here to prevent.
    """
    del argv
    data = _read()
    if data.get("state") != "probation":
        return 0

    version = str(data.get("version") or "?")
    attempts = int(data.get("attempts") or 0) + 1
    data["attempts"] = attempts

    if attempts <= MAX_ATTEMPTS:
        _write(data)
        _say(f"version {version} is on probation (start {attempts} of {MAX_ATTEMPTS})")
        return 0

    good = str(data.get("good") or "")
    if not good:
        # Nothing to go back to: this was the first install. Stop counting
        # rather than complaining on every launch forever.
        _say(f"version {version} keeps failing, but there is no earlier version to restore")
        data["state"] = "good"
        data["attempts"] = 0
        _write(data)
        return 0

    _say(f"version {version} failed to start {MAX_ATTEMPTS} times — restoring {good}")
    restored = [name for name in _TRACKED if _restore_one(name, good)]
    if not restored:
        _say(f"nothing was kept for {good}; leaving {version} in place")
        data["state"] = "good"
        data["attempts"] = 0
        _write(data)
        return 0

    blocked = data.get("blocked")
    blocked = [str(v) for v in blocked] if isinstance(blocked, list) else []
    if version not in blocked:
        blocked.append(version)
    data.update(
        {
            "version": good,
            "state": "good",
            "attempts": 0,
            "blocked": blocked[-16:],
            "rolled_back_from": version,
        }
    )
    _write(data)
    _say(f"restored {', '.join(restored)} at {good}; {version} will not be installed again")
    return 0


def keep_as_good(version: str) -> None:
    """Copy the running code aside as the version to come back to.

    Called by the updater *before* it overlays, so what is kept is the version
    that was working a moment ago. Exactly one generation is kept: code is a
    few megabytes, and the seven gigabytes on this machine are models.
    """
    if not version or version == "0.0.0":
        return
    try:
        ROLLBACK_DIR.mkdir(parents=True, exist_ok=True)
        for stale in ROLLBACK_DIR.iterdir():
            if stale.is_dir() and not stale.name.endswith(f"-{version}"):
                shutil.rmtree(stale, ignore_errors=True)
        for name in _TRACKED:
            source = ROOT / name
            if not source.is_dir():
                continue
            dest = ROLLBACK_DIR / f"{name}-{version}"
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__"))
    except Exception as exc:  # noqa: BLE001 - never fail an update over this
        _say(f"could not keep {version} for rollback: {exc}")


def rollout_bucket(version: str, machine: str) -> int:
    """Which slice of the fleet this machine is in for this version, 0-99.

    Staging is normally something a server decides. Here the percentage rides
    in the signed manifest and each machine works out its own answer, so a
    staged rollout needs no infrastructure at all — publish at 5, watch, edit
    one number to 25, then to 100.

    Deterministic in (machine, version), which is what makes raising the
    percentage *add* machines rather than reshuffle them: a machine that was
    inside 25 is still inside 50.
    """
    import hashlib

    digest = hashlib.sha256(f"{machine}|{version}".encode()).hexdigest()
    return int(digest[:4], 16) % 100


if __name__ == "__main__":
    # Every path above is absolute and derived from this file, so the guard
    # works from whatever directory the launcher happens to be in.
    raise SystemExit(check(sys.argv[1:]))
