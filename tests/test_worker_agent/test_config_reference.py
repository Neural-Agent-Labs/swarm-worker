"""The config reference has to stay true, because it says it is exhaustive.

`worker-config.example.json` tells the reader, in its own words: "Anything not
listed here is not read, whatever other docs may say." That is a strong claim
and a useful one — it is the file somebody checks before concluding a variable
does nothing. It was wrong about six variables, including both of the ones
that turn self-update and off-LAN groups on, which are exactly the settings a
person goes looking for.

A doc that promises completeness needs a test, or it degrades into the most
misleading kind of documentation: the confident kind.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "worker-config.example.json"

# Where a worker actually reads its environment. `dist/` is a built package and
# `Wan2GP/` is the vendored engine — neither is ours to document here.
SEARCHED = ("worker_agent", "runtimes", "worker_gui", "launcher.py", "launcher_gui.py")

# Read by something other than the worker, so out of scope for this file.
NOT_THE_WORKERS = {
    # The engine's own settings, via pydantic-settings' NAL_WAN2GP_ prefix.
    "NAL_WAN2GP_",
}

# A name in QUOTES — which is what separates code from prose. There are three
# ways the worker reads one (`os.environ`, `get_config_value("agent_update_url")`
# lowercase-suffixed, and `_env_flag("NAL_NET_POSE_EXTRACT")`), and chasing
# each helper meant the scan went stale every time somebody added a fourth.
# Docstrings write them bare or in ``backticks``, so they do not match.
_VAR = re.compile(r"[\"']((?:NAL_(?:NET|WORKER)|SWARM_HUB)_[A-Z0-9_]+)[\"']")
_INDIRECT = re.compile(r"get_config_value\(\s*[\"']([A-Za-z0-9_]+)[\"']")


def _documented() -> set[str]:
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    found: set[str] = set()
    for group in data["_env_overrides"].values():
        if isinstance(group, dict):
            found.update(k for k in group if k != "_comment")
    return found


def _read_by_the_worker() -> dict[str, set[str]]:
    """Every NAL_NET_*/NAL_WORKER_* name the worker reads, and where."""
    where: dict[str, set[str]] = {}
    for entry in SEARCHED:
        target = ROOT / entry
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            rel = str(path.relative_to(ROOT))
            for key in _INDIRECT.findall(text):
                where.setdefault(f"NAL_NET_{key.upper()}", set()).add(rel)
            for name in _VAR.findall(text):
                if any(name.startswith(p) for p in NOT_THE_WORKERS):
                    continue
                where.setdefault(name, set()).add(rel)
    return where


def test_every_variable_the_worker_reads_is_documented():
    read = _read_by_the_worker()
    missing = {name: sorted(files) for name, files in read.items() if name not in _documented()}
    assert not missing, (
        "worker-config.example.json claims to list every variable the worker "
        f"reads, and these are missing: {json.dumps(missing, indent=2)}"
    )


def test_nothing_documented_is_actually_dead():
    """The other direction. A reference that lists a variable nothing reads
    sends somebody to set it and wonder why it changed nothing."""
    read = set(_read_by_the_worker())
    # Set by `load_config` through a generic loop rather than a literal, so
    # they never appear next to `environ` on one line.
    from worker_agent.config import WorkerConfig

    generic = {f"NAL_NET_{f.upper()}" for f in WorkerConfig.__dataclass_fields__}
    dead = sorted(name for name in _documented() if name not in read | generic)
    assert not dead, f"documented but read nowhere: {dead}"


def test_the_reference_still_says_it_is_exhaustive():
    """If that sentence is ever removed, these tests stop being worth having —
    and someone should decide that deliberately rather than by deletion."""
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert "not read" in data["_env_overrides"]["_comment"]
