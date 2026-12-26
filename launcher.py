"""SWARM Worker Launcher — cross-platform installer, updater and runner for wan2gp.

Usage:
    python launcher.py install   [--env venv|uv|conda]  First-time GPU setup
    python launcher.py start     [--no-update]           Start worker (default)
    python launcher.py update    [--force]               Update engine + deps
    python launcher.py rollback                          Restore previous version
    python launcher.py status                            Show version & env info

Wraps Wan2GP's own setup.py for GPU-aware installation (torch, CUDA, attention
kernels) and layers our FastAPI service on top with auto-update + rollback.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IS_WIN = os.name == "nt"
ROOT = Path(__file__).resolve().parent
ENGINE_DIR = ROOT / "Wan2GP"
WORKER_DIR = ROOT / ".worker"
SNAPSHOTS_DIR = WORKER_DIR / "snapshots"
VERSION_FILE = WORKER_DIR / "version.json"
UPDATE_LOG = WORKER_DIR / "update.log"

ENGINE_REPO = "https://github.com/deepbeepmeep/Wan2GP.git"
ENGINE_BRANCH = "main"
# The upstream commit this worker was tested with, and the files we add to it.
# Written by scripts/pin_engine.py; followed by `install` and `update`.
ENGINE_PIN_FILE = ROOT / "engine-pin.json"
ENGINE_OVERLAY_DIR = ROOT / "engine-overlay"

# Our extra dependencies (installed into the same env as Wan2GP)
WRAPPER_DEPS = [
    "fastapi>=0.111",
    "uvicorn[standard]>=0.30",
    "pydantic-settings>=2.0",
    "httpx>=0.27",
    "redis>=5.0",
    "cryptography>=43.0",
]

DEFAULT_PORT = 8050
# Loopback, not 0.0.0.0. This process is a GPU engine with a job queue, and
# `app/middleware/auth.py` accepts a caller's own `X-User-ID` header as proof
# of who they are -- which is correct behind Kong and nowhere else. Bound to
# 0.0.0.0 on a laptop, anything on the same Wi-Fi could submit renders, read
# other people's job results and cancel their work, with one curl and no
# credential. The agent, the panel and the engine all live on this machine, so
# nothing legitimate needed the wider bind. `--host` still overrides, for the
# operator who is deliberately putting a gateway in front.
DEFAULT_HOST = "127.0.0.1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")


def log_to_file(msg: str) -> None:
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
    with open(UPDATE_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now(timezone.utc).isoformat()}] {msg}\n")


def run(cmd: str | list, cwd: str | Path | None = None, check: bool = True,
        capture: bool = False, env_vars: dict | None = None) -> subprocess.CompletedProcess:
    """Run a shell command with optional cwd and env overrides."""
    full_env = os.environ.copy()
    if env_vars:
        full_env.update(env_vars)

    shell = isinstance(cmd, str)
    if not capture:
        log(f">>> {cmd if shell else ' '.join(cmd)}")

    return subprocess.run(
        cmd, shell=shell, cwd=cwd, check=check, capture_output=capture,
        text=True, env=full_env,
    )


def _total_ram_gb() -> float:
    """System RAM in GB, or 0.0 when it cannot be determined."""
    try:
        if IS_WIN:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MS()
            st.dwLength = ctypes.sizeof(_MS)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return 0.0
            return st.ullTotalPhys / (1024 ** 3)
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:  # noqa: BLE001 - an unknown machine just keeps the default
        return 0.0


def _total_vram_gb() -> float:
    """VRAM of the largest GPU in GB, or 0.0 when nvidia-smi is unavailable.

    This one was already right about which card to pick; it is here so there is
    one query to keep right rather than five.
    """
    from worker_agent.gpu import best_gpu

    gpu = best_gpu()
    return gpu.vram_mb / 1024.0 if gpu else 0.0


# The mmgp memory profiles. The panel shows these names, and the worded help
# beside them lives in worker_gui/server.py -- these are mmgp's own labels.
PROFILE_LABELS: dict[int, str] = {
    1: "HighRAM_HighVRAM",
    2: "HighRAM_LowVRAM",
    3: "LowRAM_HighVRAM",
    4: "LowRAM_LowVRAM",
    5: "VerylowRAM_LowVRAM",
}


def measure_memory() -> tuple[float, float]:
    """(system RAM, largest-GPU VRAM) in GB. 0.0 for anything unmeasurable.

    One reader for both numbers, so the panel and the engine cannot disagree
    about the machine they are both looking at. The panel used to have its own
    RAM probe that rounded to one decimal; on a 15.96 GB machine that reads as
    16.0 and lands on the other side of the `< 16` test below, which would have
    had the panel promise a profile the engine then did not use.
    """
    return _total_ram_gb(), _total_vram_gb()


VALID_PROFILES: frozenset[str] = frozenset({"1", "2", "3", "4", "5"})

# How each source reads in a log line and in the panel. The tokens are the API;
# these strings are the prose.
PROFILE_SOURCE_TEXT: dict[str, str] = {
    "environment": "set in this machine's environment",
    "panel": "pinned in the panel",
    "auto": "measured from this machine",
}

# Hardware never reports the round number it is sold as. Some VRAM is reserved
# before nvidia-smi ever sees it (a 24 GB card reports 24564 MiB = 23.99 GB),
# and the firmware, integrated graphics and kernel take their cut of RAM before
# it is counted (this dev box: 64 GB installed, 63.7 GB reported; its 16 GB
# card reports 15.9). Thresholds written on the sold capacity therefore fail on
# exactly the hardware they were written for -- `vram >= 24` excluded every
# real 24 GB card, and `ram < 16` put a genuine 16 GB machine on profile 5, the
# slowest one we have. Half a gigabyte of slack is far more than any of these
# deductions and far less than the gap to the next tier up.
_SLACK_GB = 0.5


def auto_profile(ram_gb: float, vram_gb: float) -> int:
    """The profile this machine's memory implies.

    Pure on purpose: no environment, no config, no logging, no measuring. That
    lets the panel show what auto WOULD choose without re-deriving it, and lets
    the ladder be tested without owning a machine that has the memory in
    question.

    `ram_gb and ...` rather than a bare comparison: 0.0 means "could not
    measure", and an unmeasurable machine must not be treated as a tiny one --
    that would put every machine we cannot read on the slowest setting, which
    is not a safe default but a permanent invisible performance cut.
    """
    if ram_gb and ram_gb < 16 - _SLACK_GB:
        return 5
    if ram_gb >= 48 - _SLACK_GB and vram_gb >= 24 - _SLACK_GB:
        return 1
    if ram_gb >= 48 - _SLACK_GB:
        return 2
    if vram_gb >= 24 - _SLACK_GB:
        return 3
    return 4


def saved_profile() -> str:
    """The profile pinned in the panel, or "" for automatic. Never raises.

    Imported lazily: `worker_agent.config` calls `get_active_config()` at
    module scope, and launcher.py is imported by things that must not pay for
    that.
    """
    try:
        from worker_agent.config import load_config

        cfg = load_config()
        return ((getattr(cfg, "memory_profile", "") if cfg else "") or "").strip()
    except Exception:  # noqa: BLE001 - a config we cannot read just means "automatic"
        return ""


def resolve_profile(saved: str, ram_gb: float, vram_gb: float) -> tuple[str, str]:
    """(profile, where it came from) for the given inputs. Pure.

    The single definition of precedence, so that the panel and the engine
    cannot disagree about it: an exported `NAL_WAN2GP_PROFILE` outranks the
    panel's saved pin, which outranks the measurement.

    The environment wins because that is how a deployment configures a worker
    (`Dockerfile.worker`, any orchestrated rollout). If a click in a panel
    could override it, a machine would drift from the configuration it was
    deployed with and nothing would say so.

    A value mmgp does not know is dropped here rather than passed on. It would
    otherwise reach `app/config.py`, which types this variable as `int` under
    pydantic-settings and raises at import -- so the engine would not start at
    all, through all five restart backoffs, over a typo in a JSON file that
    `worker-config.example.json` invites people to hand-edit.
    """
    env_pin = os.environ.get("NAL_WAN2GP_PROFILE", "").strip()
    for value, source in ((env_pin, "environment"), ((saved or "").strip(), "panel")):
        if not value:
            continue
        if value in VALID_PROFILES:
            return value, source
        log(
            f"Ignoring memory profile {value!r} ({PROFILE_SOURCE_TEXT[source]}): "
            f"not one of 1-5.",
            "WARN",
        )
    return str(auto_profile(ram_gb, vram_gb)), "auto"


def engine_profile() -> str:
    """mmgp memory profile for THIS machine.

    The service defaults to 4 (LowRAM_LowVRAM), which is a statement about the
    machine it grew up on. Measured here: a 16 GB Blackwell card with 13.7 GB of
    system RAM died with `CUDA error: out of memory` after loading LTX-2.5 --
    a 14.7 GB transformer and a 12.9 GB text encoder do not stream through that
    budget at profile 4. Profile 5 (VerylowRAM_LowVRAM) exists for exactly this
    machine and was never selected because nothing looked at the hardware.

    Three things can decide it -- see `resolve_profile` for the order. The
    decision is made HERE, rather than by whoever starts us, so that it holds
    for every way the worker can be started: the panel, the console launcher
    (`launcher_ui.py`), and `python launcher.py start-earn` by hand. An earlier
    draft had the panel inject the pin into our environment instead, which
    worked only for the panel -- someone who pinned profile 5 because the
    engine ran out of memory, and then started the worker from the console on
    the next reboot, would have silently got the automatic choice back.

    The chosen value and its source are always logged. `.worker/worker.log` is
    what support reads afterwards, and a setting whose effect leaves no trace
    there cannot be diagnosed at all.
    """
    ram, vram = measure_memory()
    choice, source = resolve_profile(saved_profile(), ram, vram)
    label = PROFILE_LABELS[int(choice)]
    log(
        f"Memory profile {choice} ({label}), {PROFILE_SOURCE_TEXT[source]}, "
        f"for {ram:.1f} GB RAM / {vram:.1f} GB VRAM"
    )
    return choice


SERVICE_KEY_FILE = WORKER_DIR / "service_key"


def service_sign_key() -> str:
    """Per-install signing key for the local engine's API, minted on first use.

    `app/main.py` refuses to start when auth is on and `jwt_sign_key` is still
    the shipped dev literal -- correct, since that key is public. But nothing
    in the package ever supplied a real one, so the engine aborted at startup
    on every install and "Start earning" failed for every user with a
    RuntimeError about an environment variable they have never heard of.

    The engine listens on localhost and its only client is the agent in this
    same directory, so the key does not need to be shared with anyone: a random
    per-install secret satisfies the guard honestly. Kept in `.worker/` beside
    the rest of the install state, readable only as well as that directory is.
    """
    try:
        existing = SERVICE_KEY_FILE.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing
    except OSError:
        pass
    key = secrets.token_urlsafe(48)
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
    SERVICE_KEY_FILE.write_text(key, encoding="utf-8")
    log("Generated this install's local engine key (.worker/service_key)")
    return key


def read_json(path: Path) -> dict:
    """Read a small JSON file, tolerating a BOM and refusing to crash on junk.

    `utf-8-sig` rather than `utf-8`: the packaged build wrote
    `.worker/version.json` through .NET's `Encoding::UTF8`, which prepends a
    BOM, and `json.load` rejects it outright ("Unexpected UTF-8 BOM"). That
    single byte sequence made `start-earn` die before it ever reached the
    engine, so the shipped package could never earn -- and the traceback named
    `json/__init__.py`, pointing nowhere near the build script that wrote it.
    A damaged marker now reads as "no marker" (the caller's own message tells
    the user to install) instead of a stack trace.
    """
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except (ValueError, OSError) as exc:
        log(f"{path.name} is unreadable ({exc}) — treating it as absent", "WARN")
        return {}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Environment resolution (reuses Wan2GP's envs.json)
# ---------------------------------------------------------------------------

# Directory names to look for when there is no envs.json: ours, then the ones
# upstream's setup.py proposes.
ENGINE_ENV_NAMES = ("env", "venv", ".venv", "env_venv", "env_uv", "env_conda")


def get_envs_data() -> dict:
    """Read Wan2GP's envs.json to find the active environment."""
    return read_json(ENGINE_DIR / "envs.json")


def resolve_python() -> str:
    """Return the python executable path from Wan2GP's active env."""
    data = get_envs_data()
    active = data.get("active")
    envs = data.get("envs", {})

    if not active or active not in envs:
        # Fallback: look for env/ directory directly
        for candidate in ENGINE_ENV_NAMES:
            d = ENGINE_DIR / candidate
            for rel in (
                Path("python.exe"),           # conda root (Windows)
                Path("Scripts") / "python.exe",  # venv (Windows)
                Path("bin") / "python",          # venv/conda (Linux)
            ):
                py = d / rel
                if py.exists():
                    return str(py)
        # Last resort: system python
        return sys.executable

    env_info = envs[active]
    env_type = env_info.get("type", "venv")
    # Upstream's setup.py writes `./env_venv`, relative to the engine it ran
    # in, not to us. An absolute path passes through the join unchanged.
    env_path = str(ENGINE_DIR / env_info.get("path", ""))

    if env_type == "conda":
        # conda may have python in root (Windows) or bin/ (Linux)
        for rel in (
            Path("python.exe"),
            Path("Scripts") / "python.exe",
            Path("bin") / "python",
        ):
            candidate = Path(env_path) / rel
            if candidate.exists():
                return str(candidate)
        return f"conda run -p \"{env_path}\" python"

    # venv / uv
    py = Path(env_path) / "Scripts" / "python.exe" if IS_WIN else Path(env_path) / "bin" / "python"
    if py.exists():
        return str(py)

    return sys.executable


def resolve_pip() -> str:
    """Return pip install command prefix for the active env."""
    py = resolve_python()
    if py.startswith("conda run"):
        return f"{py.rsplit('python', 1)[0]}pip install"
    return f'"{py}" -m pip install'


# ---------------------------------------------------------------------------
# Git operations
# ---------------------------------------------------------------------------

def engine_is_git_checkout() -> bool:
    """True only when the engine directory is itself a git checkout.

    Without this, `git` run with `cwd=ENGINE_DIR` walks UP the tree and finds
    whatever repository happens to contain the install. Running the packaged
    worker from inside the wan2gp repo therefore fetched, pulled and (on a
    failed update) `git checkout`ed the *developer's* repository, leaving it on
    a detached HEAD. A real user's install has no git anywhere, so the update
    path was already inert for them -- this makes that explicit rather than
    accidental.
    """
    return (ENGINE_DIR / ".git").exists()


def engine_commit() -> str:
    """Return current HEAD commit hash of the engine."""
    if not engine_is_git_checkout():
        return "unknown"
    try:
        r = run(["git", "rev-parse", "HEAD"], cwd=ENGINE_DIR, capture=True, check=False)
        return r.stdout.strip()[:12] if r.returncode == 0 else "unknown"
    except FileNotFoundError:
        return "unknown"


def engine_remote_commit() -> str:
    """Fetch and return remote HEAD without merging."""
    if not engine_is_git_checkout():
        return "unknown"
    try:
        run(["git", "fetch", "origin", ENGINE_BRANCH], cwd=ENGINE_DIR, capture=True, check=False)
        r = run(["git", "rev-parse", f"origin/{ENGINE_BRANCH}"], cwd=ENGINE_DIR, capture=True, check=False)
        return r.stdout.strip()[:12] if r.returncode == 0 else "unknown"
    except FileNotFoundError:
        return "unknown"


def engine_pull() -> bool:
    """Pull latest engine code. Returns True on success."""
    if not engine_is_git_checkout():
        log("Engine is not a git checkout — nothing to pull.")
        return True
    r = run(["git", "pull", "origin", ENGINE_BRANCH], cwd=ENGINE_DIR, check=False)
    return r.returncode == 0


def engine_pin() -> str:
    """The upstream commit to run, or "" when this copy carries no pin."""
    return str(read_json(ENGINE_PIN_FILE).get("upstream_commit") or "")


def engine_has(commit: str) -> bool:
    """Whether the engine's HEAD is `commit` or something built on top of it."""
    r = run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=ENGINE_DIR, capture=True, check=False)
    return r.returncode == 0


def engine_behind_pin() -> bool:
    """Whether the engine still has to be moved to the pinned commit.

    An engine that already contains the pin is not behind: that is the owner
    who asked for the newest one, and the development machine, whose engine is
    a merge of ours that exists on no remote.
    """
    pin = engine_pin()
    try:
        return bool(pin) and engine_is_git_checkout() and not engine_has(pin)
    except FileNotFoundError:  # no git: nothing here can move the engine anyway
        return False


def engine_move_to_pin(fresh: bool = False) -> bool:
    """Put the engine on the pinned commit. Returns True when it is there.

    `fresh` is a clone nothing was checked out of yet. Its HEAD is the tip of
    upstream, which contains the pin, and would pass for an engine somebody
    chose to run newer than ours.
    """
    if not engine_is_git_checkout():
        log("Engine is not a git checkout — leaving it as it is.")
        return True
    pin = engine_pin()
    if not pin:
        log(f"{ENGINE_PIN_FILE.name} names no engine commit.", "ERROR")
        return False
    if not fresh and not engine_behind_pin():
        return True
    # The branch first, because it is what makes the ancestry below readable;
    # then the commit by itself, for one upstream has since rewritten away.
    run(["git", "fetch", "origin", ENGINE_BRANCH], cwd=ENGINE_DIR, capture=True, check=False)
    known = ["git", "cat-file", "-e", f"{pin}^{{commit}}"]
    if run(known, cwd=ENGINE_DIR, capture=True, check=False).returncode != 0:
        run(["git", "fetch", "origin", pin], cwd=ENGINE_DIR, capture=True, check=False)
        if run(known, cwd=ENGINE_DIR, capture=True, check=False).returncode != 0:
            log(f"Engine commit {pin[:12]} could not be fetched from {ENGINE_REPO}.", "ERROR")
            return False
    local = run(["git", "rev-list", "--count", "HEAD", f"^origin/{ENGINE_BRANCH}", f"^{pin}"],
                cwd=ENGINE_DIR, capture=True, check=False).stdout.strip()
    if local != "0":
        log(f"The engine has commits of its own; not moving it to {pin[:12]}.", "ERROR")
        return False
    return engine_checkout(pin, force=fresh)


def apply_engine_overlay(replace: bool = False) -> None:
    """Copy the files we add to the engine into it.

    Missing ones always; a file that is there and differs only when the engine
    has just been moved, so an owner's edit survives an ordinary start.
    """
    for rel in read_json(ENGINE_PIN_FILE).get("overlay") or {}:
        source, target = ENGINE_OVERLAY_DIR / rel, ENGINE_DIR / rel
        if source.is_file() and (replace or not target.exists()):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def engine_checkout(commit: str, force: bool = False) -> bool:
    """Checkout a specific commit (for rollback)."""
    if not engine_is_git_checkout():
        return False
    r = run(["git", "checkout", *(["-f"] if force else []), commit], cwd=ENGINE_DIR, check=False)
    return r.returncode == 0


# ---------------------------------------------------------------------------
# Snapshot / rollback
# ---------------------------------------------------------------------------

def create_snapshot(label: str) -> Path:
    """Freeze current pip state + engine commit for rollback."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{label}_{ts}"

    # pip freeze
    py = resolve_python()
    freeze_cmd = f'"{py}" -m pip freeze' if not py.startswith("conda") else f"{py.rsplit('python', 1)[0]}pip freeze"
    r = run(freeze_cmd, capture=True, check=False)
    freeze_file = SNAPSHOTS_DIR / f"{name}.requirements.txt"
    freeze_file.write_text(r.stdout, encoding="utf-8")

    # engine commit
    commit = engine_commit()
    meta = {
        "label": label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine_commit": commit,
        "freeze_file": str(freeze_file.name),
    }
    meta_file = SNAPSHOTS_DIR / f"{name}.json"
    write_json(meta_file, meta)

    log(f"Snapshot created: {name} (engine: {commit})")
    return meta_file


def get_latest_snapshot() -> dict | None:
    """Find the most recent snapshot."""
    if not SNAPSHOTS_DIR.exists():
        return None
    metas = sorted(SNAPSHOTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not metas:
        return None
    return read_json(metas[0])


def restore_snapshot(meta: dict) -> bool:
    """Restore engine commit and pip packages from a snapshot."""
    commit = meta.get("engine_commit", "")
    freeze_name = meta.get("freeze_file", "")

    success = True

    # Restore engine code
    if commit and commit != "unknown":
        log(f"Restoring engine to commit {commit}...")
        if not engine_checkout(commit):
            log("Failed to restore engine commit", "ERROR")
            success = False

    # Restore pip packages
    freeze_path = SNAPSHOTS_DIR / freeze_name
    if freeze_path.exists():
        log("Restoring pip packages from snapshot...")
        pip = resolve_pip()
        r = run(f'{pip} -r "{freeze_path}"', check=False)
        if r.returncode != 0:
            log("Failed to restore pip packages", "ERROR")
            success = False

    return success


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def smoke_test() -> bool:
    """Quick import check to verify the engine loads correctly.

    Uses our actual bootstrap module's comprehensive gradio stub to
    ensure the same import path the real service uses.
    """
    py = resolve_python()
    # Use our bootstrap module (app/engine/bootstrap.py) which has a
    # comprehensive gradio stub that handles all wgp.py imports.
    test_script = (
        "import sys, os; "
        "sys.path.insert(0, os.getcwd()); "
        "from app.engine.bootstrap import ensure_wgp_path; "
        "from app.config import settings; "
        "ensure_wgp_path(str(settings.wan2gp_path)); "
        "from shared.api import WanGPSession; "
        "print('SMOKE_OK')"
    )

    if py.startswith("conda"):
        cmd = f'{py} -c "{test_script}"'
    else:
        cmd = [py, "-c", test_script]

    # `app.config` defaults to a path on the machine this service grew up on.
    r = run(cmd, cwd=ROOT, capture=True, check=False,
            env_vars={"NAL_WAN2GP_WAN2GP_PATH": str(ENGINE_DIR)})
    ok = "SMOKE_OK" in r.stdout
    if not ok and r.stderr:
        # Log first error line for debugging
        first_err = r.stderr.strip().split("\n")[-1][:200]
        log(f"Smoke test detail: {first_err}", "DEBUG")
    return ok


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _has_env() -> bool:
    """Check if a Python environment directory exists (env/, venv/, etc.)."""
    for candidate in ENGINE_ENV_NAMES:
        d = ENGINE_DIR / candidate
        for rel in (
            Path("python.exe"),
            Path("Scripts") / "python.exe",
            Path("bin") / "python",
        ):
            if (d / rel).exists():
                return True

    # Also check envs.json
    data = get_envs_data()
    return bool(data.get("active"))


def _adopt_existing() -> bool:
    """Detect and adopt an existing working Wan2GP installation.

    If the engine is present, an env exists, and the smoke test passes,
    create VERSION_FILE and a snapshot without re-running setup.py.
    Returns True if adoption succeeded.
    """
    if not (ENGINE_DIR / "wgp.py").exists():
        return False

    if not _has_env():
        return False

    log("Existing Wan2GP installation detected — verifying...")
    if not smoke_test():
        log("Smoke test failed — full install required.", "WARN")
        return False

    log("Existing installation is healthy, adopting.")
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
    write_json(VERSION_FILE, {
        "version": "1.0.0",
        "engine_commit": engine_commit(),
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    create_snapshot("adopt")
    return True


def cmd_install(env_type: str = "venv", latest_engine: bool = False) -> None:
    """First-time installation: clone engine, setup GPU env, install our deps.

    The engine is the commit in engine-pin.json, the one this worker was
    tested with; `latest_engine` takes the tip of upstream instead.
    """
    log("=== SWARM Worker — First-Time Setup ===")

    # Fast path: adopt existing working installation
    if _adopt_existing():
        # Still install our wrapper deps to be safe
        log("Installing the worker's own dependencies...")
        pip = resolve_pip()
        deps_str = " ".join(f'"{d}"' for d in WRAPPER_DEPS)
        run(f"{pip} {deps_str}", check=False)
        log("=== Existing installation adopted! Run: python launcher.py start ===")
        return

    # Step 1: Ensure engine is present, at the version we mean
    fresh = not (ENGINE_DIR / "wgp.py").exists()
    if not fresh:
        log("Wan2GP engine already present.")
    elif shutil.which("git") is None:
        log("The engine is downloaded with git, and git is not on this computer. "
            "Install it from https://git-scm.com and run this again.", "ERROR")
        sys.exit(1)
    elif not engine_is_git_checkout():
        log(f"Cloning Wan2GP engine from {ENGINE_REPO}...")
        run(["git", "clone", "--no-checkout", "--branch", ENGINE_BRANCH, ENGINE_REPO, str(ENGINE_DIR)])
    if latest_engine:
        ready = (not fresh or engine_checkout(ENGINE_BRANCH, force=True)) and engine_pull()
    else:
        ready = engine_move_to_pin(fresh=fresh)
    if not ready:
        log("The engine is not at the version this worker needs. Installation stopped.", "ERROR")
        sys.exit(1)
    apply_engine_overlay(replace=True)
    log(f"Engine at {engine_commit()}" + ("" if latest_engine else " (the version this worker was tested with)"))

    # Step 2: Run Wan2GP's own setup.py (GPU detection + torch + kernels)
    log("Running Wan2GP GPU setup (this may take a while)...")
    wan2gp_setup = ENGINE_DIR / "setup.py"
    if not wan2gp_setup.exists():
        log("Wan2GP setup.py not found — engine may be too old", "ERROR")
        sys.exit(1)

    run([sys.executable, str(wan2gp_setup), "install", "--env", env_type], cwd=ENGINE_DIR)

    # Step 3: Install our wrapper deps into the same env
    log("Installing the worker's own dependencies...")
    pip = resolve_pip()
    deps_str = " ".join(f'"{d}"' for d in WRAPPER_DEPS)
    run(f"{pip} {deps_str}")

    # Step 4: Write initial version marker
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
    write_json(VERSION_FILE, {
        "version": "1.0.0",
        "engine_commit": engine_commit(),
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })

    # Step 5: Create initial snapshot
    create_snapshot("install")

    log("=== Installation complete! Run: python launcher.py start ===")


def cmd_update(force: bool = False, latest_engine: bool = False) -> bool:
    """Bring engine + deps to the pinned version, rolling back on failure.

    Every start runs this, so it follows engine-pin.json and not upstream:
    otherwise the engine changes under a working machine on the day somebody
    else pushes. `latest_engine` asks for the tip of upstream.

    Returns True if update succeeded or was skipped.
    """
    log("Checking for updates...")

    local = engine_commit()
    if latest_engine:
        remote = engine_remote_commit()
        behind = local != remote
    else:
        remote = engine_pin()[:12]
        behind = engine_behind_pin()

    if not behind and not force:
        if engine_is_git_checkout():
            apply_engine_overlay()
        log("Already up to date.")
        return True

    if behind:
        log(f"Update available: {local} -> {remote}")
    elif force:
        log("Forcing update...")

    # Snapshot before update
    snapshot_meta_path = create_snapshot("pre_update")
    snapshot_meta = read_json(snapshot_meta_path)
    log_to_file(f"Update started: {local} -> {remote}")

    # Move the engine
    if not (engine_pull() if latest_engine else engine_move_to_pin()):
        log("Could not move the engine — aborting update", "ERROR")
        log_to_file("Update failed: engine not moved")
        return False
    if behind:
        apply_engine_overlay(replace=True)

    # Update deps
    pip = resolve_pip()
    req_file = ENGINE_DIR / "requirements.txt"
    if req_file.exists():
        r = run(f'{pip} -r "{req_file}"', check=False)
        if r.returncode != 0:
            log("pip install failed — rolling back", "ERROR")
            log_to_file("Update failed: pip install error, rolling back")
            restore_snapshot(snapshot_meta)
            return False

    # Install our deps too (in case pyproject changed)
    deps_str = " ".join(f'"{d}"' for d in WRAPPER_DEPS)
    run(f"{pip} {deps_str}", check=False)

    # Smoke test
    if not smoke_test():
        log("Smoke test failed after update — rolling back!", "WARN")
        log_to_file(f"Update failed: smoke test, rolling back to {local}")
        restore_snapshot(snapshot_meta)
        # Verify rollback
        if smoke_test():
            log("Rollback successful, running previous version.")
        else:
            log("Rollback also failed! Manual intervention needed.", "ERROR")
        return False

    # Success — update version file
    ver_data = read_json(VERSION_FILE)
    ver_data["engine_commit"] = engine_commit()
    ver_data["updated_at"] = datetime.now(timezone.utc).isoformat()
    ver_data["previous_commit"] = local
    write_json(VERSION_FILE, ver_data)

    new_commit = engine_commit()
    log(f"Update successful: {local} -> {new_commit}")
    log_to_file(f"Update success: {local} -> {new_commit}")
    return True


def _engine_on_port(port: int) -> bool:
    """Whether OUR engine is already answering on this port.

    Not "is the port in use". A port can be held by anything, and the thing
    that matters is whether the holder is a wan2gp engine we can drive.
    """
    try:
        import json
        import urllib.request

        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as r:
            return json.loads(r.read().decode("utf-8")).get("service") == "wan2gp"
    except Exception:  # noqa: BLE001
        return False


def _port_holder_pid(port: int) -> int | None:
    """Best effort: who is listening on this port. None whenever unsure.

    Only used to put a number in a message a person is going to act on, so
    every failure here is silent and simply drops the number.
    """
    try:
        if IS_WIN:
            out = subprocess.run(["netstat", "-ano"], capture_output=True,
                                 text=True, check=False).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3] == "LISTENING":
                    if parts[1].endswith(f":{port}"):
                        return int(parts[4])
        else:
            out = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                                 capture_output=True, text=True, check=False).stdout
            if out.strip():
                return int(out.split()[0])
    except Exception:  # noqa: BLE001
        pass
    return None


def _stop_engine(proc: subprocess.Popen | None) -> None:
    """Take the engine down with the launcher that started it.

    Without this the engine outlives every exit of its own launcher, because
    on Windows a child is not killed when its parent goes away. The launcher
    ran it inside a daemon thread, so `Ctrl+C`, a `taskkill` on the launcher,
    or any exception past the start all ended the same way: the launcher gone,
    a uvicorn still holding the port.

    That is not a leak, it is an outage. The NEXT start boots a whole second
    engine, imports its ~2600 modules, reaches "Service ready", and only then
    fails to bind with WinError 10048 -- and `_engine_died` correctly concludes
    the engine is dead and stops the worker. Twice on 2026-09-07 that took the
    owner's entire fleet offline, and the message named neither the port nor
    the process that was holding it.

    `/T /F` rather than a polite close: the engine is a grandchild through the
    shell, and console Python ignores the WM_CLOSE that `taskkill` posts
    without `/F`. A job in flight is lost either way here -- the launcher is
    already leaving. The graceful path is a drain (`worker_agent/drain.py`),
    which finishes the job first and never reaches this line.
    """
    if proc is None or proc.poll() is not None:
        return
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, check=False)
        else:
            proc.terminate()
        proc.wait(timeout=20)
    except Exception:  # noqa: BLE001
        pass


def _engine_died(code: int, *, during_startup: bool) -> None:
    """Say what happened, loudly, and name the likeliest cause.

    Worth the words: the failure is otherwise invisible. The console shows a
    normal start, the panel shows a running worker, and the only evidence is
    that every job fails -- which reads as a network or hub problem long before
    it reads as a dead engine.
    """
    when = "while starting" if during_startup else "after it had started"
    log(f"The wan2gp engine exited {when} (code {code}). This worker cannot "
        f"render anything, so it is stopping instead of failing every job it "
        f"wins.", "ERROR")
    profile = os.environ.get("NAL_WAN2GP_PROFILE", "")
    label = PROFILE_LABELS.get(int(profile), profile) if profile.isdigit() else profile
    if profile:
        log(f"  It was running memory profile {profile} ({label}). If the log above "
            f"ends in an out-of-memory error, that profile assumes more memory "
            f"than this machine has — pick a higher number in the panel, or "
            f"clear the pin to let it measure.", "ERROR")
    log("  The engine's own error is in the output above this line.", "ERROR")


def cmd_start(no_update: bool = False, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start the engine service."""

    # Pre-flight check
    if not (ENGINE_DIR / "wgp.py").exists():
        log("Wan2GP engine not found. Run: python launcher.py install", "ERROR")
        sys.exit(1)

    if not VERSION_FILE.exists():
        log("Worker not initialized. Run: python launcher.py install", "ERROR")
        sys.exit(1)

    # Auto-update (unless disabled)
    if not no_update:
        try:
            cmd_update()
        except Exception as exc:
            log(f"Update check failed ({exc}), starting with current version.", "WARN")

        # Self-update our worker_agent/ code (manifest-based, dormant by
        # default). Done here in the launcher BEFORE we spawn worker_agent,
        # so overlaying its files is safe. Fully fail-open.
        try:
            sys.path.insert(0, str(ROOT))
            from worker_agent.self_update import check_and_update

            res = check_and_update()
            log(f"worker_agent self-update: {res}")
        except Exception as exc:
            log(f"worker_agent self-update skipped ({exc}).", "WARN")

    # Start service
    py = resolve_python()
    ver_data = read_json(VERSION_FILE)
    log(f"Starting SWARM Worker (engine: {ver_data.get('engine_commit', '?')}, port: {port})")

    # Set PYTHONPATH so our app/ imports work alongside Wan2GP
    env_vars = {
        "PYTHONPATH": str(ROOT),
        "NAL_WAN2GP_HOST": host,
        "NAL_WAN2GP_PORT": str(port),
        "NAL_WAN2GP_JWT_SIGN_KEY": service_sign_key(),
        "NAL_WAN2GP_PROFILE": engine_profile(),
        # The service resolves `wan2gp_path` from a relative default that only
        # lands correctly in a source checkout ("../../thirdparty/Wan2GP"). The
        # package ships the engine at <install>/Wan2GP, so without this the
        # engine aborted with "wgp.py not found at .../thirdparty/Wan2GP".
        # ENGINE_DIR is the same path this command pre-flight-checks for
        # wgp.py, so the check and the service can no longer disagree.
        "NAL_WAN2GP_WAN2GP_PATH": str(ENGINE_DIR),
        # Belt as well as braces: even if this install is started with a wider
        # --host, an off-box caller must present a JWT signed with the key
        # below rather than simply asserting a user id. See
        # `trust_proxy_user_header` in app/config.py.
        "NAL_WAN2GP_TRUST_PROXY_USER_HEADER": "0",
    }

    if py.startswith("conda"):
        cmd = f'{py} -m uvicorn app.main:app --host {host} --port {port}'
    else:
        cmd = f'"{py}" -m uvicorn app.main:app --host {host} --port {port}'

    run(cmd, cwd=ROOT, env_vars=env_vars, check=False)


def cmd_rollback() -> None:
    """Restore the previous version from the latest snapshot."""
    meta = get_latest_snapshot()
    if meta is None:
        log("No snapshots found — nothing to roll back to.", "ERROR")
        sys.exit(1)

    log(f"Rolling back to: {meta.get('label', '?')} (engine: {meta.get('engine_commit', '?')})")
    confirm = input("Continue? [y/N]: ").strip().lower()
    if confirm != "y":
        log("Rollback cancelled.")
        return

    if restore_snapshot(meta):
        ver_data = read_json(VERSION_FILE)
        ver_data["engine_commit"] = engine_commit()
        ver_data["updated_at"] = datetime.now(timezone.utc).isoformat()
        ver_data["rollback_from"] = ver_data.get("engine_commit", "")
        write_json(VERSION_FILE, ver_data)
        log("Rollback complete.")
    else:
        log("Rollback had errors — check output above.", "ERROR")


def cmd_status() -> None:
    """Display current worker status."""
    print()
    print("=" * 60)
    print(f"{'SWARM WORKER STATUS':^60}")
    print("=" * 60)

    # Version info
    ver = read_json(VERSION_FILE)
    if ver:
        print(f"  Version:        {ver.get('version', '?')}")
        print(f"  Engine commit:  {ver.get('engine_commit', '?')}")
        print(f"  Installed:      {ver.get('installed_at', '?')}")
        print(f"  Last updated:   {ver.get('updated_at', '?')}")
    else:
        print("  Not installed. Run: python launcher.py install")

    # GPU info
    print()
    # This split the *whole* output on commas without splitting lines first, so
    # a second card ran the fields together: `parts[2]` became the first card's
    # driver, a newline, and the second card's name, printed as the "Driver"
    # row. Wrong card and visibly broken output, on the same machines.
    from worker_agent.gpu import probe_gpu, vram_display

    gpus, reason = probe_gpu()
    if not gpus:
        print(f"  GPU:            Not detected ({reason})")
    else:
        best = gpus[0]
        print(f"  GPU:            {best.model}")
        print(f"  VRAM:           {vram_display(best)}")
        print(f"  Driver:         {best.driver_version}")
        for other in gpus[1:]:
            print(f"  Also present:   {other.model} ({vram_display(other)})")

    # Environment info
    print()
    data = get_envs_data()
    active = data.get("active", "none")
    envs = data.get("envs", {})
    if active and active in envs:
        info = envs[active]
        print(f"  Environment:    {active} ({info.get('type', '?')})")
        print(f"  Path:           {info.get('path', '?')}")
    else:
        print("  Environment:    not configured (using system python)")

    # Python version
    py = resolve_python()
    print(f"  Python:         {py}")

    # Snapshots
    print()
    snaps = sorted(SNAPSHOTS_DIR.glob("*.json")) if SNAPSHOTS_DIR.exists() else []
    print(f"  Snapshots:      {len(snaps)}")
    if snaps:
        latest = read_json(snaps[-1])
        print(f"  Latest:         {latest.get('label', '?')} ({latest.get('timestamp', '?')[:19]})")

    # Engine version against the pin
    print()
    local = engine_commit()
    if not (ENGINE_DIR / "wgp.py").exists():
        print("  Engine update:  engine not installed")
    elif engine_behind_pin():
        print(f"  Engine update:  Available ({local} -> {engine_pin()[:12]})")
    else:
        print(f"  Engine update:  Up to date ({local})")

    print()
    print("=" * 60)
    print()


def cmd_join_net() -> None:
    """Start worker agent and connect to SWARM."""
    log("Starting SWARM worker agent...")

    python = resolve_python()
    if not python:
        log("No Python environment found. Run 'install' first.", "ERROR")
        return

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    try:
        subprocess.run(
            [str(python), "-m", "worker_agent"],
            cwd=str(ROOT),
            env=env,
        )
    except KeyboardInterrupt:
        log("Worker agent stopped.")


def _engine_gpu_env(env_vars: dict[str, str]) -> dict[str, str]:
    """`env_vars` plus whatever aims the engine at the operator's chosen cards.

    Which cards the ENGINE may touch, and only the engine.

    `app/config.py` defaults the engine to `cuda:0` and tells multi-GPU
    operators to pin `CUDA_VISIBLE_DEVICES` by hand. Nobody does, so on this
    very machine the engine loaded onto a laptop RTX 3070 while an RTX 5060 Ti
    sat idle beside it. Pinning here makes the operator's choice
    (`NAL_NET_GPUS`, default: every card) actually reach the process that
    renders, and makes `cuda:0` mean the largest selected card rather than
    whichever one the driver enumerated first.

    The result is deliberately NOT `env_vars` itself, which both children
    receive. The agent's own runtime children include ones that legitimately
    want the whole machine -- `ollama serve`, anything loading with
    `device_map="auto"` -- and a worker that pins those has quietly shrunk
    itself. `cuda_visible_devices` returns "" when every card is selected, so
    the common single-card and use-everything cases set nothing at all and
    behave exactly as before.
    """
    engine_env = dict(env_vars)
    try:
        from worker_agent.gpu import cuda_visible_devices

        pinned = cuda_visible_devices()
        if pinned:
            engine_env["CUDA_VISIBLE_DEVICES"] = pinned
            # And the device must be named WITHOUT an index, or the engine
            # throws our pin away and re-pins itself against the wrong list.
            #
            # `Wan2GP/shared/default_device.py`, imported on wgp.py line 9,
            # reads `--gpu cuda:N`, and if N is a digit it *overwrites*
            # `CUDA_VISIBLE_DEVICES` with that bare N before torch loads. It is
            # solving the same problem we are, from the other end, and it wins
            # because it runs later.
            #
            # So an index is not merely redundant here, it is destructive. The
            # index we would pass is correct *relative to our own pin* -- after
            # `CUDA_VISIBLE_DEVICES`, `cuda:0` is the first card WE listed --
            # and the engine re-reads it against the FULL driver enumeration,
            # where 0 is whatever CUDA's FASTEST_FIRST put first. Measured on
            # this machine 2026-09-06: pinning the RTX 5060 Ti by UUID and
            # passing `cuda:0` handed the engine the laptop RTX 3070 instead,
            # which is the exact defect this pin exists to prevent.
            #
            # `_cuda_visible_device()` returns "" for anything non-numeric and
            # the engine then leaves the environment alone, so a device string
            # with no index is the engine's own documented way of saying "the
            # pin is already made". `torch.device("cuda")` is the first visible
            # card, which after our pin is the largest SELECTED card -- verified
            # live: `--gpu cuda` under the 5060 Ti's UUID reports
            # `device_count: 1` and lands `"cuda"` on the 5060 Ti.
            #
            # It also has to be said here rather than left to `.env`, which on
            # this machine says `cuda:1` -- an operator hand-pin from before
            # this code existed. Under a one-card pin `cuda:1` does not exist at
            # all, and the failure lands at weight load, minutes after a start
            # that looked completely normal. An env var beats `.env` in
            # pydantic-settings, so setting it here settles that.
            engine_env["NAL_WAN2GP_GPU"] = "cuda"
            log(f"Engine pinned to {pinned.count(',') + 1} selected GPU(s).")
    except Exception as exc:                        # noqa: BLE001
        # Never a reason not to start: unpinned is what every install did until
        # now, and it renders on SOMETHING.
        log(f"GPU selection unavailable ({exc}); engine will use all cards.", "WARN")
    return engine_env


LIGHT_ENV = "NAL_WORKER_LIGHT"


def _light_mode() -> bool:
    """A worker WITHOUT the Wan2GP engine: only the runtimes that need none
    (`readiness.LIGHT_RUNTIMES` -- the prism/Ollama text servers, System One,
    the embedder). The local agent's stick ships it this way: its chat server
    is the text runtime, and 7 GB of video engine has no place on it.

    Asked for explicitly, never inferred from a missing engine: on a full
    install a missing `Wan2GP/wgp.py` is a broken install, and quietly earning
    with text only would hide it.
    """
    return os.environ.get(LIGHT_ENV, "").strip() == "1"


def _run_light_agent(cfg) -> None:
    """Run the agent alone, on this interpreter, until it exits."""
    log("Starting SWARM worker agent (light: no video engine)...")
    env = os.environ.copy()
    env.update({
        "PYTHONIOENCODING": "utf-8",
        "NAL_NET_USER_ID": str((cfg.user_id if cfg else 0) or 0),
    })
    agent = subprocess.Popen([sys.executable, "-m", "worker_agent"], cwd=str(ROOT), env=env)
    try:
        agent.wait()
    except KeyboardInterrupt:
        log("Worker stopped.")
        agent.terminate()


def _earn_config():
    """The config the agent will run with: the saved file, then `NAL_NET_*` env.

    Reading the file alone refused a fresh install joining a self-hosted hub:
    it has no file yet, only the two variables `cli.ts add` printed.
    """
    from worker_agent import config as wc

    return wc.apply_env_overrides(wc.load_config(wc.CONFIG_FILE) or wc.WorkerConfig())


def _work_sources(cfg, *, groups: list) -> list[str]:
    """Who this machine would take work from, in words; empty means nobody.

    A pool key with a hub address is a source on its own: that is how a
    machine joins a self-hosted hub, with no NAL account at all.
    """
    out: list[str] = []
    if cfg is not None and cfg.is_authenticated:
        out.append("SWARM")
    if cfg is not None and cfg.free_pool_key and (cfg.free_pool_url or "").strip():
        out.append(f"your hub {cfg.free_pool_url.strip()}")
    for g in groups:
        out.append(f"local group {g.get('name') or str(g.get('gid', ''))[:8]}")
    return out


def cmd_start_earn(no_update: bool = False, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start wan2gp service AND SWARM worker agent together."""
    import threading

    light = _light_mode()

    # Pre-flight checks. A light worker has no engine on purpose, so these
    # two would refuse the very install it is.
    if not light and not (ENGINE_DIR / "wgp.py").exists():
        log("Wan2GP engine not found. Run: python launcher.py install", "ERROR")
        sys.exit(1)

    if not light and not VERSION_FILE.exists():
        log("Worker not initialized. Run: python launcher.py install", "ERROR")
        sys.exit(1)

    # A NAL account is one of two ways to have work to do, not the only one.
    # A machine in a local group needs no account at all -- that is the whole
    # point of groups -- and gating the launcher on `is_authenticated` meant
    # the packaged product could not start the very mode it shipped: the panel
    # let you create a group, and then the Start button refused.
    # `worker_agent.__main__` already decides correctly between hub, groups and
    # both; all this has to do is not stop before reaching it.
    sys.path.insert(0, str(ROOT))
    try:
        cfg = _earn_config()
    except ImportError:
        log("Worker agent module not found. Run install first.", "ERROR")
        sys.exit(1)

    try:
        from worker_agent.group_cli import active_memberships
        groups = active_memberships()
    except Exception as exc:                        # noqa: BLE001
        log(f"Could not read local groups ({exc}); continuing without them.", "WARN")
        groups = []

    sources = _work_sources(cfg, groups=groups)
    if not sources:
        log("Nothing to work for: not logged in to SWARM, no hub key, no local group.", "ERROR")
        log("Log in from the launcher menu, create/join a group in the panel, or set", "ERROR")
        log("SWARM_HUB_URL and SWARM_HUB_KEY to work for your own hub (SWARM Lite).", "ERROR")
        sys.exit(1)
    log(f"Working for: {', '.join(sources)}")
    if not (cfg and cfg.is_authenticated):
        log("No NAL account — nothing is billed and nothing is paid.")

    # Auto-update (unless disabled). It updates the ENGINE; a light worker has
    # none, and cmd_update would clone 7 GB of it.
    if not no_update and not light:
        try:
            cmd_update()
        except Exception as exc:
            log(f"Update check failed ({exc}), starting with current version.", "WARN")

    # A light worker is updated with the package that carries it, after that
    # package is tested; overlaying its files from the channel here would ship
    # untested code onto the stick. Same rule as launcher_gui.main.
    if light:
        _run_light_agent(cfg)
        return

    # Self-update our worker_agent/ code (manifest-based, dormant by default).
    # Runs in the launcher BEFORE the worker_agent subprocess is spawned, so
    # overlaying worker_agent/ files is safe. Fully fail-open; never blocks earning.
    try:
        from worker_agent.self_update import check_and_update

        res = check_and_update()
        log(f"worker_agent self-update: {res}")
    except Exception as exc:
        log(f"worker_agent self-update skipped ({exc}).", "WARN")

    py = resolve_python()
    ver_data = read_json(VERSION_FILE)
    log(f"Starting SWARM Worker (engine: {ver_data.get('engine_commit', '?')}, port: {port})")

    env_vars = {
        "PYTHONPATH": str(ROOT),
        "NAL_WAN2GP_HOST": host,
        "NAL_WAN2GP_PORT": str(port),
        "PYTHONIOENCODING": "utf-8",
        "NAL_WAN2GP_JWT_SIGN_KEY": service_sign_key(),
        "NAL_WAN2GP_PROFILE": engine_profile(),
        # The agent signs its calls into the engine with the same key (see
        # runtimes/common.engine_auth_headers) and stamps this owner on them,
        # so engine-side job ownership matches the account that is earning.
        # 0 on a group-only machine, which has no account by construction. The
        # engine only uses this to stamp ownership on its own jobs.
        "NAL_NET_USER_ID": str((cfg.user_id if cfg else 0) or 0),
        # The service resolves `wan2gp_path` from a relative default that only
        # lands correctly in a source checkout ("../../thirdparty/Wan2GP"). The
        # package ships the engine at <install>/Wan2GP, so without this the
        # engine aborted with "wgp.py not found at .../thirdparty/Wan2GP".
        # ENGINE_DIR is the same path this command pre-flight-checks for
        # wgp.py, so the check and the service can no longer disagree.
        "NAL_WAN2GP_WAN2GP_PATH": str(ENGINE_DIR),
        # Belt as well as braces: even if this install is started with a wider
        # --host, an off-box caller must present a JWT signed with the key
        # below rather than simply asserting a user id. See
        # `trust_proxy_user_header` in app/config.py.
        "NAL_WAN2GP_TRUST_PROXY_USER_HEADER": "0",
    }

    # Which cards the ENGINE may touch, and only the engine. See
    # `_engine_gpu_env`; deliberately not `env_vars`, which both children get.
    engine_env = _engine_gpu_env(env_vars)

    # Start wan2gp service in background thread.
    #
    # Its exit code lands in `engine_exit` because until it did, the engine
    # dying was completely unobserved: this thread ended, the launcher carried
    # on to the agent, the panel kept reporting `earning: true` because the
    # process IT spawned (this one) was still alive -- and every job the worker
    # won went to /fail, which is the one outcome that costs reputation.
    #
    # The usual cause is a memory profile pinned heavier than the machine can
    # actually hold, which OOMs at weight load, minutes after a start that
    # looked completely normal.
    engine_exit: dict[str, int] = {}
    engine_proc: dict[str, subprocess.Popen] = {}

    # Somebody is already on our port. Almost always our own engine, left over
    # from a launcher that was killed rather than asked to stop -- see
    # `_stop_engine`. Starting a second one on top of it cannot work, and the
    # way it failed said nothing about the port: the second engine booted for
    # half a minute, failed to bind, and the worker stopped with "the engine
    # exited (code 1)".
    #
    # So look before starting. An engine that answers /health is one this
    # worker can drive, and driving it is strictly better than going offline
    # beside it. The cost is that its build is whatever it was started with, so
    # that is said out loud rather than left to be discovered: an engine update
    # applied a minute ago is NOT in a process that has been up for an hour.
    adopted = False
    if _engine_on_port(port):
        held_by = _port_holder_pid(port)
        who = f" (pid {held_by})" if held_by else ""
        log(f"A wan2gp engine is already answering on port {port}{who}; using it "
            f"rather than starting a second one.", "WARN")
        log("  It is running whatever build it was started with. To be certain "
            "this worker runs the engine version just installed, stop that "
            "process and start again.", "WARN")
        adopted = True

    def run_service():
        if py.startswith("conda"):
            cmd = f'{py} -m uvicorn app.main:app --host {host} --port {port}'
        else:
            cmd = f'"{py}" -m uvicorn app.main:app --host {host} --port {port}'
        full = os.environ.copy()
        # `engine_env`, never `env_vars`: the engine is the only child that may
        # be aimed at a subset of the cards, and `_engine_gpu_env` is where that
        # aiming is decided. Handing it the plain `env_vars` here is exactly the
        # bug that let the engine re-pin itself onto card 0.
        full.update(engine_env)
        # Popen and not `run`, purely so the process can be stopped again:
        # `subprocess.run` hands back an exit code and never a handle, which is
        # how the engine came to outlive its launcher in the first place.
        proc = subprocess.Popen(cmd, shell=True, cwd=str(ROOT), env=full, text=True)
        engine_proc["p"] = proc
        engine_exit["code"] = proc.wait()

    service_thread = None
    if not adopted:
        service_thread = threading.Thread(target=run_service, daemon=True)
        service_thread.start()

    # Wait for the service to come up. Thirty seconds was the old budget and a
    # FIRST start does not fit in it: the engine imports ~2600 modules, and on a
    # clean Windows box with a freshly extracted package (nothing in the file
    # cache, the antivirus reading every file once) that measured 9m05s. The
    # agent was started anyway and spent six of those minutes advertising video
    # it could not render. Wait properly, and keep saying so -- a silent console
    # for nine minutes is indistinguishable from a hang, and the user's only
    # other signal is a GPU doing nothing.
    import time as _time

    budget = float(os.environ.get("NAL_WORKER_ENGINE_START_TIMEOUT", "1800"))
    if not adopted:
        log("Waiting for the wan2gp engine (a first start takes several minutes)...")
    started = _time.monotonic()
    next_note = 60.0
    while True:
        try:
            import urllib.request

            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            log(f"wan2gp engine ready after {int(_time.monotonic() - started)}s")
            break
        except Exception:
            waited = _time.monotonic() - started
            if "code" in engine_exit:
                # It is not slow, it is gone. Without this the launcher sat out
                # the whole 30-minute budget waiting on a dead process, then
                # started the agent anyway -- half an hour of a console saying
                # "still loading" about something that had already crashed.
                _engine_died(engine_exit["code"], during_startup=True)
                return
            if waited >= budget:
                log(
                    f"wan2gp engine still not answering after {int(waited)}s. "
                    f"Starting the agent anyway -- it will offer only the runtimes "
                    f"that ARE answering, so no video job can be taken until the "
                    f"engine finishes.",
                    "WARN",
                )
                break
            if waited >= next_note:
                log(f"  still loading the engine ({int(waited)}s)...")
                next_note += 60.0
            _time.sleep(2)

    # Start worker agent (blocks)
    log("Starting SWARM worker agent...")
    full_env = os.environ.copy()
    full_env.update(env_vars)

    try:
        agent = subprocess.Popen(
            [str(py), "-m", "worker_agent"],
            cwd=str(ROOT),
            env=full_env,
        )
    except KeyboardInterrupt:
        log("Worker stopped.")
        return

    # Watch the engine for the rest of the run. An agent that keeps polling
    # after the engine has gone wins jobs it cannot start and fails every one
    # of them, so it is stopped rather than left earning a negative.
    def watch_engine():
        if service_thread is None:
            # Adopted: it is not ours to watch. An engine we did not start can
            # stop without us hearing, and the agent already withdraws the
            # capabilities it stops answering for -- see `worker_agent.liveness`.
            return
        service_thread.join()
        if agent.poll() is None:
            _engine_died(engine_exit.get("code", -1), during_startup=False)
            agent.terminate()

    threading.Thread(target=watch_engine, daemon=True).start()

    try:
        agent.wait()
    except KeyboardInterrupt:
        log("Worker stopped.")
        agent.terminate()
    finally:
        # Only ever the engine WE started. An adopted one belongs to whoever
        # started it, and killing somebody else's process on the way out is how
        # a second launcher run silently ends the first one's renders.
        if not adopted:
            _stop_engine(engine_proc.get("p"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SWARM Worker Launcher — install, update and run the worker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Command to run")

    # install
    p_install = sub.add_parser("install", help="First-time GPU setup")
    p_install.add_argument("--env", default="venv", choices=["venv", "uv", "conda"],
                           help="Environment type (default: venv)")
    latest_help = "Take the newest WanGP instead of the version this worker was tested with"
    p_install.add_argument("--latest-engine", action="store_true", help=latest_help)

    # start
    p_start = sub.add_parser("start", help="Start the engine only, for local use (default)")
    p_start.add_argument("--no-update", action="store_true", help="Skip update check")
    p_start.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")

    # update
    p_update = sub.add_parser("update", help="Update engine and dependencies")
    p_update.add_argument("--force", action="store_true", help="Force update even if up to date")
    p_update.add_argument("--latest-engine", action="store_true", help=latest_help)

    # rollback
    sub.add_parser("rollback", help="Restore previous version")

    # status
    sub.add_parser("status", help="Show version and environment info")

    # join-net
    sub.add_parser("join-net", help="Start the agent only: take work, without starting the engine")

    # start-earn
    p_start_earn = sub.add_parser("start-earn", help="Start the engine and take work: from your own hub, a group or SWARM")
    p_start_earn.add_argument("--no-update", action="store_true", help="Skip update check")
    p_start_earn.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    p_start_earn.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")

    args = parser.parse_args()

    # Default to 'start' if no command given
    if not args.command:
        if not VERSION_FILE.exists():
            log("Worker not installed yet. Starting installation...")
            cmd_install()
        else:
            cmd_start()
        return

    if args.command == "install":
        cmd_install(env_type=args.env, latest_engine=args.latest_engine)
    elif args.command == "start":
        cmd_start(no_update=args.no_update, host=args.host, port=args.port)
    elif args.command == "update":
        cmd_update(force=args.force, latest_engine=args.latest_engine)
    elif args.command == "rollback":
        cmd_rollback()
    elif args.command == "status":
        cmd_status()
    elif args.command == "join-net":
        cmd_join_net()
    elif args.command == "start-earn":
        cmd_start_earn(no_update=args.no_update, host=args.host, port=int(args.port))


if __name__ == "__main__":
    main()
