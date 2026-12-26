"""FastAPI shell behind the worker's graphical front-end.

Every action here delegates to the code the TUI already uses:

    login / logout      -> worker_agent.auth, worker_agent.config
    model downloads     -> model_manager.download_model / download_required
    engine install      -> launcher.py install   (subprocess)
    start working       -> launcher.py start-earn (subprocess)

Long-running work never blocks the event loop: installs and the worker itself
run as child processes whose stdout is pumped into a shared ring buffer, and
model downloads run on a thread with stdout redirected into the same buffer.
The page polls `/api/state` and `/api/log`, so there is no websocket to keep
alive and nothing breaks if the user closes and reopens the tab.

Bound to 127.0.0.1 only. The page drives a login form and can stop the worker,
so it must not be reachable from the network.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IS_WIN = os.name == "nt"

# Terminal colouring from the shared code paths would otherwise land in the log
# panel as literal escape sequences.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

_log: deque[str] = deque(maxlen=4000)
_log_seq = 0
_lock = threading.RLock()

# The ring buffer is what the page shows; this file is what support reads. A
# failure that happens overnight is otherwise unrecoverable: the worker's live
# console repaints a full status box every ten seconds, so 4000 lines is under
# an hour of history and a traceback is long gone before anyone looks at it.
LOG_FILE = ROOT / ".worker" / "worker.log"
LOG_FILE_MAX_BYTES = 8 * 1024 * 1024
_log_fh: io.TextIOWrapper | None = None

# The live console box is a repainting TUI frame, not history. It is the single
# largest producer of lines and every one of them is stale the moment the next
# frame lands, so it is kept out of both sinks.
_BOX = re.compile("^[═-╬─-│]")


def _open_log_file():
    """Open the log file, rotating one generation if it has grown too large."""
    global _log_fh
    if _log_fh is not None:
        return _log_fh
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > LOG_FILE_MAX_BYTES:
            prev = LOG_FILE.with_name("worker.log.1")
            prev.unlink(missing_ok=True)
            LOG_FILE.rename(prev)
        _log_fh = LOG_FILE.open("a", encoding="utf-8", errors="replace")
    except Exception:
        # Never let logging stop the worker from earning.
        _log_fh = None
    return _log_fh


# The single child process this UI owns at a time (worker, install, or update).
_proc: subprocess.Popen | None = None
_proc_kind = ""
_proc_started_at = 0.0

# Set while a model download thread is running.
_download: dict[str, Any] = {"active": False, "label": "", "percent": 0.0}


def log(line: str) -> None:
    """Append one line to the ring buffer the page polls."""
    global _log_seq
    clean = _ANSI.sub("", line).rstrip("\r\n")
    if not clean.strip() or _BOX.match(clean):
        return
    with _lock:
        _log_seq += 1
        _log.append(f"{_log_seq}\x00{clean}")
        fh = _open_log_file()
        if fh is not None:
            try:
                print(time.strftime("%Y-%m-%d %H:%M:%S"), clean, file=fh, flush=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Child-process handling
# ---------------------------------------------------------------------------


def _python() -> str:
    """The interpreter to spawn children with.

    In the portable package this process already runs on the embedded Python,
    so `sys.executable` is exactly the interpreter the launcher expects — the
    same one `Launch_SWARM_Worker.bat` starts us with.
    """
    return sys.executable


def _spawn(kind: str, args: list[str]) -> bool:
    """Start a child process and pump its output into the log. One at a time."""
    global _proc, _proc_kind, _proc_started_at
    with _lock:
        if _proc is not None and _proc.poll() is None:
            log(f"[gui] {_proc_kind} is already running — ignoring {kind}")
            return False

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        if kind == "worker" and "NAL_NET_EXCLUDE_MODELS" not in env:
            # An operator who set this themselves outranks the panel's advice.
            excluded = _excluded_models()
            if excluded:
                env["NAL_NET_EXCLUDE_MODELS"] = excluded
                log(f"[gui] not advertising (not enough system RAM): {excluded}")
        env["PYTHONIOENCODING"] = "utf-8"
        # Children print progress bars; unbuffered keeps the log panel live
        # instead of delivering everything at exit.
        env["PYTHONUNBUFFERED"] = "1"

        kwargs: dict[str, Any] = {}
        if IS_WIN:
            # Own process group so stopping the worker also stops the engine
            # and agent it spawned, rather than orphaning them on the GPU.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        try:
            _proc = subprocess.Popen(
                [_python(), *args],
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user, never fatal
            log(f"[gui] failed to start {kind}: {exc}")
            return False

        _proc_kind = kind
        _proc_started_at = time.time()

    log(f"[gui] {kind} started (pid {_proc.pid})")
    threading.Thread(target=_pump, args=(_proc, kind), daemon=True).start()
    return True


# Set when the user asked to be earning, cleared when they ask to stop. It is
# the difference between "the worker exited" and "the worker exited and nobody
# wanted it to" -- only the second is worth restarting.
_want_worker = False
_restart_attempts = 0

# A crash loop must not become a fork bomb against the GPU. Back off, and give
# up loudly rather than hammering a machine whose driver has fallen over.
_RESTART_BACKOFF = (10, 30, 60, 120, 300)

# Pids the panel killed in order to start a replacement. See `_pump`.
_replaced_on_purpose: set[int] = set()
_HEALTHY_RUN_SECONDS = 300


def _pump(proc: subprocess.Popen, kind: str) -> None:
    """Forward a child's output into the ring buffer until it exits."""
    global _restart_attempts
    started = time.time()
    if proc.stdout is not None:
        for line in proc.stdout:
            log(line)
    code = proc.wait()
    log(f"[gui] {kind} exited with code {code}")

    if kind != "worker" or not _want_worker:
        return
    if proc.pid in _replaced_on_purpose:
        # `_restart_worker` killed it to start a new one with new settings. Not
        # a crash, and its replacement is already up: restarting it again from
        # here would only log "already running" and burn a backoff step.
        _replaced_on_purpose.discard(proc.pid)
        return
    if code == 0:
        # A clean exit is the engine deciding to stop, not a crash. Restarting
        # it would fight whatever made that decision.
        log("[gui] worker exited cleanly — not restarting")
        return

    if time.time() - started >= _HEALTHY_RUN_SECONDS:
        # It ran for a while before dying, so this is a fresh fault rather than
        # a loop. Start the backoff over.
        _restart_attempts = 0

    if _restart_attempts >= len(_RESTART_BACKOFF):
        log(
            "[gui] worker has crashed repeatedly and is not being restarted again. "
            "Check the log above, then press Start."
        )
        return

    delay = _RESTART_BACKOFF[_restart_attempts]
    _restart_attempts += 1
    log(f"[gui] worker died unexpectedly — restarting in {delay}s (attempt {_restart_attempts})")

    def _restart() -> None:
        if not _want_worker:
            # Stopped while we were waiting.
            return
        _spawn("worker", ["launcher.py", "start-earn"])

    threading.Timer(delay, _restart).start()


def _stop_child() -> bool:
    """Terminate the current child and everything it spawned.

    `launcher.py start-earn` runs the engine in a thread and the agent as a
    grandchild, so killing only the direct child leaves a process holding VRAM.
    On Windows that means `taskkill /T`; elsewhere, signalling the process group.
    """
    global _proc
    with _lock:
        proc = _proc
        if proc is None or proc.poll() is not None:
            _proc = None
            return False
        pid = proc.pid

    log(f"[gui] stopping {_proc_kind} (pid {pid})")
    try:
        if IS_WIN:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception as exc:  # noqa: BLE001 - best effort, reported to the user
        log(f"[gui] stop failed: {exc}")

    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        log("[gui] child did not exit in time; killing")
        with contextlib.suppress(Exception):
            proc.kill()
    return True


def _worker_running() -> bool:
    with _lock:
        return _proc is not None and _proc.poll() is None and _proc_kind == "worker"


# A restart to apply new settings waits for the job in hand, up to this long.
# Past it the job is dropped anyway: a setting the owner saved must not wait
# forever on a render that has wedged.
RESTART_DRAIN_MAX_SECONDS = 600.0
_RESTART_POLL_SECONDS = 2.0
# Longer than the wait, so the pause outlives the waiting, and bounded, so a
# panel that dies mid-wait does not leave the card paused for good.
_RESTART_PAUSE_TTL = RESTART_DRAIN_MAX_SECONDS + 120.0

# The one restart that is waiting for the worker to go idle, or None. A second
# save while it waits joins it rather than stacking a second restart: the
# agent reads its settings when it starts, so the restart that is already
# coming applies the latest save too.
_pending_restart: dict[str, Any] | None = None


def _restart_view() -> dict[str, Any]:
    with _lock:
        pending = dict(_pending_restart) if _pending_restart else None
    if pending is None:
        return {"pending": False}
    return {
        "pending": True,
        "reason": pending.get("reason", ""),
        "since": pending.get("since"),
        "deadline": pending.get("deadline"),
    }


def _restart_worker(reason: str) -> bool:
    """Restart the running worker so a new setting applies -- after its job.

    Settings are read once, when the agent starts, so saving one while it runs
    changes nothing until this. It used to kill the worker there and then,
    which dropped a render in progress: the claim then sits on the hub until
    its watchdog expires it, and the drop is counted against this worker.

    Now the worker is asked to stop taking new work (a pause, marked as the
    panel's own and bounded in time), and a thread restarts it once the agent
    reports it is idle -- or after `RESTART_DRAIN_MAX_SECONDS` regardless.

    Returns True when a restart is coming (now or after the job), False when
    there was no worker to restart -- the choice then simply applies on the
    next Start.
    """
    global _pending_restart
    if not _want_worker:
        # Running, but on its way out: a cold shutdown was asked for. Bringing
        # it back up with new settings would overrule the owner's own Stop.
        return False
    with _lock:
        proc = _proc
        if proc is None or proc.poll() is not None or _proc_kind != "worker":
            return False
        if _pending_restart is not None:
            _pending_restart["reason"] = reason
            joined = True
        else:
            now = time.time()
            _pending_restart = {
                "reason": reason,
                "since": now,
                "deadline": now + RESTART_DRAIN_MAX_SECONDS,
                "pid": proc.pid,
            }
            joined = False
    if joined:
        log(
            "[gui] a restart is already waiting for the current job to finish -- "
            "it will apply this change too"
        )
        return True

    # The owner's own pause is theirs: it stays, and survives the restart as it
    # always does. Otherwise the panel pauses the worker itself, so no new job
    # is taken while the current one finishes.
    owner_paused = drain.requested() == drain.MODE_PAUSE and (
        drain.read().get("purpose") != drain.PURPOSE_RESTART
    )
    if not owner_paused:
        drain.request(
            drain.MODE_PAUSE,
            note="applying new settings",
            expires_in=_RESTART_PAUSE_TTL,
            purpose=drain.PURPOSE_RESTART,
        )
    log(
        f"[gui] {reason}: the worker will restart after its current job finishes "
        f"(at most {int(RESTART_DRAIN_MAX_SECONDS // 60)} minutes); no new jobs meanwhile"
    )
    _start_drain_thread(proc, owner_paused)
    return True


def _start_drain_thread(proc: subprocess.Popen, owner_paused: bool) -> None:
    threading.Thread(
        target=_drain_then_restart, args=(proc, owner_paused), daemon=True
    ).start()


def _our_pause_is_on() -> bool:
    return drain.read().get("purpose") == drain.PURPOSE_RESTART


def _release_our_pause() -> None:
    """Withdraw the panel's own pause, and only that one."""
    if _our_pause_is_on():
        drain.clear()


def _agent_is_idle(since: float, *, draining: bool) -> bool:
    """Has the agent said, since `since`, that it holds no job?

    Only a fresh report from THIS run counts. With `draining`, the report must
    also show the agent past the top of its loop with the pause in effect --
    the one point where no poll is in flight, so no job can arrive after we
    look. Anything we cannot read is not idle: "could not find out" is never
    taken for "nothing running".
    """
    from worker_agent import pool_status

    data = pool_status.read()
    if not data:
        return False
    with _lock:
        started = _proc_started_at
    updated = data.get("updated_at")
    if not isinstance(updated, (int, float)):
        return False
    if updated < max(since, started) or time.time() - updated > pool_status.STALE_AFTER_SECONDS:
        return False
    if data.get("busy") is not False:
        return False
    if not draining:
        return True
    readiness = data.get("readiness") or {}
    return readiness.get("ready") is False and readiness.get("reason") == drain.REASON


def _drain_then_restart(
    proc: subprocess.Popen, owner_paused: bool, *, sleep=time.sleep, clock=time.time
) -> str:
    """Wait for the worker to go idle, then restart it. Returns what happened.

    Runs on its own thread. Stops waiting, without restarting, if the worker
    goes away or the owner stops it; restarts after the deadline regardless.
    """
    global _pending_restart, _restart_attempts
    with _lock:
        pending = _pending_restart
    since = (pending or {}).get("since", clock())
    deadline = (pending or {}).get("deadline", since + RESTART_DRAIN_MAX_SECONDS)
    outcome = ""
    try:
        while True:
            with _lock:
                current = _proc
            if current is not proc or proc.poll() is not None:
                log("[gui] the worker exited while waiting to restart; new settings apply on its next start")
                _release_our_pause()
                outcome = "gone"
                return outcome
            if not _want_worker:
                # Stop, or a cold shutdown: the owner's word outranks a restart.
                _release_our_pause()
                outcome = "cancelled"
                return outcome
            ours = _our_pause_is_on()
            # If our pause was withdrawn (the owner pressed Resume), the agent
            # takes work again, so the best we can wait for is "not busy".
            if _agent_is_idle(since, draining=owner_paused or ours):
                log("[gui] the worker is idle -- restarting it with the new settings")
                outcome = "idle"
                break
            if clock() >= deadline:
                log(
                    f"[gui] the current job has not finished in "
                    f"{int(RESTART_DRAIN_MAX_SECONDS // 60)} minutes (or the worker is not "
                    f"reporting) -- restarting anyway"
                )
                outcome = "timeout"
                break
            sleep(_RESTART_POLL_SECONDS)

        with _lock:
            gone = _proc is not proc or proc.poll() is not None
            if not gone:
                _replaced_on_purpose.add(proc.pid)
        if gone:
            _release_our_pause()
            return "gone"
        _stop_child()
        # After the old process is gone and before the new one starts: cleared
        # earlier, the old worker could take a job in the gap; cleared later,
        # the new one would start paused.
        _release_our_pause()
        _restart_attempts = 0
        _spawn("worker", ["launcher.py", "start-earn"])
        return outcome
    finally:
        with _lock:
            _pending_restart = None


# ---------------------------------------------------------------------------
# State the page renders
# ---------------------------------------------------------------------------


def _gpu() -> dict[str, Any]:
    """The card to show on the dashboard: the one with the most VRAM.

    This took line 0 of `nvidia-smi`, which is driver enumeration order. The
    dashboard could therefore name a different card than the one the engine
    loads onto, on exactly the machines whose owners care most.
    """
    from worker_agent.gpu import probe_gpu, vram_display

    gpus, reason = probe_gpu()
    if not gpus:
        return {"present": False, "reason": reason}
    best = gpus[0]
    return {
        "present": True,
        "name": best.model,
        "vram": vram_display(best),
        "driver": best.driver_version,
    }


def _account() -> dict[str, Any]:
    try:
        from worker_agent.config import load_config

        cfg = load_config()
    except Exception as exc:  # noqa: BLE001 - a broken config must not blank the page
        return {"logged_in": False, "error": str(exc)[:200]}
    if cfg is None or not getattr(cfg, "is_authenticated", False):
        return {"logged_in": False}
    return {
        "logged_in": True,
        "email": getattr(cfg, "email", "") or "",
        "user_id": getattr(cfg, "user_id", 0) or 0,
        "worker_name": getattr(cfg, "worker_name", "") or "",
        "hub_url": getattr(cfg, "hub_url", "") or "",
    }


def _engine() -> dict[str, Any]:
    version_file = ROOT / ".worker" / "version.json"
    installed = (ROOT / "Wan2GP" / "wgp.py").exists() and version_file.exists()
    data: dict[str, Any] = {"installed": installed}
    if version_file.exists():
        try:
            import json

            data.update(json.loads(version_file.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - a corrupt marker is not worth failing on
            pass
    return data


def _models() -> dict[str, Any]:
    try:
        import model_manager as mm

        manifest = mm.load_manifest()
        items = []
        for m in manifest:
            items.append(
                {
                    "id": m.id,
                    "name": m.name,
                    "category": m.category,
                    "runtime": m.runtime,
                    "description": m.description,
                    "size": m.size_human,
                    "required": bool(m.required),
                    "status": mm.check_model_status(m),
                }
            )
        return {
            "ok": True,
            "summary": mm.get_models_summary(),
            "items": items,
            # Lets the page tell "nothing left to download" apart from "nothing
            # this card can run". Both used to arrive as required_total == 0.
            "video_fit": mm.video_fit_report(),
        }
    except Exception as exc:  # noqa: BLE001 - model catalogue issues stay non-fatal
        return {"ok": False, "error": str(exc)[:300], "summary": {}, "items": []}


def _system_ram_gb() -> float:
    """Total physical RAM in GB, or 0.0 if it cannot be determined.

    Deliberately dependency-free: the worker package ships an embedded Python
    and adding psutil to it for one number is not a trade worth making.
    """
    if IS_WIN:
        import ctypes

        class _MemStatus(ctypes.Structure):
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

        status = _MemStatus()
        status.dwLength = ctypes.sizeof(_MemStatus)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024**3), 1)
        except OSError:
            # No memory reading means no gate, which is the pre-W5 behaviour.
            return 0.0
        return 0.0

    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024**2), 1)
    except OSError:
        return 0.0
    return 0.0


_RAM_CACHE: tuple[float, dict[str, Any]] | None = None


def _ram_check(force: bool = False) -> dict[str, Any]:
    """Which catalogued models this machine is under-provisioned for.

    The hub publishes `min_ram_gb` per model; we compare and report. Nothing
    here refuses anything — the answer is a recommendation the user can
    override, because an under-provisioned worker is slow, not wrong, and only
    its owner can decide whether slow is acceptable.
    """
    global _RAM_CACHE
    now = time.time()
    if not force and _RAM_CACHE is not None and now - _RAM_CACHE[0] < 300:
        return _RAM_CACHE[1]

    ram = _system_ram_gb()
    out: dict[str, Any] = {"ram_gb": ram, "underpowered": [], "advertise_anyway": False}

    try:
        from worker_agent.config import WorkerConfig, load_config

        cfg = load_config() or WorkerConfig()
    except Exception as exc:  # noqa: BLE001 - a broken config disables the gate
        out["error"] = str(exc)[:200]
        _RAM_CACHE = (now, out)
        return out
    out["advertise_anyway"] = bool(getattr(cfg, "advertise_underpowered", False))

    # `/api/models` needs no credentials in the hub itself, but the Kong route
    # in front of it rejects an unauthenticated request to anything under
    # /v1/net -- so the token goes on when we have one. Without it the gate
    # simply does not run, which is the pre-W5 behaviour and is said out loud
    # rather than looking like "nothing is under-provisioned".
    base_url = (getattr(cfg, "hub_url", "") or "").rstrip("/")
    key = getattr(cfg, "api_key", "") or ""
    if not base_url or not ram:
        out["error"] = "" if ram else "Could not read how much RAM this machine has"
    else:
        try:
            import httpx

            headers = {"Authorization": f"Bearer {key}"} if key else {}
            resp = httpx.get(base_url + "/api/models", timeout=8, headers=headers)
            if resp.status_code == 200:
                out["checked"] = True
                for m in resp.json().get("models", []):
                    need = float(m.get("min_ram_gb") or 0)
                    if need and need > ram:
                        out["underpowered"].append({"slug": m["slug"], "min_ram_gb": need})
            elif resp.status_code in (401, 403):
                out["error"] = "Sign in to check this machine against the model catalogue"
            else:
                out["error"] = f"The hub answered {resp.status_code} for the model catalogue"
        except Exception as exc:  # noqa: BLE001 - an unreachable hub disables the gate
            out["error"] = str(exc)[:200]

    _RAM_CACHE = (now, out)
    return out


def _excluded_models() -> str:
    """The value of NAL_NET_EXCLUDE_MODELS for a worker spawned right now.

    Empty whenever the check did not actually run: an unreachable catalogue
    must not silently narrow what this worker offers.
    """
    check = _ram_check()
    if check.get("advertise_anyway") or not check.get("checked"):
        return ""
    return ",".join(m["slug"] for m in check.get("underpowered", []))


def _worker_id(cfg: Any, gpu: dict[str, Any]) -> str:
    """The id the agent will register under.

    `worker_name` is blank in a fresh config — the agent derives it at startup
    (agent.py) and never writes it back. Mirroring that derivation here is what
    lets the stats card fill in on the first run instead of staying blank until
    someone sets a name by hand.
    """
    explicit = os.environ.get("NAL_NET_WORKER_NAME") or getattr(cfg, "worker_name", "") or ""
    if explicit:
        return explicit
    user_id = getattr(cfg, "user_id", 0) or 0
    model = (gpu.get("name") or "").replace(" ", "-").lower()
    if not user_id or not model:
        return ""
    return f"nal-worker-{user_id}-{model}"


def _metrics(account: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
    """Live worker stats from the Hub. Absent stats are normal, not an error."""
    if not account.get("logged_in"):
        return {"available": False}
    try:
        import httpx

        from worker_agent.config import load_config

        cfg = load_config()
        worker_id = _worker_id(cfg, gpu)
        if not worker_id:
            return {"available": False}
        resp = httpx.get(
            f"{cfg.hub_url.rstrip('/')}/api/workers/{worker_id}/metrics",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=8,
        )
        if resp.status_code != 200:
            return {"available": False, "status": resp.status_code}
        return {"available": True, **resp.json()}
    except Exception as exc:  # noqa: BLE001 - the Hub being unreachable is a state
        return {"available": False, "error": str(exc)[:200]}


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="SWARM Worker", docs_url=None, redoc_url=None)

# Binding to 127.0.0.1 is not on its own a boundary: a page on any site can
# point its own hostname at 127.0.0.1 and then read this API as same-origin.
# See worker_gui/localonly.py -- it was demonstrated against these routes, not
# theorised.
from worker_gui.localonly import install as _install_local_only  # noqa: E402

_install_local_only(app)

# Offline groups. Kept in their own module and under their own prefix because
# `/api/workspaces` below already uses the words "trusted group" for the hub's
# workspaces, which need an account and do bill -- a different thing entirely.
# Sharing the word would put another row in the map's name-traps table.
from worker_agent import drain  # noqa: E402
from worker_gui.localgroup import router as _localgroup_router  # noqa: E402

app.include_router(_localgroup_router)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/licenses")
async def licenses() -> Response:
    """The notices that ship with this package, readable from the panel.

    The engine's license asks for credit, and a credit line nobody can follow
    up on is thin. This makes it one click: the same INDEX.txt the build wrote
    into LICENSES/, served as plain text.

    A source checkout has no LICENSES/ -- it is assembled at package time --
    so fall back to the repository's own notices rather than 404ing on the
    machine where they are actually being edited.
    """
    for candidate in (ROOT / "LICENSES" / "INDEX.txt", ROOT / "THIRD-PARTY-NOTICES.md"):
        if candidate.exists():
            return Response(
                candidate.read_text(encoding="utf-8", errors="replace"),
                media_type="text/plain; charset=utf-8",
            )
    return Response(
        "License texts were not found next to this worker. They ship in LICENSES/ inside the packaged product.",
        media_type="text/plain; charset=utf-8",
        status_code=404,
    )


@app.get("/api/state")
async def state() -> dict[str, Any]:
    with _lock:
        running = _proc is not None and _proc.poll() is None
        kind = _proc_kind if running else ""
        uptime = int(time.time() - _proc_started_at) if running else 0
        download = dict(_download)

    account = _account()
    gpu = _gpu()
    return {
        "account": account,
        "work_source": _has_work_source(),
        "gpu": gpu,
        "engine": _engine(),
        "models": _models(),
        "metrics": _metrics(account, gpu),
        "task": {"running": running, "kind": kind, "uptime": uptime},
        "download": download,
        "earning": running and kind == "worker",
        # Read from disk rather than remembered here, because the request
        # outlives this process: the panel can be restarted between pressing
        # the button and the worker noticing, and the button that is showing
        # has to match what the worker will actually do.
        "drain": drain.read(),
        # A restart that is waiting for the current job, so the page can say so.
        "restart": _restart_view(),
    }


@app.get("/api/log")
async def get_log(after: int = 0) -> dict[str, Any]:
    with _lock:
        lines = []
        last = after
        for raw in _log:
            seq_s, _, text = raw.partition("\x00")
            seq = int(seq_s)
            if seq > after:
                lines.append(text)
                last = seq
    return {"lines": lines, "after": last}


class LoginBody(BaseModel):
    email: str
    password: str


@app.post("/api/login")
async def login(body: LoginBody) -> JSONResponse:
    """Log in through nal-users (SRP) and persist the worker config.

    Runs on a thread: the SRP exchange is blocking `httpx` and would otherwise
    stall every other request the page makes while it is in flight.
    """
    result: dict[str, Any] = {}

    def _do() -> None:
        try:
            from worker_agent.auth import login as auth_login
            from worker_agent.config import WorkerConfig, load_config, save_config

            info = auth_login(body.email.strip(), body.password)
            cfg = load_config() or WorkerConfig()
            cfg.api_key = info["api_key"]
            cfg.user_id = int(info["user_id"])
            cfg.email = info["email"]
            save_config(cfg)
            result["ok"] = True
            result["email"] = info["email"]
        except Exception as exc:  # noqa: BLE001 - message is shown to the user
            result["ok"] = False
            result["error"] = str(exc)[:400]

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    t.join(timeout=90)
    if t.is_alive():
        return JSONResponse({"ok": False, "error": "Login timed out"}, status_code=504)

    if result.get("ok"):
        log(f"[gui] logged in as {result.get('email')}")
        return JSONResponse({"ok": True})
    log(f"[gui] login failed: {result.get('error')}")
    return JSONResponse({"ok": False, "error": result.get("error", "Login failed")}, status_code=400)


@app.post("/api/logout")
async def logout() -> dict[str, Any]:
    try:
        from worker_agent.config import CONFIG_FILE

        if CONFIG_FILE.exists():
            CONFIG_FILE.unlink()
        log("[gui] logged out")
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001 - reported to the user
        return {"ok": False, "error": str(exc)[:300]}


class DownloadBody(BaseModel):
    model_id: str = "required"


@app.post("/api/models/download")
async def download(body: DownloadBody) -> dict[str, Any]:
    """Download one model, or every required one.

    Runs on a thread and reports through `model_manager.progress_to`, which
    hands `_download_progress` the percentage as a number. It used to capture
    the printed progress bar and read the number back out of it -- see that
    function for why the capture was the part worth removing.
    """
    with _lock:
        if _download["active"]:
            return {"ok": False, "error": "A download is already running"}
        _download.update({"active": True, "label": body.model_id, "percent": 0.0})

    def _do() -> None:
        # Report the OUTCOME, not merely that the thread ended. This said
        # "download finished" unconditionally, so a checkpoint that stopped
        # 6 GB short read as a success and the user moved on to Start earning.
        ok = False
        try:
            import model_manager as mm

            with mm.progress_to(_download_progress):
                if body.model_id == "required":
                    ok = mm.download_required()
                else:
                    match = [m for m in mm.load_manifest() if m.id == body.model_id]
                    if not match:
                        log(f"[gui] unknown model {body.model_id}")
                    else:
                        ok = mm.download_model(match[0])
        except Exception as exc:  # noqa: BLE001 - a failed download is not fatal
            log(f"[gui] download failed: {exc}")
        finally:
            with _lock:
                _download.update({"active": False, "label": "", "percent": 0.0})
            if ok:
                log(f"[gui] {body.model_id} downloaded")
            else:
                log(
                    f"[gui] {body.model_id} did NOT finish — start it again to "
                    f"resume from where it stopped"
                )

    threading.Thread(target=_do, daemon=True).start()
    return {"ok": True}


def _download_progress(message: str, *, percent: float | None = None,
                       transient: bool = False) -> None:
    """Where `model_manager` reports download progress on this end.

    This used to be a file object. The download ran under
    `contextlib.redirect_stdout`, every printed line was captured, and the
    percentage was recovered from the text with a regex for digits before a
    per-cent sign -- so the number the browser showed had been rendered into a
    progress bar and parsed back out again.

    Two things are better for not doing that. The percentage is now the number
    `model_manager` computed, not a reading of how it formatted it. And
    `redirect_stdout` replaces `sys.stdout` for the whole process while these
    downloads run on a `threading.Thread`; nothing else in the panel prints
    today -- `_pump` forwards child output through `log()` -- so it was not
    misbehaving, but it was one stray `print()` away from it for the length of
    a multi-gigabyte download.

    `transient` is the redrawn progress bar. It is dropped from the log when it
    carries a percentage, because the percentage is the whole of its content
    and the ring buffer does not need ten bars a second. When it carries none
    -- `huggingface_hub` drawing its own, or a server that sent no
    `Content-Length` -- the text is the only progress there is, so it is kept.
    """
    if percent is not None:
        with _lock:
            _download["percent"] = max(0.0, min(100.0, percent))
    if transient and percent is not None:
        return
    clean = _ANSI.sub("", message).strip()
    if clean:
        log(clean)


@app.post("/api/install")
async def install() -> dict[str, Any]:
    return {"ok": _spawn("install", ["launcher.py", "install"])}


@app.post("/api/update")
async def update() -> dict[str, Any]:
    return {"ok": _spawn("update", ["launcher.py", "update"])}


def _has_work_source() -> bool:
    """Whether this machine has anywhere to take work FROM.

    A NAL account is one of three answers. A machine in a local group needs no
    account by construction, and neither does one holding the key of a hub its
    owner runs; gating the Start button on login meant the panel refused both.
    `worker_agent.__main__` picks between them; the panel only has to not stop
    before it gets there.
    """
    if _account().get("logged_in"):
        return True
    try:
        from worker_agent.config import get_active_config

        cfg = get_active_config()
        if cfg.free_pool_key and cfg.free_pool_ready:
            return True
    except Exception:  # noqa: BLE001 - an unreadable config is not a work source
        pass
    try:
        from worker_agent.group_cli import active_memberships

        return bool(active_memberships())
    except Exception:  # noqa: BLE001 - an unreadable store is not a work source
        return False


@app.post("/api/worker/start")
async def worker_start() -> dict[str, Any]:
    global _want_worker, _restart_attempts
    if not _has_work_source():
        return {"ok": False, "error": "Sign in, join a local group, or set SWARM_HUB_URL and SWARM_HUB_KEY first"}
    _want_worker = True
    _restart_attempts = 0
    # Pressing Start means "take work", so any outstanding pause or cold
    # shutdown is spent. Without this a `pause` set yesterday would survive
    # into today's run and the machine would sit there heartbeating, visibly
    # started and never asking for a job.
    drain.clear()
    return {"ok": _spawn("worker", ["launcher.py", "start-earn"])}


@app.post("/api/worker/stop")
async def worker_stop() -> dict[str, Any]:
    """Stop now, whatever is running.

    Still here, still a kill, and still the right button for "this thing is
    wedged". What it is no longer is the only way out: see `/api/worker/drain`
    for the one to reach for when the machine is merely finished for the day.
    """
    global _want_worker
    # Cleared BEFORE the kill, or the supervisor treats the user's own stop as
    # a crash and starts it straight back up.
    _want_worker = False
    drain.clear()
    return {"ok": _stop_child()}


class DrainBody(BaseModel):
    mode: str = drain.MODE_STOP
    note: str = ""


@app.post("/api/worker/drain")
async def worker_drain(body: DrainBody) -> dict[str, Any]:
    """Stop taking new work; finish what is running.

    `mode="stop"` is the cold shutdown -- the worker finishes the job in hand,
    tells the hub it is not taking more, and exits. `mode="pause"` does the
    same but stays up, for an owner who wants their card back for an hour and
    does not want to think about starting the worker again afterwards.

    Answers immediately; the worker acts at the top of its next poll, which is
    within `POLL_TIMEOUT` when it is idle and after the current render when it
    is not. That gap is the entire point, so the response says how far along
    the request is rather than pretending it is done.
    """
    global _want_worker
    if body.mode not in drain.MODES:
        return {"ok": False, "error": f"mode must be one of {list(drain.MODES)}"}
    with _lock:
        running = _proc is not None and _proc.poll() is None and _proc_kind == "worker"
    if not running:
        return {"ok": False, "error": "The worker is not running"}
    if body.mode == drain.MODE_STOP:
        # So the supervisor does not read the coming clean exit as something to
        # recover from. It would not restart on code 0 anyway, but a worker
        # that exits non-zero on its way out -- an engine thread that throws
        # during teardown -- would otherwise be brought straight back up in the
        # middle of the owner's reboot.
        _want_worker = False
    drain.request(body.mode, note=body.note)
    log(f"[gui] drain requested: {body.mode}")
    return {"ok": True, "mode": body.mode}


@app.delete("/api/worker/drain")
async def worker_undrain() -> dict[str, Any]:
    """Withdraw a pause and go back to taking work.

    Only meaningful for `pause`: a `stop` that has already been honoured left
    no process to change its mind.
    """
    global _want_worker
    _want_worker = True
    drain.clear()
    log("[gui] drain withdrawn")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Autostart
# ---------------------------------------------------------------------------
#
# The launcher says "keep this window open while the worker runs", and it means
# it — the panel is the parent of the engine and the agent. Closing the console,
# logging out of RDP or dropping the SSH session that started it takes the whole
# worker down. A machine that only earns while somebody is watching it is not
# supply, so the panel can register a logon task that brings itself back.


class AutostartBody(BaseModel):
    start_worker: bool = True


# mmgp's profile names say what they assume, not what they cost you. These do.
# Ordered the way mmgp numbers them: 1 assumes the most memory, 5 the least.
_PROFILE_HELP: dict[int, str] = {
    1: "Fastest. Keeps the model resident -- needs a big card AND plenty of RAM.",
    2: "Plenty of system RAM, ordinary card.",
    3: "Big card, ordinary system RAM.",
    4: "The safe middle. Streams weights through both.",
    5: "Slowest, smallest footprint. Use when 4 still runs out of memory.",
}

_MEM_CACHE: tuple[float, tuple[float, float]] | None = None

# `secretfile.write_secret_json` is atomic, but the read-modify-write around it
# is not, and it says so itself. Login, the RAM policy and the memory profile
# all load-mutate-save the same file; without this, a pin saved while a login
# is in flight is silently lost and the panel shows the old value on the next
# poll with no error. Distinct from `_lock`, which guards the child process.
_config_lock = threading.Lock()


def _mutate_config(apply: Any) -> Any:
    """load -> apply(cfg) -> save, serialised, returning the reloaded config.

    Reloading afterwards is not paranoia: `save_config` writes `asdict(cfg)`,
    so a field this build knows but the installed `worker_agent` does not is
    dropped on the floor. `worker_agent/self_update.py` ships `worker_gui/`
    separately from `worker_agent/`, which makes that skew reachable, and
    without the reload the endpoint would answer 200 for a value it did not
    store.
    """
    from worker_agent.config import WorkerConfig, load_config, save_config

    with _config_lock:
        cfg = load_config() or WorkerConfig()
        apply(cfg)
        save_config(cfg)
        return load_config() or WorkerConfig()


def _measured_memory() -> tuple[float, float]:
    """RAM/VRAM for this machine, cached -- reading VRAM costs an nvidia-smi."""
    global _MEM_CACHE
    now = time.time()
    if _MEM_CACHE is not None and now - _MEM_CACHE[0] < 300:
        return _MEM_CACHE[1]
    from launcher import measure_memory

    got = measure_memory()
    _MEM_CACHE = (now, got)
    return got


def _profile() -> dict[str, Any]:
    """Which memory profile the engine will use, and which of the three
    sources decided it.

    The panel has to be honest about two things or it misleads its user. The
    profile is read once, when the engine starts, so a change made while the
    worker is running does nothing until it is restarted -- `restart_needed`.
    And an exported NAL_WAN2GP_PROFILE beats the saved pin, so when one is set
    the control must show as locked rather than silently doing nothing.
    """
    from launcher import (
        PROFILE_LABELS,
        PROFILE_SOURCE_TEXT,
        auto_profile,
        resolve_profile,
        saved_profile,
    )

    ram, vram = _measured_memory()
    auto = auto_profile(ram, vram)
    saved = saved_profile()
    env_pin = os.environ.get("NAL_WAN2GP_PROFILE", "").strip()
    # Asking launcher rather than re-deriving it: this panel's job is to show
    # what the engine will do, and the only way to be sure of that is to call
    # the function the engine's start path calls.
    effective, source = resolve_profile(saved, ram, vram)

    running = _proc is not None and _proc.poll() is None and _proc_kind == "worker"
    return {
        "ram_gb": round(ram, 1),
        "vram_gb": round(vram, 1),
        "auto": str(auto),
        "saved": saved,
        "effective": effective,
        "source": source,
        "source_text": PROFILE_SOURCE_TEXT[source],
        "env_locked": bool(env_pin),
        "restart_needed": bool(running),
        "choices": [
            {
                "value": str(n),
                "label": PROFILE_LABELS[n],
                "help": _PROFILE_HELP[n],
                # Lower number = assumes more memory. Flagging the ones that
                # assume more than this machine measured is a warning, not a
                # veto: the same stance as the RAM gate above, and for the same
                # reason -- only the owner knows what else the machine is doing.
                # Only claimable when the memory was actually readable. With
                # nothing measured `auto` falls back to 4, which would other-
                # wise have the panel tell a user their machine is short of
                # memory we just said we could not read.
                "heavier_than_auto": bool(ram or vram) and n < auto,
            }
            for n in sorted(PROFILE_LABELS)
        ],
    }


class ProfileBody(BaseModel):
    memory_profile: str = ""


class RamPolicyBody(BaseModel):
    advertise_anyway: bool


@app.get("/api/ram")
async def ram_check() -> dict[str, Any]:
    return _ram_check()


@app.post("/api/ram")
async def ram_policy(body: RamPolicyBody) -> dict[str, Any]:
    """Record the owner's decision about under-provisioned models."""
    def _apply(cfg: Any) -> None:
        cfg.advertise_underpowered = bool(body.advertise_anyway)

    cfg = _mutate_config(_apply)
    log(
        "[gui] advertising models this machine is short of RAM for"
        if cfg.advertise_underpowered
        else "[gui] holding back models this machine is short of RAM for"
    )
    return _ram_check(force=True)


@app.get("/api/profile")
async def profile_get() -> dict[str, Any]:
    return _profile()


@app.post("/api/profile")
async def profile_set(body: ProfileBody) -> Any:
    """Pin the memory profile, or clear the pin with an empty string."""
    from launcher import VALID_PROFILES

    want = (body.memory_profile or "").strip()
    allowed = set(VALID_PROFILES)
    if want and want not in allowed:
        # Refused rather than saved-and-ignored: a value mmgp does not know
        # would be passed straight through to the engine and fail there, long
        # after the click, with an error naming a variable the user never set.
        return JSONResponse(
            {"error": f"memory_profile must be empty or one of {sorted(allowed)}"},
            status_code=400,
        )

    def _apply(cfg: Any) -> None:
        cfg.memory_profile = want

    stored = getattr(_mutate_config(_apply), "memory_profile", None)
    if (stored or "") != want:
        # See `_mutate_config`: the field did not survive the round trip, so
        # this build's panel is newer than its worker_agent. Saying so beats a
        # green tick over a setting that will never take effect.
        return JSONResponse(
            {
                "error": "This worker's agent is too old to store a memory "
                "profile. Update the worker, then try again."
            },
            status_code=409,
        )

    log(
        f"[gui] memory profile pinned to {want} (applies when the worker next starts)"
        if want
        else "[gui] memory profile back to automatic"
    )
    return _profile()


@app.get("/api/autostart")
async def autostart_status() -> dict[str, Any]:
    from worker_gui import autostart

    return autostart.status()


@app.post("/api/autostart")
async def autostart_install(body: AutostartBody) -> dict[str, Any]:
    from worker_gui import autostart

    result = autostart.install(start_worker=body.start_worker)
    if not result.get("ok"):
        log(f"[gui] autostart install failed: {result.get('error')}")
        return result

    # Which mechanism, because they are not equivalent: a scheduled task and a
    # systemd user unit are undone with different commands, and the person
    # reading this log later is the one who has to find it.
    log(f"[gui] autostart installed ({result.get('method', 'unknown')})")
    if result.get("starts_at_boot") is not True and result.get("linger_note"):
        # The linger caveat, in the log as well as on the card. This log is what
        # people paste when they ask why the worker was not running after a
        # reboot, and on Linux this is the most likely answer -- while the unit
        # is enabled, correct, and reports itself installed.
        log(f"[gui] autostart: {result['linger_note']}")
    return result


@app.delete("/api/autostart")
async def autostart_remove() -> dict[str, Any]:
    from worker_gui import autostart

    result = autostart.uninstall()
    log("[gui] autostart removed" if result.get("ok") else f"[gui] {result.get('error')}")
    return result


def autostart_worker_if_requested() -> None:
    """Start earning without anyone clicking, for the logon task.

    Called by `launcher_gui.py --autostart`, never by the HTTP layer: an
    endpoint that starts the worker with no click is a very different thing from
    a flag on a task the user installed on purpose.
    """
    global _want_worker, _restart_attempts
    if not _has_work_source():
        log("[gui] autostart: no account, no hub key and no local group, staying idle")
        return
    log("[gui] autostart: starting the worker")
    _want_worker = True
    _restart_attempts = 0
    _spawn("worker", ["launcher.py", "start-earn"])


# ---------------------------------------------------------------------------
# Trusted groups
# ---------------------------------------------------------------------------
#
# The hub has always isolated a private workspace's queue, and `poll_for_job`
# re-reads this worker owner's memberships on EVERY poll. So joining a group
# needs no restart and no change to worker_agent: the next poll simply starts
# watching one more Redis key. All the panel has to provide is the paste box.


def _hub() -> tuple[str, str]:
    """(base_url, api_key) for the logged-in account, or ("", "")."""
    try:
        from worker_agent.config import load_config

        cfg = load_config()
        if not getattr(cfg, "api_key", ""):
            return "", ""
        return cfg.hub_url.rstrip("/"), cfg.api_key
    except Exception:  # noqa: BLE001 - a missing config is "not logged in"
        return "", ""


def _hub_call(method: str, path: str, payload: dict | None = None) -> dict[str, Any]:
    import httpx

    base, key = _hub()
    if not base:
        return {"ok": False, "error": "Log in first"}
    try:
        resp = httpx.request(
            method,
            f"{base}{path}",
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=15,
        )
    except Exception as exc:  # noqa: BLE001 - the Hub being unreachable is a state
        return {"ok": False, "error": f"Hub unreachable: {str(exc)[:160]}"}
    if resp.status_code >= 400:
        detail = ""
        try:
            body = resp.json()
            detail = body.get("detail") if isinstance(body, dict) else ""
        except Exception:  # noqa: BLE001 - a non-JSON error body is still an error
            detail = ""
        return {"ok": False, "error": str(detail or f"HTTP {resp.status_code}")[:200]}
    try:
        return {"ok": True, "data": resp.json()}
    except Exception:  # noqa: BLE001
        return {"ok": True, "data": {}}


class JoinBody(BaseModel):
    invite: str


class LeaveBody(BaseModel):
    workspace_id: str


@app.get("/api/fleet")
async def fleet() -> dict[str, Any]:
    """Every machine this account has on the hub, not just this one.

    The panel has always been able to describe the machine it is running on and
    nothing else, which is the wrong shape for the question people actually ask:
    a second box is switched on downstairs and there is no way to tell from here
    whether the hub can see it. `/api/state` cannot answer that -- it is local
    by construction -- and the hub's per-worker route needs an id that nothing
    would hand you.

    Failure is a state, not an error: a hub one version behind has no such route
    and answers 404, and the panel's own job view must keep working. The caller
    renders `ok: false` as a line of muted text.
    """
    return _hub_call("GET", "/api/workers/mine")


@app.get("/api/fleet/stats")
async def fleet_stats() -> dict[str, Any]:
    """What those machines have done lately, and what the hub escrowed for it.

    Escrowed, not earned: nal-net quotes a job and escrows the worker's share,
    and nal-users is where a payout becomes real. The panel says so out loud
    because the person reading it is the one who would notice the difference at
    the end of the month.
    """
    return _hub_call("GET", "/api/workers/mine/stats")


@app.get("/api/workspaces")
async def list_workspaces() -> dict[str, Any]:
    """Groups this worker owner has joined.

    Always includes the two open pools, because that is what the worker is
    really doing when it has joined nothing — showing an empty list would read
    as "this worker gets no jobs at all", which is the opposite of the truth.
    """
    result = _hub_call("GET", "/api/workspaces/memberships")
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error"), "pools": [], "groups": []}
    return {"ok": True, "pools": ["public", "free"], "groups": result.get("data") or []}


@app.post("/api/workspaces/join")
async def join_workspace(body: JoinBody) -> dict[str, Any]:
    invite = (body.invite or "").strip()
    if not invite:
        return {"ok": False, "error": "Paste the invite you were sent"}

    # An encrypted workspace's invite ends in the key that opens its prompts
    # and results. It is split off here and kept on this machine: the hub is
    # sent the three segments it has always been sent, and refuses the call
    # outright if it ever receives the fourth.
    from worker_agent import workspace_keys
    from worker_agent.content_crypto import split_invite

    for_hub, key_half = split_invite(invite)
    result = _hub_call("POST", "/api/workspaces/join", {"invite": for_hub})
    if not result.get("ok"):
        return result

    data = result.get("data") or {}
    name = data.get("name") or data.get("workspace_id")
    if key_half:
        workspace_id = data.get("workspace_id") or for_hub.split(".")[1]
        try:
            kid = workspace_keys.remember(workspace_id, key_half)
            log(f"joined encrypted group {name} — content key {kid} stored on this machine")
        except Exception as exc:  # noqa: BLE001 - joined either way; say what broke
            # `log` takes one argument. Passing two raised TypeError from
            # inside this except block, which turned "the key did not save"
            # into an unhandled 500 on a join the hub had already accepted.
            log(
                f"WARN: joined {name}, but its content key could not be stored "
                f"({exc}). Jobs from it will be refused rather than run in clear."
            )
    else:
        log(f"joined trusted group {name}")
    return result


@app.post("/api/workspaces/leave")
async def leave_workspace(body: LeaveBody) -> dict[str, Any]:
    ws = (body.workspace_id or "").strip()
    if not ws:
        return {"ok": False, "error": "workspace_id required"}
    result = _hub_call("DELETE", f"/api/workspaces/{ws}/membership")
    if result.get("ok"):
        from worker_agent import workspace_keys

        dropped = workspace_keys.forget(ws)
        log(f"left trusted group {ws}" + (" and dropped its content key" if dropped else ""))
    return result


# ---------------------------------------------------------------------------
# Where my card works
# ---------------------------------------------------------------------------
#
# The owner's choice of pools: their own account, some or all of their closed
# groups, public SWARM, the free pool -- any mix. Stored in the worker's
# config (`WorkerConfig.serve`) and read by the agent when it starts; the paid
# hub is told the SWARM part with `serve` on every poll.

# A group id is a hub workspace UUID or a local gid -- both short. Bounded so a
# pasted essay cannot become a poll parameter, and comma-free because the hub
# splits `serve` on commas.
_GROUP_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def _hub_groups() -> tuple[list[dict[str, Any]], str]:
    """The owner's closed groups on the paid hub, and why not, if not.

    The personal workspace ("My devices") is left out: it is the "Only my own
    account" checkbox, and listing it again as a group would give one pool two
    switches that disagree. So are the open pools, should a hub ever list them.
    """
    base, _ = _hub()
    if not base:
        return [], ""
    result = _hub_call("GET", "/api/workspaces/memberships")
    if not result.get("ok"):
        return [], str(result.get("error") or "The hub did not answer")
    rows = result.get("data")
    if not isinstance(rows, list):
        return [], "The hub answered with something that is not a list of groups"
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("personal"):
            continue
        if row.get("type") in ("public", "free"):
            continue
        wid = str(row.get("workspace_id") or "").strip()
        if not wid:
            continue
        out.append({"id": wid, "name": str(row.get("name") or wid[:8]), "kind": "hub"})
    return out, ""


def _local_groups() -> tuple[list[dict[str, Any]], str]:
    try:
        from worker_agent.group_cli import active_memberships

        recs = active_memberships()
    except Exception as exc:  # noqa: BLE001 - an unreadable store lists nothing
        return [], f"Could not read this machine's local groups: {str(exc)[:160]}"
    out = []
    for rec in recs:
        gid = str(rec.get("gid") or "")
        if gid:
            out.append({"id": gid, "name": str(rec.get("name") or gid[:8]), "kind": "local"})
    return out, ""


def _pools_view() -> dict[str, Any]:
    from worker_agent.config import WorkerConfig, apply_env_overrides, load_config

    cfg = load_config() or WorkerConfig()
    serve = cfg.serve
    hub, hub_error = _hub_groups()
    local, local_error = _local_groups()
    chosen = serve["groups"]
    groups = []
    listed = set()
    for g in hub + local:
        if g["id"] in listed:
            continue
        listed.add(g["id"])
        groups.append({**g, "selected": chosen is None or g["id"] in chosen})
    # A chosen group that is not listed right now is kept on screen, ticked:
    # the hub may just be unreachable, and a Save from a page that had silently
    # dropped it would un-choose a group the owner never touched.
    for gid in chosen or []:
        if gid not in listed:
            groups.append(
                {"id": gid, "name": gid[:8], "kind": "hub", "selected": True, "unlisted": True}
            )
    ready = apply_env_overrides(load_config() or WorkerConfig())
    out: dict[str, Any] = {
        "ok": True,
        "own": serve["own"],
        "public": serve["public"],
        "free_pool": serve["free_pool"],
        "all_groups": chosen is None,
        "groups": groups,
        "logged_in": bool(ready.is_authenticated),
        "free_pool_ready": bool(ready.free_pool_ready),
        "worker_running": _worker_running(),
    }
    if hub_error:
        out["hub_error"] = hub_error
    if local_error:
        out["local_error"] = local_error
    return out


class PoolsBody(BaseModel):
    own: bool
    public: bool
    free_pool: bool
    all_groups: bool = True
    groups: list[str] = []


@app.get("/api/pools")
async def pools_get() -> dict[str, Any]:
    try:
        return _pools_view()
    except Exception as exc:  # noqa: BLE001 - the page must render, not 500
        return {"ok": False, "error": f"Could not read the saved choice: {str(exc)[:160]}"}


@app.post("/api/pools")
async def pools_set(body: PoolsBody) -> dict[str, Any]:
    """Save where this card works, and restart a running worker so it applies."""
    ids: list[str] = []
    if not body.all_groups:
        for raw in body.groups:
            gid = (raw or "").strip()
            if not _GROUP_ID.match(gid):
                return {"ok": False, "error": f"Not a group id: {gid[:40]!r}"}
            if gid not in ids:
                ids.append(gid)
    want = {
        "own": bool(body.own),
        "public": bool(body.public),
        "free_pool": bool(body.free_pool),
        "groups": None if body.all_groups else ids,
    }
    from worker_agent.config import serve_is_empty

    if serve_is_empty(want):
        # Refused here rather than saved and refused at Start: the owner is
        # looking at the checkboxes now, and later they would be looking at a
        # worker that will not start for a reason three screens away.
        return {
            "ok": False,
            "error": "Tick at least one place for your card to work — with nothing "
            "ticked it would take no jobs at all.",
        }

    previous: dict[str, Any] = {}

    def _apply(cfg: Any) -> None:
        previous.update(getattr(cfg, "serve", None) or {})
        cfg.serve = dict(want)

    stored = getattr(_mutate_config(_apply), "serve", None)
    if stored != want:
        # See `_mutate_config`: the panel is newer than its worker_agent, which
        # dropped the field. A green tick here would be a lie.
        return {
            "ok": False,
            "error": "This worker's agent is too old to store this choice. "
            "Update the worker, then try again.",
        }
    log(f"[gui] where this card works: {_describe_serve(want)}")
    restarted = False
    if previous != want:
        restarted = _restart_worker("the choice of where this card works changed")
    view = _pools_view()
    view["saved"] = True
    view["restarted"] = bool(restarted)
    view["restart"] = _restart_view()
    return view


# ---------------------------------------------------------------------------
# Is the card actually working there?
# ---------------------------------------------------------------------------


def _agent_report() -> tuple[dict[str, Any] | None, str]:
    """The agent's own report, if it is fresh and from the worker running now.

    `(report, "")`, or `(None, why)` with why one of "stopped", "missing",
    "stale". A report written before this run started, or longer ago than the
    agent's heartbeat allows, describes a process that may no longer exist.
    """
    from worker_agent import pool_status

    if not _worker_running():
        return None, "stopped"
    data = pool_status.read()
    if not data:
        return None, "missing"
    with _lock:
        started = _proc_started_at
    updated = data.get("updated_at")
    if not isinstance(updated, (int, float)) or updated < started:
        return None, "stale"
    if time.time() - updated > pool_status.STALE_AFTER_SECONDS:
        return None, "stale"
    return data, ""


def _row_for(payload: Any, worker_id: str) -> dict[str, Any] | None:
    """This worker's row in a `/api/workers/mine` answer, or None if absent.

    The paid hub keys rows `id`, the free pool `worker_id`; both are accepted.
    """
    rows = payload.get("workers") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("the answer has no list of workers")
    for row in rows:
        if isinstance(row, dict) and worker_id and worker_id in (row.get("id"), row.get("worker_id")):
            return row
    return None


def _ask_hub_about(base: str, credential: str, worker_id: str) -> dict[str, Any]:
    """`{"ok": True, "row": ...}` or `{"ok": False, "error": ...}`. Never raises."""
    import httpx

    try:
        resp = httpx.get(
            f"{base.rstrip('/')}/api/workers/mine",
            headers={"Authorization": f"Bearer {credential}"},
            timeout=8,
        )
    except Exception as exc:  # noqa: BLE001 - unreachable is a state
        return {"ok": False, "error": f"unreachable: {str(exc)[:160]}"}
    if resp.status_code != 200:
        return {"ok": False, "error": f"HTTP {resp.status_code}"}
    try:
        return {"ok": True, "row": _row_for(resp.json(), worker_id)}
    except Exception as exc:  # noqa: BLE001 - a shape we cannot read is not "absent"
        return {"ok": False, "error": f"unreadable answer: {str(exc)[:120]}"}


_HUB_GROUPS_TTL = 60.0
_hub_groups_cache: tuple[float, list[dict[str, Any]]] | None = None


def _hub_groups_cached() -> list[dict[str, Any]]:
    """The hub groups, re-asked at most once a minute.

    The status line is refreshed every few seconds and only needs to know
    which listed groups are hub groups; the membership list changes when the
    owner joins or leaves one, which `/api/pools` shows on its own schedule.
    A failed listing is not cached, so it is asked again next time.
    """
    global _hub_groups_cache
    now = time.time()
    cached = _hub_groups_cache
    if cached is not None and now - cached[0] < _HUB_GROUPS_TTL:
        return cached[1]
    groups, error = _hub_groups()
    if not error:
        _hub_groups_cache = (now, groups)
    return groups


def _pools_status() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from worker_agent.config import WorkerConfig, apply_env_overrides, load_config
    from worker_gui import poolstatus

    cfg = apply_env_overrides(load_config() or WorkerConfig())
    serve = cfg.serve
    running = _worker_running()
    agent, why = _agent_report()

    local, _ = _local_groups()
    hub_listed = _hub_groups_cached() if cfg.is_authenticated else []
    groups = list(local) + [g for g in hub_listed if g["id"] not in {x["id"] for x in local}]
    # A chosen id that is listed nowhere right now is a hub workspace, as
    # `_plan_sources` reads it.
    for gid in serve["groups"] or []:
        if gid not in {g["id"] for g in groups}:
            groups.append({"id": gid, "kind": "hub", "name": gid[:8]})

    logged_in = bool(cfg.is_authenticated and cfg.is_provisioned)
    worker_id = str((agent or {}).get("worker_id") or "") or (
        _worker_id(cfg, _gpu()) if running else ""
    )
    asks: dict[str, tuple[str, str]] = {}
    if running and worker_id:
        hub_ticked = serve["own"] or serve["public"] or serve["groups"] is None or any(
            g["kind"] == "hub" and g["id"] in (serve["groups"] or []) for g in groups
        )
        if hub_ticked and logged_in:
            asks[poolstatus.PAID_HUB] = (cfg.hub_url, cfg.api_key)
        if serve["free_pool"] and cfg.free_pool_ready:
            asks[poolstatus.FREE_POOL] = (cfg.free_pool_url, cfg.free_pool_credential)
    hubs: dict[str, dict[str, Any]] = {}
    if asks:
        # Side by side, so a hub that hangs costs its own timeout and not the
        # other's; and each answer is separate, so one failing blanks nothing.
        with ThreadPoolExecutor(max_workers=len(asks)) as pool:
            futures = {
                key: pool.submit(_ask_hub_about, base, cred, worker_id)
                for key, (base, cred) in asks.items()
            }
            for key, fut in futures.items():
                try:
                    hubs[key] = fut.result()
                except Exception as exc:  # noqa: BLE001 - never raises, but belt
                    hubs[key] = {"ok": False, "error": str(exc)[:160]}

    pools = poolstatus.merge(
        choice=serve,
        groups=groups,
        logged_in=logged_in,
        free_pool_ready=bool(cfg.free_pool_ready),
        worker_running=running,
        agent=agent,
        agent_why=why,
        hubs=hubs,
    )
    return {
        "ok": True,
        "worker_running": running,
        "worker_id": worker_id,
        "agent": "fresh" if agent is not None else why,
        "busy": (agent or {}).get("busy") if agent is not None else None,
        "readiness": (agent or {}).get("readiness") if agent is not None else None,
        "disk_floor_gb": (agent or {}).get("disk_floor_gb") if agent is not None else None,
        "restart": _restart_view(),
        "pools": pools,
    }


@app.get("/api/pools/status")
async def pools_status() -> dict[str, Any]:
    """Whether the card is actually taking work in each ticked pool, and why not.

    Local-only like every route here (see `worker_gui/localonly.py`). Asks the
    hubs on a thread: two HTTP calls must not hold the panel's event loop.
    """
    import asyncio

    try:
        return await asyncio.to_thread(_pools_status)
    except Exception as exc:  # noqa: BLE001 - the page must render, not 500
        return {"ok": False, "error": f"Could not work out the pools' state: {str(exc)[:160]}"}


def _describe_serve(serve: dict[str, Any]) -> str:
    parts = []
    if serve["own"]:
        parts.append("own account")
    if serve["groups"] is None:
        parts.append("all groups")
    elif serve["groups"]:
        parts.append(f"{len(serve['groups'])} chosen group(s)")
    if serve["public"]:
        parts.append("public SWARM")
    if serve["free_pool"]:
        parts.append("free pool")
    return ", ".join(parts)
