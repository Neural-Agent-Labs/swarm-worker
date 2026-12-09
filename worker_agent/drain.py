"""Stop taking new work without dropping the job in hand.

Until this existed, the panel's only way to stop a worker was
`_stop_child()` -- `taskkill /PID <pid> /T /F` on Windows, `SIGTERM` to the
process group elsewhere. On an idle machine that is fine. On a busy one it
kills a render several minutes in, and the damage is not confined to this
machine: the claim stays held until the hub's watchdog expires it, the
consumer waits out the whole claim window for a job that is already gone, and
`note_abandoned_job` files the disappearance against this worker's suspicion
count. An owner who quits politely to reboot their PC gets treated as a
worker who takes jobs and drops them.

So there are now two ways to stop, and only one of them is sudden:

    pause   stop asking for work, finish what is running, stay up
    stop    the same, and exit once the machine is idle

`pause` is for "I want my card back for an hour"; `stop` is the cold
shutdown -- what to press before closing the laptop or rebooting.

## Why a file and not a signal or an HTTP call

Because of the three processes involved and the platform they mostly run on.

Windows has no polite signal from one process to another. `taskkill` without
`/F` posts WM_CLOSE, which a console Python process does not act on, and with
`/F` it is `TerminateProcess` -- the very thing this module exists to avoid.
`CTRL_BREAK_EVENT` needs a shared console the panel deliberately does not
share, since the panel spawns the worker detached so that closing the panel
does not take the fleet down with it.

The local API (`local_api.py`, port 11435) is the other candidate and is
worse in a way that matters here: it is best-effort. It logs a warning and
carries on when the port is taken, so on exactly the machine where somebody
already has 11435 the stop button would silently do nothing.

A file has none of that. It works when the panel is restarted between the
request and the worker noticing, it works from an SSH session on a headless
box (`echo '{"mode":"stop"}' > .worker/drain.json`), and it is read at a
defined point in the poll loop rather than inside a signal handler, where the
worker is holding a claim and half a render.

## The trap a sentinel file brings, and where it is closed

A flag on disk outlives the thing that set it. Cold-shut a worker down on
Monday, press Start on Tuesday, and a naive reading of the file drains the
worker again before it takes a single job -- with the panel showing "running"
and the hub showing a machine that never asks for work.

Two places close it, and both are the moment intent is unambiguous:

* the agent clears the flag as it honours a `stop`, so the request is spent
  by the process that carried it out rather than by the one that made it;
* the panel clears it when the owner presses Start, because pressing Start
  means "take work" and nothing else.

`pause` deliberately survives a restart. A pause you have to re-apply every
time the machine reboots is not a pause.
"""

from __future__ import annotations

import json
import logging
import os
import time

from worker_agent.config import WORKER_DIR

logger = logging.getLogger("worker-agent.drain")

#: No request outstanding.
MODE_NONE = ""
#: Stop asking for work; stay up.
MODE_PAUSE = "pause"
#: Stop asking for work; exit once nothing is running.
MODE_STOP = "stop"

MODES = (MODE_PAUSE, MODE_STOP)

FLAG_FILE = WORKER_DIR / "drain.json"

#: The reason that reaches the hub, and through it the owner's phone. Kept
#: apart from the mode because the hub renders reasons and does not need to
#: know that one of them is on its way out.
REASON = "draining"


#: `purpose` of a pause the panel takes on its own account, to restart the
#: worker with new settings once the job in hand is finished. Not the owner's
#: pause: the panel withdraws it itself, and the page says what it is for.
PURPOSE_RESTART = "restart"


def request(
    mode: str, *, note: str = "", expires_in: float | None = None, purpose: str = ""
) -> None:
    """Ask the worker to stop taking new jobs.

    `expires_in` bounds a request that something other than the owner made.
    The panel pauses the worker to restart it with new settings; if the panel
    dies before it restarts anything, a pause that survives restarts (as the
    owner's does, on purpose) would leave the card idle forever with nobody
    having asked for that. An expired request reads as no request.

    Written whole and renamed into place. A worker reading a half-written
    flag would parse nothing, decide there is no request, and take the job the
    owner was trying to prevent -- and the window for that is exactly the
    moment the button is pressed.
    """
    if mode not in MODES:
        raise ValueError(f"drain mode must be one of {MODES}, got {mode!r}")
    FLAG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FLAG_FILE.with_suffix(".json.tmp")
    payload: dict = {"mode": mode, "note": note, "requested_at": time.time()}
    if expires_in is not None:
        payload["expires_at"] = payload["requested_at"] + float(expires_in)
    if purpose:
        payload["purpose"] = purpose
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, FLAG_FILE)
    logger.info("Drain requested: %s%s", mode, f" ({note})" if note else "")


def clear() -> None:
    """Withdraw any outstanding request. Safe to call when there is none."""
    try:
        FLAG_FILE.unlink()
    except FileNotFoundError:
        return
    except OSError as e:
        logger.warning("Could not clear the drain flag: %s", e)
        return
    logger.info("Drain request cleared.")


def read() -> dict:
    """The outstanding request, or an empty dict.

    Never raises. This is called from the poll loop on every tick, and a
    worker that stops because its stop-flag was unreadable is a worse failure
    than the one this module prevents. An unparseable file is treated as no
    request: the safe direction here is to keep working, because the owner can
    always press the button again, whereas a machine that silently refuses
    every job looks like a machine that is broken.
    """
    try:
        raw = FLAG_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as e:
        logger.warning("Could not read the drain flag: %s", e)
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        logger.warning("Drain flag is not JSON; ignoring it")
        return {}
    if not isinstance(data, dict) or data.get("mode") not in MODES:
        return {}
    expires_at = data.get("expires_at")
    if isinstance(expires_at, (int, float)) and time.time() >= expires_at:
        return {}
    return data


def requested() -> str:
    """The outstanding mode, or `MODE_NONE`."""
    return str(read().get("mode") or MODE_NONE)


def check():
    """A readiness check, for `readiness.check(..., extra_checks=...)`.

    Draining is reported through readiness rather than by simply not polling,
    for the reason `readiness.py` opens with: a worker that goes quiet is
    indistinguishable from one that was switched off, and the hub responds to
    those two facts differently. Reported this way the owner's phone can say
    "on, finishing up, not taking new work" -- which is the third state
    `one-definition-of-a-serving-worker` insists on, and the only one that
    explains an idle card without sending somebody to reboot a healthy
    machine.
    """
    from worker_agent import readiness

    data = read()
    mode = data.get("mode")
    if mode not in MODES:
        return None
    evidence = {"mode": mode}
    note = str(data.get("note") or "")
    if note:
        evidence["note"] = note[:120]
    return readiness.Readiness(ready=False, reason=REASON, evidence=evidence)


__all__ = [
    "FLAG_FILE",
    "MODES",
    "MODE_NONE",
    "MODE_PAUSE",
    "MODE_STOP",
    "PURPOSE_RESTART",
    "REASON",
    "check",
    "clear",
    "read",
    "request",
    "requested",
]
