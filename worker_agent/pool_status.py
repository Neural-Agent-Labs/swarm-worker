"""What each pool this worker serves is actually doing, written where the panel reads it.

The owner ticks pools under "Where my card works" and, until this, had no way
to see whether ticking one did anything. The checkbox is config; whether the
card is taking work there is a fact only the running agent has -- the last
answer each source gave to a poll -- and that fact lived in a log line that
scrolled away in a minute.

## The channel is a file, like `drain.json`

The panel and the agent are separate processes, and the one channel between
them that already carries state is a small JSON file in `.worker/`: `drain.py`
explains why a file and not the local API on 11435 (best-effort, silently
absent when the port is taken) -- and that API also answers every web page
with `Access-Control-Allow-Origin: *`, which is not where a list of the
owner's pools and the hub's error text belongs. So this is the same road in
the other direction: the agent writes `pool-status.json`, the panel reads it.

## A missing or stale file is "unknown", never "offline"

The file carries the time it was written and the time this process started.
The agent rewrites it at least every `HEARTBEAT_SECONDS`, including in the
middle of a two-hour render, so a reader can tell "the agent says it is
idle" from "the agent said so an hour ago and has since died". A file older
than `STALE_AFTER_SECONDS`, or written by an earlier run than the one the
panel started, is not evidence of anything and the panel must say so.

## What is recorded per source

The OUTCOME of the last poll, not the configuration: `waiting` (it answered,
no job), `working` (it gave us the job in hand), `rate_limited` (429),
`rejected` (401/403 -- the key or the worker row is refused), `unreachable`
(connection failure, timeout, 5xx), `no_peers` (a group with no node
reachable), or `error` (anything else, with the text). A source that has not
been asked yet this run is `starting`. A change of outcome is logged once, so
the console says the same thing the panel does.

Writing never raises and never blocks the poll loop: the loop marks the board
dirty, and a background task does the write on a thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any

from worker_agent.config import WORKER_DIR

logger = logging.getLogger("worker-agent.pools")

STATUS_FILE = WORKER_DIR / "pool-status.json"

#: The agent rewrites the file at least this often, busy or not.
HEARTBEAT_SECONDS = 15.0
#: Older than this, the file says nothing about the agent's present.
STALE_AFTER_SECONDS = 60.0

STARTING = "starting"
WAITING = "waiting"
WORKING = "working"
RATE_LIMITED = "rate_limited"
REJECTED = "rejected"
UNREACHABLE = "unreachable"
NO_PEERS = "no_peers"
ERROR = "error"

OUTCOMES = (STARTING, WAITING, WORKING, RATE_LIMITED, REJECTED, UNREACHABLE, NO_PEERS, ERROR)

# How each outcome reads in the console. The panel has its own wording.
_SAYS = {
    STARTING: "not asked yet",
    WAITING: "connected, waiting for jobs",
    WORKING: "working on a job",
    RATE_LIMITED: "rate-limited",
    REJECTED: "refused this worker",
    UNREACHABLE: "unreachable",
    NO_PEERS: "no group machine reachable",
    ERROR: "error",
}

PAID_HUB = "nal-net"
FREE_POOL = "nal-net-free"


def classify_error(exc: BaseException) -> tuple[str, int | None]:
    """`(outcome, status_code)` for a poll that raised.

    By status where there is one. `TransportPollError(0)` is `MultiTransport`
    saying every source failed, which is the loop's "unreachable"; a 5xx is a
    hub that is up enough to answer and not up enough to work, which to the
    owner is the same thing.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status == 429:
            return RATE_LIMITED, status
        if status in (401, 403):
            return REJECTED, status
        if status == 0 or status >= 500:
            return UNREACHABLE, status
        return ERROR, status
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return UNREACHABLE, None
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):
            return UNREACHABLE, None
    except Exception:  # noqa: BLE001 - httpx is always there; this is belt only
        pass
    return ERROR, None


def _short(text: Any, limit: int = 200) -> str:
    return " ".join(str(text or "").split())[:limit]


class PoolBoard:
    """The agent's view of every source, and the job in hand.

    One per worker process. The poll loop and `MultiTransport` report into it;
    `run` writes it out.
    """

    def __init__(
        self,
        path=None,
        *,
        worker_id: str = "",
        clock=time.time,
    ):
        # Resolved here, not as a default, so a test can move `STATUS_FILE`.
        self.path = path if path is not None else STATUS_FILE
        self._clock = clock
        self.worker_id = worker_id
        self.started_at = clock()
        self.sources: dict[str, dict[str, Any]] = {}
        self.job: dict[str, Any] | None = None
        self.readiness: dict[str, Any] | None = None
        self.disk_floor_gb: float | None = None
        self._dirty = True
        self._written_at = 0.0

    # -- what the loop tells it ------------------------------------------
    def declare(self, key: str, label: str = "") -> None:
        """A source this worker will poll. Shown as `starting` until asked."""
        if key not in self.sources:
            self.sources[key] = {"label": label or key, "outcome": STARTING}
            self._dirty = True

    def polled(
        self,
        key: str,
        outcome: str,
        *,
        detail: str = "",
        status_code: int | None = None,
    ) -> None:
        """Record what one source answered. Logs when the answer changes."""
        if outcome not in OUTCOMES:
            outcome = ERROR
        now = self._clock()
        rec = self.sources.setdefault(key, {"label": key, "outcome": STARTING})
        before = rec.get("outcome")
        before_detail = rec.get("detail", "")
        rec["outcome"] = outcome
        rec["at"] = now
        rec["detail"] = _short(detail)
        if status_code is not None:
            rec["status_code"] = status_code
        else:
            rec.pop("status_code", None)
        if outcome in (WAITING, WORKING):
            rec["ok_at"] = now
        if outcome == WORKING:
            rec["job_at"] = now
        self._dirty = True
        if before != outcome or (outcome not in (WAITING, WORKING) and before_detail != rec["detail"]):
            self._log_change(key, rec)

    def _log_change(self, key: str, rec: dict[str, Any]) -> None:
        outcome = rec["outcome"]
        text = f"Pool {rec.get('label') or key}: {_SAYS.get(outcome, outcome)}"
        if rec.get("status_code") is not None:
            text += f" (HTTP {rec['status_code']})"
        if rec.get("detail") and outcome not in (WAITING, WORKING):
            text += f" -- {rec['detail']}"
        if outcome in (WAITING, WORKING, STARTING):
            logger.info(text)
        else:
            logger.warning(text)

    def job_started(self, job_id: str, key: str) -> None:
        self.job = {"id": str(job_id), "source": key, "started_at": self._clock()}
        self.polled(key, WORKING)

    def job_done(self) -> None:
        """Nothing in hand. Called at the top of every loop round.

        The source's outcome goes back to `waiting` only if it was `working`:
        the job ended, the source did not stop answering.
        """
        if self.job is None:
            return
        key = self.job.get("source") or ""
        self.job = None
        rec = self.sources.get(key)
        if rec is not None and rec.get("outcome") == WORKING:
            rec["outcome"] = WAITING
            rec["at"] = self._clock()
        self._dirty = True

    def set_readiness(self, ready: bool, reason: str | None, evidence: dict | None = None) -> None:
        now = {"ready": bool(ready), "reason": reason or None, "evidence": dict(evidence or {})}
        previous = self.readiness
        if previous is None or previous.get("ready") != now["ready"] or previous.get("reason") != now["reason"]:
            now["since"] = self._clock()
            self._dirty = True
        else:
            now["since"] = previous.get("since", self._clock())
            if previous.get("evidence") != now["evidence"]:
                self._dirty = True
        self.readiness = now

    # -- what is written ---------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "v": 1,
            "pid": os.getpid(),
            "worker_id": self.worker_id,
            "started_at": self.started_at,
            "updated_at": self._clock(),
            "busy": self.job is not None,
            "job": dict(self.job) if self.job else None,
            "readiness": dict(self.readiness) if self.readiness else None,
            "disk_floor_gb": self.disk_floor_gb,
            "sources": {k: dict(v) for k, v in self.sources.items()},
        }

    def flush(self) -> bool:
        """Write the file whole. Never raises; False when it could not."""
        snap = self.snapshot()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(snap), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as e:  # noqa: BLE001 - a status file is never worth the worker
            logger.debug("Could not write %s: %s", self.path, e)
            return False
        self._dirty = False
        self._written_at = snap["updated_at"]
        return True

    def due(self) -> bool:
        return self._dirty or (self._clock() - self._written_at) >= HEARTBEAT_SECONDS

    async def run(self, stopping=lambda: False, *, tick: float = 1.0) -> None:
        """Write whenever something changed, and at least every heartbeat.

        On a thread, for the reason `agent._current_readiness` gives: on a
        dying disk a file write is exactly the call that hangs.
        """
        while not stopping():
            if self.due():
                await asyncio.to_thread(self.flush)
            await asyncio.sleep(tick)
        await asyncio.to_thread(self.flush)


def read(path=None) -> dict[str, Any] | None:
    """The file as written, or None when there is none or it is unreadable."""
    path = path if path is not None else STATUS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


__all__ = [
    "ERROR",
    "FREE_POOL",
    "HEARTBEAT_SECONDS",
    "NO_PEERS",
    "OUTCOMES",
    "PAID_HUB",
    "RATE_LIMITED",
    "REJECTED",
    "STALE_AFTER_SECONDS",
    "STARTING",
    "STATUS_FILE",
    "UNREACHABLE",
    "WAITING",
    "WORKING",
    "PoolBoard",
    "classify_error",
    "read",
]
