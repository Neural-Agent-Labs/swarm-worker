"""The peer that holds work: queue, encrypted RPC, and a blob store.

## Where the "server" went

A group has no central service, so this is not one — it is the role a member
takes when it *has work to give out*. Any member can run it, several can run it
at once, and a group where nobody is holding work simply has no node up. That
is the difference between "decentralised" and "our server, but smaller": there
is no instance whose loss ends the group, and no instance anyone had to be
given permission to run.

The seven operations mirror the hub's exactly, because `worker_agent/agent.py`
is written against them and this must be a drop-in for `HubTransport`. Two more
exist that the hub does not need to expose to workers:

    submit    put a job in (needs `submit` in the ticket)
    status    ask after a job you submitted

## Authorization

The ticket does all of it. `submit` needs `CAP_SUBMIT`, everything a worker
does needs `CAP_EXECUTE`, and the capabilities come from the ticket presented
in the handshake — checked once, at session setup, then carried on the session.
There is no account, no bearer token, and nothing to ask a server about.

## Two channels, deliberately

RPC is encrypted (`wire.py`), and so is the artifact — but by different means
and for different reasons. Moving a result video through base64-in-JSON would
cost a third more bytes and buffer the whole thing in memory at both ends, so
`upload_url` mints a 256-bit token bound to one job and one holder, and the
artifact moves as a plain PUT whose *body* is sealed by the worker under
`HKDF(psk, salt=token)` (`blobcrypt.py`). The node stores what it cannot read,
which is worth having on a machine nobody chose as a place to keep other
people's renders.

The token is a capability, and treated as one: it is only ever handed out
inside the encrypted channel, and the file that persists it is written with
`write_secret`. What it is *not* is single-use — a completed artifact stays
readable at its URL, because that is how the submitter fetches it.

## What is durable, and what is not

The queue survives a restart when the caller passes `state_file` (the CLI and
the panel both do; tests and short probes do not). Jobs, their order, and live
blob tokens come back. What deliberately does not: sessions, which are cheap to
re-establish and whose keys should not outlive a process, and progress, which
the running worker re-reports within seconds.

A job that was `running` is the interesting case, and `_restore` documents the
choice it makes.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import math
import secrets
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from worker_agent.group import CAP_EXECUTE, CAP_SUBMIT, Ticket, TicketError, verify
from worker_agent.p2p.blobcrypt import blob_key, key_to_b64
from worker_agent.p2p.wire import Session, WireError, server_accept
from worker_agent.revocation import RevocationList
from worker_agent.secretfile import write_secret

logger = logging.getLogger("worker-agent.p2p.node")

DEFAULT_PORT = 47900
# A session unused for this long is dropped. Re-handshaking costs one round
# trip, so this can be short; it exists so a node that has been up for weeks is
# not holding keys for machines that left.
SESSION_IDLE = 900.0
# The bound that does not depend on the peer. A session is re-handshaked at
# least this often no matter how busy it is, which is what puts a ceiling on
# how long a revoked ticket can keep working -- see `_sweep_sessions`.
SESSION_MAX_AGE = 1800.0
# How many handshaken sessions this node will hold at once.
#
# The two rules above are both about TIME, and neither bounds COUNT. A member
# with a perfectly valid ticket — one machine, one PSK, nothing stolen — can
# handshake in a loop, and every `/g/hello` minted a `Live` holding a session
# key, a parsed ticket and an address, kept for `SESSION_IDLE` (15 minutes)
# whether or not it was ever used again. `_sweep_sessions` runs on each hello
# and removes none of them, because none is old enough yet. A few thousand
# handshakes a second against a node running on somebody's desktop is a memory
# graph that only goes up, from inside the group, with a credential the founder
# issued on purpose.
#
# 512 is far above any real group — a session is per MACHINE, not per job — and
# far below anything that matters for memory. Eviction takes from whichever
# TICKET is under the most pressure, then from whichever HOLDER of that ticket
# has the most sessions. Two measures, because a flood can attack from either
# side: it can open many sessions on its own credential, which the first
# catches, or it can present a credential it was handed by the member it wants
# to displace, which INFLATES that member's total rather than diluting it and
# which only the second catches. Scoring the address instead of the holder --
# which this did for one round -- evicts an office behind one NAT in favour of
# a smaller flood. `_evict_sessions` has the derivation, including what neither
# measure reaches and what bounds it instead.
MAX_SESSIONS = 512
# How often the eviction warning may be emitted. See `_evict_sessions`: once a
# flood holds the table at the cap the line fires on every hello, at whatever
# rate the flooder chooses.
EVICT_WARNING_INTERVAL = 60.0
# How many distinct holders that warning will name before it stops collecting
# them. The set is keyed partly on the address, and an attacker sourcing from
# many of them contributes a new tuple per eviction, so the set is otherwise as
# unbounded as the log the interval above exists to bound.
EVICT_HOLDER_SAMPLE = 64
# How long a claimed job may go without progress before it returns to the
# queue. The hub calls this the watchdog; here it is the same idea with one
# less service involved.
CLAIM_STALE = 660.0
MAX_QUEUE = 512
# A control message is a few hundred bytes; nothing legitimate approaches this.
# It applies to the two routes reachable before anything is authenticated.
MAX_CONTROL_BYTES = 1 << 20
# One artifact. Generous for a render, finite for a disk.
MAX_BLOB_BYTES = 16 << 30
# Finished jobs are kept so `group status` can still answer about them after
# the fact, but not forever: each one is re-serialised on every save, and its
# `params` are caller-supplied JSON that goes to disk.
MAX_FINISHED = 256


async def _small_json(request: Request) -> dict[str, Any] | None:
    """Read a JSON body, or None if it is oversized, malformed, or not an object."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_CONTROL_BYTES:
        return None
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_CONTROL_BYTES:
            return None
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return body if isinstance(body, dict) else None


@dataclass
class Job:
    job_id: str
    job_type: str
    model: str
    params: dict[str, Any]
    submitted_at: float
    state: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    claimed_by: str = ""
    claimed_at: float = 0.0
    declines: int = 0
    # Who may act on this job, as opposed to `claimed_by`, which is a label the
    # caller chose for itself. This is the `jti` of the ticket that claimed it:
    # stable across a re-handshake and across either end restarting, which a
    # session id would not be, and unforgeable, which a name is not.
    claimed_key: str = ""


# The names `_restore` will accept out of a stored record. Derived rather
# than listed, so a new field on `Job` is carried across a restart without
# anyone remembering to add it here — and an unknown key in an older file is
# dropped rather than raising.
_JOB_FIELDS = tuple(f.name for f in fields(Job))


# Which session was established first, asked as an ORDERING rather than as a
# time. `started_at` cannot answer it: `time.monotonic()` has a ~15ms floor on
# Windows, so several hundred handshakes inside one tick carry the identical
# value and the tie falls through to `last_used` -- which is the measure an
# attacker controls, and the whole reason age is consulted at all. A flood
# arrives faster than the clock ticks by construction.
#
# Only ever advanced from `Live.__init__` on the event loop, so there is no
# concurrency question to answer here at all. (An earlier version of this
# comment reasoned about the worker thread in `_drop_revoked_sessions`, which
# never touches this counter -- and called `next()` "a single bytecode", which
# it is not. The atomicity such an argument would need comes from the C-level
# increment holding the GIL, not from a bytecode count.)
_session_seq = itertools.count()


def _holder_rank(
    key: tuple[str, str],
    held: list[tuple[str, Live]],
    by_ticket: dict[str, int],
) -> tuple[int, int, int]:
    """Which holder gives up a session next. Higher sorts first.

    Sessions are BUCKETED by (ticket, address) but SCORED by the total under
    the ticket, and the split is deliberate: the bucket decides which sessions
    a holder can be charged from, the ticket total decides how much pressure
    that holder is putting on the table. Scoring by anything the attacker
    controls the granularity of is what breaks:

      * by bucket size — the (ticket, address) pair — a flood that varies its
        apparent address holds one session per bucket, every bucket ties at
        one, and the ranking collapses to the global never-used-then-coldest
        sort that `_evict_sessions` explains is the worse failure. On the relay
        path the address is a per-connection label, so this is not a matter of
        the attacker trying;
      * by `max(ticket total, address total)`, which was the previous attempt
        and looks strictly stronger: it charges whichever dimension the
        pressure is on, so neither can be diluted. What it misses is that an
        ADDRESS is not a holder. Put three hundred honest workers behind one
        office NAT and they share an address total of three hundred, which
        beats a two-hundred-session flood — the cap then evicts the workers
        and leaves the flood, which is precisely inverted. Address sharing is
        ordinary and ticket sharing is not.

    So: the ticket total, then bucket size, which settles a borrowed ticket
    presented from ONE other host — attacker and victim tie on the ticket
    total, and the attacker holds hundreds of that bucket against the victim's
    one.

    Then by arrival ORDER rather than by clock -- see `_session_seq`. That is
    the last measure an attacker does not control:
    `last_used` is stamped at the START of an RPC, so a worker inside a
    ten-second poll is the coldest thing on the node while a flood refreshing
    itself is the warmest, and one cheap RPC per session buys the whole
    ordering. It also needs stating because the obvious tie-break is wrong in
    the same direction: `max` returns the FIRST maximal element and the dict it
    scans is built by iterating `_sessions`, so ties went to whichever holder
    appeared earliest -- the worker attached longest, exactly the one to keep.

    Say plainly what that buys and what it does not. It is unspoofable, and it
    is not fair: on a tie of the first two measures the holder whose oldest
    session is NEWEST pays, so a party that established itself first and then
    sat still is the one KEPT, and the one that reconnects pays. "Higher sorts
    first" above means higher pays, so do not read this as a ranking. That is survivable only because
    `_sweep_sessions` expires every session at `SESSION_MAX_AGE` regardless of
    who holds it -- an attacker cannot buy permanent seniority by sitting
    still, because it is evicted from its own foothold on the same 30-minute
    schedule as everyone else. If that sweep is ever made conditional on
    behaviour, this tie-break becomes a way to hold a node forever and must be
    revisited with it.

    `used` is deliberately NOT here, though it is the first thing the intuition
    reaches for and it was here for one round. Deciding which HOLDER pays by it
    is backwards: a session is `used=False` for exactly the window between a
    handshake and its first RPC, so a worker that has just re-attached becomes
    the strict maximum over every incumbent, and its own hello evicts it. That
    is the round-11 livelock arrived at from a fourth direction, and it was
    reachable by anyone holding the worker's ticket.

    It is not in the intra-bucket sort either, and an earlier version of this
    paragraph said it was -- that it had been moved down a level to decide which
    of a holder's own sessions goes, which sounded like a demotion and was
    actually the same lever one level down. `used` is set by any well-formed
    envelope, and a bucket is not a holder; see `_evict_sessions`. It now
    decides nothing. The flag is still carried, because
    `_evict_unused_since_warning` reports how much of a flood never spoke, which
    is the difference between an oversized group and an attack.

    That last case is bounded, not closed, and the bound lives in two other
    places: `/g/hello` leaves the newcomer out of the eviction its own arrival
    triggers, and the relay hands out one label per PEER rather than per
    request, so a flood coming through it lands in one bucket and `len(held)`
    charges it. What remains is an attacker presenting the victim's own
    credential -- from hundreds of addresses, or from the victim's; see
    `_evict_sessions` for both -- and the answer to it is to revoke the ticket,
    which this node can do and which drops those sessions immediately.
    """
    head = held[0][1]
    return (
        by_ticket.get(key[0], 0),
        len(held),
        head.seq,
    )


@dataclass
class Live:
    """A handshaken peer."""

    session: Session
    ticket: Ticket
    last_used: float
    addr: str = ""
    # Set once, never bumped. `last_used` answers "is anyone there"; this
    # answers "how long has this credential been trusted without being looked
    # at again", and only the second one bounds anything. Defaulted to now
    # rather than to zero, because a zero here means "older than any maximum"
    # and would expire a session the instant it was created.
    started_at: float = field(default_factory=time.monotonic)
    # Arrival order, for the eviction tie-break that asks which session was
    # established first. Deliberately not `started_at`: see `_session_seq`.
    seq: int = field(default_factory=lambda: next(_session_seq))
    # How many times this session has asked to trade revocation lists. One
    # exchange leaves both sides holding the union, so a second is either a
    # retry or somebody spending our CPU on signature checks.
    revocation_calls: int = 0
    # Whether this session has ever carried an RPC, as opposed to merely
    # completing a handshake. This, not `last_used`, is what separates a flood
    # from a worker — see `_evict_sessions`.
    used: bool = False


# Generous for a retry, useless as a lever: each call verifies up to MAX_MERGE
# signatures on this node's CPU.
MAX_REVOCATION_CALLS = 4

# The longest a member may ask this node to hold a poll open. The client asks
# for 10; `MultiTransport` can hand a group source a larger share, so this is
# not the same number.
MAX_POLL_WAIT = 60.0


def _poll_wait(raw: object) -> float:
    """How long to park a poll, from a number the caller chose.

    Taken straight from the request, unbounded and unsanitised, it was both a
    resource lever and a crash. `json.loads` accepts `Infinity` and `NaN` by
    default — they are not in the JSON spec, but they are in Python's parser,
    and this value arrives through it inside a decrypted envelope. `Infinity`
    parks a request forever, holding a connection and a task apiece for as long
    as a member cares to open them; `NaN` is worse than an outage because every
    comparison against it is False, so `remaining <= 0` never fires and the loop
    reaches `wait_for(..., nan)` instead of returning.

    An authenticated CAP_EXECUTE member is not a stranger, but "not a stranger"
    is the whole population of a group whose founder handed out one bearer
    ticket, and a bound costs nothing. A worker asking for longer than the cap
    gets the cap and simply polls again.
    """
    try:
        wait = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 10.0
    if not math.isfinite(wait):
        return 10.0
    return max(0.0, min(MAX_POLL_WAIT, wait))


class GroupNode:
    """Holds a queue for one group and serves it to members over encrypted RPC."""

    def __init__(
        self,
        ticket: str,
        *,
        blob_dir: Path | None = None,
        revocations: list[str] | None = None,
        on_revocations: Callable[[list[str]], None] | None = None,
        state_file: Path | None = None,
    ):
        # The node's own ticket names the group it serves and carries the key
        # everything else is derived from. Verified here rather than on first
        # use, so a node started with an expired ticket fails at startup with a
        # clear message instead of rejecting every peer for no stated reason.
        # The string is kept alongside the parsed form because the handshake
        # hands it back to the client, which checks it against its own
        # revocation list — a node the founder has revoked should not be able
        # to collect work from members who already know that.
        self.ticket_str = ticket
        try:
            self.ticket = verify(ticket)
        except TicketError as e:
            raise ValueError(f"this node's own group ticket is unusable: {e}") from e
        if not self.ticket.psk:
            raise ValueError(
                "this ticket carries no transport key — it was issued before "
                "groups could talk. Ask the founder to issue a new one."
            )
        self.gid = self.ticket.gid
        self.psk = self.ticket.psk
        self.node_id = uuid.uuid4().hex

        self._sessions: dict[str, Live] = {}
        self._last_evict_warning = float("-inf")
        self._evicted_since_warning = 0
        self._evict_holders_since_warning: set[tuple[str, str]] = set()
        self._evict_unused_since_warning = 0
        self._queue: deque[str] = deque()
        self._jobs: dict[str, Job] = {}
        self._blobs: dict[str, tuple[str, str, Path]] = {}  # token -> (job, worker, path)
        self._workers: dict[str, dict[str, Any]] = {}
        self._blob_dir = blob_dir or Path.cwd() / ".worker" / "group-blobs"
        # What this node knows has been taken back. Passed in rather than read
        # from disk here: the node is also constructed in tests and by the
        # panel, and a class that reaches for `.worker/groups.json` on its own
        # is a class that cannot be instantiated twice in one process.
        self.revocations = RevocationList(self.gid, revocations)
        # Called with the full list whenever a peer teaches this node
        # something. The node does not own the store -- see above -- so this is
        # how what it learns reaches the disk.
        self.on_revocations = on_revocations
        # Where the queue survives a restart. None means memory only, which is
        # what tests and short-lived probes want; the CLI and the panel both
        # pass a path, because for them "the node restarted" is a Tuesday and
        # losing everybody's queued work to it is not acceptable.
        self._state_file = state_file
        self._work = asyncio.Event()
        self._restore()
        self.app = self._build_app()

    # -- durability -------------------------------------------------------
    def _restore(self) -> None:
        """Load the queue left by a previous run of this node.

        Jobs come back as they were, with one correction: a job that was
        `running` had a worker on it, and this process has no idea whether
        that worker is still alive. Requeueing immediately would duplicate a
        render already half done; trusting the claim forever would strand the
        job if the worker is gone. So the claim clock is restarted, which hands
        the question to the stale-claim reaper that already exists: report
        progress within CLAIM_STALE and keep the job, or lose it to the queue.
        """
        if self._state_file is None or not self._state_file.exists():
            return
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            # A corrupt queue file must not stop a node from coming up. The
            # cost of ignoring it is the same work lost that a node without
            # persistence loses every time.
            logger.warning("Ignoring unreadable queue file %s: %s", self._state_file, e)
            return
        if data.get("gid") != self.gid:
            # The machine changed groups. Another group's queue is not ours to
            # serve, and its job ids would collide with nothing but confusion.
            logger.info("Queue file belongs to a different group — starting empty")
            return

        now = time.time()
        for raw in data.get("jobs") or []:
            try:
                job = Job(**{k: raw[k] for k in _JOB_FIELDS if k in raw})
            except (TypeError, KeyError):
                continue
            if job.state == "running":
                job.claimed_at = now
            self._jobs[job.job_id] = job
        for job_id in data.get("queue") or []:
            if job_id in self._jobs:
                self._queue.append(job_id)
        blob_root = self._blob_dir.resolve()
        for token, entry in (data.get("blobs") or {}).items():
            # Tokens outlive the process so an upload in flight when the node
            # restarted can still land. Storing them is not storing a secret
            # worth much any more: the artifact behind one is encrypted, so a
            # token alone buys ciphertext.
            try:
                dest = Path(entry[2]).resolve()
                job_id, worker_id = str(entry[0]), str(entry[1])
            except (IndexError, TypeError, OSError):
                continue
            # The destination is read off disk and then written to by an
            # UNAUTHENTICATED PUT, so it is attacker-controlled input in every
            # sense that matters. Without this check, anyone who can edit the
            # queue file -- another account on a shared machine -- picks the
            # path and this process, running as somebody else, writes their
            # bytes to it. Containment is what makes the token a capability
            # for one directory rather than for the filesystem.
            if not dest.is_relative_to(blob_root):
                logger.warning("Ignoring a stored blob destination outside %s", blob_root)
                continue
            self._blobs[token] = (job_id, worker_id, dest)
        if self._jobs:
            logger.info(
                "Recovered %d job(s), %d still queued", len(self._jobs), len(self._queue)
            )
        if self._queue:
            self._work.set()

    def _persist(self) -> None:
        """Write the queue out. Called on state changes, not on progress ticks.

        Progress is a float that moves every few seconds per running job and
        is worth nothing after a restart — the worker reports it again on its
        next call. Writing on every tick would turn a queue file into a disk
        that never stops being written to.
        """
        if self._state_file is None:
            return
        self._forget_old_results()
        data = {
            "v": 1,
            "gid": self.gid,
            "saved_at": time.time(),
            "jobs": [asdict(j) for j in self._jobs.values()],
            "queue": list(self._queue),
            "blobs": {t: [j, w, str(p)] for t, (j, w, p) in self._blobs.items()},
        }
        try:
            # `write_secret` rather than a plain write, and the queue file is
            # not obviously a secret: it holds no keys. It holds live blob
            # tokens, and a token is a capability to read and to overwrite an
            # artifact the group is producing -- so on a shared machine it is
            # exactly as readable as it should not be. It also renames into
            # place, which is the atomicity this used to open-code.
            write_secret(self._state_file, json.dumps(data))
        except OSError as e:
            logger.warning("Could not save the queue to %s: %s", self._state_file, e)

    # -- queue ------------------------------------------------------------
    def submit_local(
        self, job_type: str, model: str, params: dict[str, Any] | None = None
    ) -> str:
        """Queue a job from this process (the CLI uses it; so do tests)."""
        if len(self._queue) >= MAX_QUEUE:
            raise RuntimeError("group queue is full")
        job = Job(
            job_id=uuid.uuid4().hex,
            job_type=job_type,
            model=model or job_type,
            params=params or {},
            submitted_at=time.time(),
        )
        self._jobs[job.job_id] = job
        self._queue.append(job.job_id)
        self._work.set()
        self._persist()
        logger.info("Queued %s (%s) — %d waiting", job.job_id[:8], job.model, len(self._queue))
        return job.job_id

    def job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def jobs(self) -> list[Job]:
        return list(self._jobs.values())

    def workers(self) -> list[dict[str, Any]]:
        """Every member that has registered, and what it says it can run.

        The panel's model picker reads this so it can offer only what somebody
        in the group could actually take. A job for a model nobody has is not
        rejected anywhere — `_take` simply never matches it — so without this
        it sits `queued` forever with nothing on screen saying why.
        """
        return [dict(w) for w in self._workers.values()]

    def cancel_local(self, job_id: str) -> bool:
        """Take a job back out of the queue.

        **Only while it is still waiting.** A running job is on somebody else's
        GPU, and this node has no way to interrupt it: the worker polls, it is
        not commanded. Marking it cancelled here would produce a job the panel
        calls dead while a machine goes on rendering it for ten minutes and
        then reports a result for a job nobody is waiting for. Refusing is the
        honest answer, and the caller says so.
        """
        job = self._jobs.get(job_id)
        if job is None or job.state != "queued":
            return False
        with contextlib.suppress(ValueError):
            self._queue.remove(job_id)
        job.state = "failed"
        job.error = "cancelled before anyone started it"
        self._persist()
        logger.info("Cancelled %s — %d waiting", job_id[:8], len(self._queue))
        return True

    def _reap_stale_claims(self) -> None:
        """Give back a job whose worker stopped reporting.

        `list(...)` and ONE `_persist` at the end, both for the same reason:
        `_persist` calls `_forget_old_results`, which pops from `self._jobs`.
        Persisting inside the loop popped the dict it was iterating the moment
        a node held more than `MAX_FINISHED` finished jobs -- `RuntimeError:
        dictionary changed size during iteration`, out of whichever `poll` was
        unlucky enough to run the sweep, and then out of every poll after it
        for as long as the condition held. Only a node with a state file
        reaches it, which is every node the CLI or the panel starts.

        Hoisting the write also stops one sweep costing N disk writes.
        """
        now = time.time()
        requeued = 0
        for job in list(self._jobs.values()):
            if job.state == "running" and (now - job.claimed_at) > CLAIM_STALE:
                logger.warning(
                    "Job %s went quiet on %s — requeueing", job.job_id[:8], job.claimed_by
                )
                job.state = "queued"
                job.claimed_by = ""
                job.claimed_key = ""
                self._queue.appendleft(job.job_id)
                self._work.set()
                requeued += 1
        if requeued:
            self._persist()

    def _forget_old_results(self) -> None:
        """Drop the oldest finished jobs once there are too many of them.

        A node that has been up for a month has done thousands of jobs, and
        every one of them was kept: re-serialised on each save (so the cost of
        saving grew with the node's whole history), holding caller-supplied
        `params` on disk, and holding a blob token that still resolved. Keeping
        the recent ones is what `group status` needs; keeping all of them was
        an accident.

        The artifact files themselves are left alone. Deleting somebody's
        render because the queue got busy is not this function's call to make.
        """
        finished = [j for j in self._jobs.values() if j.state in ("done", "failed")]
        if len(finished) <= MAX_FINISHED:
            return
        finished.sort(key=lambda j: j.submitted_at)
        for job in finished[: len(finished) - MAX_FINISHED]:
            self._jobs.pop(job.job_id, None)
            for token, (job_id, _w, _p) in list(self._blobs.items()):
                if job_id == job.job_id:
                    self._blobs.pop(token, None)

    def _take(self, capabilities: set[str]) -> Job | None:
        """Pop the first queued job this worker can actually run.

        Jobs it cannot run are kept, in order — skipping without dropping is
        what lets a mixed group (one GPU box, one laptop) share a queue.
        """
        self._reap_stale_claims()
        skipped: list[str] = []
        found: Job | None = None
        while self._queue:
            job_id = self._queue.popleft()
            job = self._jobs.get(job_id)
            if job is None or job.state != "queued":
                continue
            if capabilities and job.model not in capabilities and job.job_type not in capabilities:
                skipped.append(job_id)
                continue
            found = job
            break
        # Put the passed-over jobs back at the FRONT, in their original order,
        # so a queue with one unservable job at its head does not reorder every
        # time somebody polls.
        for job_id in reversed(skipped):
            self._queue.appendleft(job_id)
        return found

    # -- sessions ---------------------------------------------------------
    def _sweep_sessions(self) -> None:
        """Drop sessions that have gone quiet, and sessions that have aged out.

        The idle rule alone is not enough, and the reason is worth stating: a
        worker polls every few seconds and posts progress every two, so
        `last_used` never ages. An idle-only sweep therefore expires exactly
        the sessions nobody is using and never expires the one an attacker is
        using, which is precisely backwards. `SESSION_MAX_AGE` is the bound
        that does not depend on the peer's behaviour — the cost of reaching it
        is one re-handshake, one round trip, and a fresh look at the
        revocation list.
        """
        now = time.monotonic()
        # `list(...)` before the comprehension reads it: `_drop_revoked_sessions`
        # pops from this dict on a worker thread (`asyncio.to_thread`), and
        # nothing in `GroupNode` holds a lock. A pop landing inside a live
        # iteration is `RuntimeError: dictionary changed size during iteration`,
        # surfacing as a 500 on whichever request happened to be sweeping.
        for sid in [
            s
            for s, live in list(self._sessions.items())
            if now - live.last_used > SESSION_IDLE or now - live.started_at > SESSION_MAX_AGE
        ]:
            self._sessions.pop(sid, None)

    def _evict_sessions(self, headroom: int = 0) -> None:
        """Hold the count down by taking from whoever holds the most.

        The time-based sweep above cannot do this: its whole premise is that a
        session becomes droppable by getting OLD, and a flood of fresh
        handshakes is by construction never old. See `MAX_SESSIONS`.

        The question this has to answer is "whose session goes", and every
        ordering that ranks sessions GLOBALLY gets it wrong, because the flood
        and the worker are not competing on any axis a global sort can read.

        Least-recently-used alone was backwards. A new `Live` is minted with
        `last_used = now`, so every session in a flood is as fresh as a clock
        can make it; `last_used` is stamped at the START of an RPC, before the
        op runs, so a worker inside a ten-second poll carries a number up to ten
        seconds stale. The flood was therefore the newest thing on the node and
        the worker the coldest, and the cap evicted the worker.

        Never-used-first — sorting on `(used, last_used)` — fixed that case and
        broke a worse one. `used` is set for any well-formed envelope, so it
        costs one cheap RPC per session to defeat; and once the table was full
        of `used=True` sessions, the worker's re-handshake inserted a
        `used=False` entry which the eviction on that same request then chose,
        so the new session was evicted at the hello that created it. (`/g/hello`
        now evicts BEFORE it inserts, which is what makes that unrepresentable
        rather than something each new ordering has to keep getting right.) The worker
        could then never get a foothold at all: 409, re-handshake, evicted,
        forever. Plain LRU at least let it back in.

        So evict per HOLDER instead. Sessions are grouped by the `jti` of the
        ticket that opened them and the biggest group gives one up, repeatedly.
        A flood is one credential opening hundreds of sessions, so it is always
        the biggest group and it always evicts itself; a worker holding one or
        two is never the biggest while somebody else holds hundreds. That is a
        property of the attack rather than of the clock, which is why it does
        not invert. Within a holder the old ordering still decides which of
        THEIR sessions goes: never-used first, then least-recently-used.

        The holder cannot be the ticket alone, because a ticket is not a secret
        between two members. Any member may run a node (see the module
        docstring), a client hands its FULL ticket to every peer it handshakes
        with, and `_hello_key` is derived from the group PSK — which every
        member has — so one member logging one line holds everybody's
        credentials. Grouped on the ticket alone, that member opens 511 sessions
        presenting the VICTIM's ticket: the victim's own group becomes the
        biggest, every eviction is taken from it, and the one session in it that
        is actually working is the one that goes. The attacker is never charged,
        because the group he inflated is not his.

        So sessions are bucketed by (ticket, address) and the bucket is SCORED
        by the total under its ticket — the pair decides what a holder can be
        charged from, the ticket total decides how much pressure it is putting
        on the table. Scoring by the bucket itself does not work: pairing can
        only SPLIT a group, never merge two, which was argued as making it
        strictly harder to become the argmax. Both halves are true and the
        conclusion is backwards — becoming the argmax is how an attacker gets
        CHARGED, so making it harder to reach protects the attacker. Split
        finely enough and every bucket holds one session, all tie, and the
        ranking degenerates to exactly the global never-used-then-coldest sort
        described above. That was not hypothetical: the relay used to mint
        `addr` as `relay-{sid}` from a per-REQUEST counter, so on that path
        every session DID land in its own bucket and the cap bounded nothing.
        `relay.py` now hands out one label per peer, which is what makes
        `len(held)` mean anything at all here -- so the property this paragraph
        depends on lives in another file, and breaking it there silently
        disarms this one.

        Nor can the ADDRESS total enter the score, which was the fix before
        this one — `max(ticket total, address total)`, on the reasoning that
        neither dimension can then be diluted by spreading over the other. It
        reads as strictly stronger and is not, because an address is not a
        holder: three hundred honest workers behind one office NAT share an
        address total of three hundred, which outranks a two-hundred-session
        flood, and the cap evicts the workers. Sharing an address is ordinary;
        sharing a ticket is not.

        None of that reaches the case where the attacker holds the VICTIM's
        ticket and sprays addresses, because then every measure ties: the
        ticket total counts them together and each bucket holds one. Ordering
        cannot separate two parties presenting the same credential from
        different places, and three rounds of trying produced three different
        orderings under which the victim lost. Two things bound it instead,
        and neither is a tie-break:

          * the caller of this function leaves the newly arrived session OUT of
            the eviction its own hello triggers (`headroom`), so the attacker
            cannot take the victim's session on the same request that creates
            his own. Read that as sequencing, not as a price: `/g/hello` has no
            rate limit of any kind -- no per-ticket, per-address or global
            handshake budget exists in this file -- so "his next hello" is one
            HTTP POST at whatever rate he chooses. It orders the two events; it
            does not make the second one cost anything;
          * the relay hands the node one label per PEER, not per request. That
            was the whole attack: `relay-{sid}` came from a per-request counter,
            so a flood arrived as hundreds of strangers and `len(held)` -- the
            one measure that charges a holder for its size -- saw one session
            each. With a per-peer label the flood is one bucket of hundreds
            against the worker's one, and it is charged.

        One premise under all of this is worth naming because nothing
        enforces it: `jti` is fresh per ISSUANCE, not per member (`group.py`),
        so members are in distinct buckets only as long as each was invited
        with its own ticket. Copy one invite to five machines -- an ordinary
        shortcut -- and those five share a nonce and, behind one terminator,
        an address too. They then are one bucket of five, `len(held)` charges
        them as one holder, and the reasoning in `relay.serve` about a
        terminator not merging honest members does not hold for them.

        What is left after both is an attacker who presents what the victim
        presents. Two shapes, and they are the same residual seen from opposite
        ends:

          * a stolen ticket sprayed from hundreds of genuinely distinct
            addresses -- every bucket holds one, every measure ties;
          * a stolen ticket from the victim's OWN address, which is one
            bucket holding both parties. Free whenever they share a NAT, an
            ISP CGNAT range, or a TLS terminator in front of a relay, because
            `_peer_label` can only hash the source address it is given.

        The node has no signal that separates two parties presenting one
        credential, and no ordering will invent one. The intra-bucket sort
        above does not remove the attacker's choice either, and an earlier
        version of this paragraph said it did. Concretely, with
        `MAX_SESSIONS == 512` and the victim's ticket T: 510 sessions from 510
        distinct addresses make 510 buckets of one, and one more session from
        the victim's own address makes the bucket `(T, A_v)` hold two. Every
        bucket ties on `by_ticket[T]`, that one wins on `len(held)`, and
        `held.sort(key=seq)` then puts whichever of the two handshaked FIRST at
        index 0 -- so an attacker who handshakes after the victim still picks
        the victim, and `/g/hello` has no rate limit to make that cost
        anything. What changed is the price: under the old `(used, last_used)`
        sort the victim was the coldest thing in the bucket by construction and
        died on every eviction for one cheap RPC; now the attacker must
        re-handshake after each reconnect to get back on the newer side, which
        is roughly two POSTs per kill instead of one. Higher, not prohibitive.

        The answer to both is revocation, which this node implements and
        applies to live sessions immediately -- see `_drop_revoked_sessions`.

        One dilution is not closed and is worth knowing before trusting
        `len(held)` as a bound: a member holding this node's id can reach it
        both directly and through every relay named in the ticket, and the node
        cannot tell which path a request took. Splitting a flood across those
        divides `len(held)` by the number of paths, for nothing.
        """
        over = len(self._sessions) - (MAX_SESSIONS - headroom)
        if over <= 0:
            return
        by_holder: dict[tuple[str, str], list[tuple[str, Live]]] = {}
        by_ticket: dict[str, int] = {}
        # `list(...)`: `_drop_revoked_sessions` pops from this dict on a worker
        # thread, and a pop landing inside a live iteration is a RuntimeError
        # out of `/g/hello`.
        for sid, live in list(self._sessions.items()):
            ticket = live.ticket.nonce
            by_holder.setdefault((ticket, live.addr), []).append((sid, live))
            by_ticket[ticket] = by_ticket.get(ticket, 0) + 1
        for held in by_holder.values():
            # OLDEST first, by arrival order. Not `(used, last_used)`, which is
            # what this was and which handed the whole decision to the
            # attacker.
            #
            # `_holder_rank` decides which BUCKET pays; this decides who in it
            # actually dies, and it is the only thing that does. The rank
            # docstring rejects `used` and `last_used` because a peer sets both
            # with one cheap RPC -- and then this line used them anyway, one
            # level down, where nothing had established that a bucket holds one
            # party. It does not. A bucket is (ticket nonce, address), and two
            # parties share both whenever they share a NAT and a pasted ticket,
            # or sit behind one TLS terminator.
            #
            # In that bucket the old sort was a remote control: the attacker
            # kept its sessions `used=True` and refreshed at 1 Hz, the victim
            # sat inside a `MAX_POLL_WAIT` long poll and was by construction the
            # coldest thing there, so the victim was `held[0]` on every eviction
            # forever -- one RPC per handshake, indefinitely. `seq` is stamped
            # once at the handshake and can never be bumped, so no traffic an
            # attacker generates moves it.
            #
            # Oldest rather than newest, and the direction matters. A flood that
            # arrives first is the oldest thing in the bucket and eats itself. A
            # flood that arrives after the victim takes the victim's session
            # once; the victim reconnects as the newest and is then safe while
            # the flood drains its own. Newest-first loses both ways round.
            held.sort(key=lambda kv: kv[1].seq)
        dropped: list[tuple[str, Live]] = []
        while len(dropped) < over:
            live_holders = [(key, held) for key, held in by_holder.items() if held]
            if not live_holders:
                break  # unreachable while `over` <= len(self._sessions)
            key, biggest = max(
                live_holders,
                key=lambda kh: _holder_rank(kh[0], kh[1], by_ticket),
            )
            dropped.append(biggest.pop(0))
            # Decremented as we go, so a holder charged once is re-ranked
            # against the others rather than being drained on a stale total.
            by_ticket[key[0]] -= 1
        for sid, _ in dropped:
            self._sessions.pop(sid, None)
        # Rate-limited, because this fires on EVERY hello once a flood is
        # holding the table at the cap — at whatever rate the flooder chooses.
        # A line per eviction is then a remote party writing to this machine's
        # disk without limit, which is the same denial it is warning about.
        #
        # Accumulated rather than reported per call, because in production
        # `over` is always exactly 1 (this runs on the authenticated hello path,
        # one insert at a time). A per-call line would say "dropped 1 session
        # from 1 holder" once a minute for a sustained flood — indistinguishable
        # from a group that is merely oversized, and it would hide a second
        # attacker arriving inside the same minute.
        self._evicted_since_warning += len(dropped)
        # Bounded, because this set is keyed partly on the ADDRESS: a flood
        # sourced from many of them contributes a distinct tuple per eviction,
        # at whatever rate the flooder chooses, and
        # an unbounded set is the same unbounded remote write to this machine
        # that the rate limit below exists to stop — just into memory instead of
        # the log. It is a sample for the operator, not an inventory; the count
        # that matters is `_evicted_since_warning`, which stays exact.
        for _, live in dropped:
            # Per element, not per batch. `.update()` behind a single length
            # test overshoots by the whole batch, and the only reason that has
            # never mattered is that `over` is 1 on the one path that calls
            # this -- an invariant nobody had written down.
            if len(self._evict_holders_since_warning) >= EVICT_HOLDER_SAMPLE:
                break
            self._evict_holders_since_warning.add((live.ticket.nonce, live.addr))
        self._evict_unused_since_warning += sum(1 for _, live in dropped if not live.used)
        now = time.monotonic()
        if now - self._last_evict_warning >= EVICT_WARNING_INTERVAL:
            self._last_evict_warning = now
            holders = len(self._evict_holders_since_warning)
            logger.warning(
                "Dropped %d session(s) to stay under %d, from %s holder(s) "
                "(%d had never been used) since the last such line. Further "
                "evictions are logged at most every %ds.",
                self._evicted_since_warning,
                MAX_SESSIONS,
                f"{holders}+" if holders >= EVICT_HOLDER_SAMPLE else str(holders),
                self._evict_unused_since_warning,
                int(EVICT_WARNING_INTERVAL),
            )
            self._evicted_since_warning = 0
            self._evict_holders_since_warning.clear()
            self._evict_unused_since_warning = 0

    def _drop_revoked_sessions(self) -> int:
        """Throw out every live session whose ticket has just been taken back.

        Called when this node learns a revocation, so that a machine already
        connected is cut off at that moment rather than at its next handshake
        — which, for a worker that never stops polling, would be never.
        """
        if not self.revocations:
            return 0
        # Snapshot, for the same reason as the sweep above: this runs on a
        # worker thread and the sweep runs on the loop.
        doomed = [
            sid
            for sid, live in list(self._sessions.items())
            if self.revocations.check(live.ticket)
        ]
        for sid in doomed:
            self._sessions.pop(sid, None)
        if doomed:
            logger.warning("Dropped %d live session(s) on a revoked ticket", len(doomed))
        return len(doomed)

    def members(self) -> list[dict[str, Any]]:
        """Who is currently attached to this queue.

        This is not the same question as "who is on the LAN", and the panel
        needs this one. The beacon only ever finds machines that *serve* a
        queue, and it skips the machine it runs on -- so on the one host that
        is actually hosting the group, the discovered-peer list is empty by
        construction while every other machine in the group works away
        invisibly. A member that only executes jobs never announces at all.

        A session outlives the work by design (SESSION_IDLE), so report the
        idle time rather than implying everyone listed is busy right now.
        """
        self._sweep_sessions()
        now = time.monotonic()
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        # `list(...)`, like every other read of this table: it is mutated from
        # a worker thread by `_drop_revoked_sessions` with no lock anywhere in
        # this class, and a pop landing mid-iteration raises RuntimeError out of
        # whichever request happened to be reading.
        for live in list(self._sessions.values()):
            idle = round(now - live.last_used, 1)
            # One machine reconnecting looks like several sessions; collapse
            # them and keep the liveliest. The key is the address AND the
            # ticket, because neither alone answers "who is attached":
            #
            #   * by address alone, several members behind one NAT -- or one
            #     relay, now that the relay hands out one label per peer -- are
            #     reported as a single machine;
            #   * by ticket alone, a member that reconnects from a new address
            #     is folded into its own old row.
            #
            # The relay used to paper over the first by minting a label per
            # REQUEST, which traded this display bug for a worse one: one
            # machine appeared as many, and the eviction ranking believed it.
            prev = seen.get((live.addr, live.ticket.nonce))
            if prev is None or idle < prev["idle"]:
                seen[(live.addr, live.ticket.nonce)] = {
                    "addr": live.addr,
                    "idle": idle,
                    "caps": sorted(live.ticket.caps),
                }
        return sorted(seen.values(), key=lambda m: m["addr"])

    # -- RPC operations ---------------------------------------------------
    async def _dispatch(self, op: str, args: dict[str, Any], live: Live) -> Any:
        caps = live.ticket.caps

        if op == "revocations":
            # First, and behind no capability at all. Exchanging revocations is
            # not "running work" and not "queueing work"; gating it on either
            # means the member holding a submit-only ticket can neither learn
            # what the founder took back nor tell anyone else -- which is the
            # one thing this operation exists to do, silently disabled for a
            # whole class of member.
            live.revocation_calls += 1
            if live.revocation_calls > MAX_REVOCATION_CALLS:
                # One exchange settles it: both sides end up holding the union.
                # A member repeating the call is not syncing, and each call is
                # signature verification the node pays for -- measured at 119 ms
                # of blocked event loop for a full 1024-record list of
                # well-formed forgeries, which needs nothing but the group id.
                raise PermissionError("this session has already exchanged revocations")
            # Off the event loop: `merge` verifies an Ed25519 signature per
            # record, and this node is also serving /g/hello, /g/rpc, blob
            # uploads and the claim reaper from the same loop.
            return await asyncio.to_thread(
                self._sync_revocations, list(args.get("known") or [])
            )

        if op == "submit":
            if CAP_SUBMIT not in caps:
                raise PermissionError("this ticket may not queue work")
            return {
                "job_id": self.submit_local(
                    str(args.get("job_type") or ""),
                    str(args.get("model") or ""),
                    dict(args.get("params") or {}),
                )
            }

        if op == "status":
            job = self._jobs.get(str(args.get("job_id")))
            if job is None:
                return {"found": False}
            return {
                "found": True,
                "state": job.state,
                "progress": job.progress,
                "result": job.result,
                "error": job.error,
            }

        # Everything below is a worker acting on the queue.
        if CAP_EXECUTE not in caps:
            raise PermissionError("this ticket may not run work")

        if op == "register":
            payload = dict(args.get("payload") or {})
            name = str(payload.get("worker_name") or "")
            self._workers[name] = {**payload, "seen": time.time()}
            logger.info("Group worker registered: %s", name or "(unnamed)")
            return {"ok": True, "group": self.ticket.name, "node_id": self.node_id}

        if op == "poll":
            worker_id = str(args.get("worker_id") or "")
            capabilities = {
                c.strip() for c in str(args.get("capabilities") or "").split(",") if c.strip()
            }
            deadline = time.monotonic() + _poll_wait(args.get("timeout"))
            while True:
                job = self._take(capabilities)
                if job is not None:
                    job.state = "running"
                    job.claimed_by = worker_id
                    job.claimed_key = live.ticket.nonce
                    job.claimed_at = time.time()
                    self._persist()
                    return {
                        "job_id": job.job_id,
                        "job_type": job.job_type,
                        "model": job.model,
                        "params": job.params,
                    }
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._work.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._work.wait(), remaining)

        job = self._jobs.get(str(args.get("job_id") or ""))
        worker_id = str(args.get("worker_id") or "")
        if job is None:
            # Not an error worth failing the session over: a worker reporting
            # on a job this node has forgotten (restart) should be told so and
            # move on, not disconnected.
            return {"ok": False, "reason": "unknown job"}
        # Everything from here acts on a job somebody is holding, and the
        # authority to act on it comes from the ticket that claimed it -- never
        # from `worker_id`, which the caller picks for itself and which is
        # announced to the whole group by `register`. Trusting the name would
        # let any member with CAP_EXECUTE overwrite another worker's result,
        # or ask for an upload token (and its encryption key) for a render it
        # is not running.
        #
        # A job nobody has claimed is nobody's to report on either: without
        # this, `complete` on a queued job sailed past a check that only ever
        # looked at a non-empty `claimed_by`.
        if job.state == "queued" or not job.claimed_key:
            return {"ok": False, "reason": "job is not claimed"}
        if job.claimed_key != live.ticket.nonce:
            # Two machines sharing one bearer ticket look like one holder here,
            # which is what sharing a bearer ticket means.
            return {"ok": False, "reason": "job is claimed by another worker"}

        if op == "progress":
            payload = dict(args.get("payload") or {})
            with contextlib.suppress(TypeError, ValueError):
                job.progress = float(payload.get("progress") or 0.0)
            job.claimed_at = time.time()  # this is also the liveness signal
            return {"ok": True}

        if op == "upload_url":
            filename = str(args.get("filename") or "result.bin")
            token = secrets.token_urlsafe(32)
            safe = Path(filename).name or "result.bin"
            path = self._blob_dir / job.job_id / safe
            self._blobs[token] = (job.job_id, worker_id, path)
            # Persisted so an upload in flight when this node restarts still
            # has somewhere to land: without it the PUT 404s after a render
            # that already cost the worker an hour.
            self._persist()
            base = str(args.get("_base") or "").rstrip("/")
            return {
                "upload_url": f"{base}/g/blob/{token}",
                "result_url": f"{base}/g/blob/{token}",
                # The artifact is sealed before it leaves the worker, under a
                # key derived from the group PSK and this token. The key rides
                # inside the already-encrypted RPC channel; the blob itself
                # crosses the wire as ciphertext, so catching the token no
                # longer means reading the video. This node stores what it
                # cannot read either, which is worth having on a machine
                # nobody chose as a place to keep other people's renders.
                "encrypt_key": key_to_b64(blob_key(self.psk, token)),
            }

        if op == "complete":
            job.state = "done"
            job.progress = 1.0
            job.result = dict(args.get("body") or {})
            self._persist()
            logger.info("Job %s completed by %s", job.job_id[:8], worker_id)
            # `earned` is 0.0 and always will be. A group does not bill, and the
            # dashboard reads this field — returning nothing would make it show
            # a blank where it shows a number on the hub.
            return {"ok": True, "earned": 0.0}

        if op == "fail":
            job.state = "failed"
            job.error = str(dict(args.get("payload") or {}).get("error") or "")[:500]
            self._persist()
            logger.warning("Job %s failed on %s: %s", job.job_id[:8], worker_id, job.error)
            return {"ok": True}

        if op == "release":
            job.state = "queued"
            job.claimed_by = ""
            # Cleared, as the stale-claim reaper already does when it re-queues
            # one. A queued job carrying the ticket nonce of whoever last held
            # it is a released job that still names an owner, and the only
            # reason it was harmless is that the guard above happens to test
            # `state == "queued"` first.
            job.claimed_key = ""
            job.declines += 1
            self._queue.append(job.job_id)
            self._work.set()
            self._persist()
            logger.info(
                "Job %s released by %s: %s",
                job.job_id[:8],
                worker_id,
                dict(args.get("payload") or {}).get("reason", ""),
            )
            return {"ok": True}

        raise ValueError(f"unknown operation {op!r}")

    def _sync_revocations(self, incoming: list[str]) -> dict[str, Any]:
        """Trade revocation lists with a peer. Runs on a worker thread.

        Called through `to_thread`, so it must not touch anything the loop
        mutates concurrently. It touches `self.revocations` (owned here) and,
        through `_drop_revoked_sessions`, the session dict -- which the loop
        also writes on handshake. The window is real but the operation is a
        dict pop of entries this function just decided are dead; a session
        added during it is one whose ticket was checked at handshake against
        the list as it stood, and the next call catches it.

        Merging from any peer, including one nobody trusts, is safe because
        every entry carries the founder's signature: the worst a hostile peer
        can do is hand over entries already trustworthy, or withhold ones
        learned from the next peer instead. Nothing can be forged, and nothing
        can be *removed* -- a dropped entry is indistinguishable from one never
        heard, and the node that did hear it still refuses the ticket.
        """
        added = self.revocations.merge([str(r) for r in incoming])
        if added:
            logger.info("Learned %d revocation(s) from a peer", added)
            # Two things have to happen the moment this node learns something,
            # and neither used to. A machine already connected on a revoked
            # ticket is cut off now rather than at a handshake it may never
            # perform again; and the entry is handed to whoever owns the store,
            # so a restart does not walk it back. Without the second, the
            # machine holding the queue -- the one an operator is told to
            # inform first -- was the one that forgot.
            self._drop_revoked_sessions()
            if self.on_revocations is not None:
                try:
                    self.on_revocations(self.revocations.records())
                except Exception as e:  # noqa: BLE001 - saving is best effort
                    logger.warning("Could not save learned revocations: %s", e)
        return {"revocations": self.revocations.records(), "learned": added}

    # -- HTTP -------------------------------------------------------------
    def _build_app(self) -> FastAPI:
        app = FastAPI(title="NAL group node", docs_url=None, redoc_url=None)

        @app.post("/g/hello")
        async def hello(request: Request) -> Response:
            # Bounded before it is parsed. This route is reachable by anyone
            # who can reach the port -- no ticket, no session -- so an
            # unbounded `await request.json()` is a machine that runs out of
            # memory to whoever asks.
            body = await _small_json(request)
            if body is None:
                return JSONResponse({"error": "rejected"}, status_code=400)
            try:
                reply, session, ticket = server_accept(
                    body, expected_gid=self.gid, psk=self.psk, own_ticket=self.ticket_str
                )
            except WireError as e:
                # Logged in full locally; the peer gets one word. Telling it
                # *why* would let a prober enumerate tickets.
                logger.info("Handshake refused from %s: %s", request.client, e)
                return JSONResponse({"error": "rejected"}, status_code=403)
            # Checked after the signature, before a session exists. A
            # revoked ticket is cryptographically perfect -- that is the whole
            # problem with an offline credential -- so this is the only place
            # it can be stopped, and it has to be here rather than per-op: a
            # session outlives the handshake by SESSION_IDLE.
            revoked = self.revocations.check(ticket)
            if revoked is not None:
                logger.info(
                    "Handshake refused from %s: revoked (%s)",
                    request.client,
                    revoked.describe(),
                )
                # Same one-word answer as a bad signature. Telling a caller
                # that its ticket is *revoked* rather than simply wrong tells
                # it the ticket was once real, which is worth knowing to
                # whoever stole it.
                return JSONResponse({"error": "rejected"}, status_code=403)

            self._sweep_sessions()
            # Make room BEFORE inserting, not after. Every ordering this file
            # has tried -- four of them -- has had some tied state in which the
            # newly created session is the one selected, and a session evicted
            # at the hello that created it is not a slow client, it is a client
            # that can never attach: 409, re-handshake, evicted, forever.
            # Evicting to `MAX_SESSIONS - 1` first makes that unrepresentable
            # rather than something the next tie-break has to keep winning.
            self._evict_sessions(headroom=1)
            self._sessions[session.sid] = Live(
                session,
                ticket,
                time.monotonic(),
                addr=request.client.host if request.client else "",
            )
            return JSONResponse(reply)

        @app.post("/g/rpc")
        async def rpc(request: Request) -> Response:
            # Same bound, and for the same reason: the session id inside is not
            # checked until after the body has been read.
            envelope = await _small_json(request)
            if envelope is None:
                return JSONResponse({"error": "rejected"}, status_code=400)
            live = self._sessions.get(str(envelope.get("sid") or ""))
            if live is None:
                # 409, not 403: "handshake again", which is exactly what the
                # client does. A 403 would look like a rejected ticket.
                return JSONResponse({"error": "no such session"}, status_code=409)

            try:
                seq = live.session.accept_seq(envelope.get("seq"))
                request_obj = live.session.open(str(envelope.get("ct") or ""), seq)
            except WireError as e:
                logger.warning("Dropping session %s: %s", live.session.sid[:8], e)
                self._sessions.pop(live.session.sid, None)
                return JSONResponse({"error": "rejected"}, status_code=403)

            # Re-checked on every operation, not only at the handshake. The
            # handshake check alone bounds nothing: a worker that polls every
            # few seconds refreshes `last_used` forever, so a session opened
            # before a revocation arrived would outlive it indefinitely. This
            # is a scan of a handful of entries against one already-parsed
            # ticket -- cheap enough to do per call, and the only place that
            # makes "revoked" mean "stops now".
            gone = self.revocations.check(live.ticket)
            if gone is not None:
                logger.warning("Cutting off a revoked session: %s", gone.describe())
                self._sessions.pop(live.session.sid, None)
                return JSONResponse({"error": "rejected"}, status_code=403)

            live.last_used = time.monotonic()
            live.used = True
            op = str((request_obj or {}).get("op") or "")
            args = dict((request_obj or {}).get("args") or {})
            # The node cannot know the address a peer reached it on — it may be
            # behind an interface with several. Take it from the request.
            args["_base"] = str(request.base_url).rstrip("/")

            try:
                result = await self._dispatch(op, args, live)
                payload = {"ok": True, "result": result}
            except PermissionError as e:
                payload = {"ok": False, "error": str(e), "kind": "permission"}
            except Exception as e:  # noqa: BLE001 - an op must not kill the node
                logger.exception("Group RPC %s failed", op)
                payload = {"ok": False, "error": f"{type(e).__name__}: {e}", "kind": "error"}

            return JSONResponse({"seq": seq, "ct": live.session.seal(payload, seq)})

        @app.put("/g/blob/{token}")
        async def put_blob(token: str, request: Request) -> Response:
            entry = self._blobs.get(token)
            if entry is None:
                return JSONResponse({"error": "no such upload"}, status_code=404)
            _job_id, _worker, path = entry
            path.parent.mkdir(parents=True, exist_ok=True)
            # Streamed, not read whole: results are videos. Capped, because
            # this route is the one thing in the node that takes bytes from an
            # unauthenticated caller and puts them on the disk -- a token is a
            # capability to store one artifact, not to fill the volume. The
            # partial file is removed rather than left looking like a result.
            written = 0
            try:
                with open(path, "wb") as f:
                    async for chunk in request.stream():
                        written += len(chunk)
                        if written > MAX_BLOB_BYTES:
                            raise ValueError("blob exceeds the maximum size")
                        f.write(chunk)
            except ValueError:
                path.unlink(missing_ok=True)
                logger.warning("Refused an oversized upload for %s", path.name)
                return JSONResponse({"error": "too large"}, status_code=413)
            logger.info("Stored %s (%d bytes)", path.name, written)
            return Response(status_code=200)

        @app.get("/g/blob/{token}")
        async def get_blob(token: str) -> Response:
            entry = self._blobs.get(token)
            if entry is None:
                return JSONResponse({"error": "no such object"}, status_code=404)
            _job_id, _worker, path = entry
            if not path.exists():
                return JSONResponse({"error": "not uploaded yet"}, status_code=404)
            return FileResponse(path)

        @app.get("/g/health")
        async def health() -> dict[str, Any]:
            # Deliberately says nothing about the group: this endpoint is
            # reachable without a ticket, so it must not confirm which group a
            # machine belongs to.
            return {"status": "ok", "service": "nal-group-node"}

        return app

    async def serve(self, host: str = "0.0.0.0", port: int = DEFAULT_PORT) -> None:
        import uvicorn

        config = uvicorn.Config(
            self.app,
            host=host,
            port=port,
            log_level="warning",
            # `request.client.host` is a security identity here — it is half of
            # what `_evict_sessions` charges a flood against. uvicorn defaults
            # `proxy_headers=True` with `forwarded_allow_ips` trusting loopback,
            # so any process on this machine could rewrite it with an
            # `X-Forwarded-For` header and mint unlimited eviction buckets; an
            # operator setting `FORWARDED_ALLOW_IPS=*` (the usual Docker
            # incantation) would hand that to every remote peer. Nothing
            # legitimately needs the header: this node is directly exposed, and
            # the relay path supplies its own client tuple through ASGI.
            proxy_headers=False,
        )
        await uvicorn.Server(config).serve()
