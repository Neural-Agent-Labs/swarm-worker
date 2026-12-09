"""The seam between the worker loop and whatever carries its jobs.

`run_worker` used to open a fresh `httpx.AsyncClient` at eight call sites, each
hard-coding `cfg.hub_url` and `Authorization: Bearer`. That made the hub the
only thing the loop could talk to, which is the one obstacle between us and the
mesh: `docs/design/2026-07-22-nal-net-decentralization.md` (§"Reuse of nal-net's
proven invariants") calls for exactly this interface with two implementations,
`HubTransport` today and `MeshTransport` over Iroh later.

The interface is deliberately the *hub's* seven operations and nothing more.
Anything a mesh peer cannot do is not in here:

    register / poll / progress / upload_url / complete / fail / release

Two notes on what this is NOT:

* **Not a retry or backoff layer.** The *decisions* stay in `run_worker`, where
  they already live (a failed progress post is ignored, a failed poll sleeps
  5s, a failed complete fails the job). Moving them here would change behaviour
  under the cover of a refactor.

  Reporting a failure is not deciding what to do about it, and for a while
  three operations did neither: `progress`, `fail` and `release` discarded the
  response without looking at its status, so a non-2xx reached `run_worker` as
  nothing at all. `_hand_back` wraps exactly those calls in order to log "could
  not hand this job back", and its `except` had no way to fire. All seven
  operations now surface a non-2xx; every caller either already catches, or
  wants to know. The sibling implementations (`GroupTransport`,
  `MultiTransport`) always did.

  One narrow exception, added deliberately: `reregister_due` holds the SHAPE of
  the re-registration backoff. Not the decision — the two callers still decide
  when to ask and what to do with the answer — but the curve itself, because
  there are two repair paths for one failure and they had drifted into
  different answers about a hazard they both face (see the constants below).
  A shared curve is the point; a shared decision would not be.
* **Not billing.** A mesh transport settles nothing and reports nothing to a
  central service; see `docs/P2P_GROUPS.md`. That is a deliberate divergence
  from the design doc, which kept the hub in the loop for reputation.

## One client instead of eight

`HubTransport` holds a single `AsyncClient` for its lifetime instead of
building one per call. That is not just tidier — the old code paid a full TLS
handshake to `api.nal.digital` **every 2 seconds** for the duration of every
job, because `PROGRESS_INTERVAL` posts progress from inside its own `async
with`. A 90-minute video meant ~2700 handshakes through Kong to deliver 2700
small JSON bodies.

Per-call timeouts are preserved exactly (poll gets `POLL_TIMEOUT + 5`, progress
10s, the rest 15s) by passing `timeout=` per request rather than per client.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol, runtime_checkable

import httpx

# 120s was a guess made when uploads were thumbnails. A render on a slow
# domestic uplink outlives it easily, and the failure looks like the job
# failing rather than the upload timing out.
_UPLOAD_TIMEOUT = 1800

logger = logging.getLogger("worker-agent.transport")

# Kept identical to the values that were inline in agent.py.
_T_DEFAULT = 15.0
_T_PROGRESS = 10.0


@runtime_checkable
class Transport(Protocol):
    """What the worker loop needs from the thing that gives it jobs."""

    async def register(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Announce this worker. Returns the peer's reply, or None if it
        declined to say anything useful. Raises on transport failure."""
        ...

    async def poll(
        self, worker_id: str, capabilities: str, timeout: int
    ) -> dict[str, Any] | None:
        """Long-poll for one job. `None` means "nothing right now" — the
        ordinary idle case, not an error."""
        ...

    async def progress(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        """Report progress. Callers treat failure as unimportant."""
        ...

    async def upload_url(
        self, job_id: str, worker_id: str, filename: str, content_type: str
    ) -> dict[str, Any]:
        """Get somewhere to put a result artifact.

        Returns at least `{"upload_url": ..., "result_url": ...}`. On the hub
        these are pre-signed R2 URLs; a mesh transport is free to return
        anything the same two-step upload can drive.
        """
        ...

    async def complete(
        self, job_id: str, worker_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Mark the job done. Returns the completion record."""
        ...

    async def fail(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        """Terminal failure. This is the ONLY thing that moves reputation down,
        so a transport that silently swallows it is lying about the worker."""
        ...

    async def release(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        """Hand a claimed-but-not-run job back for someone else."""
        ...

    async def aclose(self) -> None:
        ...


class HubTransport:
    """Today's behaviour: HTTP against the NAL NET hub.

    Byte-for-byte the same requests `run_worker` used to build inline — same
    paths, same `worker_id` query parameter, same bodies, same timeouts. Only
    the connection is now reused.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        serve: str | None = None,
    ):
        self.base_url = base_url
        # Which of the owner's pools to take work from (`mine`, `groups`, a
        # workspace id, `public`), comma-separated. None sends no `serve` at
        # all, which the hub reads as "everything" -- the request every build
        # before this one made, byte for byte.
        self.serve = serve
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=_T_DEFAULT,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    # -- lifecycle ---------------------------------------------------------
    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> HubTransport:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- operations --------------------------------------------------------
    async def register(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        resp = await self._client.post("/api/workers/register", json=payload)
        if resp.status_code == 200:
            return resp.json()
        # Non-200 is not fatal, but it is not harmless either, and the claim
        # that used to stand here -- "the hub re-learns it from the first poll"
        # -- was simply false: `poll_for_job` resolves the worker row and
        # answers 404 "Unknown worker" when there is none. A failed
        # registration therefore produced a worker that polled forever and was
        # never seen. The loop now re-registers on that 404, which is what
        # makes this survivable; without that branch, returning None here is a
        # dead worker.
        logger.warning("Hub registration returned %d: %s", resp.status_code, resp.text)
        return None

    async def ensure_personal_workspace(self) -> dict[str, Any] | None:
        """Make sure this machine serves its owner's own "my devices" group.

        `POST /api/workspaces/mine` creates the account's personal private
        group on first call and adds the owner as a member, which is what
        makes the owner's phone able to route to this GPU ahead of the open
        pool. Idempotent on the hub, so calling it on every start is the
        right amount of calling it.

        Not on the `Transport` protocol: a group transport has no account and
        therefore no such group. Advisory like `register` — a hub too old to
        know the route answers 404/405, and the worker starts regardless.
        """
        resp = await self._client.post("/api/workspaces/mine")
        if resp.status_code == 200:
            return resp.json()
        logger.warning(
            "Could not join the personal 'my devices' group (%d): %s",
            resp.status_code,
            resp.text[:200],
        )
        return None

    async def poll(
        self, worker_id: str, capabilities: str, timeout: int
    ) -> dict[str, Any] | None:
        params: dict[str, Any] = {
            "worker_id": worker_id,
            "capabilities": capabilities,
            "timeout": timeout,
        }
        if self.serve is not None:
            params["serve"] = self.serve
        resp = await self._client.get(
            "/api/workers/poll",
            params=params,
            timeout=timeout + 5,
        )
        if resp.status_code == 204:
            return None
        if resp.status_code != 200:
            # Bounded: the body is a FastAPI error envelope, but a
            # misconfigured proxy in front of the hub can answer with a whole
            # HTML page, and this string is logged.
            #
            # The bound is a hazard, not just a courtesy. `wants_reregistration`
            # decides repairability by reading this string, so anything past the
            # cut is invisible to it -- and the hub's capability refusal used to
            # put its unbounded list of slugs BEFORE the repair phrase, which
            # meant a wide drift (the fleet-shaped kind: a restored database, a
            # removed model pin) could not self-repair while a one-slug drift
            # could. The hub now leads with the phrase and a test pins the
            # order; this bound is kept generous enough that the two together
            # leave no realistic gap.
            raise TransportPollError(resp.status_code, resp.text[:BODY_KEPT])
        return resp.json()

    async def readiness(self, worker_id: str, payload: dict[str, Any]) -> bool:
        """Declare whether this worker can take work, and why not. True if the hub took it.

        Deliberately NOT on the `Transport` protocol: a mesh peer has no
        hub-wide capacity register to update, and `p2p.client` implements that
        protocol structurally. `agent._report_readiness` probes for the method
        instead, so a transport without one simply keeps its readiness to
        itself.

        Raises on a bad response for the same reason `progress` does — the
        caller logs it, and a hub that starts rejecting these should not produce
        a worker that has silently stopped telling anyone it is broken.
        """
        resp = await self._client.post(
            f"/api/workers/{worker_id}/readiness",
            json=payload,
            timeout=_T_PROGRESS,
        )
        resp.raise_for_status()
        return True

    async def telemetry(self, worker_id: str, payload: dict[str, Any]) -> bool:
        """Report what this machine's card is doing. True if the hub took it.

        Like `readiness`, deliberately NOT on the `Transport` protocol: a mesh
        peer keeps no capacity register, so `agent._report_telemetry` probes for
        the method and a transport without one simply keeps its measurements to
        itself.

        Unlike `readiness`, this does NOT raise on a bad response. A worker that
        has stopped telling anyone it is broken is a problem worth surfacing; a
        worker whose advisory GPU sample was refused is not, and raising here
        would put a traceback in the log every thirty seconds for the life of a
        hub that is one version behind and has no such route.
        """
        try:
            resp = await self._client.post(
                f"/api/workers/{worker_id}/telemetry",
                json=payload,
                timeout=_T_PROGRESS,
            )
        except Exception:
            return False
        return resp.status_code < 400

    async def diagnostics(self, worker_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Ship spooled failure reports. Returns the hub's answer, or None.

        Like `telemetry`, deliberately NOT on the `Transport` protocol: a LAN
        peer keeps no such table, so `diagnostics.drain` probes for the method
        and a transport without one simply holds its reports.

        Returns the BODY rather than a bool, and that is the contract the whole
        feature rests on. The worker deletes its local copies only for the
        `stored` count in this answer, so a shape we cannot read must come back
        as None -- keep everything -- and never as an optimistic success. Same
        rule as `Meter.deliver()` in the billing outbox, for the same reason.
        """
        try:
            resp = await self._client.post(
                f"/api/workers/{worker_id}/diagnostics",
                json=payload,
                timeout=_T_PROGRESS,
            )
        except Exception:
            return None
        if resp.status_code >= 400:
            return None
        try:
            body = resp.json()
        except Exception:
            return None
        return body if isinstance(body, dict) else None

    async def progress(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        resp = await self._client.post(
            f"/api/jobs/{job_id}/progress",
            params={"worker_id": worker_id},
            json=payload,
            timeout=_T_PROGRESS,
        )
        # Raising here is not a retry policy — it is the difference between the
        # caller knowing and not knowing. `run_worker` already wraps this call
        # and logs, and a hub that starts 422-ing progress (it validates the
        # 0..1 range) currently produces a completely silent worker.
        resp.raise_for_status()

    async def upload_url(
        self, job_id: str, worker_id: str, filename: str, content_type: str
    ) -> dict[str, Any]:
        resp = await self._client.get(
            f"/api/jobs/{job_id}/upload-url",
            # worker_id is REQUIRED: the hub authorizes the upload URL against
            # this worker's live Redis claim on the job. Without it every
            # file-output job is rejected 403 (audit P0-F).
            params={"filename": filename, "content_type": content_type, "worker_id": worker_id},
        )
        resp.raise_for_status()
        return resp.json()

    async def complete(
        self, job_id: str, worker_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        resp = await self._client.post(
            f"/api/jobs/{job_id}/complete",
            params={"worker_id": worker_id},
            json=body,
        )
        resp.raise_for_status()
        return resp.json()

    # `fail` and `release` hand a claimed job back. Both raise on a non-2xx,
    # and that is load-bearing rather than tidy: `run_worker._hand_back` exists
    # to log "could not hand this job back", and its `except` could never fire,
    # because a discarded response is not an exception. A hub that answered 500
    # left the worker certain it had reported — while the job sat claimed until
    # the watchdog expired it (~11 min x 3 retries), and `jobs_failed`, the only
    # signal that moves reputation down, never moved. A worker dropping every
    # job kept a spotless record *and* a clean log.

    async def fail(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        resp = await self._client.post(
            f"/api/jobs/{job_id}/fail", params={"worker_id": worker_id}, json=payload
        )
        resp.raise_for_status()

    async def release(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        resp = await self._client.post(
            f"/api/jobs/{job_id}/release", params={"worker_id": worker_id}, json=payload
        )
        resp.raise_for_status()


# How much of a failed poll's body is kept. Pinned as a name because the hub
# asserts against it: `nal-net/tests/test_poll_403_names_the_repair.py` checks
# that the repair phrase fits inside this many bytes whatever the worker's
# capability drift.
BODY_KEPT = 500


class TransportPollError(RuntimeError):
    """A poll that came back with neither a job (200) nor "nothing" (204).

    Carries the status so the loop can keep logging what it always logged, and
    the response body so it can tell two 403s apart. The hub answers 403 both
    for "this worker belongs to someone else" and for "you asked for a
    capability your row does not declare" -- and only the second is repairable
    from here, by registering again with the current capability list. The hub
    says so in the body it sends ("Re-register with available_models to
    extend."), which is the only place the difference exists.

    `detail` defaults to empty so every existing construction site -- notably
    `MultiTransport`'s `TransportPollError(0)` -- keeps working unchanged.
    """

    def __init__(self, status_code: int, detail: str = ""):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"poll returned {status_code}")


def wants_reregistration(exc: TransportPollError) -> bool:
    """Is this poll failure one that registering again would actually fix?

    Two are, and they are the two a peer answers when the row it looked up does
    not match the worker asking:

    * **404** — there is no row at all. The hub's `poll_for_job` resolves the
      worker and answers "Unknown worker".
    * **403 naming `available_models`** — the row exists but declares fewer
      capabilities than the worker just asked for. This is the DRIFT case, and
      it is more durable than the 404 because the row survives: the self-updater
      installs a build that discovers another runtime, the startup `register`
      that would have widened the row failed on a blip, and every poll from then
      on is refused with nothing ever revisiting it.

    The hub's own message for that one is "Re-register with available_models to
    extend." — it is telling the worker the repair, and until now nothing read
    it. Matching on the body rather than on 403 alone is what keeps the OTHER
    403 out: "Worker not owned by you" is not repairable from here, and
    re-registering under a name someone else owns is refused anyway.

    That string is a cross-service contract, so it is pinned on both sides:
    `nal-net/tests/test_poll_403_names_the_repair.py` asserts the hub still
    sends it, and `test_reregistration.py` asserts this reads it.

    Lives here rather than in `agent` so `transport_multi` can use the same
    answer without importing the whole worker loop — the two paths repairing
    different halves of the same failure must not drift on which failures are
    repairable.
    """
    if exc.status_code == 404:
        return True
    return exc.status_code == 403 and "available_models" in (getattr(exc, "detail", "") or "")


# ── the re-registration backoff, shared by both repair paths ─────────────────
#
# There are two of them: `agent._reregister_if_forgotten`, which repairs the
# single-transport loop, and `MultiTransport._reregister`, which repairs one
# source of a multi-source worker. They face the same hazard and had different
# answers to it -- one escalated 5s->5min with jitter, the other retried flat on
# whatever the poll backoff happened to be, with none. That was five times the
# steady-state rate on the topology the product is moving toward, and in
# lockstep across a fleet that all failed in the same second.
#
# One curve, one place. `state` is an opaque dict the caller owns; nothing here
# holds it, so a worker process and a per-source record can both use it.
REREGISTER_BASE_SECONDS = 5.0
REREGISTER_MAX_SECONDS = 300.0
# The EXPONENT is clamped, not merely the product. `5.0 * 2 ** misses` is a
# float times an unbounded int and CPython raises `OverflowError: int too large
# to convert to float` at 2**1024 -- it does not return inf. Both call sites are
# inside an exception handler, so that raise escapes into the poll loop and
# stops the worker taking work from anywhere. At the 300s cap it is about three
# and a half days of an unrepaired 404, which a revoked API key produces exactly.
REREGISTER_MAX_MISSES = 20
# Bounded because both call sites run inside a poll the caller has budgeted, and
# neither transport passes a per-call timeout to `register` -- both inherit the
# 15s client default. A peer that accepts the connection and then says nothing
# (the ordinary overloaded shape) would otherwise hold the loop, and the owner's
# Ctrl+C, for fifteen seconds per attempt.
REREGISTER_TIMEOUT = 5.0


def reregister_due(state: dict, *, now: float, jitter=random.random) -> bool:
    """May we attempt a re-registration now? Advances the backoff if so.

    Returns False while the previous attempt's window is still open, so a busy
    poll loop cannot turn the repair into a request per poll.

    The delay is multiplied by a random 0.5-1.5. The case that decides this is
    not one worker: the failure is usually hub-wide -- an empty workers table
    after a restore, a migration that dropped rows -- so every worker on the
    network hits it in the same second and, without jitter, comes back in the
    same second, each attempt costing an auth round trip to nal-users at the
    moment the hub is already failing. A repair that adds load exactly then is a
    second outage.
    """
    if now < float(state.get("next_at", 0.0)):
        return False
    misses = int(state.get("misses", 0))
    delay = min(
        REREGISTER_MAX_SECONDS,
        REREGISTER_BASE_SECONDS * (2 ** min(misses, REREGISTER_MAX_MISSES)),
    )
    state["misses"] = min(misses + 1, REREGISTER_MAX_MISSES)
    state["next_at"] = now + delay * (0.5 + jitter())
    return True


def reregister_worked(state: dict) -> None:
    """Forget the backoff. Call this on a SUCCESSFUL POLL, not on a successful
    register.

    Those are different pieces of evidence and only one of them proves the
    repair landed. A `register` that returns 200 while the poll keeps answering
    404 is not hypothetical -- a read replica behind the write, a hub that
    accepted the row into a shard the poll does not read -- and resetting on it
    produces exactly the loop the backoff exists to stop: repair, reset, poll
    fails, repair, one request per poll cycle forever, at whatever rate the poll
    loop runs. The backoff is then permanently disarmed on the one machine that
    needs it.

    Taking work is the only unambiguous evidence the hub can see this worker.
    """
    state["misses"] = 0
    state["next_at"] = 0.0


async def upload_to_presigned(
    upload_url: str,
    file_path: str,
    content_type: str = "video/mp4",
    encrypt_key: str | None = None,
) -> None:
    """PUT a file at a pre-signed URL, sealing it first when asked to.

    Not a `Transport` method on purpose: it talks to object storage, not to a
    peer, and the URL it uses came from `upload_url()`. A mesh transport that
    hands back a peer-local URL gets this for free.

    `encrypt_key` arrives in the dict `upload_url()` returned, and only the
    group transport puts one there -- object storage on the hub has its own
    server-side encryption and a signed URL that nobody else holds. In a group
    the destination is somebody's PC on a network we make no assumptions about,
    so the artifact is sealed before it leaves this machine. See
    `worker_agent/p2p/blobcrypt.py`.

    Streamed either way. This used to do `data = f.read()` -- fine on a
    thumbnail, and a way to hold a 4 GB render in RAM on the machine least
    likely to have it spare.
    """
    async with httpx.AsyncClient(timeout=_UPLOAD_TIMEOUT) as client:
        if encrypt_key:
            from worker_agent.p2p.blobcrypt import key_from_b64, seal_file

            chunks: Iterator[bytes] = seal_file(file_path, key_from_b64(encrypt_key))
        else:
            chunks = _file_chunks(file_path)
        resp = await client.put(
            upload_url, content=_as_async(chunks), headers={"Content-Type": content_type}
        )
    # Checked, because the caller reports the job complete with this URL the
    # moment this returns. A 404 from a peer that lost the token, a 413, an
    # expired signature -- all of them used to produce a job in state `done`
    # whose result link serves nothing, which looks to the submitter like a
    # successful render and to everyone else like a mystery.
    resp.raise_for_status()


async def _as_async(chunks: Iterator[bytes]) -> AsyncIterator[bytes]:
    """Hand a sync generator to an async client.

    Two reasons, and the first is not optional: httpx refuses a sync iterable
    on an AsyncClient outright ("Attempted to send an sync request with an
    AsyncClient instance"), so a plain generator body does not merely block --
    it fails. The second is that each pull does a disk read and an AES pass, so
    it goes to a thread rather than sitting on the event loop for the length of
    a multi-gigabyte upload.
    """
    done = object()
    try:
        while True:
            chunk = await asyncio.to_thread(next, chunks, done)
            if chunk is done:
                return
            yield chunk  # type: ignore[misc]
    finally:
        # `seal_file` holds the render open for the length of the upload. An
        # abandoned generator is collected eventually; on Windows "eventually"
        # is long enough for the caller's next move -- deleting the file it
        # just uploaded -- to fail on a sharing violation.
        close = getattr(chunks, "close", None)
        if close is not None:
            close()


def _file_chunks(file_path: str, chunk: int = 1 << 20) -> Iterator[bytes]:
    with open(file_path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                return
            yield data
