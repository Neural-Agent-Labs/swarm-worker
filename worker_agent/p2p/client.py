"""`GroupTransport` — the worker's seven operations, carried to a group peer.

This is the half that was missing. `group.py` could mint and check tickets;
nothing presented one, so a worker's only possible answer to "where do jobs
come from" was still the hub. `GroupTransport` satisfies exactly the same
`Transport` protocol as `HubTransport`, so `run_worker` cannot tell them apart
— which was the entire point of extracting the seam.

## Shape

    peer discovery (beacon.py)  ->  handshake (wire.py)  ->  encrypted RPC

Everything is lazy. Nothing happens until the worker's first call, so
constructing one costs nothing and a worker configured for a group that has no
node up simply idles, the same way it idles when the hub has no work.

## Failure is idleness, not error

The distinction the loop cares about is "nothing to do" versus "something is
broken", and for a group those collapse more often than they do for a hub: a
group with nobody holding work is the normal weekday-evening state, not an
outage. So `poll` returns `None` — plain idle — when there is no peer, and
raises only when a peer answered with something unusable.

The retry and backoff decisions stay in `run_worker`, as they do for
`HubTransport`. A transport that quietly retried would make the two behave
differently under failure while claiming to be interchangeable.

## Sessions

One session per peer, re-established transparently. If a node restarts it
forgets our session and answers 409; that is not an error worth surfacing, so
the next call re-handshakes and retries once. Twice would be a loop.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx

from worker_agent.config import machine_id
from worker_agent.group import CAP_EXECUTE, Ticket, TicketError, verify
from worker_agent.p2p.beacon import Peer
from worker_agent.p2p.discovery import for_ticket as discovery_for
from worker_agent.p2p.wire import Session, WireError, client_finish, client_hello
from worker_agent.revocation import RevocationList
from worker_agent.transport import TransportPollError

logger = logging.getLogger("worker-agent.p2p.client")

_T_DEFAULT = 15.0
_T_PROGRESS = 10.0
# How long to wait for a peer to appear before calling a poll idle. Kept under
# the caller's own poll timeout so the worker loop keeps its usual cadence.
_PEER_WAIT_FRACTION = 0.9
# One announce interval plus slack. Long enough that a one-shot command (`group
# submit`) does not lose a race it cannot see; short enough that a genuinely
# empty group still answers promptly.
DISCOVERY_GRACE = 7.0

# The idle giveback's ceiling, and the slice it wakes on. See `_idle_out`: it is
# the only deliberate multi-second wait in this module, and the worker's
# shutdown is a flag rather than a cancellation, so a single long sleep here is
# a Ctrl+C the owner has to wait out.
_IDLE_GIVEBACK_MAX = 2.0
_IDLE_SLICE = 0.5


def _points_at_nobody(address: str) -> bool:
    """Whether an advertised address is really a bind host.

    See `beacon.advertised_endpoint`: this is the defence for peers running a
    build that has not been updated, since their announcement cannot be fixed
    from here.
    """
    from urllib.parse import urlsplit

    from worker_agent.p2p.beacon import _UNROUTABLE

    return (urlsplit(address).hostname or "") in _UNROUTABLE


class GroupTransportError(RuntimeError):
    """A peer answered, and the answer was not usable."""


# The smallest share worth giving one address: below this the attempt cannot
# finish a TCP handshake, so it would spend budget proving nothing.
_MIN_ADDRESS_TRY = 0.5

# How much sooner httpx's own clock runs than the `wait_for` around it, as a
# fraction of the phase timeout rather than a flat quarter-second.
#
# Flat was wrong at the bottom of the range, which is the range a poll runs in.
# A one-second group budget across two addresses gives each `_MIN_ADDRESS_TRY`,
# and taking a flat 0.25 off 0.5 left httpx 250 ms to complete a TCP handshake —
# under a round trip to anything off the LAN, so a relay or WAN peer became
# unreachable on the poll path while `register`, which walks unbudgeted at
# `_T_DEFAULT`, still reached it. A source that works for registration and never
# for work is a worse symptom than either failure on its own.
#
# A fraction keeps the ordering the slack exists to guarantee at every scale
# while costing proportionally little. At the 500 ms floor it takes 75 ms and
# leaves httpx 425 ms — a margin measured against a `wait_for` arming cost of
# microseconds, and nearly twice the connect window the flat value allowed.
_CONNECT_SLACK_FRACTION = 0.15
# The most it will ever take off. It binds from about 1.7 s upward, so a full
# `_T_DEFAULT` phase gives httpx 14.75 s rather than losing 2.25 s to a fraction
# that is only needed where the numbers are small.
#
# Both were set to the same number, and that quietly decided every dropped-SYN
# case the wrong way. `asyncio.wait_for` arms its deadline BEFORE the coroutine
# body starts — before `client_hello` generates an X25519 key, before httpx
# takes a pool slot and starts its connect timer — so with equal values the
# outer one always fires first. `httpx.ConnectTimeout` was therefore unreachable
# on this path, and the `TimeoutError` branch below, whose whole justification
# is "httpx raises ConnectTimeout on its own before this fires", was in fact
# catching the plain switched-off case and marking it `answered = True`.
#
# That is not a cosmetic mislabel. `answered` is what separates
# `NoReachablePeer` from `GroupTransportError`, which is what `MultiTransport`
# uses to pick between the low absent-source ceiling and the 60s failing-source
# one. Round 7 added the distinction and this made it undecidable: a group whose
# only machine is switched off got the long backoff it was meant to be spared.
#
# Subtracted from the phase timeout rather than added to the wait, so the walk's
# total is unchanged and `poll_ceiling` needs no re-derivation.
_CONNECT_SLACK_MAX = 0.25


def _inner_timeout(per_address: float) -> float:
    """The clock httpx gets: strictly shorter than the `wait_for` around it."""
    slack = min(_CONNECT_SLACK_MAX, per_address * _CONNECT_SLACK_FRACTION)
    return max(0.1, per_address - slack)


# Failures that can only happen once a connection EXISTS. httpx files them
# under `RequestError` alongside a dropped SYN, and the difference decides
# whether a source is treated as absent (re-probe soon, it may come back) or as
# failing (leave it alone, it will not fix itself). Listed rather than caught by
# base class: `httpx.TimeoutException` also covers `ConnectTimeout`, which is
# the opposite answer.
_CONNECTION_MADE = (
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


class NoReachablePeer(GroupTransportError):
    """Nothing answered at all — every address dropped or refused the connection.

    Distinct from its parent because the two mean different things to the
    caller, and conflating them cost the group feature its recovery time. A peer
    that refuses our ticket is a source that is FAILING and belongs on the long
    backoff; a peer that is switched off is a source that is ABSENT, and
    re-checking that costs one connection attempt. `MultiTransport` gives the
    second its own much lower ceiling, and could not reach it while both arrived
    as the same exception.

    A subclass, so anything that only knows about `GroupTransportError` — every
    other caller in this module — keeps behaving exactly as it did.
    """


# Operations it is NOT safe to send twice when the first attempt died in flight.
#
# `_call` retried EVERY op on `httpx.RequestError`, which covers a failure after
# the request reached the node and was acted on — the reply is what went
# missing. For `poll` that means the node handed this worker a job, recorded the
# hand-out, and the answer never arrived; the retry takes a SECOND job, and the
# first is now assigned to a worker that has never heard of it and will not
# report on it. It sits until the node's own claim sweep expires it. `submit`
# mints a fresh `job_id` per call, so a retry queues the same work twice.
#
# Those two are the whole list, and the list is stated that way round on
# purpose. The first version of this named the ops that were SAFE, which is the
# same rule read backwards but fails in the opposite direction: anything not
# thought of defaults to "do not retry", and the op nobody thought of was
# `complete`. That is the call that follows a multi-gigabyte upload. At the node
# it is three assignments to the values it already holds (`node.py`, `op ==
# "complete"`) and it answers `{"ok": True}` a second time, so it was always
# replayable — but excluded, a transient RST there raised out of `_call`, out of
# `run_worker`'s render, and into `_hand_back(endpoint="fail")`, reporting a
# finished and delivered render to the group as failed. The default has to be
# "retry", because the cost of a needless retry on an idempotent op is one extra
# request and the cost of not retrying is the render.
#
# Everything else is keyed by a `job_id` this worker already holds and assigns
# values it already knows: `complete`, `fail` and `release` are same-value
# writes, `progress` is a report about work in hand, `register` and
# `revocations` overwrite state keyed by this worker, `upload_url` mints a URL
# nobody has used yet (a replay leaves one unused token behind, which the node's
# own job pruning collects), and `status` is a read.
#
# `_SessionGone` (a 409) stays retryable for everything, and that is not an
# inconsistency: 409 is the node saying it rejected the envelope before doing
# anything with it, so the operation provably did not happen.
_NOT_REPLAYABLE = frozenset({"poll", "submit"})

def _acked(op: str, job_id: str, result: Any) -> Any:
    """Log a node that took the call and declined to act on it.

    A refusal from a job-report op is not an error at either end of the wire.
    The node returns `{"ok": False, "reason": ...}` as the RESULT of a
    successful RPC — `_dispatch` returns it, `/g/rpc` wraps it in
    `{"ok": True, "result": ...}`, and `_once` unwraps that and hands the inner
    dict straight back. So `complete` on a job the node has forgotten (it
    restarted) or on one claimed by a machine sharing this bearer ticket
    returned normally, `_account_for` read no `earned` from it, and the render
    was logged as delivered. Nothing anywhere said otherwise.

    Reported, not raised. Raising would send a finished render down
    `run_worker`'s failure path and into `_hand_back(endpoint="fail")`, which is
    the same defect this round is fixing in `_NOT_REPLAYABLE`, arrived at from
    the other side. The worker genuinely cannot do anything about it; what it
    can do is not be silent.
    """
    if isinstance(result, dict) and result.get("ok") is False:
        logger.warning(
            "Group node declined %s for job %s: %s",
            op,
            job_id[:8],
            result.get("reason") or result.get("error") or "no reason given",
        )
    return result


class _SessionGone(GroupTransportError):
    """The node no longer knows this session — re-handshake and try again.

    Internal, and a subclass of the public error so that anything catching
    `GroupTransportError` still behaves if one ever escapes `_call`.
    """


class GroupTransport:
    """Talks to whichever member of the group is currently holding work."""

    def __init__(
        self,
        ticket: str,
        *,
        static_peers: list[str] | None = None,
        node_id: str = "",
        client: httpx.AsyncClient | None = None,
        discovery: Any | None = None,
        require_cap: str = CAP_EXECUTE,
        revocations: list[str] | None = None,
        on_revocations: Callable[[list[str]], None] | None = None,
    ):
        # Starts True so a transport that has not polled yet is never mistaken
        # for a dead one.
        self._reached_a_peer = True
        # Set by whoever owns the shutdown flag — `run_worker` does, and it is a
        # `nonlocal` rather than a module global, so it can only arrive this way.
        # Unset is the honest default: a one-shot CLI command has no shutdown to
        # notice.
        self.should_stop: Callable[[], bool] | None = None
        try:
            self.ticket_obj: Ticket = verify(ticket)
        except TicketError as e:
            raise ValueError(f"group ticket unusable: {e}") from e
        if not self.ticket_obj.psk:
            raise ValueError(
                "this ticket carries no transport key, so it cannot open a "
                "channel. It was issued before groups could talk — ask the "
                "founder for a new one."
            )
        if require_cap and require_cap not in self.ticket_obj.caps:
            # Worth refusing loudly at construction. A submit-only ticket in a
            # worker would otherwise handshake fine and be denied on every
            # single poll, which reads as a broken group rather than a
            # misissued ticket.
            have = ", ".join(sorted(self.ticket_obj.caps)) or "nothing"
            raise ValueError(
                f"this ticket grants {have}, but {require_cap!r} is needed here"
            )

        self.ticket = ticket
        self.gid = self.ticket_obj.gid
        self.psk = self.ticket_obj.psk
        self.group_name = self.ticket_obj.name
        # The machine id is what makes this unique. Without it the default was
        # `exec-<gid[:8]>` -- the same string on every executing machine in the
        # group, which is invisible today because executors do not announce and
        # becomes a collision the moment anything keys on a node id.
        self.node_id = node_id or f"exec-{self.gid[:8]}-{machine_id()}"

        # One factory decides this, for the worker and for the doctor alike.
        # When they disagreed, the tool whose job is explaining why discovery
        # failed was explaining a different discovery than the one that failed.
        self._discovery = discovery or discovery_for(
            self.ticket_obj,
            node_id=self.node_id,
            static_peers=list(static_peers or []),
        )

        self._client = client or httpx.AsyncClient(timeout=_T_DEFAULT)
        self._started = False
        self._peer: Peer | None = None
        self._session: Session | None = None
        # Revocations this machine already knows, and a way to write back what
        # it learns. Both optional: a transport with neither still exchanges
        # lists with its peer for the duration of the process, which is enough
        # for a one-shot command, and the CLI supplies the persistence.
        self.revocations = RevocationList(self.gid, revocations)
        self._on_revocations = on_revocations
        self._synced_with: set[str] = set()
        # Where the next connect walk starts in the candidate list. See
        # `_connect`: without it, a budget that only affords the first two of
        # five addresses tries those same two forever.
        self._walk_from = 0
        # Whether the "these addresses point at us" line has been said. Once is
        # a diagnosis; every poll is a log nobody reads.
        self._warned_unroutable = False

    # -- plumbing ---------------------------------------------------------
    async def _ensure_started(self) -> None:
        if not self._started:
            await self._discovery.start()
            self._started = True

    async def _handshake(self, peer: Peer, *, timeout: float = _T_DEFAULT) -> Session:
        hello, pending = client_hello(self.ticket, self.psk)
        resp = await self._client.post(f"{peer.endpoint}/g/hello", json=hello, timeout=timeout)
        if resp.status_code == 403:
            raise GroupTransportError(
                f"{peer.endpoint} refused our ticket — expired, or issued by a "
                f"different group"
            )
        if resp.status_code != 200:
            raise GroupTransportError(f"{peer.endpoint} answered {resp.status_code} to hello")
        session = client_finish(resp.json(), pending)
        # The peer names itself in the sealed confirm, so this is the one
        # moment we can decline to work for a machine the founder has taken
        # back. Revocation was one-directional without it: a revoked machine
        # could not *take* work, but it could still hand work out -- collecting
        # prompts, parameters and artifacts from members who honestly believed
        # they had cut it off. A peer that names nothing is not refused; older
        # nodes do not answer this and the group still has to work.
        if session.peer_ticket:
            try:
                gone = self.revocations.check(verify(session.peer_ticket, expected_gid=self.gid))
            except TicketError:
                raise GroupTransportError(
                    f"{peer.endpoint} presented a ticket we cannot verify"
                ) from None
            if gone is not None:
                raise GroupTransportError(
                    f"{peer.endpoint} is running on a revoked ticket ({gone.describe()})"
                )
        logger.info("Joined group %r via %s", self.group_name or self.gid[:8], peer.endpoint)
        return session

    async def _connect(self, *, budget: float | None = None) -> tuple[Peer, Session]:
        """Reach a peer, spending at most `budget` seconds trying.

        `budget` is not a nicety. Without it this walk was `_T_DEFAULT` (15s)
        per ADDRESS, per PEER, no matter what the caller had been allotted --
        and the caller on the hot path is `poll`, which `MultiTransport` gives
        one or two seconds. One group host that is switched off, or simply
        behind the Windows firewall this package ships a helper to open, drops
        the TCP SYN: 15s inside a 2s budget, every cycle, taken straight out of
        the hub's long poll. Three static peers off is 45s. The worker was then
        not listening to the hub for a fifth to a third of its paid poll time,
        permanently, because of PCs that are not on.

        The deadline covers the whole walk rather than each address, or N
        addresses would multiply it back up again.
        """
        await self._ensure_started()
        if self._peer is not None and self._session is not None:
            return self._peer, self._session
        clock = asyncio.get_running_loop().time
        # Armed BEFORE the discovery grace, which is the point. `budget` is the
        # caller's whole allowance, and on the hot path that caller is `poll`
        # with one or two seconds; a fixed 7s grace taken before the clock
        # started meant the walk could not begin until the budget was already
        # several times overspent. Nothing downstream could correct for it —
        # every per-address share is computed from `deadline`, so the overrun
        # was invisible to the arithmetic that exists to prevent exactly this.
        deadline = None if budget is None else clock() + budget
        if not self._discovery.peers():
            # Discovery is periodic, so the first call after start-up always
            # arrives between announcements and would otherwise fail with "no
            # group peer" on a network where everything is fine. Costs nothing
            # once a peer is known, and nothing at all with a static peer.
            #
            # Capped at what is left rather than a flat `DISCOVERY_GRACE`. On a
            # generous budget (`register`) the grace is unchanged; on a poll it
            # spends what the poll actually has. A budget already gone waits not
            # at all — the walk below will find nothing and say so promptly,
            # which is the answer that gets the absent-source backoff.
            grace = DISCOVERY_GRACE
            if deadline is not None:
                grace = min(grace, max(0.0, deadline - clock()))
            if grace > 0:
                await self._wait_for_peer(grace)
        # Flattened first, because the share each address gets depends on how
        # many are still to come. A single per-address value equal to the whole
        # budget means the FIRST address that times out consumes all of it, and
        # a peer behind NAT advertises exactly two: a direct address that works
        # on its own LAN and a relay address that works from anywhere. The one
        # that does not apply to us is the one that hangs, so spending the whole
        # budget on it makes the fallback address unreachable on the poll path —
        # the path that runs every cycle — while it still works on `register`,
        # which has a budget of its own. That is the shape of a bug reported as
        # "it works when I restart it".
        #
        # De-duplicated on the address, because the same host reaches this list
        # twice by an ordinary route: `--peer HOST:PORT` enters it as a static
        # entry that never expires, and the same machine's own announcements
        # enter it again under its real node id. Both carry the same endpoint.
        # A poll affording two attempts then spends both on one address and
        # concludes the group is unreachable while a second peer sits untried —
        # and the rotation above cannot help, since it rotates a list in which
        # the duplicate moves with its twin.
        #
        # First wins, so the static entry keeps its deliberate priority.
        candidates: list[tuple[Peer, str]] = []
        blocked: list[str] = []
        seen_addresses: set[str] = set()
        for peer in self._discovery.peers():
            for address in peer.endpoints:
                if _points_at_nobody(address):
                    # A peer on a build before `advertised_endpoint` announces
                    # its BIND host. Resolved here that is this machine, and on
                    # a machine also serving the group the handshake SUCCEEDS
                    # -- same group, same PSK -- so the worker silently attaches
                    # to its own local queue and never reaches the peer at all.
                    blocked.append(address)
                    continue
                if address in seen_addresses:
                    continue
                seen_addresses.add(address)
                candidates.append((peer, address))
        if blocked and not self._warned_unroutable:
            # Once per process, at INFO. Dropping these is right and it is also
            # the difference between "the group works" and "no group peer", so
            # discarding them without a word left the one diagnosis that
            # explains the symptom findable only by reading this function.
            self._warned_unroutable = True
            logger.info(
                "Ignoring %d group address(es) that point at this machine "
                "rather than at the peer (%s) -- those peers are running a "
                "build from before advertised endpoints",
                len(blocked),
                ", ".join(sorted(set(blocked))[:4]),
            )
        # Rotated, not restarted. A poll's budget affords two or three
        # addresses; the list is peers × endpoints and a NAT'd peer advertises
        # two apiece, so a group of three is six and the walk never reached the
        # back half. The addresses at the front are the ones that FAILED — they
        # are why the walk got that far — so a fixed start meant the reachable
        # peer at position four was never asked, on every cycle, indefinitely.
        #
        # Order within a cycle still matters (direct before relay, all of one
        # peer before the next), so this rotates rather than shuffles: the same
        # sequence, entered at a different point, so over a few cycles every
        # address gets an early slot. Reset on success, because a walk that
        # found somebody has no unexplored tail to worry about.
        if candidates:
            start = self._walk_from % len(candidates)
            candidates = candidates[start:] + candidates[:start]
        last: Exception | None = None
        # Whether anything answered at all. A dropped SYN and a peer that
        # refuses our ticket are not the same event, and only the first means
        # "nobody is home" -- see `NoReachablePeer`.
        answered = False
        # Addresses in the order the peers offered them, best first, and every
        # address of one peer before moving on to the next. Which one applies
        # depends on who is asking, and asking is cheaper than working it out.
        for index, (peer, address) in enumerate(candidates):
            if deadline is not None and clock() >= deadline:
                logger.debug("Out of connect budget before trying %s", address)
                break
            if deadline is None:
                per_address = _T_DEFAULT
            else:
                # Never below the floor: a share too small to complete a TCP
                # handshake would spend the budget proving nothing. Going over
                # by at most one floor is the price, and `poll_ceiling` allows
                # for it.
                share = (deadline - clock()) / (len(candidates) - index)
                per_address = max(_MIN_ADDRESS_TRY, min(_T_DEFAULT, share))
            here = peer if address == peer.endpoint else replace(peer, endpoint=address)
            try:
                # `wait_for` as well as the httpx timeout, because httpx applies
                # a bare float PER PHASE — connect, read, write and pool each
                # get the whole value — so the number is not the bound anyone
                # reading the call site would take it for. `MultiTransport`
                # derives a ceiling from these numbers; they have to be true.
                #
                # The two are deliberately NOT equal. See `_CONNECT_SLACK`: the
                # inner clock has to run out first, or the one failure mode this
                # walk exists to classify never reaches its own branch.
                session = await asyncio.wait_for(
                    self._handshake(here, timeout=_inner_timeout(per_address)),
                    timeout=per_address,
                )
            except TimeoutError as e:
                # httpx raises `ConnectTimeout` on its own first — it is given a
                # strictly shorter clock, which is the whole reason for
                # `_CONNECT_SLACK`. Reaching here therefore means several phases
                # each partly elapsed, i.e. a connection was made. A host that
                # accepts and then goes quiet is present and broken, not absent
                # — see `NoReachablePeer`.
                logger.debug("Peer %s accepted and then went quiet", address)
                answered = True
                last = e
                continue
            except _CONNECTION_MADE as e:
                # Same reasoning from the other direction: a read/write timeout
                # or a broken reply can only happen on a connection that exists.
                logger.debug("Peer %s answered badly: %s", address, e)
                answered = True
                last = e
                continue
            except httpx.RequestError as e:
                logger.debug("Peer %s did not answer: %s", address, e)
                last = e
                continue
            except (WireError, GroupTransportError, ValueError) as e:
                # It answered; it just would not have us. That is a source
                # that is failing, not a source that is absent.
                logger.debug("Peer %s unusable: %s", address, e)
                answered = True
                last = e
                continue
            self._walk_from = 0
            self._peer, self._session = here, session
            # Inside the budget too, and for the same reason: this is a full RPC
            # on the connection we just made, it runs on the first poll of every
            # process, and at `_T_DEFAULT` it was fifteen seconds a two-second
            # poll had no way to see coming.
            remaining = _T_DEFAULT if deadline is None else max(0.0, deadline - clock())
            await self._sync_revocations(here, session, timeout=remaining)
            return here, session
        # Nothing worked. Start one further along next time so the tail is
        # reachable at all.
        self._walk_from += 1
        if answered:
            raise GroupTransportError(f"no usable group peer ({last})")
        raise NoReachablePeer(f"no reachable group peer ({last})" if last else "no group peer")

    async def _sync_revocations(
        self, peer: Peer, session: Session, *, timeout: float = _T_DEFAULT
    ) -> None:
        """Trade revocation lists once per peer, per process.

        Done here rather than on every call because it belongs to joining a
        peer, not to doing work — and because a worker polls this peer every
        few seconds for hours. Failure is silent by design: a peer too old to
        know the operation, or one that simply will not answer, must not stop
        the work. The node's own check is the one that enforces anything; this
        only spreads what it will check against.
        """
        if peer.endpoint in self._synced_with:
            return
        if timeout <= 0:
            # No budget left. Skipping is right: this is bookkeeping that the
            # next call will retry, and spending a poll's whole allowance on it
            # is how a working group looks like a broken one.
            logger.debug("No budget left for revocation sync with %s", peer.endpoint)
            return
        try:
            result = await self._once(
                peer, session, "revocations", {"known": self.revocations.records()}, timeout
            )
        except Exception as e:  # noqa: BLE001 - never worth failing a poll over
            # Marked only on success, and that ordering is the whole point. A
            # worker process runs for days; one unreachable moment used to
            # disable revocation exchange with that peer for the rest of its
            # life, silently. Logged at INFO rather than DEBUG for the same
            # reason: an exchange that never happens is not a detail.
            logger.info("Revocation sync with %s did not happen (%s); will retry", peer.endpoint, e)
            # Put back what the failure took. `_once` calls `_drop_session` on
            # anything but a 409, and it does not know that `_connect` set
            # `self._peer`/`self._session` moments ago — so a peer that is fine
            # for work but will not answer `revocations` (an older node, a
            # momentary blip) left the caller holding a live session the object
            # itself had forgotten. Every subsequent call then re-handshaked
            # from scratch: a new X25519 exchange per poll, forever, and the
            # `INFO` line above once rather than every time, so the log gave no
            # hint that anything was repeating.
            #
            # Only restore what we ourselves put there. If `_drop_session` ran
            # for some other reason in between, the fields are already something
            # else and are not ours to overwrite.
            if self._peer is None and self._session is None:
                self._peer, self._session = peer, session
            return
        self._synced_with.add(peer.endpoint)
        if not isinstance(result, dict):
            return
        learned = self.revocations.merge([str(r) for r in result.get("revocations") or []])
        if learned and self._on_revocations:
            logger.info("Learned %d revocation(s) from %s", learned, peer.endpoint)
            self._on_revocations(self.revocations.records())

    def _drop_session(self) -> None:
        self._peer = None
        self._session = None

    async def _once(
        self,
        peer: Peer,
        session: Session,
        op: str,
        args: dict[str, Any],
        timeout: float,
    ) -> Any:
        """One RPC on a session that already exists.

        Split out from `_call` so `_sync_revocations` can use it during the
        handshake without recursing: `_call` starts by calling `_connect`, and
        `_connect` is what calls the sync.
        """
        seq = session.next_seq()
        envelope = {"sid": session.sid, "seq": seq, "ct": session.seal(
            {"op": op, "args": args}, seq
        )}
        try:
            # Bounded for real, for the same reason as the handshake: a bare
            # float is per-phase to httpx, so `timeout` alone permits several
            # times itself. Not retried — a peer that accepted the request and
            # then held it is not a peer a second identical request will help.
            resp = await asyncio.wait_for(
                self._client.post(f"{peer.endpoint}/g/rpc", json=envelope, timeout=timeout),
                timeout=timeout,
            )
        except TimeoutError as e:
            self._drop_session()
            raise GroupTransportError(f"peer went quiet during {op}") from e
        if resp.status_code == 409:
            raise _SessionGone(op)
        if resp.status_code != 200:
            self._drop_session()
            raise GroupTransportError(f"peer answered {resp.status_code} to {op}")

        body = resp.json()
        try:
            payload = session.open(str(body.get("ct") or ""), int(body.get("seq", -1)))
        except (WireError, ValueError, TypeError) as e:
            # A reply we cannot authenticate means this session is no longer
            # trustworthy. Dropping it is the only safe move.
            self._drop_session()
            raise GroupTransportError(f"unreadable reply to {op}: {e}") from e

        if not payload.get("ok"):
            raise GroupTransportError(f"{op} refused: {payload.get('error')}")
        return payload.get("result")

    async def _call(
        self,
        op: str,
        args: dict[str, Any],
        *,
        timeout: float = _T_DEFAULT,
        connect_budget: float | None = None,
    ) -> Any:
        for attempt in (0, 1):
            peer, session = await self._connect(budget=connect_budget)
            try:
                return await self._once(peer, session, op, args, timeout)
            except httpx.RequestError:
                self._drop_session()
                if attempt == 0 and op not in _NOT_REPLAYABLE:
                    continue
                raise
            except _SessionGone:
                # The node forgot us — it restarted, or swept an idle session.
                self._drop_session()
                if attempt == 0:
                    continue
                break
        raise GroupTransportError(f"{op} failed after re-handshake")

    # -- Transport ---------------------------------------------------------
    async def register(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return await self._call("register", {"payload": payload})
        except GroupTransportError as e:
            # Same contract as HubTransport: registration is advisory, the
            # worker polls regardless.
            logger.info("Group registration deferred: %s", e)
            return None

    def reached_a_peer(self) -> bool:
        """Whether the LAST poll actually had a node to ask.

        A group with nobody home and a group whose node answered "no work" both
        come back as `None`, and they are not the same event. `MultiTransport`
        needs to tell them apart: it treats a `None` as a healthy source and
        resets that source's backoff, so a group whose only machine is switched
        off is asked in full every cycle forever -- each time burning
        `max(1.0, budget * 0.9)` in `wait_for_peer` and taking that second out
        of the hub's long poll -- `MultiTransport._budgets` gives the hub
        `timeout - per * len(earlier)`, so an earlier source costs the hub its
        share whether or not anybody was there to answer. Three switched-off
        desktops spend 3s of every 10s cycle waiting on nobody and leave the hub
        7s instead of 10, permanently, which is precisely the cost
        `transport_multi`'s docstring says its backoff prevents. (`_budgets` now
        also skips sources that are inside their backoff, so the share is
        returned rather than merely unspent.)

        Reported rather than raised, because `GroupTransport` is also used as
        the SOLE transport (`__main__` builds one directly when the worker is
        group-only). There, a quiet group IS the normal idle tick and raising
        would turn every cycle into a warning and a 5s sleep.
        """
        return self._reached_a_peer

    async def poll(
        self, worker_id: str, capabilities: str, timeout: int
    ) -> dict[str, Any] | None:
        await self._ensure_started()
        started = asyncio.get_running_loop().time()
        if not self._discovery.peers():
            # No node is holding work. Wait a little in case one appears, then
            # report idle -- NOT an error. A quiet group is the normal state.
            await self._wait_for_peer(max(1.0, timeout * _PEER_WAIT_FRACTION))
            if not self._discovery.peers():
                self._reached_a_peer = False
                return await self._idle_out(started, timeout)
        self._reached_a_peer = True
        try:
            return await self._call(
                "poll",
                {"worker_id": worker_id, "capabilities": capabilities, "timeout": timeout},
                timeout=timeout + 5,
                connect_budget=max(1.0, float(timeout)),
            )
        except NoReachablePeer as e:
            # The OTHER way to find nobody home, and until now the only one that
            # did not say so. The branch above catches it when discovery has
            # never heard of a peer -- but a STATIC peer never expires from
            # `Beacon.peers()` (deliberately: it is what a fixed studio machine
            # should use), so for any group joined with `--peer HOST:PORT` that
            # list is never empty, the failure always arrived as an exception,
            # and the low no-peer ceiling could not fire at all. The 60s
            # failing-source cap plus jitter is up to ninety seconds with
            # nothing in the log, which unattended reads as "the group feature
            # does not work" -- exactly the case the low ceiling exists for.
            logger.debug("Group poll found nobody home: %s", e)
            self._reached_a_peer = False
            return await self._idle_out(started, timeout)
        except GroupTransportError as e:
            logger.debug("Group poll failed: %s", e)
            raise TransportPollError(0) from e

    async def _wait_for_peer(self, budget: float) -> bool:
        """`wait_for_peer`, but woken by the worker's shutdown flag.

        This is the longest wait on the idle path — nine seconds of a ten-second
        poll — and it is the one an empty group takes EVERY cycle, so it is
        where a Ctrl+C actually lands. `_idle_out` was capped and sliced for
        exactly this reason last round and it changed nothing here, because on
        the discovery-empty path the poll never reaches `_idle_out` with any
        budget left to give back: this call has already spent it.

        `run_worker`'s shutdown is a FLAG its signal handler sets, not a
        cancellation, so nothing outside this coroutine will interrupt it. Slice
        it and check. `wait_for_peer` re-tests `peers()` before waiting, so a
        peer announcing between slices is caught on the next one rather than
        lost with the cleared event.
        """
        if self.should_stop is None:
            # Nothing to be interrupted BY. A one-shot command and a test have
            # no signal handler and no flag, so slicing there would buy nothing
            # and cost the wait its exactness -- `register`'s full announce
            # interval is a deliberate number, not a budget to be approximated.
            return await self._discovery.wait_for_peer(budget)
        clock = asyncio.get_running_loop().time
        deadline = clock() + budget
        while True:
            if self.should_stop():
                return bool(self._discovery.peers())
            remaining = deadline - clock()
            if remaining <= 0:
                return bool(self._discovery.peers())
            slice_ = min(_IDLE_SLICE, remaining)
            at = clock()
            if await self._discovery.wait_for_peer(slice_):
                return True
            # A discovery that answers WITHOUT waiting turns this into a busy
            # loop: `StaticOnly.wait_for_peer` is `return bool(self.endpoints)`,
            # so an empty one comes straight back and the slice bounds nothing.
            # Only `Beacon` actually sleeps. Sleeping the remainder makes the
            # slice cost a slice whoever is answering.
            spent = clock() - at
            if spent < slice_:
                await asyncio.sleep(slice_ - spent)

    async def _idle_out(self, started: float, timeout: int) -> None:
        """Spend the rest of the budget the caller granted, then report idle.

        A poll that finds work takes the worker off this loop for a render, and
        a poll that reaches a node blocks there for the whole timeout. Those are
        the only two things pacing `run_worker`, whose idle path is
        `if job is None: continue` with nothing of its own. Returning early from
        the third case is therefore not a saving — it is a spin.

        On a LAN, "nobody home" is a TCP RST that arrives in well under a
        millisecond, so a `--group-only` worker (which `__main__` builds as a
        bare `GroupTransport`, with no `MultiTransport` backoff anywhere near
        it) ran this branch hundreds of times a second: a pegged core, the
        bootguard file read every iteration, and not one line above DEBUG to say
        so. Before round 7 the same case arrived as an exception and got
        `run_worker`'s five-second sleep; making the diagnosis better removed the
        thing that made it survivable.

        Under a `MultiTransport` this is also what makes the budget split mean
        something: a source that answers instantly still costs its share, so the
        arithmetic that hands the remainder to the hub is arithmetic about time
        that was actually available.

        Never extends past the budget, so it cannot raise `poll_ceiling`: what
        it adds, it adds only to a poll that came back early.

        Capped, and slept in slices, because this is the one place in the
        transport that blocks for seconds on purpose. `run_worker`'s shutdown is
        a FLAG its signal handler sets, not a cancellation — everything else
        that waits there goes through `_interruptible_sleep` for exactly this
        reason — so a single `asyncio.sleep(10)` here held the owner's Ctrl+C
        for the full poll timeout. The cap is a bounded version of the very
        defect round 7's message called out, on the path round 7 added.

        Two seconds is enough for what the giveback is for. The spin it prevents
        is a busy loop at hundreds of iterations a second, and `run_worker` now
        carries `IDLE_POLL_FLOOR` of its own besides.
        """
        clock = asyncio.get_running_loop().time
        remaining = min(timeout - (clock() - started), _IDLE_GIVEBACK_MAX)
        # Counted down rather than re-read from the clock. Re-reading is more
        # accurate and terminates only if the clock moves, which makes the loop
        # depend on something outside it -- and a wait whose exit condition is
        # "time passed" is the wrong shape for a wait that already knows exactly
        # how long it means to be. Sleeps can overrun, so this can under-wait by
        # a fraction; it can never over-wait, which is the direction
        # `poll_ceiling` cares about.
        while remaining > 0:
            if self.should_stop is not None and self.should_stop():
                return None
            slice_ = min(_IDLE_SLICE, remaining)
            await asyncio.sleep(slice_)
            remaining -= slice_
        return None

    async def progress(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        await self._call(
            "progress",
            {"job_id": job_id, "worker_id": worker_id, "payload": payload},
            timeout=_T_PROGRESS,
        )

    async def upload_url(
        self, job_id: str, worker_id: str, filename: str, content_type: str
    ) -> dict[str, Any]:
        result = await self._call(
            "upload_url",
            {
                "job_id": job_id,
                "worker_id": worker_id,
                "filename": filename,
                "content_type": content_type,
            },
        )
        if not isinstance(result, dict) or "upload_url" not in result:
            raise GroupTransportError("peer returned no upload location")
        if not result.get("encrypt_key"):
            # This is the only place that can tell the difference. Further
            # down, `upload_to_presigned` seals if it is handed a key and does
            # not if it is not -- which is right for the hub, where there is
            # never a key, and silently wrong here: a peer that omits the field
            # gets somebody's render as plaintext on an unknown network, with
            # no log line anywhere. The symptom would surface days later as a
            # download that refuses to open, on a different machine, pointing
            # at the wrong component entirely.
            raise GroupTransportError(
                "peer offered an upload with no encryption key — refusing to "
                "send this artifact in the clear"
            )
        return result

    async def complete(
        self, job_id: str, worker_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        result = _acked(
            "complete",
            job_id,
            await self._call(
                "complete", {"job_id": job_id, "worker_id": worker_id, "body": body}
            ),
        )
        return result if isinstance(result, dict) else {}

    async def fail(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        _acked(
            "fail",
            job_id,
            await self._call(
                "fail", {"job_id": job_id, "worker_id": worker_id, "payload": payload}
            ),
        )

    async def release(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        _acked(
            "release",
            job_id,
            await self._call(
                "release", {"job_id": job_id, "worker_id": worker_id, "payload": payload}
            ),
        )

    async def submit(
        self, job_type: str, model: str, params: dict[str, Any] | None = None
    ) -> str:
        """Queue work on a peer. Not part of `Transport` — a worker never
        submits — but the CLI needs it and it belongs on this object."""
        result = await self._call(
            "submit", {"job_type": job_type, "model": model, "params": params or {}}
        )
        return str((result or {}).get("job_id") or "")

    async def status(self, job_id: str) -> dict[str, Any]:
        return await self._call("status", {"job_id": job_id}) or {}

    async def aclose(self) -> None:
        await self._discovery.stop()
        await self._client.aclose()
