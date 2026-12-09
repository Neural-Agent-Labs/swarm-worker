"""Running against several groups and the network at the same time.

The ask was specific: an idle machine should take work from NAL NET while its
own working group is quiet, and go straight back to the group's work the moment
there is any. One worker, several sources, groups before the hub.

`run_worker` holds exactly one transport, and that is worth keeping — it is
what made the loop indifferent to where jobs come from. So this is a transport
too. It holds the others, and `run_worker` still cannot tell.

## Why sources are polled in order, not raced

Racing two long-polls is the obvious implementation and it is wrong. Polling a
source *dequeues* — the hub writes a Redis claim naming this worker, a group
node marks the job running — so if both answered, the loser's job would be
claimed by a worker that is about to run the winner's. It would sit there until
a watchdog reaped it: on the hub that is `stale_after_seconds` x `max_retries`,
about half an hour of a job appearing to run while nothing runs it. Exactly the
bug `_hand_back` exists to prevent, reintroduced one layer up.

So: ask the first source, and only if it has nothing ask the next. Nothing
here may be made concurrent on the grounds that LAN peers are fast; the
one-job-at-a-time, one-source-at-a-time shape is what keeps that closed.

## Priority, and why it is not join order

Sources sit in tiers. Lower tier goes first, always; sources *within* a tier
share fairly, polled from a rotating cursor so the second group in a tier is
not permanently starved by the first. The hub is always the last tier, which is
what keeps the billing invariant: a group never bills, so a group's work can
never be paid for by mistake.

The first design used join order. It is an accident of setup, invisible in the
UI, unstable across machines — the same two groups behave differently on each
PC — and the group you joined first is routinely the one you care least about.
An implicit guess is still a guess; tiers let the user say.

Strict priority *between* peer groups would starve the lower one forever with
nothing anywhere saying so, and unlike the hub, which is explicitly
opportunistic filler, both groups are people waiting at their desks. That is
why "same tier" means round-robin and not a tie-break.

What is deliberately not here: weighted fair share, per-group quotas, "no group
may take more than X% of the day". Nobody has asked, and a group's own queue
depth already limits it.

## Where the timeout goes

Each group gets a short probe and the hub gets what is left. The group probes
are capped *in total*, not per source, and that cap matters more the more
groups a machine joins: at a flat 2s each, five groups would burn ten seconds
before the hub's long poll ever started, and a shorter hub poll means more
polls — a cost paid across every worker on the network, by a user who only
joined some groups.

## Failure

A source that raises is skipped, logged once, and then backed off — up to a
minute — so a group whose machine is switched off does not cost a full probe
every cycle for days. Only if *every* source failed does this raise
`TransportPollError`, because only then is the situation what the loop's error
path is for. A dead hub must never stop a working group.

## Job ownership

Whichever source produced a job owns every later call about it. Getting this
wrong is not a cosmetic error: reporting a group job's completion to the hub
would bill a customer for work they never ordered, and reporting a hub job to a
group would silently drop the result of paid work. So the map is persisted —
the one case that would otherwise reach a guess is a restart mid-job, which is
exactly what persistence covers — and it is keyed by a stable source key, not
by a display name, because two groups may legitimately share a name.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worker_agent.transport import (
    REREGISTER_TIMEOUT,
    Transport,
    TransportPollError,
    reregister_due,
    reregister_worked,
    wants_reregistration,
)

logger = logging.getLogger("worker-agent.multi")

# A seam, so a test can assert the shape of the backoff without the jitter
# making every bound a range. Nothing in production replaces it.
_jitter = random.random

# Long enough for a LAN peer to answer with work it already has; short enough
# that an idle group costs the hub poll almost nothing.
PROBE_TIMEOUT = 2
# The hub never gets less than this share of the poll, however many groups a
# machine has joined.
HUB_SHARE = 0.5
# Jobs are forgotten once terminal. Bounded anyway, in case a transport never
# reports one either way -- an unbounded dict in a process that runs for weeks
# is a leak whatever the intention.
MAX_TRACKED = 4096
# A source that is not answering is retried on this curve, capped. Five seconds
# after the first failure, a minute once it is clearly gone.
BACKOFF_BASE = 5.0
BACKOFF_MAX = 60.0
# The EXPONENT is clamped, not only the product. `BACKOFF_BASE * 2 ** misses` is
# a float times an unbounded int, and CPython raises `OverflowError: int too
# large to convert to float` at 2**1024 rather than returning inf. `misses`
# grows by one per poll cycle, and once the 60s cap saturates a cycle IS about
# 60s -- so a single group whose machine is switched off reaches the cliff in
# about seventeen hours. The raise happens inside the per-source `except`, so it
# escapes `poll` entirely and every cycle after that dies before reaching the
# hub or any other group: one dead desktop takes the whole worker offline. The
# module docstring's own "a group whose machine is switched off ... for days" is
# exactly the case that overflows.
BACKOFF_MAX_MISSES = 20
# Multiplied into every backoff, for the same reason the agent's re-registration
# jitters: the failure is usually correlated -- a hub restart, a group node
# rebooting -- so every worker that failed in the same second would otherwise
# come back in the same second, forever.
BACKOFF_JITTER = (0.5, 1.5)

# "Nobody announced themselves" gets its own, much lower ceiling than "this
# source is actively failing". Re-checking costs one multicast wait, and the
# case behind it is the demo path: the owner switches their second PC on and
# expects the first to pick up work. At the 60s cap plus jitter that could take
# ninety seconds with nothing in the log to explain it, which unattended reads
# as "the group feature does not work". A dead host at 15s is still 15x cheaper
# than the every-cycle probing this replaced.
NO_PEER_BACKOFF_MAX = 15.0


def poll_ceiling(budget: int) -> float:
    """The longest a transport may take for a poll it was given `budget` for.

    A backstop, not the bound that does the work — `GroupTransport` now spends
    its poll budget on its own connect walk, which is what actually keeps a
    switched-off group host from eating the hub's long poll. This exists because
    `MultiTransport` otherwise takes the budget entirely on trust: it computes a
    careful split and then `await`s a coroutine that is free to ignore it. It
    already learned that lesson once for `register`, which is wrapped at
    `REREGISTER_TIMEOUT` for precisely this reason, and the poll path — the one
    that runs every cycle — was never given the same treatment.

    Derived rather than guessed, from the worst honest case:

        GroupTransport.poll(b) <= 0.9b   `wait_for_peer`
                                + 2 x (b + 0.5 + (b + 5))
                                                      `_call` connects and
                                                      retries once, each with a
                                                      connect budget of b (which
                                                      may overshoot by one
                                                      `_MIN_ADDRESS_TRY`) and an
                                                      RPC allowance of b + 5

    which is 4.9b + 11. Both of those allowances are now enforced with
    `asyncio.wait_for` rather than asserted: httpx applies a bare float timeout
    PER PHASE — connect, read, write and pool each get the whole value — so a
    call written as `timeout=b + 5` could take several times that, and this
    arithmetic was quietly counting a number that did not bound anything.

    `GroupTransport.poll` also sleeps out any budget it has not spent before
    reporting an empty round, now capped at `_IDLE_GIVEBACK_MAX` (2s). That
    cannot raise this ceiling either way: the giveback is `min(b - elapsed,
    2.0)`, so it never brings a poll past `b`, and `b` is far below the total
    above.

    The margin here sits just above the sum, so this can only fire on a
    transport that is not honouring its budget at all — at which point that
    source is broken and stranding one poll is a better outcome than every other
    source waiting on it.
    """
    return budget * 5 + 12.0


def _reached_a_peer(transport: object) -> bool:
    """Did the last poll on this transport have anybody to ask?

    Only `GroupTransport` can answer no; `HubTransport` has one address and a
    failure there is an exception, not an empty answer. Absent method means yes,
    so a transport that does not model the question is unaffected.
    """
    probe = getattr(transport, "reached_a_peer", None)
    if probe is None:
        return True
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - a diagnostic must not break the poll
        return True


def _back_off(source: Source, *, ceiling: float = BACKOFF_MAX) -> None:
    """Push this source's next attempt out along the shared curve.

    Measured from NOW, not from the `now` captured before the tier walk. That
    stale timestamp made every backoff short by however long the cycle had
    already taken, and with five groups probed at a second each plus a hub
    long-poll the cycle is routinely longer than the 5s first backoff -- so a
    dead source was asked again immediately, every cycle, until `misses` had
    climbed enough to outrun it. A re-registration awaited on the way in makes
    the gap larger still, which is exactly when a real backoff matters.

    `misses` is clamped on write and the exponent clamped again on read, so the
    product cannot reach the 2**1024 that makes CPython raise OverflowError
    rather than return inf.
    """
    source.misses = min(source.misses + 1, BACKOFF_MAX_MISSES + 1)
    delay = min(ceiling, BACKOFF_BASE * 2 ** min(source.misses - 1, BACKOFF_MAX_MISSES))
    lo, hi = BACKOFF_JITTER
    source.next_try = asyncio.get_running_loop().time() + delay * (lo + (hi - lo) * _jitter())


@dataclass
class Source:
    """One place jobs can come from."""

    name: str
    transport: Transport
    # Lower goes first. Sources sharing a tier take turns; see the module
    # docstring for why this is not simply list order.
    tier: int = 0
    # How this source is identified in the persisted ownership map. Stable
    # across restarts and across a changed join order, which a name is not:
    # two groups are allowed to have the same name.
    key: str = ""
    failing: bool = field(default=False, repr=False)
    # Monotonic time before which this source is not worth asking. `failing`
    # only ever suppressed *logging*; a dead source still cost a full probe
    # every cycle, forever.
    next_try: float = field(default=0.0, repr=False)
    misses: int = field(default=0, repr=False)
    # The re-registration backoff for THIS source, on the curve shared with the
    # single-transport loop. Separate from `next_try` on purpose: the poll
    # backoff has to stay short (a source not polled is a source whose jobs
    # wait), while re-registration is a repair that must escalate to minutes
    # under a hub-wide failure. Folding the two together is what made this path
    # re-register once a minute forever, unjittered, while the other path
    # escalated to five and jittered.
    reregister_state: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.key:
            self.key = self.name


class MultiTransport:
    """Several transports behind one, polled in tier order."""

    def __init__(self, sources: list[Source], *, state_file: Path | None = None):
        if not sources:
            raise ValueError("a MultiTransport with no sources can never get a job")
        self.sources = sources
        self._state_file = state_file
        self._owner: dict[str, str] = {}  # job_id -> Source.key
        self._order: list[str] = []
        # Where round-robin within a tier starts next time. One cursor per
        # tier, advanced past whichever source produced a job.
        self._cursor: dict[int, int] = {}
        # The payload the last `register` sent, kept so a source that forgets
        # this worker can be told about it again. See `_reregister`.
        self._registration: dict[str, Any] | None = None
        # Where each source's poll outcome is reported for the owner to see
        # (`worker_agent.pool_status.PoolBoard`). Set by `run_worker`; None
        # reports nowhere. Only this class knows per-source outcomes -- it
        # folds them into one answer for the loop -- so it is the one that
        # has to tell.
        self.board: Any = None
        self._restore()

    def _by_key(self, key: str) -> Source | None:
        for source in self.sources:
            if source.key == key:
                return source
        return None

    # -- ownership --------------------------------------------------------
    def _remember(self, job_id: str, source: Source) -> None:
        if job_id not in self._owner:
            self._order.append(job_id)
        self._owner[job_id] = source.key
        while len(self._order) > MAX_TRACKED:
            self._owner.pop(self._order.pop(0), None)
        self._persist()

    def _forget(self, job_id: str) -> None:
        if self._owner.pop(job_id, None) is not None:
            if job_id in self._order:
                self._order.remove(job_id)
            self._persist()

    def _restore(self) -> None:
        if self._state_file is None or not self._state_file.exists():
            return
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Ignoring unreadable job-owner file %s: %s", self._state_file, e)
            return
        owners = data.get("owners")
        if not isinstance(owners, dict):
            return
        known = {s.key for s in self.sources}
        for job_id, key in owners.items():
            # A source that is no longer configured -- a group this machine has
            # left -- is dropped rather than kept pointing at nothing.
            if str(key) in known:
                self._owner[str(job_id)] = str(key)
                self._order.append(str(job_id))
        if self._owner:
            logger.info("Recovered ownership of %d in-flight job(s)", len(self._owner))

    def _persist(self) -> None:
        """Write the ownership map.

        On state changes only, never on progress ticks -- the same discipline
        `GroupNode._persist` uses, for the same reason.
        """
        if self._state_file is None:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_name(self._state_file.name + ".new")
            tmp.write_text(json.dumps({"v": 1, "owners": self._owner}), encoding="utf-8")
            tmp.replace(self._state_file)
        except OSError as e:
            logger.warning("Could not save job ownership to %s: %s", self._state_file, e)

    def source_key_of(self, job_id: str) -> str | None:
        """The key of the source that produced this job, or None. No fallback."""
        return self._owner.get(job_id)

    def _note(self, source: Source, outcome: str, exc: BaseException | None = None) -> None:
        """Tell the board what this source just answered. Never raises."""
        board = self.board
        if board is None:
            return
        try:
            from worker_agent import pool_status

            if exc is not None:
                outcome, status = pool_status.classify_error(exc)
                detail = getattr(exc, "detail", "") or str(exc) or type(exc).__name__
                board.polled(source.key, outcome, detail=detail, status_code=status)
            else:
                board.polled(source.key, outcome)
        except Exception:  # noqa: BLE001 - a status line is never worth a poll
            logger.debug("could not record the outcome for %s", source.name, exc_info=True)

    def owner_of(self, job_id: str) -> Source:
        """Which source gave us this job.

        The fallback exists only for the genuinely impossible case. It used to
        cover a restart mid-job — which with two sources misrouted a hub job's
        `complete` into a group half the time, and with N groups is wrong
        N/(N+1) of the time — and that case is now persisted instead.
        """
        key = self._owner.get(job_id)
        source = self._by_key(key) if key else None
        if source is None:
            logger.warning(
                "No record of which source produced job %s — assuming %s",
                job_id,
                self.sources[0].name,
            )
            return self.sources[0]
        return source

    # -- polling order ----------------------------------------------------
    def _tiers(self) -> list[tuple[int, list[Source]]]:
        grouped: dict[int, list[Source]] = {}
        for source in self.sources:
            grouped.setdefault(source.tier, []).append(source)
        return sorted(grouped.items())

    def _rotated(self, tier: int, members: list[Source]) -> list[Source]:
        start = self._cursor.get(tier, 0) % len(members)
        return members[start:] + members[:start]

    def _advance(self, source: Source) -> None:
        members = [s for s in self.sources if s.tier == source.tier]
        if len(members) > 1:
            self._cursor[source.tier] = (members.index(source) + 1) % len(members)

    def _budgets(self, timeout: int, *, now: float | None = None) -> dict[str, int]:
        """How long each source may take, by key.

        Only sources that will actually be ASKED are counted. A backed-off
        source is skipped in the poll but used to keep its share anyway, so
        three switched-off group hosts still cut the hub's long poll from 10s to
        7s -- the worker then polls the hub roughly 40% more often, forever,
        because of three PCs that are switched off. Exactly the fleet-wide cost
        the probe cap exists to bound, arriving through the mechanism meant to
        remove it.

        The last tier — the hub, in every configuration this ships with — is
        given what is left after the earlier tiers have taken theirs, and the
        total comes to the timeout the caller asked for rather than the probes
        being added on top of it.

        `HUB_SHARE` caps what the earlier tiers may take BETWEEN THEM, which is
        not the same as a floor under the hub, and this said it was. `per` is
        floored at 1 so that a source is not asked with a zero budget, so past
        `timeout` active earlier sources the floor wins and the remainder shrinks
        below the share: at `timeout=10`, six active groups leave the hub 4s and
        nine leave it 1s. Ten or more and `per * len(earlier)` exceeds the
        timeout outright, so the cycle runs long. That is a real configuration
        — `group join` defaults every membership to priority 0, so ten groups
        without `group prefer` are ten sources in one tier — and the honest
        statement is that the split degrades gracefully rather than that the hub
        is protected.

        Whole seconds, because that is what `Transport.poll` takes, and never
        below one: a source asked with a zero budget is a source that is not
        really being asked.
        """
        clock = asyncio.get_running_loop().time() if now is None else now
        tiers = self._tiers()

        def _asked(members):
            return [s for s in members if s.next_try <= clock]

        if len(tiers) == 1:
            # One tier is the `--group-only` default: `group join` gives every
            # membership priority 0, so groups joined without `group prefer` all
            # land here together. This used to hand each of them the FULL
            # timeout and apply no backoff filtering at all, which makes the
            # cycle N x timeout -- 50s with five groups, while the module
            # docstring's own worked example is about not spending ten. The
            # sources still run in order and the first with work returns early;
            # this only bounds the idle case, which is the common one.
            here = _asked(tiers[0][1]) or tiers[0][1]
            return {s.key: max(1, timeout // len(here)) for s in here}

        earlier = [s for _t, members in tiers[:-1] for s in members if s.next_try <= clock]
        share = min(PROBE_TIMEOUT * len(earlier), int(timeout * (1 - HUB_SHARE)))
        per = max(1, share // len(earlier)) if earlier else 0
        budgets = {s.key: per for s in earlier}
        # Split across the last tier rather than given to each of its members.
        # With the single hub this ships with the two are the same number; with
        # two groups sharing the top priority and no hub, writing the whole
        # remainder to each of them overruns the cycle by exactly the amount the
        # split above was computed to avoid.
        last = _asked(tiers[-1][1]) or tiers[-1][1]
        remainder = max(1, timeout - per * len(earlier))
        for source in last:
            budgets[source.key] = max(1, remainder // len(last))
        return budgets

    # -- Transport --------------------------------------------------------
    async def register(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Announce on every source. Each wants to know about this worker."""
        self._registration = dict(payload)
        first: dict[str, Any] | None = None
        for source in self.sources:
            try:
                reply = await source.transport.register(payload)
                if reply is not None and first is None:
                    first = reply
                logger.info("Registered with %s", source.name)
            except Exception as e:  # noqa: BLE001 - registration is advisory
                logger.warning("Could not register with %s: %s", source.name, e)
        return first

    async def _reregister(self, source: Source) -> None:
        """Tell one source about this worker again, after it answered 404.

        Best-effort by construction: the caller is already inside the handler
        for a failed poll, and the backoff it is about to apply is the retry.
        A source we have never registered with (no payload yet) is left alone
        rather than sent something invented.

        **Bounded, because this runs inside the caller's poll budget.** Neither
        transport passes a per-call timeout to `register`, so both inherit a
        15s client default -- and a peer that accepts the connection and then
        says nothing (the ordinary overloaded shape) would make a
        `poll(..., timeout=10)` take twenty-five seconds. `run_worker` only
        checks its shutdown flag between polls, so a Ctrl+C would wait that out
        too. `GroupTransport.register` is worse in principle: it reconnects,
        which walks every discovered peer at the same default each.

        **Success is only claimed when the peer actually answered.** Neither
        real transport raises on a rejected registration -- `HubTransport`
        returns None after logging any non-200, `GroupTransport` swallows its
        own error and returns None -- so "no exception" would have logged a
        repair that never happened while the source kept 404ing.
        """
        if self._registration is None:
            return
        if not reregister_due(
            source.reregister_state,
            now=asyncio.get_running_loop().time(),
            # The same seam the poll backoff uses. Without this the two backoffs
            # in this module drew from different sources of randomness, so a
            # test that pinned `_jitter` still got a nondeterministic
            # re-registration window -- which is exactly the kind of flake that
            # gets a real assertion loosened until it stops meaning anything.
            jitter=_jitter,
        ):
            # Still inside the previous attempt's window. The source keeps being
            # polled on its own, shorter backoff -- this only suppresses the
            # repair, not the work.
            return
        try:
            reply = await asyncio.wait_for(
                source.transport.register(self._registration), timeout=REREGISTER_TIMEOUT
            )
        except (TimeoutError, asyncio.TimeoutError):
            # Both names: `asyncio.TimeoutError` is not the builtin before 3.11,
            # and `pyproject.toml` allows 3.10.
            logger.warning(
                "%s did not answer a re-registration within %.0fs", source.name, REREGISTER_TIMEOUT
            )
            return
        except Exception as exc:  # noqa: BLE001 - the backoff is the retry
            logger.warning("Could not re-register with %s: %s", source.name, exc)
            return
        if reply is None:
            logger.warning("%s did not accept a re-registration", source.name)
            return
        logger.warning("%s had forgotten this worker — registered again", source.name)

    async def poll(
        self, worker_id: str, capabilities: str, timeout: int
    ) -> dict[str, Any] | None:
        now = asyncio.get_running_loop().time()
        # One clock for both, or a source could be counted in the split and then
        # skipped in the walk -- which is the bug this argument exists to close.
        budgets = self._budgets(timeout, now=now)
        failures = 0
        asked = 0
        for tier, members in self._tiers():
            for source in self._rotated(tier, members):
                if source.next_try > now:
                    continue
                asked += 1
                budget = budgets.get(source.key, timeout)
                try:
                    job = await asyncio.wait_for(
                        source.transport.poll(worker_id, capabilities, budget),
                        timeout=poll_ceiling(budget),
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    # Both names: `asyncio.TimeoutError` is not the builtin
                    # before 3.11, and `pyproject.toml` allows 3.10. The same
                    # pair is caught around `register` twenty lines up, and
                    # writing only one of them here would make this branch dead
                    # on the older interpreter it is meant to protect.
                    failures += 1
                    _back_off(source)
                    self._note(source, "", TimeoutError(f"no answer within {poll_ceiling(budget):.0f}s"))
                    if not source.failing:
                        logger.warning(
                            "%s did not answer a %ds poll within %.0fs — backing off",
                            source.name,
                            budget,
                            poll_ceiling(budget),
                        )
                        source.failing = True
                    continue
                except Exception as e:  # noqa: BLE001 - see below
                    # Deliberately broad, TransportPollError included: a source
                    # that is down must not be able to stop the others, and the
                    # transports share no exception hierarchy beyond that one.
                    #
                    # Two statuses are not "down": they are the source saying it
                    # has no usable row for this worker, and no amount of
                    # backoff fixes that -- the worker would poll a source that
                    # will never answer it, forever, while the others carry on
                    # and hide the fact. `wants_reregistration` names them, and
                    # it lives in `transport` so the two paths cannot drift
                    # on which failures are repairable.
                    #
                    # The repair has to happen HERE rather than in the loop:
                    # this method collapses every per-source failure into one
                    # `TransportPollError(0)`, and only when every source it
                    # asked failed, so the status never reaches `run_worker` at
                    # all. In the real deployment the hub is the LAST tier
                    # (`__main__.py` appends it), so a hub 404 alongside a group
                    # that answers idle returns None -- an ordinary idle tick as
                    # far as the loop is concerned, with nothing anywhere saying
                    # the worker is invisible to the hub.
                    if isinstance(e, TransportPollError) and wants_reregistration(e):
                        await self._reregister(source)
                    failures += 1
                    _back_off(source)
                    self._note(source, "", e)
                    if not source.failing:
                        logger.warning("%s is not answering (%s)", source.name, e)
                        source.failing = True
                    continue
                if job is None and not _reached_a_peer(source.transport):
                    # Nobody was home. `GroupTransport` returns None both when
                    # its node says "no work" and when there is no node at all,
                    # and only the first is evidence the source is healthy.
                    # Treating the second as a good poll reset the backoff every
                    # cycle, so a group whose machine is switched off was probed
                    # in full forever -- burning `max(1.0, budget * 0.9)` in
                    # `wait_for_peer` each time and taking that out of the hub's
                    # long poll. Exactly the case the backoff was written for.
                    #
                    # It also cleared `reregister_state` on the strength of an
                    # exchange that never happened, which would disarm the
                    # stampede guard on any transport that can report a real
                    # 404 from a peer.
                    _back_off(source, ceiling=NO_PEER_BACKOFF_MAX)
                    self._note(source, "no_peers")
                    if not source.failing:
                        logger.info("%s has no node reachable right now", source.name)
                        source.failing = True
                    continue
                if source.failing:
                    logger.info("%s is answering again", source.name)
                    source.failing = False
                source.misses = 0
                source.next_try = 0.0
                # A poll this source actually answered is the only evidence that
                # a re-registration landed. A 200 from its `register` is not.
                reregister_worked(source.reregister_state)
                if job is None:
                    self._note(source, "waiting")
                if job is not None:
                    job_id = job.get("job_id")
                    if job_id:
                        self._remember(str(job_id), source)
                    self._advance(source)
                    logger.info("Job %s from %s", str(job_id)[:8], source.name)
                    return job
        if asked and failures == asked:
            # Everything we asked is down: this is what the loop's backoff is
            # for. `asked`, not `len(self.sources)` — a source still in backoff
            # was not asked and is not evidence either way.
            raise TransportPollError(0)
        if not asked:
            # Every source is in backoff. Sleep out the shortest one rather than
            # spinning, and do not call it an error: they may all come back.
            soonest = min((s.next_try for s in self.sources), default=now)
            await asyncio.sleep(min(max(0.0, soonest - now), float(timeout)))
        return None

    async def readiness(self, worker_id: str, payload: dict[str, Any]) -> bool:
        """Broadcast, not routed. Returns whether ANY source accepted it.

        Every other operation here belongs to one job and goes to the source
        that produced it. Readiness belongs to the MACHINE: a worker whose disk
        is full is no use to the hub and no use to any group it has joined, so
        each source that can hear it is told.

        One source refusing must not stop the others from being told — a group
        node that is down would otherwise hide the report from the hub.
        Sources that have no readiness method (a p2p peer) are skipped silently.

        The return value matters even though nothing here acts on a failure:
        the caller uses it to decide whether the state was really announced.
        Swallowing every error and returning None reported success when zero
        sources had heard anything, so a worker that reached nobody believed it
        had told the world it was broken and never tried again.
        """
        landed = False
        for source in self.sources:
            op = getattr(source.transport, "readiness", None)
            if op is None:
                continue
            try:
                await op(worker_id, payload)
                landed = True
            except Exception as e:  # noqa: BLE001 - one deaf source must not silence the rest
                logger.warning("%s did not accept the readiness report: %s", source.name, e)
        return landed

    async def ensure_personal_workspace(self) -> dict[str, Any] | None:
        """Join the owner's "my devices" group on every hub that has one.

        Without this, adding a second source took the paid hub's personal
        group away: `run_worker` looks the method up with `getattr`, and a
        MultiTransport had none, so a machine that also served the free pool
        silently stopped being the owner's phone's first choice. Advisory, as
        on `HubTransport`; returns the first answer, or None.
        """
        first: dict[str, Any] | None = None
        for source in self.sources:
            op = getattr(source.transport, "ensure_personal_workspace", None)
            if op is None:
                continue
            try:
                reply = await op()
            except Exception as e:  # noqa: BLE001 - advisory; one hub must not stop the next
                logger.warning("%s did not set up the personal group: %s", source.name, e)
                continue
            if reply is not None and first is None:
                first = reply
        return first

    async def progress(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        await self.owner_of(job_id).transport.progress(job_id, worker_id, payload)

    async def upload_url(
        self, job_id: str, worker_id: str, filename: str, content_type: str
    ) -> dict[str, Any]:
        return await self.owner_of(job_id).transport.upload_url(
            job_id, worker_id, filename, content_type
        )

    async def complete(
        self, job_id: str, worker_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Report a finished job to the source that produced it.

        The record is dropped on SUCCESS ONLY, unlike `fail` and `release`.
        Something follows a failed `complete`: `run_worker` catches the
        exception and calls `/fail`, and that call has to reach the same source.
        Forgetting in a `finally` ran BEFORE the exception propagated, so the
        `/fail` found no owner, took the `sources[0]` fallback -- always a group,
        because `__main__` appends the hub last -- and told a LAN peer about a
        job it had never heard of. The peer refused, `_hand_back` swallowed it,
        and the hub was never told at all.

        The cost is not the failed request: it is that the render is already in
        R2 and paid for, and the hub only learns at
        `stale_after_seconds * max_retries` -- about half an hour -- while
        `jobs_failed` stays at zero, which is exactly the "a worker that drops
        every job keeps a spotless record" hole `/fail` was added to close. And
        the trigger is ordinary: a Kong 502 or a read timeout on the request
        that immediately follows a multi-gigabyte upload.

        `_forget` also persists, so this destroyed the on-disk record too and a
        restart could not recover the owner. Keeping a record after a failed
        complete is safe: `MAX_TRACKED` bounds the map, and `_restore` drops
        keys whose source is gone.
        """
        source = self.owner_of(job_id)
        result = await source.transport.complete(job_id, worker_id, body)
        self._forget(job_id)
        return result

    async def fail(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        source = self.owner_of(job_id)
        try:
            await source.transport.fail(job_id, worker_id, payload)
        finally:
            self._forget(job_id)

    async def release(self, job_id: str, worker_id: str, payload: dict[str, Any]) -> None:
        source = self.owner_of(job_id)
        try:
            await source.transport.release(job_id, worker_id, payload)
        finally:
            self._forget(job_id)

    async def aclose(self) -> None:
        # Close them all even if one throws: a leaked httpx client keeps
        # sockets and a leaked beacon keeps a multicast membership.
        results = await asyncio.gather(
            *(s.transport.aclose() for s in self.sources), return_exceptions=True
        )
        for source, result in zip(self.sources, results, strict=True):
            if isinstance(result, Exception):
                logger.warning("Closing %s failed: %s", source.name, result)
