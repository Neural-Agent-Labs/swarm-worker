"""A worker the hub has forgotten must be able to introduce itself again.

Registration happens once, before the poll loop. That is fine right up until it
is not: if the hub is down, restarting, or merely blipping during those few
seconds, `register` fails, the loop starts anyway, and every poll from then on
answers 404 "Unknown worker" — `poll_for_job` resolves the worker row and there
is none. Nothing in the loop ever tried again, so the worker sat there polling
forever, logging one line every five seconds, invisible to the network until
somebody noticed and restarted it by hand.

Every fresh install passes through register exactly once. So this is a
first-run failure, on the machine of a person who has just joined.

The transport's own docstring claimed the hub "re-learns it from the first
poll", which was simply false and is the reason nobody looked here.

Two things this file is careful about, because both were got wrong first:

  * the REPAIR MUST NOT BE A SECOND OUTAGE. The failure is very often hub-wide
    — an empty workers table after a restore, a migration that dropped rows —
    so every worker on the network hits it in the same second, and a flat 5s
    retry with no jitter means the fleet posts `/register` in lockstep, each
    triggering an auth round trip to nal-users, at exactly the moment the hub is
    already failing.
  * "SUCCESS" MEANS THE PEER ANSWERED. Both real transports return None rather
    than raising on a rejected registration, so treating the absence of an
    exception as success logs a repair that did not happen.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
import time
from unittest.mock import AsyncMock

import pytest

from worker_agent import agent
from worker_agent.agent import _reregister_if_forgotten
from worker_agent.transport import BODY_KEPT, TransportPollError, wants_reregistration

_REGISTRATION = {
    "worker_name": "nal-worker-7-rtx-4090",
    "gpu_model": "RTX 4090",
    "vram_mb": 24576,
    "available_models": ["image_gen"],
    "loaded_model": "z-image-turbo",
    "pricing_class": "consumer",
}

# The hub's actual 403 body for a capability it does not have on file, in the
# order it actually sends: the repair phrase FIRST, then the unbounded list.
# It was written the other way round here while the comment claimed it was
# verbatim -- harmless at one slug, and exactly the shape the ordering tests
# at the bottom of this file call broken, so the fixture must not model it.
_CAPS_403 = (
    '{"detail":"Re-register with available_models to extend. '
    'Capabilities not declared by this worker: [\'video_gen\']."}'
)


def _fresh() -> dict:
    return {}


def _never_jitter() -> float:
    """Deterministic: 0.5 + 0.5 = 1.0, i.e. exactly the nominal delay."""
    return 0.5


# ── which failures are repairable ────────────────────────────────────────────


def test_a_404_is_repairable():
    assert wants_reregistration(TransportPollError(404)) is True


def test_the_capability_403_is_repairable_too():
    """The DRIFT case, and it is more durable than the 404 because the row
    survives: the self-updater installs a build that discovers another runtime,
    the startup `register` that would have widened the row failed on a blip, and
    every poll from then on is refused with nothing revisiting it. The hub even
    says how to fix it, and until now nothing read the message."""
    assert wants_reregistration(TransportPollError(403, _CAPS_403)) is True


def test_the_ownership_403_is_not():
    """"Worker not owned by you" is not repairable from here, and re-registering
    under a name someone else owns is refused anyway — so it would be a request
    per poll, forever, buying nothing."""
    assert wants_reregistration(TransportPollError(403, '{"detail":"Worker not owned by you"}')) is (
        False
    )


def test_a_403_with_no_body_is_not():
    """`MultiTransport` raises `TransportPollError(0)` with no detail, and a
    proxy can strip a body. Absent evidence is not evidence."""
    assert wants_reregistration(TransportPollError(403)) is False


@pytest.mark.parametrize("status", [0, 401, 429, 500, 502, 503])
def test_nothing_else_is(status):
    assert wants_reregistration(TransportPollError(status)) is False


# ── the repair ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_404_re_registers():
    transport = AsyncMock()
    transport.register = AsyncMock(return_value={"ok": True})

    handled = await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, _fresh(), now=0.0
    )

    assert handled is True
    transport.register.assert_awaited_once_with(_REGISTRATION)


@pytest.mark.asyncio
async def test_an_unrepairable_status_is_left_to_the_caller():
    """Returning False is what makes the caller log the real status rather than
    a repair that was never attempted."""
    transport = AsyncMock()
    transport.register = AsyncMock()

    handled = await _reregister_if_forgotten(
        transport, TransportPollError(503), _REGISTRATION, _fresh(), now=0.0
    )

    assert handled is False
    transport.register.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_re_registration_does_not_kill_the_loop():
    """The repair must never be more dangerous than the thing it repairs."""
    transport = AsyncMock()
    transport.register = AsyncMock(side_effect=RuntimeError("connection refused"))

    handled = await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, _fresh(), now=0.0
    )

    assert handled is True


# ── the backoff, which is what stops the repair becoming the outage ──────────


@pytest.mark.asyncio
async def test_a_second_404_inside_the_backoff_does_not_post_again():
    """The poll loop sleeps 5s and comes straight back. Without this, a
    permanent 404 is one `/register` every five seconds forever — and since the
    failure is usually hub-wide, that is the whole fleet at once."""
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = _fresh()

    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )
    assert transport.register.await_count == 1

    # 5s later: still inside the first 5s window.
    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=4.9, jitter=_never_jitter
    )
    assert transport.register.await_count == 1


@pytest.mark.asyncio
async def test_a_call_inside_the_window_is_inert_and_one_past_it_escalates():
    """The previous version of this test asserted only that the second call
    returned True, on the strength of a docstring claiming the caller suppresses
    its log on a True. It does not — the poll handler logs the status
    unconditionally, on purpose — so that assertion guarded nothing.

    What is worth guarding is both halves of the window. Inside it a call must
    be inert: no re-post, and no pushing the window further out either, or a
    busy poll loop would starve the repair it is waiting for. Past it the
    attempt must actually happen and the next window must be LONGER, or the
    "backoff" is a fixed five-second interval wearing the name of one.

    The test this replaced was named for the second half and exercised only the
    first: every clock it stepped through sat inside the opening 5s window.
    """
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = _fresh()

    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )
    window = state["next_at"]

    for clock in (0.1, 1.0, 2.0, 4.0):
        await _reregister_if_forgotten(
            transport,
            TransportPollError(404),
            _REGISTRATION,
            state,
            now=clock,
            jitter=_never_jitter,
        )

    assert transport.register.await_count == 1
    assert state["next_at"] == window
    assert state["misses"] == 1

    # Now actually wait it out. The nominal first delay is 5.0s and
    # `_never_jitter` makes the multiplier exactly 1.0, so `window` is 5.0 and
    # the second delay must be 10.0.
    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=window, jitter=_never_jitter
    )
    assert transport.register.await_count == 2, "the window expired and nothing was retried"
    assert state["next_at"] == pytest.approx(window + 10.0), (
        "the second window is not twice the first — the backoff is flat"
    )


@pytest.mark.asyncio
async def test_the_attempts_escalate_rather_than_repeating():
    """5, 10, 20, ... A hub that has been empty for an hour must not be taking
    720 registrations per worker by then."""
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = _fresh()

    clock = 0.0
    gaps = []
    for _ in range(4):
        await _reregister_if_forgotten(
            transport,
            TransportPollError(404),
            _REGISTRATION,
            state,
            now=clock,
            jitter=_never_jitter,
        )
        gaps.append(state["next_at"] - clock)
        clock = state["next_at"]

    assert gaps == sorted(gaps), gaps
    assert gaps[-1] > gaps[0] * 4


@pytest.mark.asyncio
async def test_the_escalation_is_capped():
    """Exactly the cap, not merely under some looser bound. `40` was the first
    figure here and it is two and a half orders of magnitude below the number
    that actually matters — see the overflow test below."""
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = {"misses": 40, "next_at": 0.0}

    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )

    # 300s, written out rather than read back from the module: asserting a name
    # against itself passes for any value it could ever hold.
    assert state["next_at"] == pytest.approx(300.0)


@pytest.mark.asyncio
async def test_days_of_an_unrepaired_404_do_not_break_the_backoff_itself():
    """`REREGISTER_BASE_SECONDS * 2 ** misses` is a float times an unbounded
    int, and CPython raises `OverflowError: int too large to convert to float`
    at 2**1024 rather than returning inf.

    That is reachable. The steady state it needs is an unrepairable 404 —
    a revoked API key, so `register` answers None forever and `misses` never
    resets — and at the 300s cap `misses` grows by one per attempt, so roughly
    three and a half days. The raise would happen BEFORE `state["next_at"]` is
    written, so `next_at` freezes in the past, the backoff guard stops firing,
    and the worker goes back to posting `/register` on every poll: the stampede
    this whole function exists to prevent, arriving by way of its own overflow.
    """
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = {"misses": 5000, "next_at": 0.0}

    handled = await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )

    assert handled is True
    assert state["next_at"] == pytest.approx(300.0)
    # And `misses` is itself bounded, so the number cannot climb back there.
    # Literal, for the same reason: the clamp and the assertion must not be the
    # same expression.
    assert state["misses"] <= 20


@pytest.mark.asyncio
async def test_a_hub_that_accepts_the_connection_and_says_nothing_does_not_hold_the_loop(
    monkeypatch,
):
    """`HubTransport` passes no per-call timeout to `register`, so it inherits
    the 15s client default — inside the poll error handler, followed by a sleep.
    A hub that is overloaded rather than down (accepts, then stalls) would hold
    the loop, and the owner's Ctrl+C, for twenty seconds per cycle.

    `MultiTransport._reregister` already bounded this and argued the case in its
    docstring; the single-transport path did not, which was the two repair paths
    disagreeing about a hazard they both face.
    """
    monkeypatch.setattr(agent, "_REREGISTER_TIMEOUT", 0.05)

    async def _mute(_payload):
        await asyncio.sleep(30)

    transport = AsyncMock()
    transport.register = _mute

    started = time.monotonic()
    handled = await asyncio.wait_for(
        _reregister_if_forgotten(
            transport, TransportPollError(404), _REGISTRATION, _fresh(), now=0.0
        ),
        timeout=5,
    )

    assert handled is True
    assert time.monotonic() - started < 2.0


@pytest.mark.asyncio
async def test_the_delay_is_jittered_so_a_fleet_does_not_come_back_in_lockstep():
    """The correlated case is the one that bites. Every worker hit the same
    hub-wide 404 in the same second; without jitter they retry in the same
    second too, forever, and the repair becomes a synchronised load spike on a
    hub that is already failing."""
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)

    delays = set()
    for value in (0.0, 0.25, 0.5, 0.75, 0.999):
        state = _fresh()
        await _reregister_if_forgotten(
            transport,
            TransportPollError(404),
            _REGISTRATION,
            state,
            now=0.0,
            jitter=lambda v=value: v,
        )
        delays.add(round(state["next_at"], 4))

    assert len(delays) == 5, delays
    # Straddling the un-jittered 5.0s base: the multiplier is `0.5 + random()`,
    # so the spread has to bracket it rather than merely be non-empty.
    assert min(delays) < 5.0 < max(delays)


@pytest.mark.asyncio
async def test_a_registration_the_hub_took_does_not_by_itself_clear_the_backoff():
    """The evidence question, and the first version got it wrong.

    A 200 from `register` says the hub accepted the payload. It does not say the
    poll will now find the row — a read replica behind the write, or a hub that
    took the row into a shard the poll does not read, both produce a register
    that succeeds while the poll keeps answering 404. Clearing on that gives:
    repair, clear, poll fails, repair — one request per poll cycle forever, with
    the backoff permanently disarmed on the one machine that needs it.

    So the backoff survives a successful register. `run_worker` clears it on the
    first successful POLL, which is the only unambiguous evidence the hub can
    see this worker.
    """
    transport = AsyncMock()
    transport.register = AsyncMock(return_value={"ok": True})
    state = {"misses": 8, "next_at": 0.0}

    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )

    assert state["misses"] == 9
    assert state["next_at"] > 0.0


def test_the_loop_clears_the_backoff_when_a_poll_finally_works():
    """The other half of the rule above. Without this the backoff only ever
    grows, and the next unrelated 404 — days later, a different incident —
    would inherit a five-minute delay from this one."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))
    handler = _poll_error_handler()
    handler_src = ast.unparse(handler)

    clears = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and "reregister_state.clear" in ast.unparse(n)
    ]
    assert clears, "nothing ever clears the re-registration backoff"
    # And not from inside the failure handler, which would be the same defect
    # wearing a different hat.
    assert "reregister_state.clear" not in handler_src


@pytest.mark.asyncio
async def test_a_registration_the_hub_did_not_accept_keeps_backing_off():
    """`HubTransport.register` returns None on any non-200 rather than raising.
    Treating that as success would clear the backoff and log a repair that never
    happened, while the worker stayed invisible."""
    transport = AsyncMock()
    transport.register = AsyncMock(return_value=None)
    state = _fresh()

    await _reregister_if_forgotten(
        transport, TransportPollError(404), _REGISTRATION, state, now=0.0, jitter=_never_jitter
    )

    assert state["misses"] == 1
    assert state["next_at"] > 0.0


# ── the loop actually calls it, and still sleeps ─────────────────────────────


def _poll_error_handler() -> ast.ExceptHandler:
    """The `except TransportPollError` block of `run_worker`, parsed.

    Parsed rather than grepped, because the regression this guards against is
    dropping the `await`: `_reregister_if_forgotten(...)` on its own line
    contains exactly the same substring as `await _reregister_if_forgotten(...)`
    and does nothing at all except emit a RuntimeWarning on the console. A
    string search cannot see the difference; an AST can.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            name = getattr(node.type, "id", "") or getattr(node.type, "attr", "")
            if name == "TransportPollError":
                return node
    raise AssertionError("run_worker no longer handles TransportPollError")


def _repair_call() -> ast.Call:
    """The `_reregister_if_forgotten(...)` call inside the poll handler.

    Matched on the tail of the dotted name, so moving the helper into its own
    module and calling it `_reregistration.attempt` — an honest refactor —
    does not read as "the repair is missing".
    """
    handler = _poll_error_handler()
    for node in ast.walk(handler):
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
            name = ast.unparse(node.value.func)
            if name.split(".")[-1] == "_reregister_if_forgotten":
                return node.value
    raise AssertionError(
        "the repair is not awaited in the poll handler — an un-awaited call "
        "creates a coroutine nobody schedules and repairs nothing"
    )


def test_the_poll_loop_awaits_the_repair():
    assert _repair_call() is not None


def test_the_repair_is_given_the_loops_own_state_and_not_a_fresh_one():
    """The single most consequential line in the change, and the easiest to get
    wrong in a way that looks right.

        await _reregister_if_forgotten(transport, e, registration, {})

    is awaited, calls the right function, and destroys the backoff completely:
    `misses` is always 0, `next_at` is always in the past, and the worker posts
    `/register` every five seconds forever — which is the fleet stampede this
    whole file exists to prevent, arriving through the fix for it.

    Nothing else in either repo asserts that the dict reaching the helper is the
    one `run_worker` owns. The unit tests all pass their own dict in.
    """
    call = _repair_call()
    # Positional AND keyword, bound by parameter name. The helper takes all four
    # positionally today, but `state=reregister_state` is a legal and likely
    # tidy-up, and a check that walked only `call.args` would answer "too few
    # arguments" to a call that is perfectly correct — a red suite over a
    # rename, which is how an assertion like this gets loosened into uselessness.
    names = ("transport", "exc", "registration", "state")
    bound = {names[i]: ast.unparse(a) for i, a in enumerate(call.args) if i < len(names)}
    bound.update({k.arg: ast.unparse(k.value) for k in call.keywords if k.arg})

    missing = [n for n in names if n not in bound]
    assert not missing, f"the repair is not given {missing}: {ast.unparse(call)}"
    assert bound["state"] == "reregister_state", (
        f"the repair's state argument is {bound['state']!r}, not the loop-scoped "
        "dict. A literal or a fresh dict here makes every attempt look like the "
        "first."
    )
    # And the payload is the one built once, at the top of `run_worker` -- not a
    # second copy assembled at the point of failure, which could silently
    # advertise fewer capabilities than the worker actually has.
    assert bound["registration"] == "registration", bound["registration"]


def test_the_poll_loop_still_sleeps_before_retrying():
    """On the single-transport path that sleep is the only thing bounding how
    often the loop comes back at all. Remove it and the worker spins on a hub
    answering 404 as fast as it can answer.

    Any sleep counts. The handler uses `_interruptible_sleep`, because a worker
    stuck in this branch has gone invisible to the hub and is therefore the
    likeliest machine in the fleet to be getting a Ctrl+C from an owner who can
    see it doing nothing — pinning `asyncio.sleep` specifically would have made
    that correct change turn the suite red.
    """
    handler = _poll_error_handler()
    sleeps = [
        n
        for n in ast.walk(handler)
        if isinstance(n, ast.Call) and "sleep" in ast.unparse(n.func)
    ]
    assert sleeps, "the poll error handler no longer sleeps before retrying"


def test_that_sleep_can_be_interrupted():
    """`_interruptible_sleep` exists because "a single `asyncio.sleep` meant the
    owner's Ctrl+C sat unanswered" — its own words, about the not-ready recheck
    twelve lines above this handler. The same argument applies here and more
    strongly."""
    handler = _poll_error_handler()
    assert "_interruptible_sleep" in ast.unparse(handler)


def test_the_poll_status_is_always_logged():
    """The literal support greps for. An earlier version logged it only when the
    failure was NOT repairable, which deleted it from exactly the cases this
    branch exists to handle."""
    handler = _poll_error_handler()
    source = ast.unparse(handler)
    assert "Poll returned %d" in source
    # Not inside an `if`: it has to happen on every path through the handler.
    top_level = "\n".join(ast.unparse(stmt) for stmt in handler.body)
    assert "Poll returned %d" in top_level


# ── the body is truncated, so where the phrase sits matters ──────────────────


def test_a_wide_capability_drift_still_repairs():
    """The failure that is backwards.

    `HubTransport.poll` keeps only the first `BODY_KEPT` bytes of a failed
    poll's body, because a misconfigured proxy can answer with an entire HTML
    page and this string is logged. The hub's refusal has one unbounded part —
    the list of slugs the row does not declare — and if that comes first, a
    worker whose row has drifted by roughly twenty-two models pushes
    `available_models` past the cut and reads its own repair instruction as
    unrepairable.

    Backwards, because the WIDE drifts are the fleet-shaped ones: a database
    restored from an old backup, a `NAL_NET_MODELS` pin removed. A one-slug
    drift would have healed itself and the incident that needs healing would
    not. The hub therefore leads with the phrase, and
    `nal-net/tests/test_poll_403_names_the_repair.py` pins that order.
    """
    slugs = ", ".join(f"'wan2.2-some-model-variant-{i}'" for i in range(60))
    body = (
        '{"detail":"Re-register with available_models to extend. '
        f"Capabilities not declared by this worker: [{slugs}].\"}}"
    )
    assert len(body) > 500, "sanity: this body has to be longer than the window"

    kept = body[:BODY_KEPT]
    assert wants_reregistration(TransportPollError(403, kept)) is True


def test_the_old_message_order_is_what_would_have_failed():
    """Not a test of our code — a demonstration that the ordering constraint is
    real, so the hub-side test guarding it is not superstition."""
    slugs = ", ".join(f"'wan2.2-some-model-variant-{i}'" for i in range(60))
    old_order = (
        f'{{"detail":"Capabilities not declared by this worker: [{slugs}]. '
        'Re-register with available_models to extend."}'
    )
    assert wants_reregistration(TransportPollError(403, old_order[:BODY_KEPT])) is False


def test_the_worker_and_the_hub_agree_on_the_window():
    """Two constants in two repositories describing one number."""
    import inspect

    from worker_agent import transport as transport_mod

    src = inspect.getsource(transport_mod.HubTransport.poll)
    assert "BODY_KEPT" in src, (
        "the poll no longer truncates through the named constant, so the hub's "
        "assertion about the size of its own message is now checking nothing"
    )
    assert BODY_KEPT == 500
