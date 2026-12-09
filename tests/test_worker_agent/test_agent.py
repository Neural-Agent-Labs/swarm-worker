"""Tests for worker agent — HTTP polling architecture.

build_worker_labels was removed when migrating from Hatchet SDK to HTTP polling.
Hub now handles worker matching via Redis queue + capabilities.

The request-shaping assertions that used to live here (paths, `worker_id`
params, bodies) moved to `test_transport.py` when `worker_agent.transport`
took over building the requests. What stays here is what `_hand_back` itself
still decides: which transport operation each endpoint name maps to, and that
a failure there never escapes into the poll loop.
"""
import pytest


def test_agent_module_imports():
    """Verify agent module loads without Hatchet SDK dependency."""
    from worker_agent.agent import JOB_TIMEOUT, POLL_TIMEOUT
    assert POLL_TIMEOUT > 0
    assert JOB_TIMEOUT > 0


def test_agent_run_worker_signature():
    """run_worker takes a config and an optional transport.

    `transport` must stay OPTIONAL: `__main__` calls `run_worker(cfg)` and the
    default has to remain the hub, or every existing worker install stops
    talking to anything on upgrade.
    """
    import inspect

    from worker_agent.agent import run_worker
    sig = inspect.signature(run_worker)
    assert list(sig.parameters.keys()) == ["cfg", "transport"]
    assert sig.parameters["transport"].default is None


class _RecordingTransport:
    """Records which transport operation `_hand_back` reached for."""

    def __init__(self):
        self.calls: list = []

    async def release(self, job_id, worker_id, payload):
        self.calls.append(("release", job_id, worker_id, payload))

    async def fail(self, job_id, worker_id, payload):
        self.calls.append(("fail", job_id, worker_id, payload))


class _ExplodingTransport(_RecordingTransport):
    async def fail(self, job_id, worker_id, payload):
        raise RuntimeError("hub is down")


@pytest.mark.asyncio
async def test_hand_back_release_targets_the_release_endpoint():
    """`/release` means "this job is fine, just not for me" — the hub re-queues it.

    Without this call the worker still holds the Redis claim it got at dequeue,
    so the job is neither runnable by anyone else nor terminal until the hub's
    watchdog reaps it — `stale_after_seconds` (660s) per retry.
    """
    from worker_agent.agent import _hand_back

    transport = _RecordingTransport()
    await _hand_back(
        transport,
        "worker-1",
        "job-abc",
        endpoint="release",
        payload={"reason": "nope"},
    )

    assert transport.calls == [("release", "job-abc", "worker-1", {"reason": "nope"})]


@pytest.mark.asyncio
async def test_hand_back_fail_targets_the_fail_endpoint():
    """`/fail` is terminal AND is the only thing that increments `jobs_failed`.

    The hub's watchdog re-queues and eventually terminalizes an abandoned job,
    but it never touches the worker's failure counter — so a worker that does
    not report its own failures keeps a perfect reputation no matter how much
    work it drops.
    """
    from worker_agent.agent import _hand_back

    transport = _RecordingTransport()
    await _hand_back(
        transport,
        "worker-1",
        "job-abc",
        endpoint="fail",
        payload={"error": "RuntimeError: boom"},
    )

    assert transport.calls == [
        ("fail", "job-abc", "worker-1", {"error": "RuntimeError: boom"})
    ]


@pytest.mark.asyncio
async def test_hand_back_swallows_transport_errors():
    """Best-effort by design.

    An unreachable hub here leaves the claim for the watchdog — exactly the old
    behaviour — so this call can only improve matters. Raising instead would
    escalate a transient hub blip into a crashed poll loop.
    """
    from worker_agent.agent import _hand_back

    await _hand_back(
        _ExplodingTransport(),
        "worker-1",
        "job-abc",
        endpoint="fail",
        payload={"error": "x"},
    )


@pytest.mark.asyncio
async def test_hand_back_endpoint_names_are_transport_operations():
    """`_hand_back` resolves `endpoint=` with getattr on the transport.

    That is only safe while the two endpoint names it is ever called with are
    real `Transport` operations. A rename on one side and not the other would
    otherwise degrade silently into the swallow-everything branch above — the
    worker would look fine and never report a single failure.
    """
    from worker_agent.transport import Transport

    for endpoint in ("release", "fail"):
        assert hasattr(Transport, endpoint)


def test_agent_holds_no_hub_url_of_its_own():
    """The loop must not reach past its transport.

    Every `cfg.hub_url` in the job path was a place the worker could only ever
    talk to the hub. One reference remains — constructing the default
    `HubTransport` — and that is the point of the seam.
    """
    import inspect

    from worker_agent import agent

    src = inspect.getsource(agent)
    hub_url_lines = [ln.strip() for ln in src.splitlines() if "cfg.hub_url" in ln]
    assert hub_url_lines, "sanity: the default transport still names the hub"
    assert all("HubTransport" in ln for ln in hub_url_lines), (
        "the job path should reach the hub only via transport, but found: "
        f"{[ln for ln in hub_url_lines if 'HubTransport' not in ln]}"
    )
    assert "httpx.AsyncClient(" not in src




def _progress_failure_handler():
    """The `except Exception as _prog_exc` block inside `run_worker`, parsed.

    Parsed rather than grepped: the two regressions worth catching here are a
    `logger.debug` where a `logger.warning` belongs, and an unconditional warn
    where a debounced one belongs. Both survive any substring search that is
    loose enough to keep passing through ordinary edits.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent import agent

    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.name == "_prog_exc":
            return node
    raise AssertionError("run_worker no longer handles a failing progress post")


def test_a_progress_post_that_never_lands_is_not_logged_at_debug():
    """The progress post is the ONLY liveness signal for a job in flight.

    The hub reaps on silence (`job_lease.lease_seconds`), so a run whose posts
    are all failing is a run being handed to a second GPU part-way through while
    this card keeps rendering — two machines on one job, and the consumer waits
    longer, not less. At DEBUG, against a default level of INFO, that happened
    with nothing in the log at all.
    """
    import ast

    handler = _progress_failure_handler()
    calls = {
        ast.unparse(n.func) for n in ast.walk(handler) if isinstance(n, ast.Call)
    }
    assert "logger.warning" in calls
    assert "logger.debug" not in calls


def test_the_progress_warning_is_debounced_but_the_count_is_not_lost():
    """Two failure modes, opposite directions, and the fix for one is the other.

    At a two-second progress interval, one line per failure buries a twenty-six
    minute render under eight hundred identical warnings. But warning only on
    the transition — the first shape this had — lost the far more useful fact:
    a post that fails, succeeds, fails, succeeds flapped between a warning and
    an info line every couple of seconds, and a run whose posts mostly failed
    read the same as one where a single post blipped.

    So: warn once, on the first failure, and count the rest for a single
    summary after the job. That summary is what tells the reader whether the
    hub was ever going to see this job finish.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent import agent

    handler = _progress_failure_handler()
    body = "\n".join(ast.unparse(stmt) for stmt in handler.body)
    # The warning is guarded, not unconditional.
    warns = [
        n
        for n in ast.walk(handler)
        if isinstance(n, ast.If)
        and "logger.warning" in ast.unparse(n)
    ]
    assert warns, f"the progress warning is not debounced: {body}"
    # And something is counted, so the summary has a number to report.
    assert "progress_failures" in body

    whole = textwrap.dedent(inspect.getsource(agent.run_worker))
    assert "never reached the hub" in whole, (
        "nothing summarises the failed progress posts after the job — the "
        "debounce would then be the only record, and it says 'at least one'"
    )


# ── things that must not be able to take a worker offline ────────────────────


def _agent_tree():
    import ast
    import inspect

    from worker_agent import agent

    return ast.parse(inspect.getsource(agent))


def test_every_wait_for_timeout_is_caught_under_both_names():
    """`asyncio.TimeoutError` is not the builtin before 3.11, and
    `pyproject.toml` declares `>=3.10`.

    The shipped bundle embeds 3.11 (`scripts/build-portable.*`), where the two
    are the same object, so this is latent there and live for anyone who
    `pip install -e .` on 3.10 — which the metadata invites.

    The expensive instance was the wedged-GPU guard. Missing the timeout there
    is not noisy, it is unrecoverable: `_probe_wedged` never latches, the cache
    is only written on success, so the next iteration re-probes immediately and
    leaks one executor thread that `wait_for` cannot cancel — the worker thread
    is inside `subprocess.run`'s post-kill `communicate()`. After
    `min(32, cpu_count + 4)` iterations the default executor is saturated and
    the next un-timed `to_thread` (the readiness check) never returns. The
    worker hangs before the poll and before the shutdown check, so Ctrl+C does
    nothing, and the log holds a few "GPU probe failed: " lines with an empty
    message.

    Checked structurally because on this interpreter the two names ARE the same
    object, so no runtime test can tell the versions apart.
    """
    import ast

    bad = []
    for node in ast.walk(_agent_tree()):
        if not isinstance(node, ast.ExceptHandler) or node.type is None:
            continue
        names = (
            [ast.unparse(e) for e in node.type.elts]
            if isinstance(node.type, ast.Tuple)
            else [ast.unparse(node.type)]
        )
        if "TimeoutError" in names and "asyncio.TimeoutError" not in names:
            bad.append(node.lineno)
    assert not bad, (
        f"line(s) {bad} catch only the builtin TimeoutError; on 3.10 "
        "`asyncio.wait_for` raises `asyncio.TimeoutError`, which is a different class"
    )


def test_no_documented_tunable_is_parsed_with_a_bare_cast():
    """A documented env var must not be able to make the worker unbootable.

    `int(os.environ.get(...))` on a typo — "30m", "1,800", a stray space —
    raises ValueError during module IMPORT, which the agent cannot catch
    because it happens on the way in. On a machine still on probation from a
    self-update, `bootguard` counts three failed launches, rolls the build back,
    and appends that version to `blocked`, which makes it permanently
    un-downloadable on that machine. Because somebody mistyped a variable the
    docs told them to set.

    `readiness._env_number` exists for exactly this and carries the same
    reasoning; three constants here had simply not been converted.
    """
    import ast

    bad = []
    for node in ast.walk(_agent_tree()):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in {"int", "float"} or not node.args:
            continue
        arg = ast.unparse(node.args[0])
        if "os.environ" in arg or "os.getenv" in arg:
            bad.append((node.lineno, arg))
    assert not bad, f"bare cast(s) over an environment variable: {bad}"


def test_the_tunables_survive_a_typo():
    from worker_agent import readiness

    assert readiness._env_number("NAL_NET_NOPE", 1800, int) == 1800
    import os

    os.environ["NAL_NET_NOPE"] = "30m"
    try:
        assert readiness._env_number("NAL_NET_NOPE", 1800, int) == 1800
    finally:
        del os.environ["NAL_NET_NOPE"]


def test_a_job_the_hub_had_already_finalized_is_recorded_as_a_loss():
    """The hub answers `/complete` with 200 `already_finalized` rather than 403
    when the row names this worker — and since the hub started recording the
    worker at hand-out, that now covers a worker that only ever polled.

    Read naively, `completion.get("earned", 0.0)` turns a discarded render into
    a completed job worth nothing: an odd zero on the dashboard instead of the
    loss it is, and no failure counted anywhere.

    The first version of this test asserted the string `already_finalized`
    appeared somewhere in `run_worker` and that `record_failure` appeared too —
    and `record_failure` was ALREADY there, in the generic `except` handler, so
    that half was a tautology. This body would have passed it while
    reintroducing the defect verbatim:

        _ = completion.get("already_finalized")   # evaluated, ignored
        earned = completion.get("earned", 0.0)
        dashboard.record_job(...)

    What has to hold is that the two arms are EXCLUSIVE: the loss is recorded
    when the key is truthy, and the earning is recorded only when it is not.

    Reads `_account_for` rather than `run_worker` since the accounting moved
    into its own function — which it did because sitting inside `run_worker`'s
    try meant an exception in here posted a `/fail` for a job that had just
    succeeded.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent import agent

    tree = ast.parse(textwrap.dedent(inspect.getsource(agent._account_for)))

    branch = None
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "already_finalized" in ast.unparse(node.test):
            branch = node
            break
    assert branch is not None, (
        "nothing branches on `already_finalized`, so a job the hub reaped is "
        "recorded as a completed job worth nothing"
    )

    def _calls(body):
        return {
            ast.unparse(n.func).rsplit(".", 1)[-1]
            for stmt in body
            for n in ast.walk(stmt)
            if isinstance(n, ast.Call)
        }

    taken, otherwise = _calls(branch.body), _calls(branch.orelse)
    assert "record_failure" in taken, taken
    assert "record_job" not in taken, (
        "the finalized arm still records an earning — a discarded render counted "
        "as a completed job"
    )
    assert "record_job" in otherwise, (
        f"the earning is not on the other arm ({otherwise}), so either it runs for "
        "both or it runs for neither"
    )


def test_delivering_a_job_is_outside_the_handler_that_reports_failures():
    """Nothing after a successful `complete` may reach the `/fail` branch.

    The job is delivered and, on the ordinary path, paid. An exception in the
    bookkeeping below it — a dashboard write, an odd `earned` value — used to be
    caught by the same handler that posts `/fail`, so a successful render was
    reported to the hub as a failure. On a `MultiTransport` that `/fail` also
    goes to the WRONG SOURCE: `complete` drops the ownership record on success,
    so `owner_of` misses and falls back to `sources[0]`, which `__main__.py`
    guarantees is a group. A LAN peer gets told about a hub job it never heard
    of.

    Structural, because the trigger is not: this asserts that the accounting is
    reached through its own guard, not that any particular value is safe.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent import agent

    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))

    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("_account_for")
    ]
    assert calls, "run_worker no longer calls the accounting at all"

    guarded = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Try)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func).endswith("_account_for")
            for stmt in n.body
            for c in ast.walk(stmt)
        )
        and not any(
            isinstance(c, ast.Call) and "_hand_back" in ast.unparse(c.func)
            for h in n.handlers
            for stmt in h.body
            for c in ast.walk(stmt)
        )
    ]
    assert guarded, (
        "the completion accounting is not inside a try of its own — an exception "
        "in it still posts /fail for a job that succeeded"
    )


def test_a_null_earned_does_not_raise_after_the_render_was_delivered():
    """`dict.get(k, default)` returns the STORED value when the key is present
    and null, so `completion.get("earned", 0.0)` yields None, and `None` reaches
    `earned_session += earned` as a TypeError — after the work was handed over.

    The hub does not send null today (`earned` comes from `worker_payment`), and
    that was checked rather than assumed. A proxy between us and it is not bound
    by that promise, and the cost of being wrong is a delivered job logged as a
    failure.
    """
    from unittest.mock import MagicMock

    from worker_agent import agent

    dash = MagicMock()
    runtime = MagicMock()
    runtime.id = "wan"

    agent._account_for({"earned": None}, "job-1", runtime, "flux", dash)

    (_id, _tag, earned), _kw = dash.record_job.call_args
    assert earned == 0.0
    assert isinstance(earned, float)


def test_a_reply_that_is_not_a_mapping_is_not_a_crash():
    """`HubTransport.complete` returns `resp.json()` unconditionally, so a 200
    whose body is not an object arrives here as a list or None."""
    from unittest.mock import MagicMock

    from worker_agent import agent

    runtime = MagicMock()
    runtime.id = "wan"
    for reply in (None, [], "ok"):
        dash = MagicMock()
        agent._account_for(reply, "job-1", runtime, "flux", dash)
        dash.record_job.assert_called_once()


def test_an_empty_round_cannot_cost_nothing():
    """The backstop for every transport this loop takes on trust.

    `run_worker` is paced by two things and neither applies to an empty round
    that returns instantly: a job takes the worker off the loop for a render,
    and a poll that reaches a hub blocks in the long poll. Both failure branches
    sleep. "Asked, told no, immediately" ran straight back round at whatever
    rate the transport could answer — several hundred a second for a
    `--group-only` worker on a LAN, with the bootguard file read each time and
    nothing above DEBUG to show for it.

    Read structurally rather than driven, because driving `run_worker` means
    standing up a transport, a dashboard, a bootguard and a registration to
    observe one sleep. The claim is narrow and local: the idle branch must
    consult a clock started before the poll, and it must sleep.
    """
    import ast
    import inspect
    import textwrap

    import worker_agent.agent as agent

    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))

    def _names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    idle = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "job"
            and any(isinstance(op, ast.Is) for op in test.ops)
            and any(isinstance(c, ast.Constant) and c.value is None for c in test.comparators)
        ):
            idle = node
            break

    assert idle is not None, "run_worker no longer has an `if job is None` branch"
    assert "IDLE_POLL_FLOOR" in _names(idle), (
        "the idle branch does not consult the floor, so any transport that "
        "answers instantly sets the loop rate"
    )
    sleeps = [
        n
        for n in ast.walk(idle)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_interruptible_sleep"
    ]
    assert sleeps, "the idle branch never sleeps"


def test_the_idle_floor_is_measured_from_before_the_poll():
    """Measuring after the poll returned would time nothing at all."""
    import ast
    import inspect
    import textwrap

    import worker_agent.agent as agent

    src = textwrap.dedent(inspect.getsource(agent.run_worker))
    tree = ast.parse(src)
    lines = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"poll_started", "job"}:
                    lines.setdefault(target.id, node.lineno)
    assert "poll_started" in lines, "nothing records when the poll began"
    assert lines["poll_started"] < lines["job"], (
        "the clock starts after the poll, so it measures nothing"
    )


def test_the_idle_floor_is_a_floor_and_not_the_whole_budget():
    """A transport that can honestly answer in milliseconds should not be made
    to wait out a ten-second budget for the privilege; one round a second is
    enough to keep this off a core."""
    import worker_agent.agent as agent

    assert 0 < agent.IDLE_POLL_FLOOR < agent.POLL_TIMEOUT


# ── round 9: start-up, and the waits that outlast a Ctrl+C ───────────────────


def _run_worker_tree():
    import ast
    import inspect
    import textwrap

    import worker_agent.agent as agent

    return ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))


def _first_line_of_call(tree, name):
    """Where `name(...)` is first called, or None."""
    import ast

    best = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        got = getattr(func, "id", None) or getattr(func, "attr", None)
        if got == name and (best is None or node.lineno < best):
            best = node.lineno
    return best


def test_ctrl_c_is_handled_before_the_first_network_call():
    """Registration is the very first thing this process does on the wire, on a
    machine whose owner has just started it and is watching — and it ran with
    SIGINT still at its default. The one moment a start-up is most likely to be
    interrupted was the one moment the interrupt was not a graceful shutdown."""
    tree = _run_worker_tree()
    handlers = _first_line_of_call(tree, "signal")
    register = _first_line_of_call(tree, "register")

    assert handlers is not None, "run_worker no longer installs signal handlers"
    assert register is not None, "run_worker no longer registers"
    assert handlers < register, (
        "the first registration runs before Ctrl+C means anything"
    )


def test_the_first_registration_is_bounded():
    """The asymmetry was the defect: `_reregister_after_404` has bounded its
    call since it was written, while the one at start-up had none.

    An unreachable hub fails fast and is logged. A hub that ACCEPTS the
    connection and then goes quiet — a rolling deploy, a gateway holding the
    request — parked start-up here indefinitely: before the dashboard, before
    the local API, with nothing printed since "Worker starting". Registration is
    advisory anyway; the poll loop re-registers on a 404.
    """
    import ast

    tree = _run_worker_tree()
    bounded = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "wait_for"
        and any(
            getattr(inner.func, "attr", None) == "register"
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
        )
    ]
    assert bounded, "the first registration is not inside a wait_for"


def test_the_shutdown_flag_reaches_the_transports_that_wait_on_purpose():
    """`GroupTransport._idle_out` deliberately sleeps out the rest of a poll
    budget — returning early there is a spin, not a saving — and the worker's
    shutdown is a flag rather than a cancellation. Everything else in this
    module that blocks goes through `_interruptible_sleep` for the same reason;
    the transport cannot, because the flag is a `nonlocal` owned by
    `run_worker`."""
    tree = _run_worker_tree()
    assert _first_line_of_call(tree, "_arm_shutdown") is not None


def test_arming_a_multi_transport_reaches_each_source():
    """`MultiTransport` holds `Source` records rather than transports, so a
    naive walk sets the attribute on the wrong object and the group that
    actually waits never hears about it."""
    from worker_agent.agent import _arm_shutdown

    class _Waits:
        should_stop = None

    class _Source:
        def __init__(self, transport):
            self.transport = transport

    class _Multi:
        def __init__(self, sources):
            self.sources = sources

    a, b = _Waits(), _Waits()
    _arm_shutdown(_Multi([_Source(a), _Source(b)]), lambda: True)

    assert a.should_stop is not None and a.should_stop() is True
    assert b.should_stop is not None and b.should_stop() is True


def test_arming_a_plain_transport_is_not_an_error():
    """A `HubTransport` has nothing that waits, and a test double has neither
    the attribute nor a `sources` list. Neither is a failure."""
    from worker_agent.agent import _arm_shutdown

    class _Plain:
        pass

    class _Waits:
        should_stop = None

    _arm_shutdown(_Plain(), lambda: True)  # must not raise

    single = _Waits()
    _arm_shutdown(single, lambda: True)
    assert single.should_stop is not None


def test_the_build_is_promoted_once_and_not_every_round():
    """`bootguard.promote` reads and rewrites a file on disk. After probation
    this ran on EVERY iteration for the life of the process — a poll loop is
    seconds, a worker runs for days. It returns False once there is nothing
    left to promote, so the outcome was fine; it was two file operations per
    cycle, forever, on the slowest thing the agent touches."""
    import ast

    tree = _run_worker_tree()
    guarded = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(n, ast.Name) and n.id == "promoted" for n in ast.walk(node.test)
        )
        and any(
            getattr(inner.func, "attr", None) == "promote"
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
        )
    ]
    assert guarded, "promotion is attempted without checking whether it already happened"


# ============================================================
# _adapter_metadata — billing metadata on ALL THREE completion paths
#
# `metadata["output_metrics"]` is what nal-net prices a finished job from.
# Only the file-upload branch ever built it; `result_text` and `result_url`
# posted a completion body with no `metadata` key at all, so an adapter billed
# by call or by token — the vision adapter, any future LLM one — was delivered
# for free no matter what its `result_metadata()` returned.
#
# Nothing observable objects to that. The job succeeds, the result is right,
# and a job with no metadata is indistinguishable from an adapter that has
# none. The only way to see it is to compare `consumed` counts against
# delivered jobs, which is exactly the shape of
# [[billing-outbox-must-use-deliver]].
# ============================================================


@pytest.mark.asyncio
async def test_adapter_metadata_returns_empty_when_adapter_has_no_result_metadata():
    from unittest.mock import MagicMock

    from worker_agent.agent import _adapter_metadata

    adapter = MagicMock(spec=["submit", "status", "cancel", "result_text"])
    assert await _adapter_metadata(adapter, "runtime-job-1", "job-1") == {}


@pytest.mark.asyncio
async def test_adapter_metadata_surfaces_output_metrics_verbatim():
    """A call-billed adapter's unit must arrive unchanged. `measure_output_metrics`
    honours an override it finds under this key; it can only find one that was
    fetched."""
    from unittest.mock import AsyncMock, MagicMock

    from worker_agent.agent import _adapter_metadata

    adapter = MagicMock()
    adapter.result_metadata = AsyncMock(
        return_value={"model": "molmo2-4b", "output_metrics": {"call": 1}}
    )
    got = await _adapter_metadata(adapter, "runtime-job-1", "job-1")
    assert got == {"model": "molmo2-4b", "output_metrics": {"call": 1}}


@pytest.mark.asyncio
async def test_adapter_metadata_swallows_result_metadata_errors():
    """Best-effort by design: the result itself already succeeded, and failing
    the job over its accounting would throw away work that was done."""
    from unittest.mock import AsyncMock, MagicMock

    from worker_agent.agent import _adapter_metadata

    adapter = MagicMock()
    adapter.result_metadata = AsyncMock(side_effect=RuntimeError("boom"))
    assert await _adapter_metadata(adapter, "runtime-job-1", "job-1") == {}


@pytest.mark.asyncio
async def test_adapter_metadata_none_result_becomes_empty_dict():
    from unittest.mock import AsyncMock, MagicMock

    from worker_agent.agent import _adapter_metadata

    adapter = MagicMock()
    adapter.result_metadata = AsyncMock(return_value=None)
    assert await _adapter_metadata(adapter, "runtime-job-1", "job-1") == {}


def test_every_completion_branch_fetches_adapter_metadata():
    """The regression guard the unit tests above cannot be.

    A helper that works is worth nothing if a branch does not call it, and that
    is precisely how this broke: `result_metadata()` was read in one branch out
    of three and nobody noticed for as long as the only adapters that had one
    happened to be file-based. Structural, because the omission has no runtime
    signature — the job completes either way.

    Asserts on the if/elif/else that builds `complete_body`: every branch of it
    must contain a call to `_adapter_metadata`.
    """
    import ast

    tree = _run_worker_tree()
    dispatch = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        source = ast.unparse(node)
        if "complete_body = {'result_text'" in source and "result_path" in source:
            dispatch = node
            break
    assert dispatch is not None, (
        "could not find the if/elif/else that builds complete_body; if it was "
        "restructured, restate this guard against the new shape rather than deleting it"
    )

    def _calls_helper(stmts) -> bool:
        return any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_adapter_metadata"
            for stmt in stmts
            for n in ast.walk(stmt)
        )

    branches = []
    node = dispatch
    while True:
        branches.append(node.body)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            node = node.orelse[0]
            continue
        if node.orelse:
            branches.append(node.orelse)
        break

    assert len(branches) == 3, f"expected 3 completion branches, found {len(branches)}"
    missing = [i for i, b in enumerate(branches) if not _calls_helper(b)]
    assert not missing, (
        f"completion branch(es) {missing} never call _adapter_metadata, so a job "
        "finishing that way reaches the hub with no output_metrics and is never billed"
    )
