"""A worker's capability list is a claim, and a claim has to keep being true.

`run_worker` builds `available_models` once, from `discover_runtimes()`. For
nine runtimes that answer is a LIVE probe — `check_service_health(port)` — and
a live answer read once at startup goes stale.

Observed on the owner's own machine 06.09.2026: the wan2gp engine wedged
(PID listening on 8050, two CLOSE_WAIT sockets, no GPU held, `/health`
unanswered after 90s). The agent kept advertising `inpaint`, `t2i`,
`image_segment` and `vlm` for the life of the process. A live `inpaint` submit
reached that card and died with `"error": "ReadTimeout: "` — and because the
hub could see a capable worker it never dispatched the paid cloud fallback,
which is mutually exclusive with local dispatch. The machine looked healthy
throughout: Ollama on another port kept completing `qwen3` jobs.

The launcher cannot cover this. It waits for `/health` once at startup and
afterwards only watches for the engine process to EXIT (`_engine_died`); a hang
is not an exit.

The two errors are not symmetric, so the policy is not either: withdrawing
something we could serve costs one interval of earnings, keeping something we
cannot costs the user's job AND suppresses the fallback that would have saved
it. So withdrawal needs consecutive misses and restoration needs one answer.

Controls throughout: an implementation that withdraws on the first miss, one
that never withdraws, one that treats a broken probe as a dead engine, and one
that withdraws a capability another runtime still serves each fail a test here.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import textwrap

import pytest

from runtimes.registry import RuntimeInfo, RuntimeRegistry
from worker_agent import liveness
from worker_agent.liveness import Liveness, Watch, watches_for


class _Clock:
    """An explicit clock. Real elapsed time inside a test is sub-millisecond,
    so an interval assertion against it would be true of any implementation."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _answers(*sequence):
    """A probe returning the given answers in order, then repeating the last."""
    box = list(sequence)

    def probe() -> bool:
        return box.pop(0) if len(box) > 1 else box[0]

    return probe


def _tracker(*watches, base=None, misses=3, clock=None):
    return Liveness(
        list(watches),
        list(base if base is not None else [c for w in watches for c in w.capabilities]),
        interval=60.0,
        misses=misses,
        clock=clock or _Clock(),
    )


ENGINE = ("inpaint", "image_segment")


# ── withdrawal ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_wedged_engine_stops_being_advertised():
    t = _tracker(Watch("engine", ENGINE, _answers(False)))
    assert await t.refresh() is False, "one miss is not evidence enough"
    assert await t.refresh() is False, "two is not either"
    assert await t.refresh() is True, "the third consecutive miss withdraws"
    assert t.advertised == []
    assert t.withdrawn_runtimes() == ["engine"]


@pytest.mark.asyncio
async def test_a_single_blip_withdraws_nothing():
    # The whole reason the counter exists. An implementation that withdraws on
    # the first miss passes the test above and fails this one.
    t = _tracker(Watch("engine", ENGINE, _answers(False, True, False, True)))
    for _ in range(4):
        assert await t.refresh() is False
    assert t.advertised == list(ENGINE)
    assert t.withdrawn_runtimes() == []


@pytest.mark.asyncio
async def test_the_misses_have_to_be_consecutive():
    t = _tracker(Watch("engine", ENGINE, _answers(False, False, True, False, False, False)))
    for _ in range(5):
        assert await t.refresh() is False, "the answer in the middle reset the count"
    assert await t.refresh() is True


@pytest.mark.asyncio
async def test_one_answer_brings_it_back():
    t = _tracker(Watch("engine", ENGINE, _answers(False, False, False, True)))
    for _ in range(2):
        await t.refresh()
    assert await t.refresh() is True
    assert t.advertised == []
    # Asymmetric on purpose: three to leave, one to return.
    assert await t.refresh() is True
    assert t.advertised == list(ENGINE)
    assert t.withdrawn_runtimes() == []


@pytest.mark.asyncio
async def test_a_settled_state_reports_no_change():
    t = _tracker(Watch("engine", ENGINE, _answers(False)), misses=1)
    assert await t.refresh() is True
    for _ in range(3):
        assert await t.refresh() is False, "already withdrawn is not a new change"


# ── positive evidence only ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_probe_that_raises_is_not_a_dead_engine():
    def broken():
        raise OSError("the probe itself is broken")

    t = _tracker(Watch("engine", ENGINE, broken), misses=1)
    for _ in range(5):
        assert await t.refresh() is False
    assert t.advertised == list(ENGINE), "suppression needs evidence, not its absence"


@pytest.mark.asyncio
async def test_a_probe_that_never_returns_is_not_a_dead_engine():
    import threading

    forever = threading.Event()

    def hangs():
        forever.wait()  # released in the finally below
        return True

    t = Liveness(
        [Watch("engine", ENGINE, hangs)],
        list(ENGINE),
        interval=60.0,
        misses=1,
        probe_timeout=0.05,
        clock=_Clock(),
    )
    try:
        # The point is both halves: no withdrawal, AND the caller came back.
        assert await asyncio.wait_for(t.refresh(), timeout=5) is False
        assert t.advertised == list(ENGINE)
    finally:
        forever.set()


# ── what survives ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_capability_no_watched_runtime_serves_is_never_touched():
    # `qwen3` comes from Ollama, whose `enabled` was not a live probe, so it
    # carries no watch. The machine keeps earning what it can still do — which
    # is exactly why the wedge was invisible in the first place.
    t = _tracker(
        Watch("engine", ENGINE, _answers(False)),
        base=["qwen3", "inpaint", "image_segment"],
        misses=1,
    )
    assert await t.refresh() is True
    assert t.advertised == ["qwen3"]


@pytest.mark.asyncio
async def test_a_capability_two_runtimes_serve_survives_one_of_them():
    t = _tracker(
        Watch("engine", ("image_gen", "inpaint"), _answers(False)),
        Watch("comfy", ("image_gen",), _answers(True)),
        base=["image_gen", "inpaint"],
        misses=1,
    )
    assert await t.refresh() is True
    assert t.advertised == ["image_gen"], "still served, so still advertised"


@pytest.mark.asyncio
async def test_the_advertised_order_is_the_operators_order():
    t = _tracker(
        Watch("a", ("one",), _answers(False)),
        Watch("b", ("two",), _answers(True)),
        base=["two", "one", "three"],
        misses=1,
    )
    await t.refresh()
    assert t.advertised == ["two", "three"]


@pytest.mark.asyncio
async def test_nothing_is_ever_added_back_that_the_owner_excluded():
    # `base` is the list AFTER NAL_NET_MODELS / NAL_NET_EXCLUDE_MODELS. An
    # engine answering must not resurrect a capability the owner removed.
    t = _tracker(
        Watch("engine", ("inpaint", "image_segment"), _answers(False, True)),
        base=["inpaint"],
        misses=1,
    )
    await t.refresh()
    assert t.advertised == []
    await t.refresh()
    assert t.advertised == ["inpaint"], "image_segment was excluded and stays excluded"


# ── when it runs at all ──────────────────────────────────────────────────


def test_the_first_call_is_not_due():
    # `run_worker` probed every one of these a second earlier to build the list.
    clock = _Clock()
    t = _tracker(Watch("engine", ENGINE, _answers(True)), clock=clock)
    assert t.due() is False
    clock.advance(59.0)
    assert t.due() is False
    clock.advance(1.0)
    assert t.due() is True


@pytest.mark.asyncio
async def test_the_interval_restarts_from_the_refresh():
    clock = _Clock()
    t = _tracker(Watch("engine", ENGINE, _answers(True)), clock=clock)
    t.due()
    clock.advance(60.0)
    assert t.due() is True
    await t.refresh()
    assert t.due() is False


def test_a_worker_with_nothing_to_watch_does_nothing():
    t = Liveness([], ["qwen3"], clock=_Clock())
    assert t.enabled is False
    assert t.due() is False
    assert t.advertised == ["qwen3"]


def test_the_operator_can_turn_it_off():
    t = Liveness([Watch("engine", ENGINE, _answers(False))], list(ENGINE), interval=0)
    assert t.enabled is False
    assert t.due() is False


def test_a_zero_miss_setting_cannot_withdraw_on_the_first_blip():
    assert liveness.MISSES_BEFORE_WITHDRAWAL >= 1


# ── building the watches ─────────────────────────────────────────────────


def test_only_runtimes_that_said_how_to_recheck_are_watched():
    def probe() -> bool:
        return True

    watched, unwatched, silent = (
        RuntimeInfo(id="engine", name="e", capabilities=["inpaint"], health=probe),
        RuntimeInfo(id="ollama", name="o", capabilities=["qwen3"]),
        RuntimeInfo(id="down", name="d", capabilities=[], health=probe),
    )
    got = watches_for([watched, unwatched, silent])
    assert [w.runtime_id for w in got] == ["engine"]
    assert got[0].capabilities == ("inpaint",)
    assert got[0].probe is probe, "the runtime's own predicate, not a copy of it"


# ── the wiring, in both directions ───────────────────────────────────────


RUNTIME_MODULES = (
    "ace_step",
    "enhance",
    "inpaint",
    "pose",
    "segment",
    "t2i",
    "ue_worlds",
    "vision",
    "wan2gp",
)


@pytest.mark.parametrize("name", RUNTIME_MODULES)
def test_every_live_probed_runtime_says_how_to_recheck_itself(name):
    """A runtime whose `enabled` is a live answer must carry `health`.

    Parsed, not grepped: `check_service_health` appears in the imports and in
    prose in most of these files, so a substring match is green on a factory
    that has stopped calling it.
    """
    module = importlib.import_module(f"runtimes.{name}_runtime")
    tree = ast.parse(inspect.getsource(module))
    factory = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("create_")
    )
    called = {
        n.func.id
        for n in ast.walk(factory)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    # Every one of these nine decides `enabled` from something it asked the
    # network. If that stops being true the assertion below is the wrong
    # question and this line says so.
    assert called & {"check_service_health", "is_service_running", "is_ready"}

    info_call = next(
        n
        for n in ast.walk(factory)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "RuntimeInfo"
    )
    assert "health" in {kw.arg for kw in info_call.keywords}, (
        f"runtimes/{name}_runtime.py gates `enabled` on a live probe but does not "
        "carry `health`, so nothing can re-ask it"
    )


@pytest.mark.parametrize("name", RUNTIME_MODULES)
def test_a_runtime_that_cannot_be_reached_reports_itself_unhealthy(name):
    """`health` and `enabled` are the same question, so they cannot disagree.

    Driven through the real factory with reachability forced to False: whatever
    else the factory checks, an unreachable service must produce both a
    disabled runtime and a `health()` that says no.
    """
    module = importlib.import_module(f"runtimes.{name}_runtime")
    original = module.check_service_health
    try:
        module.check_service_health = lambda *a, **k: False
        info = getattr(module, f"create_{name}_runtime")()
        assert info.enabled is False
        # Inside the patch, deliberately. Calling it after the `finally` asks
        # the REAL localhost, so the assertion passes or fails on whether this
        # developer happens to have an engine up -- which is how this test
        # first went red on a machine whose engine had come back.
        if info.health is not None:  # None means this machine has it uninstalled
            assert info.health() is False
    finally:
        module.check_service_health = original

    # What the hub is told comes from `enabled()`, so a runtime that is down
    # contributes nothing even where the factory still fills `capabilities`
    # (ace_step does; the other eight blank it). Asserted through the registry
    # because that is the path the answer actually travels.
    registry = RuntimeRegistry()
    registry.register(info)
    assert registry.all_capabilities() == []


def test_the_poll_loop_narrows_all_four_things_it_has_to():
    """The refresh block, parsed out of `run_worker`.

    Narrowing only `caps_str` would stop this worker being SENT the jobs while
    `workers.available_models` on the hub still claims it serves them — and
    that row is what decides whether the cloud fallback fires, so the job would
    sit in a queue nobody is draining. All four have to move together.
    """
    from worker_agent import agent

    tree = ast.parse(textwrap.dedent(inspect.getsource(agent.run_worker)))
    block = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Await)
        and "refresh" in ast.dump(node.test)
    )
    assigned = {
        t.id
        for n in ast.walk(block)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    subscripts = {
        t.slice.value
        for n in ast.walk(block)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
    }
    awaited = {
        node.value.func.id
        for node in ast.walk(block)
        if isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
    }
    assert {"caps", "caps_str"} <= assigned
    assert {"available_models", "text_models"} <= subscripts
    assert "_announce_capabilities" in awaited


@pytest.mark.asyncio
async def test_telling_the_hub_can_fail_without_taking_the_worker_with_it():
    """The local narrowing already protects the user's job; the announcement is
    the half that gets it served elsewhere, and it retries next interval."""
    from worker_agent import agent

    class _Refuses:
        async def register(self, registration):
            raise RuntimeError("hub is down")

    class _Hangs:
        async def register(self, registration):
            await asyncio.sleep(3600)

    assert await agent._announce_capabilities(_Refuses(), {"available_models": ["q"]}) is False
    agent._REREGISTER_TIMEOUT = 0.05
    assert await agent._announce_capabilities(_Hangs(), {"available_models": ["q"]}) is False


@pytest.mark.asyncio
async def test_a_hub_that_accepts_the_change_is_reported_as_such():
    """Negative control for the two above: an implementation that always
    returned False would pass both of them."""
    from worker_agent import agent

    sent: list[dict] = []

    class _Accepts:
        async def register(self, registration):
            sent.append(registration)
            return {"ok": True}

    payload = {"available_models": ["qwen3"], "text_models": ["qwen3"]}
    assert await agent._announce_capabilities(_Accepts(), payload) is True
    assert sent == [payload], "the hub is told the narrowed list, not a fresh one"
