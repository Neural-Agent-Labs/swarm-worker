"""What a worker advertises has to stay true after the first minute.

`run_worker` decides `available_models` exactly once, from
`discover_runtimes()` + `registry.all_capabilities()`, and never asks again.
For nine of the runtimes that answer is a **live probe** — `enabled` is
`check_service_health(port)`, i.e. "does the engine reply on its port right
now". A snapshot of a live fact goes stale, and this one goes stale silently:

  * the engine wedges (listens, accepts, never answers — the wan2gp service
    does this; observed on the owner's own machine 06.09.2026, PID listening
    on 8050 with two CLOSE_WAIT sockets, holding no GPU, `/health` unanswered
    after 90s);
  * the agent keeps advertising `inpaint`, `t2i`, `image_segment`, `vlm` for
    the life of the process, because nothing re-probes;
  * the hub therefore sees a capable worker, so it does **not** dispatch the
    paid cloud fallback — `_run_dispatch` treats the two as mutually
    exclusive — and every such job dies on this machine with `ReadTimeout`
    instead of being served by somebody who could.

Nothing looks broken from outside. The worker heartbeats, the panel says
`online: true`, and a second runtime on a different port (Ollama serving
`qwen3`) keeps completing jobs, so the machine's own counters stay healthy.
The launcher cannot cover this either: `launcher.py` waits for `/health` once
at startup and afterwards only watches for the engine process to **exit**
(`_engine_died`). A hang is not an exit.

## Direction of the two errors is not symmetric, so neither is the policy

Withdrawing a capability we can still serve costs the owner earnings for one
interval. Keeping a capability we cannot serve costs the *user's job*, costs us
reputation (a `/fail` is the only thing that moves it down), and suppresses the
fallback that would have rescued the job. The second is worse, but it is also
the one a single blipped probe would cause, so:

  * withdrawal needs `misses` CONSECUTIVE non-answers (default 3);
  * restoration needs ONE answer.

Same asymmetry, and for the same reason, as the telemetry pressure bands.

## Positive evidence only

A probe that RAISES is not a probe that said no. `check_service_health` already
turns every network failure into a plain `False` — that is a real answer, the
engine did not reply within its timeout. But if the probe machinery itself
fails or overruns `probe_timeout`, this module leaves the counters alone and
advertises exactly what it advertised before. Same rule as `capacity_guard`:
suppression is allowed only on evidence, never on the absence of it.

## What this cannot tell apart, and why that is accepted

The engine serves its routes synchronously, so `/health` also goes unanswered
while it is genuinely busy. A probe cannot separate "wedged" from "working
hard", and nothing available here can: the wedge holds the port and accepts
connections exactly as a busy engine does.

That is survivable because of where the check runs. `refresh()` is called from
the poll loop, which this worker only reaches BETWEEN jobs -- a job it took is
executed inline, so its own long render can never trip this. What remains is
foreign load: the owner rendering from the panel for longer than
`interval * misses`. Then the capability is withdrawn and one answer later
restored, and during that window the hub pays the cloud for work this machine
could not have started promptly anyway.

Withdrawing from a busy engine costs an interval. Advertising a dead one costs
the user's job. The tolerable error is the first one, so the check is allowed to
be wrong in that direction and not the other.

There is deliberately no floor keeping at least one capability advertised.
Withdrawing everything behind a dead engine is the CORRECT outcome — that is
what lets the hub count zero capable workers and pay for the cloud instead.
Runtimes with no live probe (Ollama, ComfyUI) carry no `Watch` at all, so they
are never withdrawn and the machine keeps earning what it can still do.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from worker_agent import readiness

logger = logging.getLogger("worker-agent.liveness")

# How often to re-ask. Long enough that a worker is not hammering its own
# engine's health route, short enough that a wedge costs a few minutes of
# mis-routing rather than the life of the process. 0 or negative disables the
# re-probe entirely and restores the previous behaviour exactly.
INTERVAL_SECONDS = readiness._env_number("NAL_NET_HEALTH_INTERVAL", 60.0, float)
# Consecutive non-answers before a capability is withdrawn. Floored at 1: a 0
# here would withdraw on the first blip, which is the failure this counter
# exists to prevent.
MISSES_BEFORE_WITHDRAWAL = max(1, readiness._env_number("NAL_NET_HEALTH_MISSES", 3, int))
# A bound on the probe itself, not on the request it makes. `check_service_health`
# carries its own 3s socket timeout; this catches the case where the probe never
# comes back at all, which must not take the poll loop with it.
PROBE_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class Watch:
    """One runtime whose `enabled` came from a live answer, and how to re-ask.

    `probe` is the SAME call the runtime factory used to decide `enabled`, not
    a re-derivation of it. Two spellings of one question drift, and the drift
    would be invisible: the worker would advertise on one predicate and refuse
    work on another.
    """

    runtime_id: str
    capabilities: tuple[str, ...]
    probe: Callable[[], bool]


@dataclass
class _State:
    misses: int = 0
    withdrawn: bool = False


@dataclass
class Liveness:
    """Tracks which watched runtimes are still answering, and what that leaves.

    `base` is the fully filtered capability list the agent decided to advertise
    — after `NAL_NET_MODELS` and `NAL_NET_EXCLUDE_MODELS`. This narrows that
    list; it never widens it. A capability the owner excluded does not come
    back because an engine answered.
    """

    watches: Sequence[Watch]
    base: Sequence[str]
    interval: float = INTERVAL_SECONDS
    misses: int = MISSES_BEFORE_WITHDRAWAL
    probe_timeout: float = PROBE_TIMEOUT_SECONDS
    clock: Callable[[], float] = time.monotonic
    _state: dict[str, _State] = field(default_factory=dict, init=False)
    _last: float | None = field(default=None, init=False)
    _advertised: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._state = {w.runtime_id: _State() for w in self.watches}
        self._advertised = list(self.base)

    @property
    def enabled(self) -> bool:
        """False when there is nothing to watch, or the operator turned it off."""
        return bool(self.watches) and self.interval > 0

    @property
    def advertised(self) -> list[str]:
        return list(self._advertised)

    def withdrawn_runtimes(self) -> list[str]:
        return sorted(rid for rid, s in self._state.items() if s.withdrawn)

    def due(self, now: float | None = None) -> bool:
        if not self.enabled:
            return False
        moment = self.clock() if now is None else now
        # Not due immediately on the first call: `run_worker` probed every one
        # of these a second ago to build the list in the first place.
        if self._last is None:
            self._last = moment
            return False
        return (moment - self._last) >= self.interval

    async def refresh(self, now: float | None = None) -> bool:
        """Re-probe every watch. Returns True when the advertised set changed."""
        self._last = self.clock() if now is None else now
        for watch in self.watches:
            answered = await self._ask(watch)
            if answered is None:
                continue  # no evidence — not a miss, not an answer
            state = self._state[watch.runtime_id]
            if answered:
                state.misses = 0
                if state.withdrawn:
                    state.withdrawn = False
                    logger.info(
                        "Runtime %r is answering again — advertising %s once more",
                        watch.runtime_id,
                        list(watch.capabilities),
                    )
                continue
            state.misses += 1
            if state.withdrawn or state.misses < self.misses:
                continue
            state.withdrawn = True
            logger.warning(
                "Runtime %r has not answered %d checks in a row — no longer advertising %s. "
                "The service is up enough to hold the port but not to reply; jobs for these "
                "would fail here instead of going somewhere that can run them.",
                watch.runtime_id,
                state.misses,
                list(watch.capabilities),
            )

        fresh = self._recompute()
        if fresh == self._advertised:
            return False
        self._advertised = fresh
        return True

    async def _ask(self, watch: Watch) -> bool | None:
        """True/False is an answer; None means the probe itself did not work."""
        try:
            return bool(
                await asyncio.wait_for(asyncio.to_thread(watch.probe), timeout=self.probe_timeout)
            )
        except (TimeoutError, asyncio.TimeoutError):
            # Both names: `pyproject.toml` allows 3.10, where these differ.
            logger.debug("Health probe for %r did not return in time", watch.runtime_id)
            return None
        except Exception:  # noqa: BLE001 - a broken probe is not a dead engine
            logger.debug("Health probe for %r failed", watch.runtime_id, exc_info=True)
            return None

    def _recompute(self) -> list[str]:
        """Drop only what NOTHING still standing can serve.

        A capability offered by two runtimes survives one of them going down,
        and a capability offered by no watched runtime at all — Ollama's models
        — is never touched by any of this.
        """
        providers: dict[str, list[str]] = {}
        for watch in self.watches:
            for cap in watch.capabilities:
                providers.setdefault(cap, []).append(watch.runtime_id)
        unserved = {
            cap
            for cap, rids in providers.items()
            if all(self._state[rid].withdrawn for rid in rids)
        }
        return [cap for cap in self.base if cap not in unserved]


def watches_for(runtimes: Iterable) -> list[Watch]:
    """Build a watch per runtime that told us how to re-check it.

    A runtime with no `health` is one whose `enabled` was not a live answer, so
    there is nothing here that could go stale. Capabilities are taken from the
    `RuntimeInfo` rather than from the adapter because that is the list the
    registry actually advertised — an empty one (the runtime was already down
    at startup) yields no watch, since withdrawing nothing is not a state
    worth tracking.
    """
    watches: list[Watch] = []
    for runtime in runtimes:
        probe = getattr(runtime, "health", None)
        caps = tuple(getattr(runtime, "capabilities", ()) or ())
        if probe is None or not caps:
            continue
        watches.append(Watch(runtime_id=runtime.id, capabilities=caps, probe=probe))
    return watches
