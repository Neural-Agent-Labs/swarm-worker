"""What this machine reports about its own card, and how often.

The hub has always had to take a worker's word for everything: what it can
serve, whether it is ready, that a job it billed for was actually rendered. This
module is the first thing that sends a *measurement* instead of a declaration.

Three jobs, kept in one file because they are one report:

  * sample the card (`worker_agent.gpu.probe_load`, which never lies about a
    card it could not read);
  * remember which models this machine has run recently, so the hub can offer
    it work it will not have to load from disk first;
  * decide when a report is worth an HTTP round trip.

## Why residency is inferred rather than asked

Nothing in the agent knows what an engine currently holds in VRAM. Ollama could
be asked (`/api/ps`); the WanGP runtime has no equivalent, and neither does
BitNet. So residency here is an INFERENCE: a model this worker ran inside
`_RESIDENCY_TTL` is probably still loaded, because nothing else has run since.

That is weaker than PAIR's `loadedByEngine`, which reads the engine directly,
and the weakness is bounded on the only axis that matters: the hub uses this to
ORDER queues, never to decide eligibility. A wrong guess costs the model load it
was trying to avoid -- exactly the cost of not guessing at all -- and never
sends a job to a worker that cannot run it.

## Why "no reading" is not zero

`probe_load` returns `None` for a machine with no NVIDIA driver, a card that
refused the field, or a query that timed out. That is passed through as absent
rather than folded to 0, all the way to the hub, because on the far side a
measured 0% across a long render is an anti-fraud signal
(`antifraud.worked_without_the_card`). Reporting an unreadable card as idle
would accuse every honest CPU-only and Apple-silicon worker of fabricating its
output.
"""

from __future__ import annotations

import time

from worker_agent import gpu

# How long after running a model we still claim it is resident. Long enough to
# cover the gap between two turns of a conversation, short enough that a machine
# which switched tasks an hour ago is not still advertising the old model.
_RESIDENCY_TTL = 900.0
# Ceiling on how many slugs we will remember. The hub caps the list at 64; this
# is smaller because a worker that has genuinely run sixteen distinct models
# inside the TTL has certainly evicted the early ones.
_RESIDENCY_MAX = 16

# The reporting cadence. PAIR samples every two seconds on a LAN; this crosses
# somebody's domestic uplink to a hub that treats a sample as good for 90s, so
# the useful rate is "often enough that the reading is never stale", not "as
# often as it can change".
REPORT_INTERVAL_SECONDS = 30.0
# A change this large is worth a report before the interval is up. Without it, a
# card going from idle to saturated takes up to a full interval to become
# visible, which is precisely the transition the hub's back-pressure gate exists
# to see.
_SIGNIFICANT_DELTA_PCT = 25

_ran_at: dict[str, float] = {}


def reset() -> None:
    """Forget the residency table. For tests."""
    _ran_at.clear()


def note_model_ran(slug: str, *, now: float | None = None) -> None:
    """Record that this machine just ran `slug`.

    Called once per job, on the path that already knows the model. Cheap enough
    to be unconditional: a dict write against a table bounded by
    `_RESIDENCY_MAX`.
    """
    if not slug:
        return
    now = time.monotonic() if now is None else now
    _ran_at[slug] = now
    if len(_ran_at) > _RESIDENCY_MAX:
        # Drop the least recently run, which is also the one an engine would
        # have evicted first.
        oldest = min(_ran_at, key=lambda k: _ran_at[k])
        _ran_at.pop(oldest, None)


def resident_models(*, now: float | None = None) -> list[str]:
    """Models this machine has probably still got loaded, most recent first.

    Sorted rather than arbitrary so the report is stable between samples, which
    keeps the hub from writing a new value for an unchanged fact.
    """
    now = time.monotonic() if now is None else now
    live = [(at, slug) for slug, at in _ran_at.items() if now - at <= _RESIDENCY_TTL]
    live.sort(reverse=True)
    return [slug for _at, slug in live]


def build_report(*, now: float | None = None) -> dict:
    """The body of one `POST /api/workers/{id}/telemetry`.

    Omits `gpu_utilization_pct` entirely when there was nothing to read, rather
    than sending null -- the hub accepts both, and leaving the key out is the
    clearer statement of "we did not measure" for anyone reading a request log.
    """
    sample = gpu.probe_load()
    body: dict = {
        "loaded_models": resident_models(now=now),
        "sample_age_ms": sample.age_ms,
    }
    if sample.util_pct is not None:
        body["gpu_utilization_pct"] = sample.util_pct
    if sample.used_mb is not None:
        body["vram_used_mb"] = sample.used_mb
    if sample.total_mb is not None:
        body["vram_total_mb"] = sample.total_mb
    return body


class TelemetryReporter:
    """When to spend a round trip on a report.

    Shaped after `readiness.ReadinessReporter` and answering the same question
    from the other side: readiness reports on CHANGE because its value is a
    decision that rarely moves, and telemetry reports on an INTERVAL because its
    value moves constantly and none of the individual moves matter. The
    exception is the one transition the hub acts on -- idle to saturated -- so a
    large jump reports immediately rather than waiting out the interval.

    Failure is not tracked. A report that did not land is simply superseded by
    the next one thirty seconds later; retrying advisory telemetry would spend a
    domestic uplink on data whose whole design assumes it can be lost.
    """

    def __init__(self, interval: float = REPORT_INTERVAL_SECONDS) -> None:
        self._interval = interval
        self._last_at: float | None = None
        self._last_util: int | None = None

    def should_report(self, util_pct: int | None, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if self._last_at is None:
            return True
        if now - self._last_at >= self._interval:
            return True
        if util_pct is None or self._last_util is None:
            return False
        return abs(util_pct - self._last_util) >= _SIGNIFICANT_DELTA_PCT

    def mark_sent(self, util_pct: int | None, *, now: float | None = None) -> None:
        self._last_at = time.monotonic() if now is None else now
        self._last_util = util_pct


__all__ = [
    "REPORT_INTERVAL_SECONDS",
    "TelemetryReporter",
    "build_report",
    "note_model_ran",
    "reset",
    "resident_models",
]
