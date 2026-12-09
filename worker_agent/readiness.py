"""Cheap local checks that answer "can this machine take a job right now?".

The worker already had two ways to communicate that it was broken, and both
were bad. It could stop polling — indistinguishable from being switched off,
and the hub responds to those two facts differently. Or it could take the job
and fail it, which costs a consumer the whole claim window, costs the watchdog
a recovery pass, and since the hub gained `note_abandoned_job` also earns the
worker suspicion. A machine with a full disk was obliged to look like a
fraudulent one in order to say its disk was full.

So: check first, and if the answer is no, say so and stop asking for work.

## What is checked, and what deliberately is not

Everything here is a **local, cheap, non-blocking** measurement. This runs
between polls, so anything that can hang has no business in it — a stuck check
is exactly the failure it is supposed to report, arriving as a hung worker
instead.

That rules out the check people ask for first: "is the model actually loadable".
Answering it means loading the model, which takes the minutes this is trying to
save. `NAL_NET_EXCLUDE_MODELS` and the capability set already narrow what the
worker advertises; readiness answers a different question, about the machine
rather than the catalogue.

## The GPU check answers only on positive evidence

The first version of this asked the runtime registry
(`registry.first_gpu_info()`) and called a zero VRAM reading "no_gpu". Both
halves of that were wrong, and a probe of a second machine found it before any
worker shipped with it.

`RuntimeInfo.gpu_info` is assigned once, inside `create_*_runtime()`. It is a
STARTUP SNAPSHOT, so it can never notice a card that disappears later — the
exact case the check claimed to cover.

Worse, it produces a false positive that silences an honest worker. A CPU-only
runtime returns an empty `GPUInfo()` deliberately — `bitnet_embed` says so in
as many words, so that it cannot answer `first_gpu_info()` with a card it never
uses — and `first_gpu_info()` falls back to the same empty value when no
enabled runtime names a card. A perfectly healthy CPU embedding worker would
have read as `no_gpu` and stopped polling, permanently, which is precisely the
failure this module's own header warns about.

So the check now takes a probe RESULT — `(cause, cards, reason)` from
`worker_agent.gpu.probe_gpu_detail`, measured now rather than at boot — and
reports a fault only for `no_cards`: nvidia-smi ran, answered, and listed
nothing. Every other cause is treated as no evidence.

That classification is structural on purpose. The first version sniffed the
reason string for "not found", so a CPU machine was recognised and everything
else — Application Control refusing the binary, a wedged driver timing out, a
stripped PATH, a driver rejecting the field list — was filed as "no_gpu" and
took an honest worker off the network permanently. The information needed to
tell those apart was already known one function away, in `gpu._query`, and
thrown away at the return. `_query` now returns it.

The caller does the probing, because `probe_gpu_detail` shells out and this
function must not block.

Free VRAM is still not checked, and cannot be cheaply: there is no free-memory
figure in what a worker keeps, and a card busy with somebody else's process
looks identical to one busy with our own job.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("worker-agent.readiness")

# Below this much free space on the output volume, a video job will fill the
# disk somewhere in the middle and fail late — after the GPU time is spent.
# Deliberately generous: the cost of refusing a job we could have run is one
# idle worker, and the cost of taking one we cannot finish is a consumer's wait
# plus a suspicion.
def _env_number(name: str, default: float, cast):
    """A documented tunable must not be able to make the worker unbootable.

    These are read at import. `float(os.getenv(...))` on a typo -- "20gb",
    "1,024", an accidental space -- raises ValueError during module import,
    which the agent cannot catch because it happens on the way in. The worker
    then fails to start, three times, and `bootguard` rolls back a build whose
    only fault was that somebody mistyped an environment variable.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw.strip())
    except (TypeError, ValueError):
        logger.warning("%s=%r is not a number — using %s", name, raw, default)
        return default


#: The floor for a worker that can be handed a job that downloads model
#: weights -- video, image, audio, anything the engine or a pipeline fetches
#: several GB for on first use.
HEAVY_MIN_FREE_GB = 20.0

#: The floor for a worker whose every advertised runtime brings no weights of
#: its own: typed decisions and LLM turns forwarded to a local server (Ollama,
#: Prism, a System One head), CPU embeddings. What such a job writes is a few
#: KB of JSON, so 20 GB withdrew a perfectly usable machine -- the whole worker,
#: from every pool -- over disk it would never have touched. Not zero: the log,
#: the diagnostics spool and the job-owner map still have to be writable.
LIGHT_MIN_FREE_GB = 2.0

#: Runtimes that download nothing when handed a job. An allowlist on purpose:
#: a runtime nobody has classified gets the generous floor, because the cost
#: of a wrong "light" is a job that fills the disk halfway through, and the
#: cost of a wrong "heavy" is an idle machine the owner can see and ask about.
#: Ollama's own models live wherever Ollama keeps them; the worker never pulls
#: one on a job's behalf, so it is light here.
LIGHT_RUNTIMES = frozenset({"ollama", "prism", "system_one", "bitnet_embed"})


def _explicit_min_free_gb() -> float | None:
    """`NAL_NET_MIN_FREE_GB` when it is set to a number, else None.

    None for unset, blank or unparseable. An unparseable value is warned about
    by `_env_number` and then treated as not set -- i.e. the floor follows what
    this worker serves, which is what the default would have been anyway.
    """
    raw = os.getenv("NAL_NET_MIN_FREE_GB")
    if raw is None or not raw.strip():
        return None
    sentinel = float("nan")
    value = _env_number("NAL_NET_MIN_FREE_GB", sentinel, float)
    return None if value != value else value  # NaN is "not a number we can use"


def disk_floor_for(runtime_ids) -> tuple[float, str]:
    """The free-space floor for a worker serving these runtimes, and why.

    Returns `(gigabytes, source)`, where `source` is `"env"` (the owner said
    so, and that always wins), `"light"` (nothing served downloads weights) or
    `"generative"` (something does, or we could not tell).

    An empty list is "could not tell", so it is the generous floor.
    """
    explicit = _explicit_min_free_gb()
    if explicit is not None:
        return explicit, "env"
    ids = [str(r) for r in runtime_ids or () if r]
    if ids and all(r in LIGHT_RUNTIMES for r in ids):
        return LIGHT_MIN_FREE_GB, "light"
    return HEAVY_MIN_FREE_GB, "generative"


def use_disk_floor_for(runtime_ids) -> float:
    """Set the floor `_check_disk` enforces from what this worker serves.

    Called once by the agent after it knows what it advertises. Module state
    rather than a parameter threaded through `check()` because `_check_disk`
    has always read `_MIN_FREE_GB`, and every test that pins the floor pins it
    there.
    """
    global _MIN_FREE_GB
    floor, source = disk_floor_for(runtime_ids)
    _MIN_FREE_GB = floor
    if source == "env":
        logger.info("Disk floor: %.1f GB free (NAL_NET_MIN_FREE_GB)", floor)
    elif source == "light":
        logger.info(
            "Disk floor: %.1f GB free -- nothing this worker serves downloads model "
            "weights (%s). Set NAL_NET_MIN_FREE_GB to override.",
            floor,
            ", ".join(sorted(set(runtime_ids))),
        )
    else:
        logger.info("Disk floor: %.1f GB free (model-downloading runtimes enabled)", floor)
    return floor


# Until the agent says what it serves, the floor is the generous one -- or the
# owner's, if they set it. A process that never calls `use_disk_floor_for`
# (the panel, a test) keeps exactly the behaviour every earlier build had.
_MIN_FREE_GB = _env_number("NAL_NET_MIN_FREE_GB", HEAVY_MIN_FREE_GB, float)

# A card reporting less installed memory than this is not a card we can use —
# in practice it means nothing answered and the field defaulted. Not a per-model
# requirement: what this worker can actually run is `available_models`, decided
# once at registration against real VRAM.
_MIN_VRAM_MB = _env_number("NAL_NET_MIN_VRAM_MB", 1024, int)


@dataclass(frozen=True)
class Readiness:
    ready: bool
    reason: str | None = None
    evidence: dict | None = None

    def payload(self) -> dict:
        return {
            "ready": self.ready,
            "reason": self.reason,
            "evidence": dict(self.evidence or {}),
        }


READY = Readiness(ready=True)


def _volumes(paths) -> list[Path]:
    """The distinct volumes behind `paths`, in the order given.

    A worker installed on C: with `NAL_WAN2GP_OUTPUT_DIR` on D: has two ways to
    run out of room and only one of them used to be measured. Deduplicating by
    anchor keeps the common case -- both on the same drive -- to a single
    `disk_usage` call.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        key = (path.anchor or str(path)).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _check_disk(paths) -> Readiness | None:
    """Free space on every volume a job needs, not just the one we install on.

    The install volume matters because model weights land there; the output
    volume matters because that is where every result has to be written. They
    are frequently different drives on a home machine, and checking only the
    first meant a full output drive was discovered by failing a job late --
    after the GPU time was spent, which is the exact cost this module exists to
    avoid.
    """
    for output_dir in _volumes(paths):
        try:
            usage = shutil.disk_usage(output_dir if output_dir.exists() else output_dir.anchor)
        except OSError as e:
            # Not being able to stat a volume we have to write to is itself
            # disqualifying.
            return Readiness(
                ready=False,
                reason="output_dir_unreachable",
                evidence={"path": str(output_dir), "error": str(e)[:200]},
            )

        free_gb = usage.free / (1024**3)
        if free_gb < _MIN_FREE_GB:
            return Readiness(
                ready=False,
                reason="disk_full",
                evidence={
                    "path": str(output_dir),
                    "free_gb": round(free_gb, 2),
                    "required_gb": _MIN_FREE_GB,
                },
            )
    return None


def _check_gpu(probe) -> Readiness | None:
    """`probe` is `(cause, cards, reason)` from `gpu.probe_gpu_detail`, or None.

    None means the caller did not measure, which is not evidence of anything.

    A card that disappears — driver crash, eGPU unplugged, another user's
    session grabbing it — is the most common way a home GPU stops being a GPU
    (`docs/HOME_GPU_FIELD_NOTES.md`). It shows up here as cause `no_cards`:
    nvidia-smi ran, exited 0, and listed nothing.

    Every other cause is deliberately NOT a fault. `no_driver` is a CPU worker,
    and saying so out loud is the difference between this check and the version
    that would have silenced every embedding worker on the network. `error` is
    the query failing — permissions, a timeout, a rejected field list — which
    says nothing at all about whether a card is present, and guessing "no_gpu"
    there is a permanent false positive on a machine that works.
    """
    if probe is None:
        return None

    cause, cards, reason = probe
    if not cards:
        if cause != "no_cards":
            return None
        return Readiness(
            ready=False,
            reason="no_gpu",
            evidence={"probe": (reason or "the driver listed no cards")[:200]},
        )

    best = max(int(getattr(c, "vram_mb", 0) or 0) for c in cards)
    if best < _MIN_VRAM_MB:
        # nvidia-smi named a card and then could not size it. It answers with a
        # bracketed sentinel (`[N/A]`, `[Insufficient Permissions]`) that
        # `probe_gpu` turns into 0, so this is a driver that is answering badly
        # rather than a small card.
        return Readiness(
            ready=False,
            reason="gpu_unreadable",
            evidence={
                "model": str(getattr(cards[0], "model", "unknown")),
                "vram_mb": best,
                "required_mb": _MIN_VRAM_MB,
            },
        )
    return None


def check(output_dirs, gpu_probe=None, *, extra_checks=()) -> Readiness:
    """Run every check and return the FIRST failure, or READY.

    First failure, not all of them, because the reason is a label an owner
    reads on `/metrics` and acts on. "disk_full" is actionable; a list of four
    simultaneous problems is a research project. If the disk is full AND the
    GPU is gone, fixing the disk surfaces the GPU on the next tick.

    Never raises: a readiness check that throws would take the worker down over
    a question about whether the worker is up.
    """
    checks = [lambda: _check_disk(output_dirs), lambda: _check_gpu(gpu_probe), *extra_checks]
    for c in checks:
        try:
            result = c()
        except Exception:
            logger.exception("readiness check raised — treating as ready")
            continue
        if result is not None and not result.ready:
            return result
    return READY


class ReadinessReporter:
    """Decides when to tell the hub, and remembers whether it worked.

    Three things this must not do. It must not post on every poll — that is a
    write to the worker row several times a minute per machine, to say nothing
    changed. It must not flap: a disk hovering at the threshold would otherwise
    alternate ready/not-ready forever, and the hub's log is where an owner is
    supposed to find out what is wrong with their machine. And it must not
    treat "I decided to say this" as "the hub heard it".

    Recovery is delayed by `recover_after` consecutive clean checks, while a
    failure is reported immediately. Asymmetric on purpose: being wrong about
    "broken" costs an idle minute, being wrong about "fixed" costs a job.

    ## Why the ANNOUNCEMENT moves on `sent`, not on `should_report`

    And why `blocked` does not. Two fields: `_local` is what this machine
    decided, `_reported` is what somebody was successfully told. The paragraph
    below is about the second.


    The state used to latch the moment the decision was made, before the POST
    was attempted. One transport blip while reporting a fault and the worker
    believed it had said "not ready" forever: it stopped polling, never retried
    the report, and the hub went on counting it as capacity and routing jobs to
    a machine that had stopped asking for them. Marking the transition only
    after a confirmed send makes an unsent report simply not a transition, so
    the next round tries again.

    ## Why a blocked worker re-posts on a timer

    `report_readiness` writes `last_heartbeat`, and that is the point of the
    whole design: a not-ready worker stays visibly ALIVE, distinguishable from
    one that is switched off. But a blocked worker stops polling, so nothing
    else refreshes the heartbeat — and after `alive_threshold_seconds` (90s in
    the hub) it decays into exactly the ambiguity the endpoint exists to
    remove, with `/metrics` showing the owner a stale heartbeat beside
    `ready=false`. Re-posting the unchanged state every `repeat_after` seconds
    keeps the row honest for the price of one write a minute.
    """

    def __init__(self, *, recover_after: int = 3, repeat_after: float = 60.0):
        # Two different questions, and conflating them turned the gate off.
        #
        # `_local` is what THIS MACHINE decided. `_reported` is what somebody
        # was successfully told. Only the second may depend on a send landing —
        # and `blocked` used to read the second, so a transport that cannot
        # report at all left it permanently False: a group-only worker (whose
        # `GroupTransport` has no `readiness` method, so `_report_readiness`
        # answers False every time) went on claiming jobs and failing every one
        # of them with a full disk. That is precisely the "a machine with a full
        # disk was obliged to look like a fraudulent one" failure this module
        # opens by describing. The same held for any hub worker whenever
        # `/readiness` answered 404, which is a live possibility during a
        # staged deploy.
        self._local: bool | None = None
        self._reported: bool | None = None
        self._clean_streak = 0
        self._recover_after = max(1, recover_after)
        self._repeat_after = max(1.0, repeat_after)
        self._pending: bool | None = None
        self._last_sent_at: float | None = None

    def should_report(self, result: Readiness, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now

        if not result.ready:
            self._clean_streak = 0
            # Immediately, and regardless of whether anyone can be told. Not
            # asking for work is a decision this machine gets to make on its own.
            self._local = False
            if self._reported is False:
                # Already announced. Re-announce only to keep the heartbeat
                # alive, since nothing else is polling while we are blocked.
                if self._last_sent_at is None or (now - self._last_sent_at) >= self._repeat_after:
                    self._pending = False
                    return True
                return False
            self._pending = False
            return True

        self._clean_streak += 1
        if self._local is not False:
            # This machine never decided it was unready (or has already come
            # back) — nothing to announce.
            #
            # Gated on the LOCAL decision, not on what landed. Round 7 split the
            # two fields precisely because a worker whose report cannot be
            # delivered still has to stop taking work, and then left the
            # recovery side reading the old field. `_reported` stays None for
            # exactly that worker — a group-only worker, whose transport has no
            # `readiness` method at all, or a hub worker during a staged deploy
            # while `/readiness` answers 404 — and `None is not False`, so the
            # branch fired on the FIRST clean check and `recover_after` was
            # skipped entirely. The delay was absent in the one configuration it
            # was written for: the machine nobody can hear.
            #
            # It also wrote `_reported = True`, recording that the hub had been
            # told something no one had ever sent.
            self._local = True
            if self._reported is not None:
                self._reported = True
            return False
        if self._clean_streak < self._recover_after:
            # Still inside the recovery delay, so still blocked locally. The
            # asymmetry is deliberate: being wrong about "broken" costs an idle
            # minute, being wrong about "fixed" costs a job.
            return False
        self._local = True
        self._pending = True
        return True

    def mark_sent(self, landed: bool, *, now: float | None = None) -> None:
        """Record the outcome of the send `should_report` asked for.

        `landed` false leaves the state untouched, so the next round asks
        again. That is the whole retry mechanism: there is no queue, because a
        readiness report is only ever worth sending for the CURRENT state.
        """
        if self._pending is None:
            return
        if landed:
            self._reported = self._pending
            self._last_sent_at = time.monotonic() if now is None else now
        self._pending = None

    @property
    def blocked(self) -> bool:
        """Whether the last decision was that this worker cannot take work.

        The LOCAL decision. Whether the hub or a group peer heard about it is a
        separate question with a separate field, and it gates the repeat
        heartbeat — not this. A worker whose report cannot land is still a
        worker that should not be claiming jobs.
        """
        return self._local is False
