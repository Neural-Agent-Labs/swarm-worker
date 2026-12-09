"""NAL NET Worker Agent — HTTP polling against Hub, multi-runtime."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import signal
import time
from typing import Any

import httpx

from app.services.video_models import nominal_vram_gb
from runtimes.registry import discover_runtimes
from worker_agent import (
    bootguard,
    content_crypto,
    diagnostics,
    drain,
    liveness,
    pool_status,
    readiness,
    telemetry,
    workspace_keys,
)
from worker_agent.config import ROOT, WORKER_DIR, WorkerConfig
from worker_agent.console import make_console_utf8
from worker_agent.dashboard import WorkerDashboard
from worker_agent.gpu import probe_gpu_detail
from worker_agent.output_metrics import measure_output_metrics
from worker_agent.runtime_adapter import TextRuntimeAdapter
from worker_agent.transport import (
    REREGISTER_TIMEOUT,
    HubTransport,
    Transport,
    TransportPollError,
    reregister_due,
    upload_to_presigned,
    wants_reregistration,
)

logger = logging.getLogger("worker-agent")

POLL_TIMEOUT = 10
# The least an empty round may cost. Backstop only — a transport that honours
# its poll budget never reaches it. See the `job is None` branch in
# `run_worker` for why a loop with no floor at all is a loop one transport bug
# away from a pegged core.
IDLE_POLL_FLOOR = 1.0
# How long a freshly installed build must stay up before it is trusted.
# Long enough to be past import errors, first-poll crashes and a panel
# that cannot bind; short enough that a machine used briefly still
# promotes rather than rolling back software that works.
PROBATION_SECONDS = 120
PROGRESS_INTERVAL = 2.0
# Per-job ceiling on the worker side. The OLD 600s was far too small: a cold
# model that has to download (flux ~12GB) or a video generation easily exceeds
# it, so the worker would kill its own job mid-run. Bumped + env-tunable, and
# video gets a much larger ceiling. The hub watchdog does NOT reap these as long
# as the worker keeps forwarding progress (it does, every PROGRESS_INTERVAL).
# Read through `readiness._env_number`, not `int(os.environ...)`. These are
# documented for owners to set by hand, and a bare cast turns a typo -- "30m",
# "1,800", a stray space -- into a ValueError during module IMPORT, which the
# agent cannot catch because it happens on the way in. On a machine still on
# probation from a self-update, `bootguard` counts three failed launches, rolls
# the build back, and adds that version to `blocked` -- permanently
# un-downloadable on that machine, because somebody mistyped an env var. The
# helper and this reasoning already existed; these three were not converted.
JOB_TIMEOUT = readiness._env_number("NAL_NET_JOB_TIMEOUT", 1800, int)  # 30 min (image / default)
VIDEO_JOB_TIMEOUT = readiness._env_number("NAL_NET_VIDEO_JOB_TIMEOUT", 5400, int)  # 90 min (video)
MUSIC_JOB_TIMEOUT = readiness._env_number("NAL_NET_MUSIC_JOB_TIMEOUT", 2400, int)  # 40 min (music)
_VIDEO_JOB_TYPES = {"video_gen", "t2v", "i2v", "a2v", "retake"}

# The ceilings above are chosen by JOB TYPE, which is the right question for
# video and the wrong one for music: a music job's type is `music_gen`, so it
# lands on the 30-minute default, and 30 minutes does not cover an ACE-Step
# 1.5-XL render that is queued behind the service's single GPU lock while the
# first job on a fresh machine also pays a cold `torch.compile` kernel build.
# Measured: a 30s track renders in 65s once warm, and the cold compile before
# it is tens of minutes.
#
# So a second question, asked of the RUNTIME, and folded into the first as a
# FLOOR rather than as an override. The difference is not academic --
# `_VIDEO_JOB_TYPES` contains "retake", and "retake" is also one of the five
# ACE-Step modes. A plain per-runtime override would take an ace_step retake
# that had correctly been given the 90-minute video ceiling and *cut* it to 40
# minutes, which is the opposite of what a per-runtime entry is for. A floor
# can only ever extend a ceiling, never shorten one, so adding a runtime here
# can never make an existing job time out sooner than it does today.
_RUNTIME_JOB_TIMEOUT_FLOORS: dict[str, int] = {"ace_step": MUSIC_JOB_TIMEOUT}


def job_timeout_for(job_type: str, runtime_id: str) -> int:
    """Seconds this worker will wait before cancelling the job and failing it.

    A free function rather than an expression at the call site, because this is
    the number the worker kills its own completed-but-slow work with, and an
    expression inlined in a 300-line loop is not something a test can reach.
    `vram_decline_reason` is factored out for the same reason.
    """
    ceiling = VIDEO_JOB_TIMEOUT if job_type in _VIDEO_JOB_TYPES else JOB_TIMEOUT
    return max(ceiling, _RUNTIME_JOB_TIMEOUT_FLOORS.get(runtime_id, 0))


# Re-registration is a repair, and a repair that runs flat out is a second
# outage: the failure it answers is very often hub-wide, so every worker on the
# network hits it in the same second. Escalating and jittered -- see
# `_reregister_if_forgotten`.
# The curve, the cap, the clamp and the timeout all live in `transport`, shared
# with `MultiTransport._reregister` -- two repair paths for one failure, and
# they had drifted into different answers about the same hazard.
#
# Only the timeout is aliased here, because `agent` is the only module that
# dereferences it (below, around the `register` call) and a test that patches it
# here therefore changes behaviour. The base, cap and clamp deliberately are NOT
# re-exported: `reregister_due` reads `transport`'s globals, so an alias would
# be inert -- patching it would change nothing while looking like it had, and
# asserting against it would be asserting a name against itself. Tests pin those
# numbers literally, where a change to them shows up as a failure.
_REREGISTER_TIMEOUT = REREGISTER_TIMEOUT
# How long a worker that has declared itself unable to work waits before
# re-checking. Long enough that a machine with a full disk is not writing to the
# hub every ten seconds; short enough that clearing the disk gets the worker back
# inside a couple of minutes.
NOT_READY_RECHECK_SECONDS = readiness._env_number("NAL_NET_NOT_READY_RECHECK", 30.0, float)


# Pool names, not workspace ids. Unencrypted traffic is routed under these and
# no key can ever exist for one, so they are excluded before any key lookup.
_UNENCRYPTED_POOLS = ("", "free", "public")


def refuses_unsealed(job_workspace: str, opened_with: str | None) -> bool:
    """Would running this job in clear be a downgrade?

    True when we hold a key for the workspace the hub says this job belongs to
    and the job nonetheless arrived with no envelope. That combination has no
    innocent reading: the owner encrypted the workspace, so either the client
    skipped the seal or something stripped it in transit.

    Kept out of the loop body so it can be tested.
    """
    if opened_with is not None:
        return False
    if job_workspace in _UNENCRYPTED_POOLS:
        return False
    return workspace_keys.key_for(job_workspace) is not None


def result_seal_key(opened_with: str | None, held_keys: dict[str, bytes]) -> bytes | None:
    """The key to seal the answer with: the one that opened the question.

    `None` means answer in clear, which is right for every unsealed job and is
    the only case in which it is right. Deriving this from the job's routing
    label instead let the hub decide whether its own copy of the result was
    readable -- relabel a sealed job "public" and the worker answered in clear
    while every other part of the exchange still looked correct.
    """
    if opened_with is None:
        return None
    psk = held_keys.get(opened_with)
    if psk is None:  # pragma: no cover - it opened the job, so it is present
        raise RuntimeError(f"key {opened_with} opened this job and then vanished")
    return psk


def vram_decline_reason(model: str, need_gb: float | None, vram_mb: int) -> str:
    """Why this card cannot take the job, or "" if it can.

    The check fails OPEN on an unknown *need*: a runtime without
    `required_vram_gb`, or a model nobody has sized, runs as it always did.

    It does not fail open on an unknown *card*. A `vram_mb` of 0 means the size
    could not be read, not that there is none -- `nvidia-smi` answers `[N/A]`
    or `[Insufficient Permissions]`, and the probe keeps such a card so the
    panel can still show it rather than claiming the machine has no GPU. Once
    that card exists, treating its falsy size as "no constraint" turns "cannot
    verify this fits" into "accept everything": the worker takes a 24 GB job,
    OOMs, and loses reputation for it. Failing is the only thing that moves
    reputation down, so an unverifiable fit declines and says why.
    """
    if need_gb is None:
        return ""
    # Card class, not usable bytes -- see video_models.nominal_vram_gb.
    have_gb = nominal_vram_gb(vram_mb)
    if need_gb <= (have_gb or 0):
        return ""
    has = f"{have_gb:.0f}GB" if have_gb else "a VRAM size that could not be read"
    return f"model '{model}' needs ~{need_gb:.0f}GB VRAM, worker GPU has {has}"


async def _hand_back(
    transport: Transport,
    worker_name: str,
    job_id: str,
    *,
    endpoint: str,
    payload: dict,
) -> None:
    """Tell the hub we are done with a job we dequeued but did not complete.

    Dequeuing writes a Redis claim naming this worker. Until that claim is
    cleared the job is neither runnable by anyone else nor terminal, so simply
    dropping it on the floor costs the consumer `watchdog.stale_after_seconds`
    (660s) per `watchdog.max_retries` (3) before the hub gives up — roughly
    half an hour of a job appearing to run while nothing is running it.

    Two endpoints, and the difference matters:
      * `/release` — "this job is fine, just not for me": the hub re-queues it
        for a capable worker, bounded by `job.max_declines`.
      * `/fail`    — "this job is bad": terminal, and it increments the
        worker's `jobs_failed`, which is the ONLY thing that moves reputation
        down. The hub's watchdog does not touch `jobs_failed`, so a worker that
        never reports its own failures keeps a perfect record no matter how
        much work it drops.

    Best-effort: a hub that is unreachable here leaves the claim for the
    watchdog, which is exactly the old behaviour — so this can only improve
    matters, never make them worse.
    """
    try:
        op = getattr(transport, endpoint)
        await op(job_id, worker_name, payload)
    except Exception as e:  # noqa: BLE001 - best-effort, see docstring
        logger.warning("Could not %s job %s on the hub: %s", endpoint, job_id, e)


# A GPU probe that never returns must not become a worker that never returns.
# `docs/HOME_GPU_FIELD_NOTES.md` §3: on a wedged driver `nvidia-smi` goes into
# an uninterruptible sleep where signals are not delivered, and "a timeout on
# starting the process does not save you". `subprocess.run(timeout=...)` is
# exactly that timeout -- worse, on expiry CPython kills the child and then
# calls `communicate()` with NO timeout, so the call that was supposed to bound
# the wait blocks forever on a process that cannot die. `asyncio.to_thread`
# does not help: the thread is stuck, and awaiting it stops the loop.
_PROBE_BUDGET_SECONDS = 20.0
# How long to trust one GPU answer. The module cache is 5s and the poll is 10s,
# so it never hit -- every poll spawned a process, which is what the docstring
# claimed it prevented.
_PROBE_TTL_SECONDS = 60.0

_probe_cache: tuple[float, tuple] | None = None
_probe_wedged = False


async def _gpu_probe() -> tuple | None:
    """The GPU half of readiness: cached, bounded, and permanently skippable.

    Returns None when we did not measure — which `readiness._check_gpu` treats
    as no evidence rather than as a missing card.

    A probe that blows the budget is assumed wedged and never retried this
    process. The alternative is leaking one stuck thread per attempt forever,
    and a driver in that state does not recover without a reboot anyway. The
    worker keeps running on its other checks; it does not silently take itself
    off the network over a question it could not ask.
    """
    global _probe_cache, _probe_wedged

    if _probe_wedged:
        return None

    now = time.monotonic()
    if _probe_cache is not None and (now - _probe_cache[0]) < _PROBE_TTL_SECONDS:
        return _probe_cache[1]

    try:
        detail = await asyncio.wait_for(
            asyncio.to_thread(probe_gpu_detail), timeout=_PROBE_BUDGET_SECONDS
        )
    except (TimeoutError, asyncio.TimeoutError):
        # Both names. `asyncio.TimeoutError` is not the builtin before 3.11 and
        # `pyproject.toml` allows 3.10, and this is the one place where missing
        # it is unrecoverable rather than noisy: the guard would not latch, the
        # cache is only written on success, so every loop iteration re-probes
        # immediately and leaks one executor thread that `wait_for` cannot
        # cancel (the thread is inside `subprocess.run`'s post-kill
        # `communicate()`). After `min(32, cpu_count + 4)` iterations the
        # default executor is saturated, and the next un-timed `to_thread` --
        # the readiness check -- never returns. The worker hangs before the poll
        # and before the shutdown check, so Ctrl+C does nothing, and the log
        # holds only a few "GPU probe failed: " lines with an empty message.
        _probe_wedged = True
        logger.warning(
            "The GPU probe did not return within %.0fs — the driver is wedged; skipping "
            "the GPU check for the rest of this run (see docs/HOME_GPU_FIELD_NOTES.md)",
            _PROBE_BUDGET_SECONDS,
        )
        return None
    except Exception as e:  # noqa: BLE001 - a probe is never worth the worker
        logger.warning("GPU probe failed: %s", e)
        return None

    _probe_cache = (now, detail)
    return detail


def _readiness_now(paths, probe) -> readiness.Readiness:
    """The owner's instruction first, then the machine's condition.

    On a thread with the rest of it: `drain.check` reads a file, and on the
    failure the disk check exists to report -- a dying drive, a dropped
    network volume -- a file read is precisely the call that hangs.
    """
    drained = drain.check()
    return drained if drained is not None else readiness.check(paths, probe)


async def _current_readiness() -> readiness.Readiness:
    """Measure this machine, now.

    Split out of the poll loop so a test can reach it. The bug this exists to
    prevent lived in exactly this line: `run_worker` binds a local named `gpu`,
    so a module-level `import gpu` was shadowed and `gpu.probe_gpu()` raised
    AttributeError on the first tick — inside the loop, where no test went. The
    pinned linter caught it; the suite could not. Hence the probe is imported
    as a FUNCTION, and hence this is a function rather than two lines inline.

    Both volumes are measured: the install directory, where model weights land,
    and `NAL_WAN2GP_OUTPUT_DIR` when it points somewhere else, which is where
    results land. On a home machine those are routinely different drives.

    The whole check runs on a thread, not just the GPU half. `Path.exists()`
    and `shutil.disk_usage()` are blocking syscalls, and on the failure this
    module is about — a dying disk, a dropped network drive, a spun-down USB
    volume — they are precisely the calls that hang.

    The GPU is measured NOW rather than read off `registry.first_gpu_info()`.
    That value is a startup snapshot, so it can never see a card that went away
    — and it is empty by design for CPU-only runtimes, which would have made
    every healthy embedding worker declare itself broken.
    """
    probe = await _gpu_probe()
    paths = [ROOT, os.environ.get("NAL_WAN2GP_OUTPUT_DIR")]
    # An owner asking for their card back is a reason not to take work, and it
    # travels the same road as a full disk on purpose: reported to the hub,
    # rendered as a reason, visible on the owner's phone. A worker that simply
    # stopped polling would be indistinguishable from one that was switched
    # off, and `readiness.py` opens by explaining why that is not good enough.
    #
    # It is asked FIRST, ahead of the machine checks, and that order is the
    # point rather than an optimisation. `readiness.check` returns the first
    # failure because the reason is a label an owner reads and acts on -- and
    # on a machine that is both low on disk and leaving at its owner's
    # request, "disk_full" is the wrong label twice over. It sends somebody to
    # clear a drive to fix a worker that is doing exactly what they told it
    # to, and it hides the one fact that explains why the card is about to go
    # quiet. A full disk is a diagnosis; a drain is a decision already taken.
    #
    # CI found this rather than review: the runner had 11.4 GB free against a
    # 20 GB floor, so every drain there reported `disk_full` and the tests
    # that asserted otherwise failed. On a developer's roomy laptop the wrong
    # order is invisible.
    return await asyncio.to_thread(_readiness_now, paths, probe)


async def _report_telemetry(
    transport: Any,
    worker_name: str,
    reporter: telemetry.TelemetryReporter,
) -> None:
    """Send one GPU sample if one is due. Never raises, never blocks the poll.

    Probing `nvidia-smi` is a subprocess spawn, so the whole thing runs in a
    thread -- the readiness path learned that the hard way, and an `async def`
    that shells out on every loop iteration is the same defect written twice.

    Failure is swallowed on purpose and at every level: the hub may be a version
    behind and have no such route, the machine may have no driver, the uplink
    may be down. None of those is a reason to interrupt a worker that is
    otherwise able to render. Telemetry is advisory on both ends -- the hub's
    readers all answer neutrally without it -- so the correct response to any
    problem here is to stop trying until the next tick.
    """
    op = getattr(transport, "telemetry", None)
    if op is None:
        return
    try:
        body = await asyncio.to_thread(telemetry.build_report)
        util = body.get("gpu_utilization_pct")
        if not reporter.should_report(util):
            return
        await op(worker_name, body)
        reporter.mark_sent(util)
    except Exception as e:  # noqa: BLE001 - a GPU sample is never worth a crash
        logger.debug("Could not report telemetry: %s", e)


async def _report_telemetry(
    transport: Any,
    worker_name: str,
    reporter: telemetry.TelemetryReporter,
) -> None:
    """Send one GPU sample if one is due. Never raises, never blocks the poll.

    Probing `nvidia-smi` is a subprocess spawn, so the whole thing runs in a
    thread -- the readiness path learned that the hard way, and an `async def`
    that shells out on every loop iteration is the same defect written twice.

    Failure is swallowed on purpose and at every level: the hub may be a version
    behind and have no such route, the machine may have no driver, the uplink
    may be down. None of those is a reason to interrupt a worker that is
    otherwise able to render. Telemetry is advisory on both ends -- the hub's
    readers all answer neutrally without it -- so the correct response to any
    problem here is to stop trying until the next tick.
    """
    op = getattr(transport, "telemetry", None)
    if op is None:
        return
    try:
        body = await asyncio.to_thread(telemetry.build_report)
        util = body.get("gpu_utilization_pct")
        if not reporter.should_report(util):
            return
        await op(worker_name, body)
        reporter.mark_sent(util)
    except Exception as e:  # noqa: BLE001 - a GPU sample is never worth a crash
        logger.debug("Could not report telemetry: %s", e)


async def _report_readiness(
    transport: Transport,
    worker_name: str,
    state: readiness.Readiness,
) -> bool:
    """Tell the peer this worker's readiness changed. Returns whether it landed.

    Optional on the transport, not part of the `Transport` protocol. Readiness
    is a statement about a shared capacity register, and a mesh peer running
    `p2p.client` has no such thing — making it required would break an
    implementation that has nothing to implement.

    Best-effort. An unreachable hub means the worker goes on believing it is
    unready and goes on not polling, which is the correct local behaviour
    regardless of whether anyone was told.
    """
    op = getattr(transport, "readiness", None)
    if op is None:
        return False
    try:
        # A transport that answers with an explicit False (MultiTransport, when
        # no source accepted) has not delivered anything, whatever the absence
        # of an exception suggests.
        if await op(worker_name, state.payload()) is False:
            logger.warning("No peer accepted the readiness report")
            return False
        logger.info(
            "Told the hub we are %s%s",
            "ready" if state.ready else "NOT ready",
            "" if state.ready else f" ({state.reason}: {state.evidence})",
        )
        return True
    except Exception as e:  # noqa: BLE001 - best-effort, see docstring
        logger.warning("Could not report readiness: %s", e)
        return False


def _arm_shutdown(transport, stopping) -> None:
    """Hand the shutdown flag to every transport that waits on purpose.

    `GroupTransport._idle_out` deliberately sleeps out the rest of a poll budget
    — returning early there is a spin, not a saving — and the worker's shutdown
    is a flag rather than a cancellation, so without this the owner's Ctrl+C
    waits for that sleep. Everything else in this module that blocks goes
    through `_interruptible_sleep` for the same reason.

    Written duck-typed and best-effort: `MultiTransport` holds `Source` objects
    rather than transports, a `HubTransport` has nothing that waits, and a test
    double has neither. None of those are errors.
    """
    targets = [transport]
    for source in getattr(transport, "sources", None) or []:
        # `getattr` rather than `s.transport`: "best-effort" in the docstring
        # above has to mean it. A `sources` attribute holding anything other
        # than `Source` objects — a test double, a future variant — would
        # otherwise raise here, at start-up, in the function whose entire job is
        # to make Ctrl+C nicer.
        inner = getattr(source, "transport", None)
        if inner is not None:
            targets.append(inner)
    for target in targets:
        if hasattr(target, "should_stop"):
            target.should_stop = stopping


async def _interruptible_sleep(seconds: float, stopping=lambda: False) -> None:
    """Sleep, but notice Ctrl+C.

    The not-ready recheck is 30s and a blocked worker spends its whole life in
    it, so a single `asyncio.sleep` meant the owner's Ctrl+C sat unanswered for
    up to half a minute on the machine most likely to be getting one — the one
    that has stopped working and is telling them so.

    `stopping` is passed in rather than read from a module global because the
    shutdown flag is a `nonlocal` owned by `run_worker`'s signal handlers.
    Reaching for it from here raised NameError on the first blocked tick.
    """
    deadline = time.monotonic() + max(0.0, seconds)
    while not stopping():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.5, remaining))


async def _announce_capabilities(transport: Transport, registration: dict) -> bool:
    """Tell the hub what this worker serves NOW. Advisory, and bounded.

    Same call and same timeout as registration itself -- `register` is
    upsert-shaped on both transports, so re-sending the payload is how a worker
    corrects its own row. Failure is swallowed deliberately: the narrowed
    `caps_str` already stops this worker taking work it cannot do, which is the
    half that protects the user's job. Getting the hub's row to agree is the
    half that gets the job served somewhere else, and it retries on the next
    interval.
    """
    try:
        await asyncio.wait_for(transport.register(registration), timeout=_REREGISTER_TIMEOUT)
    except (TimeoutError, asyncio.TimeoutError):
        logger.warning("The hub did not accept the narrowed capability list in time")
        return False
    except Exception as e:  # noqa: BLE001 - advisory, like registration itself
        logger.warning("Could not tell the hub about the capability change: %s", e)
        return False
    logger.info("Told the hub this worker now serves: %s", registration["available_models"])
    return True


async def _reregister_if_forgotten(
    transport: Transport,
    exc: TransportPollError,
    registration: dict,
    state: dict,
    *,
    now: float | None = None,
    jitter=random.random,
) -> bool:
    """The hub has no usable row for this worker. Fix it, without stampeding.

    Returns True when this was a repairable case and has been dealt with — which
    includes deliberately waiting out the backoff. The poll handler logs the
    status either way and does not branch on this: the one string support greps
    for must not disappear from the very cases this function exists to handle.
    The value is here for callers that want the distinction, and for tests, and
    an earlier docstring claimed the loop suppressed its log on a True — it does
    not, and describing a caller that does not exist is how a reader ends up
    debugging the wrong function.

    Registration happens once, before the loop. A hub that was down, or merely
    blipping, for those few seconds left the worker running, polling, and
    permanently invisible; nothing in the loop ever tried again. The symptom was
    one log line every five seconds until somebody restarted the process by
    hand. Every fresh install passes through register exactly once, so this is a
    FIRST-RUN failure, which is the worst kind to need a manual fix for. The
    transport docstring used to claim the hub "re-learns it from the first
    poll"; it does not, and never did.

    ## Why this carries its own backoff

    The poll loop sleeps 5s after a failed poll, and for a single worker that
    would be a fine retry rate. The case that decides the design is not a single
    worker: a hub-wide 404 — an empty workers table after a restore, a migration
    that dropped rows — makes EVERY worker on the network start posting
    `/register` at once, each triggering a `validate_user_auth` round trip to
    nal-users. A repair that adds load exactly when the hub is already failing
    is a second outage. So the attempts escalate 5s → 5 min, and each delay is
    multiplied by a random 0.5–1.5 so a fleet that failed together does not come
    back in lockstep.

    `state` is the caller's dict; the loop owns it so this stays a plain
    function that a test can drive with an explicit clock.

    A failure is swallowed on purpose — the loop's own sleep and this backoff
    are the retry, and raising would kill the loop over the thing meant to
    repair it. Success is only claimed when the peer actually answered: both
    real transports return None rather than raising on a rejected registration,
    so trusting the absence of an exception would log a repair that did not
    happen.
    """
    if not wants_reregistration(exc):
        return False

    clock = time.monotonic() if now is None else now
    if not reregister_due(state, now=clock, jitter=jitter):
        return True

    # The DIAGNOSIS is gated on evidence; the repair is not.
    #
    # The default hub url goes through Kong, and a route misconfiguration there
    # answers 404 with its own body. Asserting "the hub has no row for this
    # worker" on the strength of a status alone points whoever greps this line
    # at the workers table during a gateway incident — the 403 arm reads the
    # body precisely so it does not do that, and the 404 arm read nothing.
    #
    # Re-registering anyway is right: it is one bounded, backed-off request, and
    # being wrong about the cause costs nothing while refusing to repair costs a
    # worker that never comes back.
    detail = (getattr(exc, "detail", "") or "")[:200]
    if exc.status_code == 404 and "Unknown worker" not in detail:
        logger.warning(
            "Poll returned 404 and the body is not the hub's own — registering again in case "
            "the row is gone, but check the gateway route as well. Body: %s",
            detail or "<empty>",
        )
    else:
        logger.warning(
            "The hub has no usable row for this worker (poll returned %d) — registering again",
            exc.status_code,
        )
    try:
        again = await asyncio.wait_for(
            transport.register(registration), timeout=_REREGISTER_TIMEOUT
        )
    except (TimeoutError, asyncio.TimeoutError):
        # Both names, because `pyproject.toml` allows 3.10 and there
        # `asyncio.TimeoutError` is not the builtin -- a timeout would otherwise
        # fall to the generic arm below and be logged as "Re-registration
        # failed: " with an empty message. Same behaviour, useless log line, on
        # the interpreter least likely to be the one being read.
        logger.warning(
            "The hub did not answer a re-registration within %.0fs", _REREGISTER_TIMEOUT
        )
        return True
    except Exception as e:  # noqa: BLE001 - the backoff above is the retry
        logger.warning("Re-registration failed: %s", e)
        return True
    if again is None:
        logger.warning("Re-registration was not accepted — will try again later")
        return True

    # NOT `reregister_worked` here. A 200 from `register` says the hub took the
    # payload; it does not say the poll will now find the row. The backoff is
    # cleared by the first successful poll instead -- see `run_worker`.
    logger.info("Re-registered with Hub: %s", again)
    return True


async def _upload_extra_result_files(
    transport: Transport,
    worker_name: str,
    job_id: str,
    adapter,
    runtime_job_id: str,
    metadata: dict,
) -> None:
    """Upload sidecar artifacts (e.g. pose keypoints.json) next to the main
    result object (R2 key ``results/{job_id}/{filename}``).

    Runtimes opt in by exposing ``extra_result_files(runtime_job_id) ->
    list[(filename, path, content_type)]``. Each uploaded file's public URL is
    recorded under ``metadata["extra_files"][filename]`` so it rides the
    /complete payload. Failures are non-fatal — the main result already
    uploaded; we log and keep going.
    """
    if not hasattr(adapter, "extra_result_files"):
        return
    try:
        extras = await adapter.extra_result_files(runtime_job_id) or []
    except Exception as e:
        logger.warning("extra_result_files failed for %s: %s", job_id, e)
        return
    for filename, path, ctype in extras:
        try:
            info = await transport.upload_url(job_id, worker_name, filename, ctype)
            await upload_to_presigned(
                info["upload_url"], str(path), ctype, info.get("encrypt_key")
            )
            metadata.setdefault("extra_files", {})[filename] = info["result_url"]
        except Exception as e:
            logger.warning("Sidecar upload %s failed for %s: %s", filename, job_id, e)


async def _adapter_metadata(adapter, runtime_job_id: str, job_id: str) -> dict:
    """Fetch ``adapter.result_metadata()`` if the adapter exposes one.

    Shared by ALL THREE completion paths (file / result_text / result_url) so
    an adapter that computes its own ``output_metrics`` -- a token-billed LLM,
    the vision adapter's call-billed override -- is never silently dropped just
    because its job happens to finish through the text or url branch instead of
    the file-upload branch.

    Only the file-upload branch used to read ``result_metadata()`` at all. The
    other two built ``complete_body`` with no ``metadata`` key whatsoever, so
    those jobs reached the hub with nothing to meter and were delivered for
    free. Nothing observable objected: the job succeeded, the result was
    correct, and the omission looks identical to an adapter that genuinely has
    no metadata. Compare [[billing-outbox-must-use-deliver]] -- same shape, a
    billing signal that vanishes on a path nobody was looking at.
    """
    if not hasattr(adapter, "result_metadata"):
        return {}
    try:
        return await adapter.result_metadata(runtime_job_id) or {}
    except Exception as e:
        logger.warning("result_metadata failed for %s: %s", job_id, e)
        return {}


#: Matches the hub's `JobProgress.partial_text` bound. Past it the tick is
#: sent WITHOUT the text rather than with a truncated answer: a partial that
#: is silently cut mid-word reads to the user as the model stopping, and the
#: whole text still arrives through `/complete`, which has no such cap.
_MAX_PARTIAL_TEXT = 32_000


async def _partial_text(
    adapter, runtime_job_id: str, seal_with: bytes | None = None
) -> str | None:
    """The answer so far, for an adapter that streams one.

    Returns None whenever there is nothing to say — no such adapter, no text
    yet, or too much of it — and the caller then omits the field entirely.
    That distinction is load-bearing on the hub: a tick with no `partial_text`
    leaves the stored text alone, while an empty string would blank out words
    the user has already been shown.

    Failure is never worth reporting: this rides on the progress tick, whose
    real job is liveness. An adapter that raises here would turn "the preview
    is a second behind" into "the hub thinks this render died".

    `seal_with` is the key the final answer will be sealed under. The preview
    is the same words, earlier, so it is sealed the same way -- it used to go
    out in the clear on every tick of an encrypted job, the last tick carrying
    the whole answer, while `/complete` carefully sealed the copy that arrived
    a second later. The cap is applied to what is SENT: a sealed preview that
    no longer fits is omitted, not cut.
    """
    if not hasattr(adapter, "result_text"):
        return None
    try:
        text = await adapter.result_text(runtime_job_id)
    except Exception:  # noqa: BLE001 - a preview is never worth failing a tick
        return None
    if not text:
        return None
    if seal_with is not None:
        text = content_crypto.seal_text(text, seal_with, content_crypto.AAD_RESULT)
    if len(text) > _MAX_PARTIAL_TEXT:
        return None
    return text


def _pool_label(key: str, name: str = "") -> str:
    """How a source is named to its owner, in the console and the panel."""
    if key == pool_status.PAID_HUB:
        return "NAL NET"
    if key == pool_status.FREE_POOL:
        return "NAL NET free pool"
    if key.startswith("group:"):
        shown = name[len("group:"):] if name.startswith("group:") else name
        return f"group {shown or key[len('group:'):][:8]}"
    return name or key


def _pool_sources(transport: Any, cfg: WorkerConfig) -> list[tuple[str, str]]:
    """`(key, label)` for every source this transport polls.

    The keys are the ones `__main__` gives a `MultiTransport` source, so the
    panel can find a pool's line whether one source is served or several. A
    lone transport has no key of its own, so it is worked out: a group
    transport has a gid; a hub transport is the free pool iff it points where
    the free pool is configured.
    """
    sources = getattr(transport, "sources", None)
    if sources is not None:
        return [(s.key, _pool_label(s.key, s.name)) for s in sources]
    gid = getattr(transport, "gid", None)
    if gid:
        name = getattr(transport, "group_name", "") or ""
        return [(f"group:{gid}", _pool_label(f"group:{gid}", f"group:{name}" if name else ""))]
    base = str(getattr(transport, "base_url", "") or "").rstrip("/")
    free = str(getattr(cfg, "free_pool_url", "") or "").rstrip("/")
    if base and free and base == free:
        return [(pool_status.FREE_POOL, _pool_label(pool_status.FREE_POOL))]
    return [(pool_status.PAID_HUB, _pool_label(pool_status.PAID_HUB))]


def _served_runtime_ids(enabled: list, caps: list[str]) -> list[str]:
    """The runtimes behind what this worker advertises.

    A runtime whose every capability was filtered away (NAL_NET_MODELS,
    NAL_NET_EXCLUDE_MODELS) is not handed jobs, so it does not decide the disk
    floor. When nothing is advertised at all, every enabled runtime counts --
    "we could not tell" takes the generous floor.
    """
    wanted = set(caps)
    served = [r.id for r in enabled if wanted & set(r.capabilities or ())]
    return served or [r.id for r in enabled]


def default_worker_name(user_id: int, gpu_model: str) -> str:
    """`nal-worker-{user_id}-{gpu}`, unchanged for a logged-in worker.

    A worker serving the free pool on a pool key alone has no NAL account, so
    `user_id` is 0 -- and every such machine with the same card would register
    as the same `nal-worker-0-...`, the second one refused as "not owned by
    you". The machine id stands in for the account there, and only there, so
    no existing worker is renamed.
    """
    from worker_agent.config import machine_id

    who = str(user_id) if user_id else machine_id()
    return f"nal-worker-{who}-{gpu_model.replace(' ', '-').lower()}"


def _account_for(
    completion: object,
    job_id: str,
    runtime_info: Any,
    model: str,
    dashboard: Any,
) -> None:
    """Record what the hub said about a job that has already been delivered.

    Lifted out of `run_worker` so that a failure in the accounting cannot be
    mistaken for a failure of the render — see the call site for what that
    mistake cost.
    """
    reply = completion if isinstance(completion, dict) else {}
    if reply.get("already_finalized"):
        # The hub had already terminalized this job -- reaped, or failed by
        # another route -- so the render is not going to be delivered or paid
        # for. It answers 200 rather than 403 because the row names this worker
        # (the hub records the worker at hand-out), and 200 with `earned` absent
        # would otherwise be recorded here as a completed job worth nothing: the
        # loss would show up as an odd zero on the dashboard rather than as the
        # failure it is.
        #
        # Not "unpaid", although today it always is. The hub sends this same
        # shape for two different things: the watchdog finalized the job while
        # we were running it (unpaid), and "your own earlier /complete already
        # won" (paid). The second is unreachable right now because nothing
        # retries `complete` -- and adding a retry is the obvious next fix for
        # the gateway timeout that motivated this branch, at which point a paid
        # render would start being logged as a loss. Report the fact, not the
        # inference.
        logger.warning(
            "Job %s came back already finalized — this hub run is not paying for "
            "it. Almost always the hub reaped the job while it was still "
            "rendering; check the hub's watchdog log for this id.",
            job_id,
        )
        dashboard.record_failure(job_id, "hub had already finalized it")
    else:
        # `or 0.0`, not a default. `dict.get(k, default)` returns the STORED
        # value when the key is present and null, so a null `earned` would reach
        # `record_job` as None and raise inside `earned_session += earned` --
        # after the render was delivered. The hub does not send null; a proxy
        # between us and it is not bound by that promise.
        earned = float(reply.get("earned") or 0.0)
        dashboard.record_job(job_id, f"{runtime_info.id}:{model}", earned)
    dashboard.print_dashboard()


async def run_worker(cfg: WorkerConfig, transport: Transport | None = None) -> None:
    """Main worker loop with multi-runtime support.

    `transport` defaults to `HubTransport(cfg.hub_url, cfg.api_key)` — today's
    behaviour, and the only thing `__main__` passes. It is a parameter so a
    group/mesh transport can be handed in without touching this loop, and so
    tests can drive the loop without a network.
    """

    # Idempotent, and here as well as in `__main__` because `run_worker` is
    # importable: the end-to-end proof in this repo drives it directly, hit a
    # cp1251 stdout, and the worker died in `print_dashboard` two lines before
    # its first poll -- registered, local API up, silent.
    make_console_utf8()

    # Discover and initialize all runtimes. `start_services=True` here and
    # nowhere else: this is the one process that will be handed jobs, so it is
    # the one that may spend a GPU on standing a service up. The panel and the
    # launcher's status screen call the same function to ask what this machine
    # *could* do, and must not start anything by asking.
    registry = discover_runtimes(start_services=True)
    enabled = registry.enabled()

    if not enabled:
        logger.error("No runtimes available. Install at least one (wan2gp or ollama).")
        return

    logger.info("Enabled runtimes: %s", [r.id for r in enabled])

    gpu = registry.first_gpu_info()
    caps = registry.all_capabilities()
    # Kept beside `caps` and narrowed by the same two filters below, so a
    # specialized or RAM-gated worker cannot end up claiming a text model it
    # has just stopped advertising.
    text_caps = registry.text_capabilities()

    # Worker specialization (NAL_NET_MODELS): pin this worker to a fixed set of
    # models so it advertises/polls ONLY those. With a single model the engine
    # never has to evict+reload it (model-affinity keeps it warm in VRAM) — no
    # swapping "like gloves" on every job. We intersect with what the runtimes
    # can actually serve so a typo / VRAM-unfit alias doesn't make the worker
    # poll a queue it cannot run; if nothing matches we keep the full set and warn.
    pinned = [m.strip() for m in os.environ.get("NAL_NET_MODELS", "").split(",") if m.strip()]
    if pinned:
        servable = [m for m in pinned if m in caps]
        if servable:
            if len(servable) < len(pinned):
                logger.warning(
                    "NAL_NET_MODELS: ignoring un-servable %s; pinning to %s",
                    [m for m in pinned if m not in caps],
                    servable,
                )
            caps = servable
            logger.info("Specialized worker — serving ONLY: %s", caps)
        else:
            logger.warning(
                "NAL_NET_MODELS=%s but none are servable by this worker's runtimes "
                "(available: %s) — ignoring, serving all.",
                pinned,
                registry.all_capabilities(),
            )

    # W5 (#9): a soft RAM gate. The panel works out which catalogued models want
    # more system RAM than this machine has and passes them here; the hub is not
    # involved and never refuses a worker. Subtractive on purpose, unlike
    # NAL_NET_MODELS above: pinning an explicit list would also drop every
    # capability the catalog has not caught up with yet.
    excluded = {
        m.strip() for m in os.environ.get("NAL_NET_EXCLUDE_MODELS", "").split(",") if m.strip()
    }
    if excluded:
        kept = [c for c in caps if c not in excluded]
        if kept:
            if len(kept) != len(caps):
                logger.info(
                    "Not advertising %s — this machine is under the RAM they want. "
                    "Serving: %s",
                    sorted(set(caps) - set(kept)),
                    kept,
                )
            caps = kept
        else:
            # Excluding everything would take the worker off the network
            # entirely, which is worse than a slow render.
            logger.warning(
                "NAL_NET_EXCLUDE_MODELS would remove every capability (%s) — ignoring it.",
                sorted(excluded),
            )

    worker_name = (
        os.environ.get("NAL_NET_WORKER_NAME")
        or cfg.worker_name
        or default_worker_name(cfg.user_id, gpu.model)
    )

    dashboard = WorkerDashboard(
        gpu_model=gpu.model,
        vram_mb=gpu.vram_mb,
        email=cfg.email,
        loaded_model=", ".join(r.id for r in enabled),
    )

    if not caps:
        # A worker with nothing to offer still registers and still polls -- it
        # simply never matches a queue. That is the correct behaviour and a
        # terrible thing to watch: from the outside it is indistinguishable
        # from a worker that is merely idle, which is exactly the confusion the
        # honest-capability rule was meant to end. The usual cause is a fresh
        # install with no weights fetched yet, or a model whose text encoder is
        # missing -- `runtimes/wan2gp_runtime.py` drops an alias whose file
        # list (`engine-model-files.json`) is not fully present, rather than
        # winning a job it would spend the whole timeout downloading for.
        logger.error(
            "This worker is advertising NOTHING, so it will never be given a job. "
            "No runtime reported a model whose weights are all on disk. Fetch one "
            "from the panel (Models -> Download, or POST /api/models/download with "
            '{"model_id": "required"}) -- and note that a model is not complete '
            "without its text encoder, which is several GB on its own."
        )

    logger.info("Starting NAL NET worker: gpu=%s, vram=%dMB, caps=%s", gpu.model, gpu.vram_mb, caps)

    # The disk floor follows what this worker is handed, not a flat 20 GB: a
    # machine serving only decisions and LLM turns through a local server
    # downloads nothing, and was being withdrawn from every pool over space
    # it would never use. An explicit NAL_NET_MIN_FREE_GB still wins.
    disk_floor = readiness.use_disk_floor_for(_served_runtime_ids(enabled, caps))

    # Everything that leaves this machine goes through `transport`. Swapping the
    # implementation is how the worker joins a P2P group instead of the hub --
    # the loop below does not know or care which it is holding.
    if transport is None:
        transport = HubTransport(cfg.hub_url, cfg.api_key)
        owns_transport = True
    else:
        owns_transport = False

    # What each pool is actually doing, for the panel and the console. See
    # `worker_agent/pool_status.py`. Declared now, so a panel looking at a
    # worker that is still registering sees "starting" rather than nothing.
    board = pool_status.PoolBoard(worker_id=worker_name)
    board.disk_floor_gb = disk_floor
    pool_keys = _pool_sources(transport, cfg)
    for key, label in pool_keys:
        board.declare(key, label)
    single_key = pool_keys[0][0] if len(pool_keys) == 1 else None
    if getattr(transport, "sources", None) is not None:
        transport.board = board

    # Kept, because registration is not necessarily a one-time event: see the
    # 404 branch in the poll loop. The retry has to send the IDENTICAL payload,
    # so there is one copy of it.
    registration = {
        "worker_name": worker_name,
        "gpu_model": gpu.model,
        "vram_mb": gpu.vram_mb,
        "available_models": caps,
        # Which of those answer text. Always a subset of what is advertised --
        # intersected rather than passed through, because both filters above
        # can remove a capability after `text_capabilities()` was read, and a
        # worker that claims to serve a model it is no longer advertising sends
        # every chat turn into a dispatch timeout.
        "text_models": [m for m in text_caps if m in caps],
        "loaded_model": enabled[0].id if enabled else "",
        "pricing_class": cfg.pricing_class,
    }
    # Owned here rather than inside the helper so the helper stays a plain
    # function a test can drive with an explicit clock, and so the backoff is
    # per worker process rather than per module.
    reregister_state: dict = {}

    # Handlers FIRST, before anything that can block. Registration is the very
    # first network call this process makes, on a machine whose owner has just
    # started it and is watching, and until now it ran with SIGINT still at its
    # default — so the one moment a start-up is most likely to be interrupted
    # was the one moment the interrupt was not a graceful shutdown.
    _shutdown = False

    def _handle_shutdown(signum, frame):
        nonlocal _shutdown
        _shutdown = True
        logger.info("Shutdown requested, finishing current job...")

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_shutdown)

    board_task = asyncio.create_task(board.run(lambda: _shutdown))

    # The transports that block on purpose need a way to notice. `_shutdown` is
    # a `nonlocal` owned here, so handing it over is the only way it can travel.
    _arm_shutdown(transport, lambda: _shutdown)

    try:
        # Bounded, like the re-registration in `_reregister_after_404` already
        # is. The asymmetry was the whole defect: an unreachable hub fails fast
        # and is logged, but a hub that ACCEPTS the connection and then goes
        # quiet — a rolling deploy, a gateway holding the request — parked
        # start-up here indefinitely, before the dashboard, before the local
        # API, with nothing printed since "Worker starting". Registration is
        # advisory anyway: the poll loop re-registers on a 404, so beginning
        # without it costs one cycle.
        registered = await asyncio.wait_for(
            transport.register(registration), timeout=_REREGISTER_TIMEOUT
        )
        if registered is not None:
            logger.info("Registered with Hub: %s", registered)
    except (TimeoutError, asyncio.TimeoutError):
        # Both names: `pyproject.toml` allows 3.10, where `asyncio.TimeoutError`
        # is not the builtin. Same reasoning as `_reregister_after_404`.
        logger.warning(
            "Registration did not complete within %.0fs — starting anyway; the poll "
            "loop registers again if the hub has no row for this worker",
            _REREGISTER_TIMEOUT,
        )
    except Exception as e:
        logger.warning("Hub registration failed: %s", e)

    # The owner's own devices form a private group without anyone pasting an
    # invite. `getattr` rather than a protocol method: a group transport has
    # no account to have a personal group under. Bounded and advisory for
    # the same reasons as registration above.
    ensure_mine = getattr(transport, "ensure_personal_workspace", None)
    if ensure_mine is not None:
        try:
            mine = await asyncio.wait_for(ensure_mine(), timeout=_REREGISTER_TIMEOUT)
            if mine is not None:
                logger.info(
                    "Serving the owner's personal group %r (%s)",
                    mine.get("name"),
                    mine.get("id"),
                )
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning("Personal group check did not complete — continuing without it")
        except Exception as e:  # noqa: BLE001 - advisory, like registration
            logger.warning("Personal group check failed: %s", e)

    # Start local discovery API for frontends
    from worker_agent.local_api import start_local_api

    runtime_info_list = [
        {
            "id": r.id,
            "name": r.name,
            "category": r.category,
            "capabilities": r.capabilities,
            # Carried so `/capabilities` can name a real OpenAI endpoint for a
            # local agent instead of leaving every client to hardcode one.
            "base_url": getattr(r.adapter, "base_url", "") if r.adapter else "",
        }
        for r in enabled
    ]
    asyncio.create_task(start_local_api(caps, runtime_info_list))

    dashboard.print_dashboard()
    logger.info("Worker ready, polling for jobs...")

    caps_str = ",".join(caps)

    # Everything above ran ONCE. For nine of these runtimes `enabled` was a live
    # probe against a port, and a live fact read once at startup goes stale --
    # silently, because a wedged engine still holds its port and a second
    # runtime on another port keeps the worker looking healthy. See
    # `worker_agent/liveness.py` for the failure this closes.
    tracker = liveness.Liveness(liveness.watches_for(enabled), caps)
    if tracker.enabled:
        logger.info(
            "Re-checking %s every %.0fs; %d misses in a row withdraws one.",
            [w.runtime_id for w in tracker.watches],
            tracker.interval,
            tracker.misses,
        )

    # A freshly updated build is on probation until something says it works,
    # and this loop is the only thing on the machine that can. The bar is
    # deliberately low and deliberately offline: up for PROBATION_SECONDS with
    # one poll round behind it and no unhandled exception. Requiring a
    # *successful* poll would mean a group-only machine with a quiet group
    # rolls back working software for having nothing to do.
    started_at = time.monotonic()
    promoted = False
    reporter = readiness.ReadinessReporter()
    telemetry_reporter = telemetry.TelemetryReporter()
    # On disk, beside config.json and version.json, because the failures worth
    # reading are the ones that took the process down with them.
    spool = diagnostics.Spool(WORKER_DIR / "diagnostics.jsonl")

    while not _shutdown:
        try:
            # Every round starts with nothing in hand: each path that handled a
            # job -- done, failed, released, declined -- came back round here.
            board.job_done()

            # Before asking for work, decide whether we could do it. A worker
            # that polls with a full disk takes the job, fails it late, and now
            # also earns suspicion for it on the hub -- so "check, then ask" is
            # cheaper for everyone than "ask, then discover".
            #
            state = await _current_readiness()
            board.set_readiness(state.ready, state.reason, state.evidence)
            if reporter.should_report(state):
                reporter.mark_sent(await _report_readiness(transport, worker_name, state))

            # Deliberately above the not-ready branch below, which `continue`s.
            # A worker that has stopped asking for work is exactly the one whose
            # card an owner wants to see: "not ready, disk full, GPU at 0%" is a
            # diagnosis, and it was the state that reported nothing at all.
            await _report_telemetry(transport, worker_name, telemetry_reporter)

            # Drained here, on the poll loop, rather than at the moment of the
            # failure. Two reasons, and the second is the real one:
            #
            #  * the failure path already has a job to hand back and a hub that
            #    may be the thing that broke, and one more round trip there
            #    delays the `/fail` that clears the claim;
            #  * a worker whose crash was bad enough to restart the process has
            #    a spooled report and no failure path left to run. This runs on
            #    the next poll of the next start, which is the only place that
            #    still exists.
            #
            # Deletes only what the hub says it stored; anything else waits.
            await diagnostics.drain(transport, worker_name, spool)

            # A completed readiness round is the evidence, and it is LOCAL on
            # purpose. This used to require the report to have LANDED, which
            # made promotion depend on a reachable hub -- so a p2p or
            # group-only worker (whose transport has no `readiness` at all, and
            # therefore never "sends") could run perfectly for hours and never
            # promote. `bootguard` counts LAUNCHES, not failures: three starts
            # later it restores the previous version and blacklists the current
            # one permanently, on a machine where nothing was ever wrong.
            #
            # Checked here rather than after the poll so that a worker sitting
            # in the not-ready branch still promotes: a full disk is a reason to
            # stop asking for work, not a reason to roll back the software.
            if not promoted and (time.monotonic() - started_at) > PROBATION_SECONDS:
                # Once. `promote` reads and rewrites a file on disk, and after
                # probation this ran on EVERY iteration for the life of the
                # process — a poll loop is seconds, a worker runs for days. It
                # returns False once there is nothing left to promote, so
                # nothing was wrong with the outcome; it was two file operations
                # per cycle, forever, on the slowest thing the agent touches.
                promoted = True
                if bootguard.promote("worker ran for two minutes and polled"):
                    logger.info("This version is now the one to roll back to.")

            if reporter.blocked:
                logger.warning(
                    "Not asking for work: %s%s",
                    state.reason or "unspecified",
                    f" ({state.evidence})" if state.evidence else "",
                )
                dashboard.not_ready_reason = state.reason or "unspecified"
                dashboard.not_ready_detail = ", ".join(
                    f"{k}={v}" for k, v in sorted((state.evidence or {}).items())
                )
                dashboard.print_dashboard()

                # The cold shutdown lands HERE, and the position is the whole
                # design. This is the top of the poll loop, so nothing is
                # rendering: a job that was running when the owner pressed the
                # button has already been finished, accounted for and handed
                # back. And it is after the readiness report above, so the hub
                # has been told this machine is not taking work BEFORE it stops
                # answering -- which is the difference between a worker that
                # left and a worker that vanished mid-claim.
                #
                # The flag is cleared by the process that honours it, not by
                # the one that set it. A `stop` left on disk would drain the
                # worker again on the next start, with the panel showing
                # "running" and the machine never asking for a job.
                if drain.requested() == drain.MODE_STOP:
                    logger.info("Cold shutdown: nothing left running, exiting.")
                    drain.clear()
                    break

                await _interruptible_sleep(NOT_READY_RECHECK_SECONDS, lambda: _shutdown)
                continue

            # Asked here, against the poll it is about to answer for: this
            # string IS the claim "give me work of these kinds", and it must not
            # outlive the engine that backs it.
            if tracker.due():
                if await tracker.refresh():
                    caps = tracker.advertised
                    caps_str = ",".join(caps)
                    registration["available_models"] = caps
                    registration["text_models"] = [m for m in text_caps if m in caps]
                    dashboard.not_ready_detail = ""
                    # Told to the hub as well as used locally. Narrowing only the
                    # poll string would stop this worker being SENT those jobs
                    # while `workers.available_models` still says it serves them
                    # -- and that row is what decides whether the paid cloud
                    # fallback fires, so the jobs would queue for a machine that
                    # has stopped asking. Advisory, like every other call here:
                    # a hub that does not answer changes nothing locally.
                    await _announce_capabilities(transport, registration)

            poll_started = time.monotonic()
            try:
                job = await transport.poll(worker_name, caps_str, POLL_TIMEOUT)
            except TransportPollError as e:
                if single_key is not None:
                    outcome, status = pool_status.classify_error(e)
                    board.polled(single_key, outcome, detail=e.detail, status_code=status)
                # The status is logged whatever happens next. An earlier version
                # only logged it when the failure was NOT repairable, which
                # deleted the one string support greps for from exactly the
                # cases this branch exists to handle -- and in the compound case
                # (poll 404 *and* register failing too) the log then never named
                # the poll status at all.
                logger.warning("Poll returned %d, retrying in 5s...", e.status_code)
                await _reregister_if_forgotten(transport, e, registration, reregister_state)
                # Interruptible, like the not-ready recheck above. A worker
                # sitting in this branch is one that has gone invisible to the
                # hub -- which makes it the likeliest machine in the fleet to be
                # getting a Ctrl+C from an owner who can see it is doing nothing.
                await _interruptible_sleep(5, lambda: _shutdown)
                continue

            # The poll worked, so whatever was wrong with this worker's row is
            # over. This -- not a 200 from `register` -- is the evidence that
            # clears the re-registration backoff. `.clear()` rather than
            # `reregister_worked`, which writes zeros: an empty dict is the same
            # state a fresh process starts in, and this runs on every successful
            # poll.
            if reregister_state:
                reregister_state.clear()

            dashboard.not_ready_reason = ""
            dashboard.not_ready_detail = ""

            if job is None:
                if single_key is not None:
                    # `MultiTransport` records each of its sources itself; a lone
                    # transport answering "nothing" is this one's outcome. A
                    # group with nobody home returns None too, and says so.
                    reached = getattr(transport, "reached_a_peer", None)
                    try:
                        home = reached() if reached is not None else True
                    except Exception:  # noqa: BLE001 - a diagnostic, never a failure
                        home = True
                    board.polled(single_key, pool_status.WAITING if home else pool_status.NO_PEERS)
                dashboard.print_dashboard()
                # Nothing else here paces this loop. A poll that finds work
                # leaves it for a render, a poll that reaches a hub blocks in
                # the long poll, and the two failure branches above sleep — but
                # "asked, told no, instantly" runs straight back round with no
                # cost at all. Every transport is supposed to spend its budget
                # rather than answer early, and each one is a separate promise
                # this loop takes on trust; a `--group-only` worker on a LAN
                # already broke it once, at several hundred iterations a second,
                # with nothing above DEBUG to say so.
                #
                # A floor rather than the full budget, because a transport that
                # can honestly answer "no work" in milliseconds should not be
                # made to wait ten seconds for the privilege. One round a second
                # is enough to keep this off a core and out of the bootguard
                # file, and it costs a busy worker nothing: a transport that
                # spends its budget never reaches the sleep.
                idle_for = time.monotonic() - poll_started
                if idle_for < IDLE_POLL_FLOOR:
                    await _interruptible_sleep(IDLE_POLL_FLOOR - idle_for, lambda: _shutdown)
                continue

            job_id = job["job_id"]
            job_type = job.get("job_type", "")
            key_of = getattr(transport, "source_key_of", None)
            board.job_started(
                job_id,
                (key_of(str(job_id)) if key_of is not None else None) or single_key or "unknown",
            )
            model = job.get("model", job_type)
            params = job.get("params", {})

            # An encrypted workspace's content is sealed under a key the hub
            # never had, so this is the first point in the whole path where the
            # prompt exists in the clear. Unsealed params pass through
            # untouched — the public pool is not encrypted and never will be.
            held_keys = workspace_keys.all_keys()
            opened_with: str | None = None
            try:
                params, opened_with = content_crypto.open_params_with_key(params, held_keys)
            except content_crypto.ContentKeyUnavailable as exc:
                # /release, not /fail: the job is fine and another member of
                # that workspace can run it. This worker has been rotated out,
                # or was never in it. Failing would cost reputation for
                # correctly declining to guess at ciphertext.
                logger.warning("Job %s: %s", job_id, exc)
                await _hand_back(
                    transport,
                    worker_name,
                    job_id,
                    endpoint="release",
                    payload={"reason": str(exc)},
                )
                dashboard.print_dashboard()
                continue

            # A workspace we hold a key for is a workspace whose jobs are
            # sealed. An unsealed one arriving under that label is a downgrade:
            # either the hub is asking us to run something in clear that the
            # owner meant to be closed, or someone stripped the envelope in
            # transit. Both are refusals. Fail-closed here costs one job on a
            # misconfigured client; failing open costs the property the whole
            # feature exists for, and looks exactly like normal operation.
            job_workspace = job.get("workspace") or ""
            if refuses_unsealed(job_workspace, opened_with):
                reason = (
                    f"workspace {job_workspace} is encrypted for this worker but this "
                    f"job arrived unsealed — refusing to run it in clear"
                )
                logger.warning("Job %s: %s", job_id, reason)
                await _hand_back(
                    transport,
                    worker_name,
                    job_id,
                    endpoint="release",
                    payload={"reason": reason},
                )
                dashboard.print_dashboard()
                continue

            # Consumers (studioagent / nal-music) put the concrete model alias in
            # the job's top-level `model`, not in `params` — the hub keys the queue
            # by it. Runtime adapters generate by `params["model"]`, so surface it
            # there (without clobbering an explicit params.model).
            if isinstance(params, dict) and not params.get("model") and model:
                params = {**params, "model": model}

            # Find the right runtime for this model/job
            runtime_info = registry.find_runtime_for_model(model)
            if not runtime_info or not runtime_info.adapter:
                # Try job_type as fallback
                runtime_info = registry.find_runtime_for_model(job_type)

            if not runtime_info or not runtime_info.adapter:
                # We already hold the Redis claim at this point, so `continue`
                # alone stranded the job for ~11 minutes per watchdog retry
                # while nothing ran it. Hand it back so a capable worker can
                # take it immediately. `/release`, not `/fail`: the job is fine,
                # this worker just cannot serve it — which normally means the
                # advertised capability set and the installed runtimes have
                # drifted apart.
                reason = (
                    f"no runtime installed for model={model!r} (job_type={job_type!r}) — "
                    f"this worker advertises it but cannot serve it"
                )
                logger.warning("Releasing job %s: %s", job_id, reason)
                await _hand_back(
                    transport,
                    worker_name,
                    job_id,
                    endpoint="release",
                    payload={"reason": reason},
                )
                continue

            adapter = runtime_info.adapter

            # VRAM preflight (decline -> requeue): if the requested model needs
            # more VRAM than this GPU has, DON'T run it (it would OOM). Hand the
            # job back via /release so the hub can route it to a capable worker.
            # The check fails OPEN — an unknown VRAM need (or a runtime without
            # required_vram_gb) just runs as before.
            requested_model = (params or {}).get("model") or model
            need_gb = None
            if hasattr(adapter, "required_vram_gb"):
                try:
                    need_gb = await adapter.required_vram_gb(requested_model)
                except Exception as e:
                    logger.warning("VRAM preflight lookup failed for %s: %s", requested_model, e)
            reason = vram_decline_reason(requested_model, need_gb, gpu.vram_mb)
            # A runtime may also decline for a reason only it can see -- the
            # Bonsai runtime behind the local agent's router will not unload
            # the owner's model to run a network job. Same exit: /release, so
            # another worker takes it. Fails open like the VRAM check.
            if not reason and hasattr(adapter, "decline_reason"):
                try:
                    reason = await adapter.decline_reason(requested_model)
                except Exception as e:
                    logger.warning("decline check failed for %s: %s", requested_model, e)
            if reason:
                logger.info("Declining job %s: %s", job_id, reason)
                await _hand_back(
                    transport,
                    worker_name,
                    job_id,
                    endpoint="release",
                    payload={"reason": reason},
                )
                dashboard.print_dashboard()
                continue

            # Not only LLMs any more: the BitNet embedding runtime returns its
            # vectors through the same field.
            returns_text = isinstance(adapter, TextRuntimeAdapter) or hasattr(
                adapter, "result_text"
            )

            dashboard.current_job = f"{job_id[:8]}({runtime_info.id})"
            dashboard.print_dashboard()
            logger.info("Job %s → %s (model=%s)", job_id, runtime_info.id, model)
            # The whole basis of the residency report. Recorded at hand-out
            # rather than at completion: a job that fails still loaded the
            # model, and a job still running is the strongest possible evidence
            # that its model is resident right now.
            telemetry.note_model_ran(model)
            job_started_at = time.monotonic()

            # Video generations (and cold model loads) take far longer than an
            # image — give them the larger ceiling. Some runtimes need a floor
            # under that regardless of the job's type; see `job_timeout_for`.
            job_timeout = job_timeout_for(job_type, runtime_info.id)

            try:
                runtime_job_id = await adapter.submit(job_type, params)

                start_time = time.monotonic()
                # A progress post is not cosmetic: it is the ONLY liveness
                # signal for a job in flight. The hub's watchdog reaps on
                # silence, so a run whose posts are all failing is a run being
                # handed to a second GPU part-way through while this one keeps
                # rendering — the exact waste the per-job lease exists to
                # prevent, and at DEBUG (default level is INFO) it was invisible
                # while it happened.
                #
                # ONCE PER JOB, not once per tick and not once per outage. At a
                # 2s interval a line per failure would bury the log in minutes,
                # and the second failure carries no information the first did
                # not. "Once per outage" was the first attempt and it is not
                # enough: the realistic failure is not a clean outage but a
                # flapping one — a 502 on a fraction of posts through Kong, a
                # domestic uplink dropping every few seconds — and a
                # warn-on-fail/inform-on-recover pair costs two lines per
                # alternation, up to 30 a minute, ~2700 over a 90-minute video.
                # `worker_gui/server.py` keeps a 4000-line ring buffer holding
                # under an hour of history, so one flapping job evicts exactly
                # the context support would need to diagnose it.
                #
                # So: warn on the first failure, then stay quiet and count. The
                # count is what says whether this was one blip or the whole
                # render, and it is reported once, at the end.
                progress_failures = 0
                try:
                    while (time.monotonic() - start_time) < job_timeout:
                        status = await adapter.status(runtime_job_id)

                        try:
                            body = {
                                "job_id": job_id,
                                "progress": status.progress,
                                "step": status.step,
                                "total_steps": status.total_steps,
                            }
                            partial = await _partial_text(
                                adapter,
                                runtime_job_id,
                                result_seal_key(opened_with, held_keys),
                            )
                            if partial is not None:
                                body["partial_text"] = partial
                            await transport.progress(job_id, worker_name, body)
                        except Exception as _prog_exc:
                            progress_failures += 1
                            if progress_failures == 1:
                                logger.warning(
                                    "Job %s: progress updates are not reaching the hub (%s) — "
                                    "it may reap this job as stalled while we keep working",
                                    job_id,
                                    _prog_exc,
                                )

                        if status.is_done:
                            if status.state == "failed":
                                raise RuntimeError(status.error or "Job failed")
                            break

                        await asyncio.sleep(PROGRESS_INTERVAL)
                finally:
                    # The one line that says how bad it was. A single dropped
                    # post is a blip; a count near the tick count means the hub
                    # heard nothing for the whole render and this job was very
                    # likely handed to a second card while we worked.
                    #
                    # In `finally`, because the render loop has three exits and
                    # the interesting one is not the happy path: a job whose
                    # progress never reached the hub AND which then failed is
                    # where this number matters most, and it leaves by
                    # `raise RuntimeError(status.error)`. Reporting only on the
                    # normal exit meant the record of the silence died with the
                    # job that the silence probably caused.
                    if progress_failures:
                        logger.warning(
                            "Job %s: %d progress update(s) never reached the hub",
                            job_id,
                            progress_failures,
                        )

                if (time.monotonic() - start_time) >= job_timeout:
                    await adapter.cancel(runtime_job_id)
                    raise TimeoutError(f"Job timed out after {job_timeout}s")

                # Get and send result
                complete_body: dict = {}

                if returns_text:
                    # Text or vectors: send the result inline, no upload
                    text = await adapter.result_text(runtime_job_id)
                    # Seal the answer under the key that opened the question,
                    # and under nothing else.
                    #
                    # This used to key off `job["workspace"]`, the routing label
                    # the hub supplies. That made the hub the authority on
                    # whether its own copy of the result was readable: relabel a
                    # sealed job "public" and the worker would answer in clear,
                    # every other part of the exchange still looking correct.
                    # `opened_with` is derived from the envelope itself, which
                    # is the one input the hub cannot forge without the key.
                    seal_with = result_seal_key(opened_with, held_keys)
                    if seal_with is not None:
                        text = content_crypto.seal_text(
                            text, seal_with, content_crypto.AAD_RESULT
                        )
                    complete_body = {"result_text": text}
                    # Billing rides here too. See `_adapter_metadata`.
                    metadata = await _adapter_metadata(adapter, runtime_job_id, job_id)
                    if seal_with is not None and metadata.pop("tool_calls", None):
                        # Tool calls quote the conversation (file paths, commands,
                        # arguments) and metadata travels in clear. A sealed job
                        # therefore answers with its text only, and says so.
                        logger.warning(
                            "job %s: tool calls dropped -- an encrypted group "
                            "does not carry them yet", job_id,
                        )
                    if metadata:
                        complete_body["metadata"] = metadata
                elif hasattr(adapter, "result_url"):
                    # 3D/remote: result already has a URL (no re-upload needed)
                    url = await adapter.result_url(runtime_job_id)
                    complete_body = {"result_url": url}
                    metadata = await _adapter_metadata(adapter, runtime_job_id, job_id)
                    if metadata:
                        complete_body["metadata"] = metadata
                else:
                    # File-based: upload to R2 via pre-signed URL
                    result_path = await adapter.result_path(runtime_job_id)
                    filename = result_path.name or "result.mp4"
                    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
                    content_type = {
                        "mp4": "video/mp4",
                        "wav": "audio/wav",
                        "mp3": "audio/mpeg",
                        "flac": "audio/flac",
                        "ogg": "audio/ogg",
                        "webm": "video/webm",
                        "png": "image/png",
                        "jpg": "image/jpeg",
                        "jpeg": "image/jpeg",
                    }.get(ext, "application/octet-stream")

                    upload_info = await transport.upload_url(
                        job_id, worker_name, filename, content_type
                    )

                    # `encrypt_key` is present only for a group peer, and
                    # `.get` rather than `[...]` on purpose: a hub upload goes
                    # to object storage behind a signed URL and is not sealed
                    # here, so its absence is the normal case, not a fallback.
                    await upload_to_presigned(
                        upload_info["upload_url"],
                        str(result_path),
                        content_type,
                        upload_info.get("encrypt_key"),
                    )
                    complete_body = {"result_url": upload_info["result_url"]}

                    metadata = await _adapter_metadata(adapter, runtime_job_id, job_id)

                    # Sidecar artifacts (e.g. dwpose-extract keypoints.json):
                    # uploaded next to the main result; URLs land in
                    # metadata["extra_files"] for the /complete payload.
                    await _upload_extra_result_files(
                        transport,
                        worker_name,
                        job_id,
                        adapter,
                        runtime_job_id,
                        metadata,
                    )

                    # Billing (Plan 3): meter the job by its OUTPUT dimension so
                    # nal-net can price it - video/music seconds, image count.
                    # measure_output_metrics returns None when the artifact
                    # cannot be measured; nal-net then skips metering (logged).
                    try:
                        output_metrics = measure_output_metrics(result_path, content_type, metadata)
                        if output_metrics:
                            metadata["output_metrics"] = output_metrics
                    except Exception as e:
                        logger.warning("output_metrics failed for %s: %s", job_id, e)

                    if metadata:
                        complete_body["metadata"] = metadata

                # Mark complete
                completion = await transport.complete(job_id, worker_name, complete_body)

                # Everything past the delivery is BOOKKEEPING, and it gets
                # its own guard because the enclosing one posts `/fail`.
                #
                # The job is delivered and, on the ordinary path, paid. An
                # exception in the accounting would have been caught forty lines
                # down and turned into a `/fail` for a job that had just
                # SUCCEEDED — and on a `MultiTransport` that `/fail` goes to the
                # wrong place: `complete` drops the ownership record on success
                # (deliberately; see `MultiTransport.complete`), so `owner_of`
                # misses and falls back to `sources[0]`, which `__main__.py`
                # guarantees is a group. A LAN peer is told about a hub job it
                # never heard of, refuses it, and `_hand_back` swallows the
                # refusal — the only trace being the warning `owner_of` calls
                # "the genuinely impossible case".
                #
                # Checked against the hub rather than assumed: `/fail` there
                # carries the same `WHERE status NOT IN terminal` guard as
                # `/complete` and increments `jobs_failed` only on the winning
                # path, and `earned` comes from `worker_payment` and is never
                # null. Neither reputation nor money is at risk from the hub as
                # it stands. What is left is a real `/fail` sent to a stranger
                # and a delivered job logged as failed — on the strength of a
                # dashboard write, which is not a thing to leave inside a
                # handler that reports render failures.
                try:
                    _account_for(completion, job_id, runtime_info, model, dashboard)
                except Exception:
                    logger.exception("Job %s: completion accounting failed", job_id)

            except Exception as e:
                logger.exception("Job %s failed", job_id)
                dashboard.record_failure(job_id, f"{type(e).__name__}: {e}"[:50])
                # Everything the hub cannot see, captured HERE because in a
                # moment there will be nothing left to look at: the process may
                # restart, the card may be re-probed into a different state, and
                # the free disk that caused this is about to change.
                #
                # Its own guard, because it runs on the failure path of a job
                # that has already failed. A diagnostics module that can raise
                # here would turn one bad render into a worker that stops.
                claim = None
                try:
                    detail = f"{type(e).__name__}: {e}"
                    claim = diagnostics.claim_for(detail)
                    spool.record(
                        job_id=job_id,
                        error_code=claim,
                        message=detail,
                        evidence=diagnostics.collect_evidence(
                            model=model,
                            runtime=getattr(runtime_info, "id", None),
                            elapsed_seconds=time.monotonic() - job_started_at,
                            output_dir=ROOT,
                        ),
                    )
                except Exception:  # noqa: BLE001 - see above
                    logger.debug("could not spool diagnostics for %s", job_id, exc_info=True)
                # Tell the hub. Previously this branch only logged locally, so:
                #   * the consumer waited out watchdog.stale_after_seconds x
                #     max_retries (~33 min) for a failure we already knew about
                #     the instant it happened; and
                #   * `jobs_failed` never incremented, because /fail is the only
                #     thing that increments it — the watchdog does not. A worker
                #     that OOM'd or timed out on every single job therefore kept
                #     a spotless reputation. Self-reporting is the only signal
                #     the hub has here, so a worker that never reports is
                #     indistinguishable from a flawless one.
                #
                # /fail (terminal), not /release: the exception means this
                # attempt genuinely failed. `/release` is for "I cannot run this
                # model", which the VRAM preflight and the runtime lookup above
                # already handle before we ever start.
                await _hand_back(
                    transport,
                    worker_name,
                    job_id,
                    endpoint="fail",
                    payload={
                        "error": f"{type(e).__name__}: {e}"[:500],
                        # A CLAIM, not a verdict: the hub runs the same text
                        # through `failure_taxonomy` and refuses any code that
                        # would blame it or the caller, recording the attempt.
                        # Worth sending anyway -- this side has the exception,
                        # the hub has a truncated string.
                        "error_code": claim,
                    },
                )
                dashboard.print_dashboard()

        except httpx.RequestError as e:
            # Still httpx-specific: HubTransport is httpx underneath, and this
            # branch exists to keep a network blip quieter than a real bug. A
            # non-httpx transport simply lands in the generic handler below.
            logger.warning("Hub connection error: %s, retrying in 5s...", e)
            if single_key is not None and board.job is None:
                # Outside a job the only request this loop makes is the poll.
                board.polled(
                    single_key, pool_status.UNREACHABLE, detail=str(e) or type(e).__name__
                )
            await asyncio.sleep(5)
        except Exception as e:
            logger.error("Unexpected error: %s, retrying in 5s...", e)
            await asyncio.sleep(5)

    # The last write says what the loop ended with; the panel knows the
    # process is gone from its own side.
    board_task.cancel()
    try:
        await board_task
    except (asyncio.CancelledError, Exception):  # noqa: BLE001 - shutting down
        pass
    board.job_done()
    await asyncio.to_thread(board.flush)

    if owns_transport:
        # Only close what we opened: a caller that passed its own transport
        # (the group runner, tests) keeps ownership of it.
        await transport.aclose()

    logger.info("Worker shut down gracefully.")
