"""One `nvidia-smi`, for everyone who asks what card this machine has.

Eight places in this repo shelled out to `nvidia-smi` and parsed the result.
Five of them believed the wrong card on a machine with more than one:

    launcher_ui._get_gpu_info      the launcher's status screen
    worker_gui/server._gpu         the panel's dashboard
    model_manager._gpu_profile     the gate deciding which video models to offer
    app/services/gpu_detector      the advisory report at GET /api/vram/profile
    launcher.cmd_status            worse -- see below

`nvidia-smi` lists cards in driver enumeration order, which has nothing to do
with capability. On a machine with more than one card, line 0 is whichever the
driver happened to enumerate first -- an integrated adapter, a small display
card next to a large compute card, or simply the weaker of two. The runtimes
already knew this and already ranked by VRAM; they just kept it to themselves,
so the same query was written five more times, wrong.

The launcher's status screen did not even split the output into lines: it ran
`.strip().split(",")` across the whole thing, so a second card ran the fields
together and the "Driver" row printed the first card's driver, a newline, and
the second card's name. That one had been visibly broken rather than subtly
wrong, and nobody had a second card to see it.

## Ranking is only half an answer, and this is only that half

Choosing the 24 GB card decides what we *report* and what we *download*. It
does not decide what the engine loads onto: `app/config.py` defaults to
`cuda:0` and tells multi-GPU operators to pin `CUDA_VISIBLE_DEVICES` by hand.
Only `services/acestep_service.py` ever did that automatically.

The two rules usually agree, because the CUDA runtime orders devices
`FASTEST_FIRST` by default while `nvidia-smi` reports in PCI bus order, and the
fastest card is normally the biggest. Ranking by VRAM therefore agrees with the
engine's choice *more* often than reading line 0 did -- which is the state this
module leaves things in, and an improvement -- but it is still agreement rather
than identity.

Closing that gap means naming a card in a way both tools accept. An attempt
using `nvidia-smi`'s `index` was written and reverted: `CUDA_VISIBLE_DEVICES`
indexes the CUDA driver's enumeration, not NVML's, and nothing here sets
`CUDA_DEVICE_ORDER`, so the two index spaces are not guaranteed to name the
same card -- the fix would have reintroduced the bug it was written to close,
on exactly the multi-GPU machines that are its only users.

## Which card, decided by the operator and not by this file

That gap is closed below, by `GPU-<uuid>`: the one name for a card that does
not depend on who is enumerating. `selected_gpus` reads `NAL_NET_GPUS` and
`cuda_visible_devices` renders the answer for a child process, and both are
plural -- a machine with two usable cards should offer two, not the larger one
with the other silently retired.

Nothing in this repo may hardcode a card. The default is EVERY card the
machine has; naming one is an operator's decision and is spelled in one place.

Scoping still matters, and `cuda_visible_devices` returning "" is the reason
it can: the launcher hands one env dict to both the engine and the agent, and
the agent's runtime children include ones that legitimately want every card
(`ollama serve`, `device_map="auto"`). Pin the engine; do not pin those.

`index` is carried on every card because ranking by VRAM reorders the list, so
a position in it identifies nothing. It is a safe selector *here*, where this
module and `nvidia-smi` share the one enumeration; it is never handed to CUDA.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import NamedTuple

from worker_agent.runtime_adapter import GPUInfo

_log = logging.getLogger(__name__)

# `gpu_uuid` rides in the BASE query, unlike `compute_cap`, because selection
# and pinning both need it and a card without it cannot be named safely. It is
# also one of the oldest fields `nvidia-smi` has, so it does not carry the
# "an older driver rejects the whole query" risk that keeps `compute_cap` opt-in.
_BASE_FIELDS = ("index", "name", "memory.total", "driver_version", "gpu_uuid")
_TIMEOUT = 10

# The panel polls `/api/state` every 2.5 seconds and the launcher re-probes on
# every menu redraw, so uncached this is 24 subprocess spawns a minute, each
# with a ten-second timeout, forever, from inside an `async def`. Five seconds
# against a 2.5 second poll halves that rather than removing it -- the honest
# claim -- and the answer cannot change faster on a machine nobody is
# rebuilding. Making the panel stop blocking its own event loop is a separate
# job that this does not do.
_CACHE_TTL = 5.0
_cache: dict[bool, tuple[float, list[GPUInfo], str, str]] = {}


def reset_probe_cache() -> None:
    """Forget what the last probe found. For tests, and for a rescan."""
    _cache.clear()


def probe_gpu(*, compute_cap: bool = False) -> tuple[list[GPUInfo], str]:
    """Every NVIDIA GPU on this machine, most VRAM first, and why there are none.

    The second element is a human-readable reason, and it is only meaningful
    when the list is empty. The panel shows it, which is the whole point of
    returning it: "no NVIDIA GPU detected" and "nvidia-smi not found" send an
    operator to two different places.

    `compute_cap` is off by default because it is not a field every driver
    knows. Ask `nvidia-smi` for a field it does not recognise and it fails the
    *entire* query rather than omitting a column, so requesting it
    unconditionally would turn "an older driver" into "no GPU at all" for the
    callers that only ever wanted a name and a size. When it is asked for and
    refused, the query is retried without it: a card whose compute capability
    we cannot read is still a card, and reporting its VRAM correctly is better
    than reporting no card.

    The retry happens only when `nvidia-smi` ran and returned an error, which
    is what a refused field looks like. A machine with no NVIDIA driver costs
    exactly one failed spawn, and so does a machine that answers with no cards.
    """
    return probe_gpu_detail(compute_cap)[1:]


def probe_gpu_detail(compute_cap: bool = False) -> tuple[str, list[GPUInfo], str]:
    """`probe_gpu` plus the structured cause: `(cause, cards, reason)`.

    Separate entry point rather than a wider `probe_gpu`, because `probe_gpu`
    has five callers that want a card and a message to print, and only
    readiness needs to tell "no driver" apart from "the driver would not
    answer". See `_query` for what the causes mean.
    """
    now = time.monotonic()
    hit = _cache.get(compute_cap)
    if hit is not None and now - hit[0] < _CACHE_TTL:
        return hit[3], list(hit[1]), hit[2]

    fields = (*_BASE_FIELDS, "compute_cap") if compute_cap else _BASE_FIELDS
    gpus, reason, rejected, cause = _query(fields)
    if not gpus and compute_cap and rejected:
        gpus, retry_reason, _, retry_cause = _query(_BASE_FIELDS)
        # The second failure is the current one. Reporting the first would tell
        # an operator their driver dislikes `compute_cap` when the real answer
        # is that the driver is gone.
        reason = "" if gpus else (retry_reason or reason)
        cause = retry_cause

    _cache[compute_cap] = (now, list(gpus), reason, cause)
    return cause, gpus, reason


# CREATE_NO_WINDOW: without it every probe flashes a console window in the face
# of anyone running the packaged worker under `pythonw.exe`, and readiness probes
# on a timer, not once. Same constant `secretfile` and `p2p.firewall` already use.
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _run_smi(fields: tuple[str, ...]) -> tuple[object | None, str, str]:
    """Run one `nvidia-smi --query-gpu`. `(completed, reason, cause)`.

    Extracted so the load probe below inherits every decision made here rather
    than restating them: `CREATE_NO_WINDOW` so a packaged worker under
    `pythonw.exe` does not flash a console on a timer, an explicit `utf-8`
    because these machines are frequently cp1251 and a byte that did not decode
    would raise `UnicodeDecodeError` out through callers that cannot crash, and
    a bounded timeout because a wedged driver otherwise hangs whatever asked.

    `completed` is None when the process could not be run at all, and `cause`
    then says which kind of "could not": a missing binary is a CPU-only machine
    and unremarkable, anything else is an error and evidence of nothing.
    """
    try:
        return (
            subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={','.join(fields)}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                creationflags=_NO_WINDOW,
                encoding="utf-8",
                errors="replace",
                timeout=_TIMEOUT,
                check=False,
            ),
            "",
            "ok",
        )
    except FileNotFoundError:
        return None, "nvidia-smi not found", "no_driver"
    except Exception as exc:  # noqa: BLE001 - no card is never worth a crash here
        return None, str(exc)[:200] or "nvidia-smi could not be run", "error"


def _query(fields: tuple[str, ...]) -> tuple[list[GPUInfo], str, bool, str]:
    """(cards, reason, whether nvidia-smi ran and rejected the query, cause).

    `cause` is the structured version of `reason`, and the difference between
    the two decides whether a worker takes itself offline:

        "ok"        cards were read
        "no_driver" nvidia-smi is not on this machine -- a CPU worker, fine
        "no_cards"  the driver ANSWERED and listed nothing -- the card is gone
        "error"     the query could not be completed: permissions, a timeout,
                    a driver that rejected the fields. Evidence of nothing.

    Callers used to recover this by sniffing `reason` for the substring
    "not found", which put every one of the `error` cases -- Application
    Control denying the binary, a wedged driver timing out, a stripped PATH --
    into the same bucket as a card that vanished.
    """
    out, reason, cause = _run_smi(fields)
    if out is None:
        return [], reason, False, cause

    if out.returncode != 0:
        # The driver ran and refused. That is a broken query, not a missing
        # card -- `_probe_with_fallback` retries without `compute_cap` for
        # exactly this reason.
        return [], _trimmed(out.stderr), True, "error"

    gpus: list[GPUInfo] = []
    for line in (out.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        gpus.append(
            GPUInfo(
                index=int(parts[0]),
                model=parts[1] or "GPU",
                # `nvidia-smi` answers with a bracketed sentinel rather than a
                # number when it cannot read a field -- `[N/A]`,
                # `[Not Supported]`, `[Insufficient Permissions]` -- and
                # `nounits` strips the unit suffix, not the sentinel. A card
                # whose size we cannot read is still a card. Dropping the line
                # here would make `present` false in the panel, which disables
                # the Start button and tells the operator to install a driver
                # that is already installed.
                vram_mb=int(parts[2]) if parts[2].isdigit() else 0,
                driver_version=parts[3] if len(parts) > 3 else "",
                uuid=parts[4] if len(parts) > 4 else "",
                compute_cap=parts[5] if len(parts) > 5 else "",
            )
        )

    gpus.sort(key=lambda gpu: gpu.vram_mb, reverse=True)
    if gpus:
        return gpus, "", False, "ok"
    # Exit 0 and nothing to parse: the driver answered and listed no cards.
    # This is the ONE shape that means a card actually went away.
    return [], _trimmed(out.stderr), False, "no_cards"


def _trimmed(stderr: str | None) -> str:
    return (stderr or "").strip()[:200] or "no NVIDIA GPU detected"


GPU_SELECT_ENV = "NAL_NET_GPUS"


def _resolve(gpus: list[GPUInfo], token: str) -> list[GPUInfo]:
    """The cards one selector token names, in three spellings.

    Tried in this order, and the order is the point:

        GPU-8c9f...   the UUID, exact. What pinning uses, and the only
                      spelling that survives crossing into CUDA's enumeration.
        1             an `nvidia-smi` index. Safe as a selector because this
                      module and `nvidia-smi` share one enumeration; it is
                      never handed on to CUDA.
        5060          a case-insensitive substring of the model name.

    A digit is an index if the machine HAS that index, and a name fragment
    otherwise -- because both readings are ones an operator really writes, and
    which one they meant is decided by the machine in front of them.

    Trying them in the other order was the first version and it was wrong in a
    way that only shows on real hardware: `0` as a substring matches "RTX
    4090", so selecting the first card also selected a card the operator had
    just excluded. Pinning then saw every card chosen, concluded there was
    nothing to restrict, and emitted no `CUDA_VISIBLE_DEVICES` at all -- so an
    explicit selection silently did nothing. Two cards named `40` and `4090`
    would collide the same way, and the substring rule is only reached when the
    exact ones found nothing.
    """
    token = token.strip()
    if not token:
        return []
    exact = [g for g in gpus if g.uuid and token.lower() == g.uuid.lower()]
    if exact:
        return exact
    if token.isdigit():
        by_index = [g for g in gpus if g.index == int(token)]
        if by_index:
            return by_index
    return [g for g in gpus if token.lower() in g.model.lower()]


def selected_gpus(*, compute_cap: bool = False) -> list[GPUInfo]:
    """The cards this worker may use, most VRAM first.

    Selection is EXPLICIT and plural. `NAL_NET_GPUS` names the cards, comma
    separated, and each entry may be a `GPU-<uuid>`, an `nvidia-smi` index, or
    part of the model name:

        NAL_NET_GPUS=GPU-8c9f1e2a-...,GPU-3b7d...   two cards, named exactly
        NAL_NET_GPUS=5060                            the RTX 5060 Ti only
        NAL_NET_GPUS=all       (or unset)            every card on the machine

    The default is EVERY card, not the biggest one. A two-card machine is the
    only kind this question arises on, and defaulting to one of them silently
    retires the other -- the operator who installed it gets no signal at all.
    Ranking by VRAM is kept for the callers that must choose one (a model has
    to fit on a single card), but ranking is now a property of the list rather
    than a decision taken on the operator's behalf.

    An entry that names no card is skipped and logged rather than failing the
    worker: a config that mentions a card someone removed should cost that
    card, not the machine. If NOTHING matches, every card is returned and the
    reason is logged -- a worker with no GPUs at all is a worse outcome than a
    worker that ignored a typo.
    """
    gpus, _ = probe_gpu(compute_cap=compute_cap)
    raw = os.environ.get(GPU_SELECT_ENV, "").strip()
    if not gpus or not raw or raw.lower() == "all":
        return gpus

    chosen: list[GPUInfo] = []
    for token in raw.split(","):
        if not token.strip():
            # A trailing comma is not a request for a card that does not exist.
            continue
        hits = _resolve(gpus, token)
        if not hits:
            _log.warning("%s names %r, which matches no card on this machine", GPU_SELECT_ENV, token.strip())
            continue
        for g in hits:
            if g not in chosen:
                chosen.append(g)
    if not chosen:
        _log.warning("%s=%r matched no card; using all %d", GPU_SELECT_ENV, raw, len(gpus))
        return gpus
    chosen.sort(key=lambda g: g.vram_mb, reverse=True)
    return chosen


def cuda_visible_devices() -> str:
    """`CUDA_VISIBLE_DEVICES` for a child that must be pinned to our cards.

    UUIDs, never indices: `CUDA_VISIBLE_DEVICES` indexes the CUDA driver's
    enumeration and this module reads NVML's, and nothing sets
    `CUDA_DEVICE_ORDER` -- the note at the top of this module is about exactly
    that trap, and an earlier index-based attempt was reverted for it.

    Empty string means "do not pin", which is the honest answer both when
    every card is selected and when no UUID could be read. Hand this ONLY to
    children that should be confined: `ollama serve` and anything using
    `device_map="auto"` legitimately want the whole machine.
    """
    gpus, _ = probe_gpu()
    chosen = selected_gpus()
    if len(chosen) == len(gpus):
        return ""
    return ",".join(g.uuid for g in chosen if g.uuid)


def best_gpu(*, compute_cap: bool = False) -> GPUInfo | None:
    """The largest card this worker may use, or None.

    What the worker displays and sizes downloads against, and the right answer
    for "will this model fit", since a model loads onto one card. Callers that
    ask what the machine *can* do across all its cards want [selected_gpus].

    It is not, on its own, the device the engine loads onto -- see the note at
    the top of this module.
    """
    chosen = selected_gpus(compute_cap=compute_cap)
    return chosen[0] if chosen else None


def vram_display(gpu: GPUInfo) -> str:
    """VRAM the way both front-ends have always shown it.

    They asked `nvidia-smi` for CSV *with* units and printed the field, so the
    screens read `8192 MiB`. The shared probe asks with `nounits` because every
    other caller wants to do arithmetic on it, so the unit is put back here
    rather than at two call sites that would drift apart.

    A card whose size `nvidia-smi` would not report reads "unknown" rather than
    an empty string, because the screens put this in a labelled row and a blank
    there looks like a rendering fault.
    """
    return f"{gpu.vram_mb} MiB" if gpu.vram_mb else "unknown"


# What the load query asks for. Separate from `_BASE_FIELDS` because these
# change every second and those do not -- and because a driver that refuses one
# of these must not take the card's identity down with it.
_LOAD_FIELDS = ("index", "utilization.gpu", "memory.used", "memory.total")
# Shorter than `_CACHE_TTL`: the identity of a card is a fact about the machine,
# its utilisation is a fact about right now. Still a cache, because the reporter
# and the panel can both ask inside the same second and each probe is a process
# spawn.
_LOAD_CACHE_TTL = 2.0


class LoadSample(NamedTuple):
    """What the cards are doing, not what they are.

    `util_pct` is the MAXIMUM across cards rather than a mean, which is the same
    choice PAIR's scanner makes and for the same reason: a two-card machine with
    one card saturated is a machine that cannot take more work, and averaging
    reports it as half busy. `None` means there was nothing to read -- no
    driver, no card, or a field the driver refused -- and it must not be
    confused with a measured 0.

    `age_ms` is how old the reading is by the time the caller sees it, which is
    the number the hub needs in order to know whether a cached value is being
    passed off as current.

    `used_mb` and `total_mb` are SUMS across every card, because they describe
    the machine. They are therefore NOT the number that decides whether a model
    is advertised: that is `detect_gpu().vram_mb`, the largest single card, and
    on a mixed machine the two differ by the size of the smaller card. This one
    is what the fleet page shows; reading it as one card's capacity has already
    cost a merged change that advertised nothing (8192 + 16311 = 24503, and no
    card here is 24 GB).
    """

    util_pct: int | None
    used_mb: int | None
    total_mb: int | None
    age_ms: int


_EMPTY_LOAD = LoadSample(None, None, None, 0)
_load_cache: tuple[float, LoadSample] | None = None


def reset_load_cache() -> None:
    """Forget the last load reading. For tests, and for a forced resample."""
    global _load_cache
    _load_cache = None


def probe_load() -> LoadSample:
    """How busy this machine's cards are right now.

    Never raises and never reports a card that is not there. Every failure --
    no driver, a refused field, a timeout, a sentinel like `[N/A]` where a
    number was expected -- comes back as `None` rather than as zero, because the
    hub treats a measured zero as a fraud signal and an absent reading as no
    information at all. Turning "we could not look" into "the card was idle"
    would accuse honest CPU-only and non-NVIDIA workers of doing nothing.
    """
    global _load_cache
    now = time.monotonic()
    if _load_cache is not None and now - _load_cache[0] < _LOAD_CACHE_TTL:
        cached_at, sample = _load_cache
        return sample._replace(age_ms=int((now - cached_at) * 1000))

    out, _reason, _cause = _run_smi(_LOAD_FIELDS)
    if out is None or out.returncode != 0:
        # Not cached. A driver that is missing or refusing is a condition worth
        # re-testing at the caller's own cadence, and caching the failure would
        # make a worker that recovers look broken for the life of the TTL.
        return _EMPTY_LOAD

    best_util: int | None = None
    used_total = 0
    capacity_total = 0
    saw_memory = False
    for line in (out.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        # `nounits` strips the unit, not the sentinel: a field the driver cannot
        # read comes back as `[N/A]` or `[Insufficient Permissions]`. Each field
        # is taken on its own, so a card that will report memory but not
        # utilisation still contributes the half it can.
        if parts[1].isdigit():
            util = int(parts[1])
            if 0 <= util <= 100 and (best_util is None or util > best_util):
                best_util = util
        if parts[2].isdigit() and parts[3].isdigit():
            used_total += int(parts[2])
            capacity_total += int(parts[3])
            saw_memory = True

    sample = LoadSample(
        util_pct=best_util,
        used_mb=used_total if saw_memory else None,
        total_mb=capacity_total if saw_memory else None,
        age_ms=0,
    )
    if best_util is None and not saw_memory:
        # The driver answered and there was nothing in it. Same shape as
        # `_query`'s `no_cards`, and not worth caching for the same reason as
        # the failure above.
        return _EMPTY_LOAD
    _load_cache = (now, sample)
    return sample
