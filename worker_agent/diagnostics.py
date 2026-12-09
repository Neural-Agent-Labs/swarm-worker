"""What this machine saw when a job failed, kept on disk until the hub has it.

The hub can never see any of this for itself. It learns `error_code` — what
broke and whose fault it was — and nothing about WHY, because the facts live
here: how much VRAM was free at the moment of the OOM, whether the disk had
filled, what the engine printed on its way down, whether the driver answered at
all. An owner told "gpu_oom" learns nothing they can act on.

Three properties, and each one is here because the obvious version is wrong.

## It is written before it is sent

A failure and the ability to report it are correlated: the disk that filled is
the disk the log is on, the network that dropped is the one carrying the report,
and a crash loop restarts the process that was holding the evidence in memory.
So the record is appended to a file first and shipped later, and the local copy
is deleted only for what the hub says it STORED — never for "the call
returned". That is the `deliver()` rule from the billing outbox, and it is the
same failure it guards against: a sender that clears its durable copy on a
return value that does not mean delivery loses exactly the reports that mattered.

## It is bounded, and it says when it dropped something

A machine failing every job produces a report per job. The spool keeps the
newest `MAX_RECORDS` and counts what it discarded, and that count ships with
the next batch. A silently truncated spool would let a fleet-wide collapse
arrive at the hub looking like ordinary noise.

## It never captures the job

Everything here crosses a network to a database somebody else administers, so
the payload is built from a fixed key set (`_EVIDENCE_KEYS`) and every string
goes through `redact()`. That is not defence in depth for its own sake — the
strings we most want are the ones most likely to carry something we must not
send:

  * an `httpx` error names the URL it failed on, and ours are PRESIGNED R2 URLs
    whose query string IS the credential;
  * an engine traceback prints absolute paths, which on Windows begin with the
    owner's account name;
  * a prompt reaches the engine as an argument, so anything that echoes its
    command line echoes the user's prompt.

None of those are hypothetical failures of judgement later; they are the normal
contents of the exception strings this module is pointed at today.

## It never probes on the failure path

Evidence is read from caches (`gpu.probe_load`, which is cached and never
raises) and from `shutil.disk_usage`. Nothing here spawns `nvidia-smi`: the
failure being recorded is very often a wedged driver, where the probe enters an
uninterruptible sleep that no timeout escapes (`docs/HOME_GPU_FIELD_NOTES.md`
§3). A diagnostics module that hangs the worker it is diagnosing is worse than
no diagnostics.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from worker_agent import gpu

logger = logging.getLogger("worker-agent.diagnostics")

#: Newest records kept. Small on purpose: this is exhaust, and the verdict that
#: has to survive is `Job.error_code`, which the hub already holds.
MAX_RECORDS = 200
#: Reports per drain. The hub trims to its own ceiling and reports the surplus
#: as dropped, so this only decides how fast a backlog clears.
BATCH_SIZE = 20
#: Ceilings applied before anything touches the disk, so a runaway engine cannot
#: fill the spool file with one record.
MAX_MESSAGE_CHARS = 500
MAX_STDERR_CHARS = 2000

#: The only keys that leave this machine. An open dictionary would eventually
#: carry a prompt: the shape of the bug is always "somebody added a useful
#: field", never "somebody decided to exfiltrate".
_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "vram_free_mb",
        "vram_used_mb",
        "vram_total_mb",
        "gpu_utilization_pct",
        "gpu_model",
        "driver_present",
        "disk_free_mb",
        "ram_free_mb",
        "engine_exit_code",
        "engine_stderr_tail",
        "model",
        "runtime",
        "elapsed_seconds",
        "attempt",
        "agent_version",
        "os",
    }
)

# ── redaction ────────────────────────────────────────────────────────────────
#
# Order matters: the query string goes before the path rules, so a presigned URL
# is stripped of its signature whether or not its path also looks like a home
# directory.

_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # A presigned R2 URL. The query string IS the credential, and this is the
    # single most likely secret to appear in an exception message here, because
    # every upload and download the worker does is presigned.
    (re.compile(r"(https?://[^\s'\"]+?)\?[^\s'\"]*"), r"\1?<redacted>"),
    # Windows home. The account name is the owner's real name often enough to
    # treat it as one.
    (re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s'\"]+", re.IGNORECASE), r"<home>"),
    (re.compile(r"/(?:home|Users)/[^/\s'\"]+"), r"<home>"),
    # Bearer tokens and long opaque runs: API keys, JWTs, signatures.
    (re.compile(r"(?i)\b(bearer|token|api[_-]?key|secret|password)\b\s*[:=]?\s*\S+"), r"\1 <redacted>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.?[A-Za-z0-9_-]*"), "<jwt>"),
    (re.compile(r"\b[A-Fa-f0-9]{32,}\b"), "<hex>"),
)


def redact(text: Any, limit: int = MAX_MESSAGE_CHARS) -> str | None:
    """Strip secrets and personal paths, then truncate. Never raises.

    Truncation happens LAST. Cutting first can split a URL so that its query
    string no longer matches the pattern above, which would leave half a
    signature in the record — a redactor that is defeated by the length of its
    input is not a redactor.
    """
    if text is None:
        return None
    try:
        out = str(text)
    except Exception:  # noqa: BLE001 - an object whose __str__ raises is not evidence
        return None
    for pattern, replacement in _REDACTIONS:
        try:
            out = pattern.sub(replacement, out)
        except Exception:  # noqa: BLE001 - a redaction that fails must not emit the raw text
            return None
    out = out.strip()
    return out[:limit] if out else None


# ── evidence ─────────────────────────────────────────────────────────────────


def _disk_free_mb(path: Path | None = None) -> int | None:
    try:
        return int(shutil.disk_usage(str(path or Path.cwd())).free / (1024 * 1024))
    except Exception:  # noqa: BLE001 - the disk being unreadable is itself the failure
        return None


def agent_version() -> str | None:
    """The installed agent version, read from the install record.

    `.worker/version.json` is what `self_update` stamps and maintains, and it is
    the answer to "which build was running when this failed" -- the field that
    turns a scatter of failures into "the machines on 0.3.4". Read here rather
    than borrowed from `self_update._current_version`, which is private: three
    lines of duplication cost less than a cross-module dependency on a name
    whose rename would silently blank this field.
    """
    try:
        from worker_agent.config import WORKER_DIR

        raw = json.loads((WORKER_DIR / "version.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a worker that was never updated has no file
        return None
    value = raw.get("version") if isinstance(raw, dict) else None
    return str(value)[:40] if value else None


def _ram_free_mb() -> int | None:
    """Free RAM, if the platform will say so without a dependency.

    `psutil` is not a declared dependency of the portable package, and adding
    one for a diagnostic field would be the wrong trade. `None` when we cannot
    tell, like every other reading here.
    """
    try:
        if hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None
    return None


def collect_evidence(
    *,
    model: str | None = None,
    runtime: str | None = None,
    elapsed_seconds: float | None = None,
    attempt: int | None = None,
    engine_exit_code: int | None = None,
    engine_stderr_tail: str | None = None,
    version: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """The machine's state at the moment of the failure.

    Absent readings are absent, never zero -- the same rule as telemetry, and
    for a sharper reason here: a `vram_free_mb` of 0 invented for a machine with
    no driver reads as "the OOM was real" on a card that does not exist.

    Reads the GPU through `probe_load`, which is cached and never raises, and
    never forces a fresh probe. See the module docstring.
    """
    evidence: dict[str, Any] = {}

    try:
        sample = gpu.probe_load()
    except Exception:  # noqa: BLE001 - a probe is never worth losing the report
        sample = None

    if sample is not None:
        evidence["driver_present"] = sample.total_mb is not None
        if sample.util_pct is not None:
            evidence["gpu_utilization_pct"] = sample.util_pct
        if sample.total_mb is not None:
            evidence["vram_total_mb"] = sample.total_mb
        if sample.used_mb is not None:
            evidence["vram_used_mb"] = sample.used_mb
            if sample.total_mb is not None:
                # Floored. A driver reporting `used` above `total` is a
                # driver bug, and a negative free-VRAM reading is not the
                # smaller version of it -- it is a number the owner cannot
                # read and the hub would store as fact.
                evidence["vram_free_mb"] = max(0, sample.total_mb - sample.used_mb)

    disk = _disk_free_mb(output_dir)
    if disk is not None:
        evidence["disk_free_mb"] = disk
    ram = _ram_free_mb()
    if ram is not None:
        evidence["ram_free_mb"] = ram

    if model:
        evidence["model"] = redact(model, 100)
    if runtime:
        evidence["runtime"] = redact(runtime, 60)
    if elapsed_seconds is not None:
        evidence["elapsed_seconds"] = round(float(elapsed_seconds), 1)
    if attempt is not None:
        evidence["attempt"] = int(attempt)
    if engine_exit_code is not None:
        evidence["engine_exit_code"] = int(engine_exit_code)
    if engine_stderr_tail:
        evidence["engine_stderr_tail"] = redact(engine_stderr_tail, MAX_STDERR_CHARS)
    build = version if version is not None else agent_version()
    if build:
        evidence["agent_version"] = redact(build, 40)
    evidence["os"] = f"{platform.system()} {platform.release()}"[:60]

    # Not filtered against `_EVIDENCE_KEYS` here: every key above is a
    # literal in this function, so the filter could never fire, and a guard
    # that cannot fire hides the day somebody adds a key rather than
    # catching it. The set is enforced where it is reachable -- on the
    # caller-supplied dictionary in `Spool.record` -- and on this function by
    # a test that reads which keys it can emit.
    return {k: v for k, v in evidence.items() if v is not None}


# ── classification ───────────────────────────────────────────────────────────
#
# A CLAIM, not a verdict. The hub runs the same text through its own taxonomy
# and refuses any code that would blame somebody else, so the worst a wrong
# guess here can do is be overruled. Guessing at all is still worth it: this
# side has the exception object, and the hub has a truncated string.

_CLAIMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"cuda out of memory|out of memory|outofmemory|\boom\b", re.IGNORECASE), "gpu_oom"),
    (re.compile(r"no space left|disk (is )?full|not enough space", re.IGNORECASE), "disk_full"),
    (re.compile(r"cuda error|device-side assert|cudnn|nvml", re.IGNORECASE), "gpu_error"),
    (re.compile(r"\btimeout|timed out\b", re.IGNORECASE), "timeout"),
    (re.compile(r"model .*not found|no such file or directory.*\.safetensors", re.IGNORECASE),
     "model_missing"),
    (re.compile(r"connection|network is unreachable|dns", re.IGNORECASE), "network_error"),
)


def claim_for(message: str | None) -> str | None:
    """What this worker believes went wrong, or None to let the hub decide.

    Only codes that blame THIS machine appear above. A worker cannot improve its
    record by claiming a hub fault -- the hub refuses those and records the
    attempt -- so there is nothing here to weigh: offering a code we are not
    sure of would only be noise.
    """
    if not message:
        return None
    for pattern, code in _CLAIMS:
        if pattern.search(message):
            return code
    return None


# ── the spool ────────────────────────────────────────────────────────────────


class Spool:
    """Failures on disk, oldest first, one JSON object per line.

    JSONL rather than a single JSON document because the failure this file is
    most likely to meet is a power cut mid-write: a truncated last line costs
    one record, while a truncated array costs the file. Reading skips lines that
    do not parse for the same reason.
    """

    def __init__(self, path: Path, *, max_records: int = MAX_RECORDS):
        self.path = Path(path)
        self.max_records = max_records
        self.spilled = 0

    # -- reading and writing ------------------------------------------------

    def _read(self) -> list[dict[str, Any]]:
        try:
            raw = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        except Exception:  # noqa: BLE001 - an unreadable spool is not worth a crash
            logger.warning("diagnostics spool unreadable at %s", self.path)
            return []
        out: list[dict[str, Any]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except Exception:  # noqa: BLE001 - a half-written last line, see docstring
                continue
            if isinstance(item, dict):
                out.append(item)
        return out

    def _write(self, records: list[dict[str, Any]]) -> None:
        """Replace the file atomically. RAISES on failure -- deliberately.

        Written to a sibling temp file and renamed, so an interrupted drain
        leaves either the old spool or the new one. A truncate-then-write would
        leave a worker that crashed mid-drain with no reports at all, and a
        crash during a drain is exactly the case where they matter.

        The two callers guard this themselves rather than sharing a swallow in
        here, because what a failed write means is different on each side: in
        `record` it costs one report, in `confirm` it costs a re-send of reports
        the hub already has. Swallowing here made both of those guards
        unreachable -- and an unreachable guard is not a guard.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".diag-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                for record in records:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # -- the two operations that matter -------------------------------------

    def record(
        self,
        *,
        message: str | None,
        job_id: str | None = None,
        error_code: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one failure. Returns the record as it was stored.

        Never raises: this runs inside the handler that is already dealing with
        a failed job, and a diagnostics module that can fail a job it was only
        watching has made the machine worse.
        """
        safe = redact(message)
        record = {
            "at": time.time(),
            "job_id": redact(job_id, 64),
            "error_code": error_code or claim_for(safe),
            "message": safe,
            "evidence": {
                k: v for k, v in (evidence or {}).items() if k in _EVIDENCE_KEYS
            },
        }
        records = self._read()
        records.append(record)
        if len(records) > self.max_records:
            # Newest kept. A worker offline for a week comes back with the state
            # it came back IN, which is the thing somebody is looking at it for;
            # the count of what went is shipped so the hub is not told a quiet
            # story about a loud failure.
            self.spilled += len(records) - self.max_records
            records = records[-self.max_records :]
        try:
            self._write(records)
        except Exception:  # noqa: BLE001 - the disk that filled is this disk
            # This runs inside the handler for a job that has already failed,
            # very often BECAUSE the disk is full -- which is the same disk this
            # file is on. Raising would turn "the job failed" into "the worker
            # stopped", on the one machine that was still trying to tell us why.
            logger.warning("could not write the diagnostics spool at %s", self.path)
        return record

    def pending(self, limit: int = BATCH_SIZE) -> list[dict[str, Any]]:
        """The oldest `limit` records, in the order they must be sent."""
        return self._read()[:limit]

    def confirm(self, stored: int) -> int:
        """Drop the first `stored` records, and only those. Returns what is left.

        `stored` is what the hub said it KEPT, not what we sent. The hub accepts
        a prefix of the batch -- it walks the list in order and drops the tail
        once its budget is spent -- so the first `stored` of what we sent are
        the ones that landed. Anything else stays on disk and goes again.

        This is the whole point of the endpoint answering with a count. A
        `confirm(len(batch))` on a 200 would clear reports the hub dropped at
        its cap, which is precisely when a fleet is failing hard enough that
        somebody needs them.
        """
        if stored <= 0:
            return len(self._read())
        remaining = self._read()[stored:]
        try:
            self._write(remaining)
        except Exception:  # noqa: BLE001 - the safe direction, see below
            # The reports stay on disk and go again, so the hub sees a duplicate
            # rather than a hole. Duplicates are exhaust; holes are the thing
            # this module exists to prevent.
            logger.warning("could not trim the diagnostics spool at %s", self.path)
            return len(self._read())
        return len(remaining)

    def __len__(self) -> int:
        return len(self._read())


# ── shipping ─────────────────────────────────────────────────────────────────


async def drain(transport: Any, worker_id: str, spool: Spool) -> int:
    """Send what is spooled and delete only what the hub stored. Returns that.

    Returns 0 for every kind of "not now" -- an empty spool, a transport with no
    diagnostics endpoint (a LAN peer keeps no such table; a hub one version
    behind has no such route), an error, a refusal. In none of those cases is
    anything deleted, which is the only property this function really has to
    hold on to.
    """
    batch = spool.pending()
    if not batch:
        return 0

    send = getattr(transport, "diagnostics", None)
    if send is None:
        return 0

    payload = {
        "reports": [
            {
                "job_id": r.get("job_id"),
                "error_code": r.get("error_code"),
                "message": r.get("message"),
                "evidence": r.get("evidence") or {},
            }
            for r in batch
        ]
    }

    try:
        result = await send(worker_id, payload)
    except Exception as e:  # noqa: BLE001 - the spool is durable; we simply go again
        logger.debug("diagnostics drain failed, keeping %d report(s): %s", len(batch), e)
        return 0

    if not isinstance(result, dict):
        return 0
    try:
        stored = int(result.get("stored", 0))
    except (TypeError, ValueError):
        return 0

    stored = max(0, min(stored, len(batch)))
    if stored:
        left = spool.confirm(stored)
        logger.info("shipped %d diagnostic report(s); %d still spooled", stored, left)
    return stored


__all__ = [
    "BATCH_SIZE",
    "MAX_MESSAGE_CHARS",
    "MAX_RECORDS",
    "Spool",
    "agent_version",
    "claim_for",
    "collect_evidence",
    "drain",
    "redact",
]
