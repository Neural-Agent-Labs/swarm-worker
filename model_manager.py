"""NAL Worker — Model Manager.

Downloads, verifies and manages GPU model weights.
Supports R2/S3 (primary) and HuggingFace (fallback) sources.
Progress bars, integrity checks, resume support — pure stdlib.
"""
from __future__ import annotations

import builtins
import contextlib
import contextvars
import fnmatch
import hashlib
import io
import json
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IS_WIN = os.name == "nt"
ROOT = Path(__file__).resolve().parent

# Printing is this module's normal channel -- it is a console tool. The logger
# is for the handful of things a *caller* needs and a user watching a progress
# bar does not: a model tree that could not be read, for instance, which the
# panel polls through `disk_usage` and which must not become a line of console
# noise per poll.
logger = logging.getLogger(__name__)

# Everything below draws check marks, warning signs and box rules, and a
# Windows console on a legacy code page cannot encode any of them: `print`
# raises UnicodeEncodeError and takes the download with it. That is not
# hypothetical -- it is how this import got here, out of a resume that had
# already fetched 12.3 GiB. The panel's "download model" button runs this code,
# so on a Russian or Western install the model download died at its first
# status line.
#
# `worker_agent.console` owns the one guard (`safe_print` replaces what it
# cannot encode instead of raising). The fallback keeps this module's promise
# to work in a checkout that has the catalog and nothing else.
try:
    from worker_agent.console import make_console_utf8
    from worker_agent.console import safe_print as _print
except Exception:  # noqa: BLE001 - a models-only checkout has no worker_agent

    def make_console_utf8() -> None:
        return None

    def _print(text: str = "", *, end: str = "\n", flush: bool = False) -> None:
        # `builtins.print`, spelled the long way on purpose: the sweep that
        # rewrote 29 call sites to `_print` is a regex, and it rewrote the one
        # inside this body too, turning the fallback into infinite recursion.
        # Naming it through `builtins` puts it out of that regex's reach, and
        # out of the reach of the next sweep as well.
        try:
            builtins.print(text, end=end, flush=flush)
        except Exception:  # noqa: BLE001 - drawing is never worth the download
            pass


make_console_utf8()

# Base directories per runtime
RUNTIME_DIRS = {
    "wan2gp": ROOT / "Wan2GP",
    "ue_worlds": Path("D:/Developer/AI/ML_Models/nalworlds-gen"),
    "ace_step": ROOT / ".hf_cache" / "ace-step",
}
ENGINE_DIR = ROOT / "Wan2GP"
MODELS_DIR = ENGINE_DIR / ".hf_cache"  # Legacy default
MANIFEST_FILE = ROOT / ".worker" / "models_manifest.json"
MODELS_STATE_FILE = ROOT / ".worker" / "models_state.json"

# The engine's own answer to "what does this model_type load?", captured by
# `scripts/refresh_engine_files.py`. Committed at the repo root rather than
# under `Wan2GP/` because that tree is gitignored — a file inside it would be
# absent on every fresh checkout, which is precisely when the list is needed.
SNAPSHOT_FILE = ROOT / "engine-model-files.json"

# Names that can sit in a model directory without meaning the model is there.
# `Wan2GP/shared/utils/download.py` stages into `_temp<timestamp>/` and only
# `shutil.move`s on success, so a folder holding nothing else is a download that
# died — which is how 11 GB of abandoned attempts read as an installed text
# encoder while the real weights were still 13.2 GB away.
_IGNORABLE_DIR_ENTRIES = ("_temp*", ".cache", "*.part", "*.incomplete", ".lock")

# Remote manifest URL — R2 bucket on models.nal.digital
REMOTE_MANIFEST_URL = "https://models.nal.digital/manifest.json"

# Our own mirror of the engine's weights, laid out exactly as `ckpts/` is, so a
# file's key is its manifest path. Tried BEFORE the origin URL.
#
# The origin for 172 of the 183 file entries is a single third-party
# HuggingFace account. That account going away, rate-limiting, or rewriting a
# file in place are all outside our control, and until now the third was not
# even detectable. Origin stays as the fallback, so a file that has not been
# mirrored yet still downloads exactly as it did before.
#
# Set NAL_MODEL_MIRROR="" to go straight to origin.
MIRROR_BASE_URL = os.environ.get("NAL_MODEL_MIRROR", "https://models.nal.digital").rstrip("/")

# Digests of the bytes on the mirror, written when they are put there (the
# mirroring tool is not in the public repository). Deliberately NOT taken from HuggingFace: a
# hash served beside the file it describes proves nothing about the file.
CHECKSUMS_FILE = ROOT / "model-checksums.json"

# Chunk size for downloads (64KB)
_CHUNK = 65536

# ---------------------------------------------------------------------------
# ANSI helpers (minimal, works standalone too)
# ---------------------------------------------------------------------------

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    CYAN    = "\033[36m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    RED     = "\033[31m"
    WHITE   = "\033[37m"
    BCYAN   = "\033[96m"
    BGREEN  = "\033[92m"
    BYELLOW = "\033[93m"
    BRED    = "\033[91m"
    BWHITE  = "\033[97m"
    # Cursor control
    UP      = "\033[A"
    CLEAR   = "\033[K"


# ---------------------------------------------------------------------------
# Where download progress goes
# ---------------------------------------------------------------------------
#
# Downloads report through `_emit`, and the default sink prints to the console
# exactly as this always did. A caller that is not a console -- the worker
# panel, which draws a progress bar in a browser -- installs its own sink with
# `progress_to()` and receives the percentage as a number.
#
# It used to receive it as a string. `worker_gui/server.py` wrapped the whole
# download in `contextlib.redirect_stdout`, captured every printed line, and
# recovered the percentage with a regex for digits followed by a per-cent sign.
# That worked, and it had the number travelling out through a rendered progress
# bar and back in through a regex -- so what the browser displayed depended on
# how the console had chosen to format it.
#
# The redirect is the part worth removing rather than tidying. `redirect_stdout`
# replaces `sys.stdout` for the whole process, not for the calling thread, and
# the panel runs its downloads on a `threading.Thread`. Nothing else in the
# panel prints today (`_pump` forwards child output through `log()`), so this
# was not misbehaving -- it was one stray write to stdout anywhere in the
# process away from misbehaving, for the length of a multi-gigabyte download.
#
# A ContextVar rather than a module global, so a sink installed inside one
# thread stays inside it.

ProgressSink = Callable[..., None]

_progress_sink: contextvars.ContextVar[ProgressSink | None] = contextvars.ContextVar(
    "nal_model_progress_sink", default=None
)


@contextlib.contextmanager
def progress_to(sink: ProgressSink) -> Iterator[None]:
    """Send download progress to `sink` instead of to the console.

    The sink is called as `sink(message, percent=..., transient=...)`:

    * `percent` is 0-100 where the total size is known and None where it is
      not. A server that sends no `Content-Length` is the ordinary case, and
      inventing a number for it would be a worse answer than showing none.
    * `transient` marks the redrawn progress bar. The console overwrites its
      own line with it; anything keeping a log wants the percentage and not the
      text, or the log fills with ten progress bars a second.

    Messages arrive with their ANSI colouring, because that is what the console
    default wants and stripping it is one substitution at the other end.
    """
    token = _progress_sink.set(sink)
    try:
        yield
    finally:
        _progress_sink.reset(token)


def _emit(message: str, *, percent: float | None = None, transient: bool = False) -> None:
    """Report progress to whoever is listening; the console by default."""
    sink = _progress_sink.get()
    if sink is not None:
        sink(message, percent=percent, transient=transient)
        return
    if transient:
        _print("\r" + message + C.CLEAR, end="", flush=True)
    else:
        _print(message)


class _EmitWriter(io.TextIOBase):
    """A stdout stand-in that forwards what is written to it to one sink.

    Only for `_download_hf`, where some of the output is drawn by a library
    that gives us no other way to see it. Lines are marked `transient` because
    they are somebody else's redrawn progress bar and a log does not want ten a
    second; no percentage is claimed from them, because parsing a number back
    out of a rendered bar is the thing this change exists to stop doing.

    The sink is held directly rather than looked up through `_emit`, and that
    is load-bearing twice over.

    `_emit` prints when no sink is installed -- and while this object is
    `sys.stdout`, printing arrives back here. That is not a hazard, it is a
    cycle with no exit: one write becomes a write three characters longer,
    until CPython raises `RecursionError`, which `safe_print` catches and
    discards. The output does not get printed twice, it disappears entirely --
    measured at 331 nested writes for one 22-character line.

    And `snapshot_download` fetches files through a `thread_map` pool. A fresh
    thread starts with an empty context, so a ContextVar lookup finds the
    default there however carefully the caller installed a sink -- every worker
    thread would take the printing branch even in the panel.
    """

    def __init__(self, sink: ProgressSink) -> None:
        self._sink = sink

    def write(self, text: str) -> int:
        for chunk in text.replace("\r", "\n").split("\n"):
            if chunk.strip():
                self._sink(chunk, percent=None, transient=True)
        return len(text)


def _hf_progress_class(sink: ProgressSink):
    """A `tqdm` subclass that reports to `sink` instead of drawing a bar.

    `snapshot_download` takes a `tqdm_class`, and its own documentation says
    the class "is not passed to each individual download" -- so it governs
    exactly one bar, the aggregate across files. That makes `n` and `total`
    files finished and files wanted, and the percentage a real fraction of a
    known quantity rather than a number read back out of rendered text.

    Coarser than counting bytes: a four-file repo moves in quarters. It is
    honest about what it counts, which the regex it replaces was not.

    `disable` is dropped deliberately. `tqdm.update` returns immediately on a
    disabled bar, so honouring it would freeze `n` at zero and report 0% for
    the whole download -- the exact failure this exists to fix. Nothing is
    drawn either way; `HF_HUB_DISABLE_PROGRESS_BARS` asks for a quiet console,
    and this bar was never going to a console.
    """
    try:
        from tqdm.auto import tqdm as _tqdm
    except Exception:  # noqa: BLE001 - no tqdm just means no percentage
        return None

    class _SinkTqdm(_tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("disable", None)
            kwargs["file"] = _Discard()
            super().__init__(*args, **kwargs)
            self._report()

        def update(self, n: float = 1) -> Any:
            result = super().update(n)
            self._report()
            return result

        def _report(self) -> None:
            total = int(getattr(self, "total", 0) or 0)
            sink(
                str(getattr(self, "desc", "") or "Fetching files"),
                percent=_percent_of(int(self.n), total),
                transient=True,
            )

    return _SinkTqdm


class _Discard(io.TextIOBase):
    """Somewhere for `tqdm` to draw that is not a terminal."""

    def write(self, text: str) -> int:
        return len(text)


def _percent_of(current: int, total: int) -> float | None:
    """`current` as a percentage of `total`, or None when there is no total."""
    if total <= 0:
        return None
    return min(100.0, current * 100.0 / total)


def _human_size(nbytes: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


def _human_speed(bps: float) -> str:
    if bps < 1024:
        return f"{bps:.0f} B/s"
    if bps < 1024 ** 2:
        return f"{bps / 1024:.1f} KB/s"
    return f"{bps / 1024**2:.1f} MB/s"


def _human_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def _progress_bar(current: int, total: int, width: int = 40,
                  speed: float = 0, eta: float = 0, label: str = "") -> str:
    """Render a single-line progress bar with stats."""
    if total <= 0:
        pct = 0
        fill = 0
    else:
        pct = min(current / total, 1.0)
        fill = int(width * pct)

    bar = f"{C.BGREEN}{'█' * fill}{C.DIM}{'░' * (width - fill)}{C.RESET}"
    pct_str = f"{pct * 100:5.1f}%"
    size_str = f"{_human_size(current)}/{_human_size(total)}"
    speed_str = _human_speed(speed) if speed > 0 else "---"
    eta_str = _human_eta(eta)

    if label:
        label = f" {C.BCYAN}{label}{C.RESET}"

    return f"  {bar} {pct_str}  {size_str}  {speed_str}  ETA {eta_str}{label}"


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

@dataclass
class ModelDef:
    """Definition of a downloadable model."""
    id: str                         # Unique identifier
    name: str                       # Display name
    category: str                   # generation | vision | inpaint | enhance | segment
    description: str = ""
    size_bytes: int = 0             # Expected total size
    required: bool = False          # Must be downloaded for basic operation
    files: list[dict] = field(default_factory=list)
    # Each file: {"path": "relative/path", "url": "...", "sha256": "...",
    #             "size": int, "kind": "file"|"dir", "any_of": [alternate paths]}
    runtime: str = "wan2gp"         # Runtime that owns this model
    files_exhaustive: bool = False
    """True only when `files` is the complete set the engine loads.

    Defaults to False, and that default is the point: a manifest that does not
    opt in — the remote R2 one included — is unknowable, not trusted. `files`
    used to hold just the transformer, so "every declared file is present" meant
    "the 12.65 GB we knew about are here" while a 13.2 GB text encoder the
    declaration never mentioned was still missing."""

    @property
    def size_human(self) -> str:
        return _human_size(self.size_bytes) if self.size_bytes else "unknown"


# ---------------------------------------------------------------------------
# Default model manifest (bundled — works without R2)
# ---------------------------------------------------------------------------

# This is the built-in manifest. When R2 is configured, a remote manifest
# overrides this. Models use HuggingFace URLs as default source.
# ---------------------------------------------------------------------------
# Video models — generated from the engine's own definitions
# ---------------------------------------------------------------------------
#
# These entries used to be hand-written, and they drifted: the "required" model
# pointed at `hf://Lightricks/LTX-Video-0.9.7-distilled` (a previous-generation
# model the engine never loads) and unpacked it under `models/ltx2/...`, while
# Wan2GP stores checkpoints flat in `ckpts/` and wanted Kijai's LTX-2 GGUF. The
# result was a 3 GB download on every install that the engine ignored, followed
# by a second, real download inside the first job's timeout.
#
# So nothing is hand-written any more. The alias list comes from
# `app/services/video_models.py` (the same table the runtime advertises to
# nal-net, so the download list and the capability list cannot disagree), and
# the file list for each alias comes from `engine-model-files.json` — the
# engine's own enumeration, captured by `scripts/refresh_engine_files.py`.
#
# It used to come from `Wan2GP/defaults/<model_type>.json` directly, and that
# was the second version of the same drift: the defaults file names the
# transformer and nothing else, so the list was short by a 13.2 GB text encoder
# that the first job then downloaded inside its own timeout. When the snapshot
# cannot answer, the transformer-only list is still emitted (the panel has to be
# able to fetch *something*) but the entry is flagged non-exhaustive.

_ENGINE_DEFAULTS_DIR = ENGINE_DIR / "defaults"

# Preferred build when a model_type offers several. Wan2GP picks by the user's
# quantisation setting; we take the quantised one, which is what `weights_gb`
# in the alias table was measured against.
#
# `_nvfp4` is first only where the card can run it. NVFP4 needs Blackwell
# (compute capability 10.0+); on anything older those weights are a download
# the GPU will refuse to load, which is the same failure as advertising a model
# whose files are missing, arriving later and costing more. Today no single
# model_type mixes an NVFP4 URL with another build -- upstream ships them as
# separate model_types (`i2v_nvfp4`, `ltx2_19B_nvfp4`), whose Blackwell
# requirement `_default_video_alias` already honours -- so this gate changes no
# current download. It is here because the day upstream *does* put both in one
# `URLs` list, the wrong choice is silent.
_PREFERRED_BUILD_MARKERS = ("_nvfp4", "int8_convrot", "Q4_K_M", "quanto")
_BLACKWELL_ONLY_MARKERS = ("_nvfp4",)


def _runnable_build_markers() -> tuple[str, ...]:
    """`_PREFERRED_BUILD_MARKERS` minus the builds this card cannot execute."""
    _, blackwell = _gpu_profile()
    if blackwell:
        return _PREFERRED_BUILD_MARKERS
    return tuple(m for m in _PREFERRED_BUILD_MARKERS if m not in _BLACKWELL_ONLY_MARKERS)


def _engine_model_def(model_type: str) -> dict[str, Any] | None:
    """Load `Wan2GP/defaults/<model_type>.json`, or None when absent."""
    path = _ENGINE_DEFAULTS_DIR / f"{model_type}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("model") or {}
    except (OSError, ValueError):
        return None


def _pick_main_url(urls: list[str]) -> list[str]:
    """Return the single build to download out of a model's `URLs` list.

    A model_type commonly ships bf16 *and* int8/nvfp4 of the same weights;
    downloading both doubles the disk cost for nothing.

    Preference is by what this card can run, not by size alone — see
    `_runnable_build_markers`.
    """
    if len(urls) <= 1:
        return list(urls)
    for marker in _runnable_build_markers():
        for url in urls:
            if marker in url:
                return [url]
    # No marker matched. Still refuse a build the card cannot execute when
    # there is any other; only fall back to the first URL when every one of
    # them is out of reach, because "download nothing" is not an answer the
    # panel can act on.
    skip = _BLACKWELL_ONLY_MARKERS if _runnable_build_markers() != _PREFERRED_BUILD_MARKERS else ()
    for url in urls:
        if not any(m in url for m in skip):
            return [url]
    return [urls[0]]


def _recursive_prop(model_type: str, prop: str, depth: int = 0) -> list[str]:
    """Resolve `prop` for `model_type` the way the engine does.

    A string value is not a URL — it is the name of another model_type whose
    *same property* is inherited (`wgp.get_model_recursive_prop`). Reading it
    as that model's main `URLs` instead would pull down a second, unquantised
    copy of the transformer.
    """
    if depth > 10:
        return []
    model_def = _engine_model_def(model_type)
    if model_def is None:
        return []
    value = model_def.get(prop)
    if not value:
        return []
    if isinstance(value, str):
        return _recursive_prop(value, prop, depth + 1)
    return list(value)


def _engine_urls(model_type: str) -> list[str]:
    """The transformer builds `model_type` is assembled from, in download order.

    NOT the complete file list — `defaults/<model_type>.json` names the
    transformer and sometimes a VAE, and nothing else. The text encoder, the
    upscalers and the tokenizer live in the handler's `query_model_def` /
    `query_model_files`, which only the engine can evaluate; see
    `_engine_required_files`. Kept for the callers that genuinely want "which
    checkpoint would we download for this model".
    """
    urls: list[str] = _pick_main_url(
        list((_engine_model_def(model_type) or {}).get("URLs") or [])
    )
    urls.extend(_recursive_prop(model_type, "preload_URLs"))
    urls.extend(_recursive_prop(model_type, "VAE_URLs"))

    ordered: list[str] = []
    for url in urls:
        if url not in ordered:
            ordered.append(url)
    return ordered


def _engine_local_path(url: str) -> str:
    """Where the engine stores `url`, relative to the Wan2GP directory.

    Mirrors `files_locator.get_download_location`: the basename lands directly
    in `ckpts/`, unless the entry carries an explicit `|<dir>` suffix.
    """
    head, _, alternate = url.partition("|")
    name = head.rsplit("/", 1)[-1]
    if alternate and not alternate.startswith("%"):
        return f"ckpts/{alternate.strip('/')}/{name}"
    return f"ckpts/{name}"


# ---------------------------------------------------------------------------
# Engine file snapshot
# ---------------------------------------------------------------------------
#
# `engine-model-files.json` is the only place the *complete* per-model file list
# exists outside a booted engine. Producing it needs torch and a GPU; consuming
# it needs neither, which is what lets the worker answer "are this alias's
# weights here?" before it ever advertises anything.
#
# Every entry fingerprints the engine files it was derived from. A Wan2GP
# revendor changes those hashes, the entry goes stale, and the alias degrades to
# "unknown" — which the runtime treats as "do not advertise". Stale beats wrong:
# a wrong list is what let a worker accept a job it then spent three hours
# cold-downloading inside.

_SNAPSHOT_UNREAD = object()
_snapshot_cache: Any = _SNAPSHOT_UNREAD
_freshness_cache: dict[str, bool] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _engine_snapshot() -> dict[str, Any] | None:
    """The parsed `engine-model-files.json`, or None when it is unusable."""
    global _snapshot_cache
    if _snapshot_cache is _SNAPSHOT_UNREAD:
        try:
            _snapshot_cache = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _snapshot_cache = None
        if not isinstance(_snapshot_cache, dict):
            _snapshot_cache = None
    return _snapshot_cache


def _snapshot_is_fresh(entry: dict[str, Any]) -> bool:
    """True when every engine file the entry was derived from is unchanged.

    An entry with no `sources` is never fresh: it records no way to be checked,
    and an unfalsifiable claim about 32 GB of weights is not one to act on.

    An `origin: external` entry is the exception, and not a loophole in that
    reasoning: it was never derived from the engine, so there is nothing a
    revendor could invalidate. The BitNet embedding weights are a fixed URL and
    a fixed path, and they mean the same thing at every engine version.
    """
    if entry.get("origin") == "external":
        return True
    sources = entry.get("sources") or {}
    if not sources:
        return False
    for rel_path, expected in sources.items():
        path = ENGINE_DIR / rel_path
        if not path.is_file():
            return False
        try:
            if _sha256(path) != expected:
                return False
        except OSError:
            return False
    return True


# The snapshot key under which `refresh_engine_files.py` records
# `query_core_shared_model_files()`. Not a model_type -- the engine has no such
# model -- but it lives in the same map and is enumerated the same way.
_SHARED_GROUP = "__shared__"


def _engine_required_files(model_type: str) -> list[dict[str, Any]] | None:
    """Every file the engine loads for `model_type`, or None if unknowable.

    None means one of two things, and both must be handled the same way by
    callers: there is no snapshot entry for this model_type, or the entry is
    stale. Neither is evidence of absence, and neither is evidence of presence.
    """
    snapshot = _engine_snapshot()
    if snapshot is None:
        return None
    entry = (snapshot.get("models") or {}).get(model_type)
    if not isinstance(entry, dict) or not entry.get("files"):
        return None
    fresh = _freshness_cache.get(model_type)
    if fresh is None:
        fresh = _snapshot_is_fresh(entry)
        _freshness_cache[model_type] = fresh
    if not fresh:
        return None
    return [dict(f) for f in entry["files"]]


def _dir_has_real_content(directory: Path) -> bool:
    """True when `directory` holds anything that is not download scaffolding."""
    try:
        children = list(directory.iterdir())
    except OSError:
        return False
    for child in children:
        if any(fnmatch.fnmatch(child.name, pat) for pat in _IGNORABLE_DIR_ENTRIES):
            continue
        return True
    return False


def _entry_is_present(base_dir: Path, fdef: dict[str, Any]) -> bool:
    """True when `fdef` is satisfied on disk.

    A directory never satisfies a `kind: "file"` entry and vice versa. The kind
    is declared, never inferred from the path — `Path("ace-step-v1-3.5b").suffix`
    is `".5b"`, so any suffix heuristic gets that one backwards.

    Presence at the final path is the whole check, deliberately. Both
    downloaders stage then rename (`download_file` writes `<name>.part`;
    `Wan2GP/shared/utils/download.py` downloads into `_temp*` and `shutil.move`s),
    so a file at its final name is a finished file. There is no size or hash
    check because there are no sizes or hashes to check against —
    `_video_model_entries` writes `"sha256": "", "size": 0` — and adding a fake
    one would imply an assurance we do not have.
    """
    rel_path = fdef.get("path", "")
    if not rel_path:
        return False
    full_path = base_dir / rel_path
    if fdef.get("kind", "file") == "dir":
        return full_path.is_dir() and _dir_has_real_content(full_path)
    if full_path.is_file():
        return True
    # `any_of` is the same weights under a different quantisation: the engine
    # picks its build from the server config, and an operator who set another
    # one has an equally loadable file.
    return any((base_dir / alt).is_file() for alt in fdef.get("any_of") or ())


def _entry_is_mid_download(base_dir: Path, fdef: dict[str, Any]) -> bool:
    """True when `fdef` shows an in-flight or abandoned download."""
    rel_path = fdef.get("path", "")
    if not rel_path:
        return False
    full_path = base_dir / rel_path
    if fdef.get("kind", "file") == "dir":
        return full_path.is_dir() and not _dir_has_real_content(full_path)
    return full_path.with_suffix(full_path.suffix + ".part").exists()


def _nominal_vram_gb(vram_mb: float) -> int:
    """Card class in GB. Re-exported from the video catalog, which owns the
    semantics; kept importable here so this module stays usable when the `app`
    package is absent (a models-only checkout)."""
    try:
        from app.services.video_models import nominal_vram_gb
    except Exception:  # noqa: BLE001 - fall back to the same arithmetic
        return round((vram_mb or 0) / 1024)
    return nominal_vram_gb(vram_mb)


@lru_cache(maxsize=1)
def _gpu_profile() -> tuple[float, bool]:
    """(VRAM in GB, is-Blackwell-or-newer) for the local GPU.

    Returns (0.0, False) when there is no usable nvidia-smi, which makes every
    video model optional rather than falsely marking one required.

    "The local GPU" is the card with the most VRAM, not the one nvidia-smi
    happens to list first. This asked for line 0, so on a two-card machine the
    fitting decision -- which video model is worth downloading at all -- could
    be made against the smaller card while the engine loaded onto the larger
    one. The visible symptom is the quiet one: a capable machine told that no
    video model fits it.

    The probe lives in `worker_agent.gpu`. When that is absent -- a checkout
    with the catalog and nothing else -- this reports no GPU, which is the same
    conservative answer it already gives for an unreadable nvidia-smi.

    Cached: this shells out to `nvidia-smi` with a ten-second timeout, and
    `_pick_main_url` now asks once per model_type -- 40-odd probes to answer a
    question whose answer cannot change inside one process. Tests that need a
    different card call `_gpu_profile.cache_clear()`.
    """
    try:
        from worker_agent.gpu import best_gpu
    except Exception:  # noqa: BLE001 - a models-only checkout has no worker_agent
        return 0.0, False

    gpu = best_gpu(compute_cap=True)
    if gpu is None:
        return 0.0, False
    try:
        vram_gb = float(_nominal_vram_gb(float(gpu.vram_mb)))
    except ValueError:
        return 0.0, False
    try:
        major = int(str(gpu.compute_cap).split(".")[0])
    except ValueError:
        major = 0
    return vram_gb, major >= 10


def _default_video_alias(specs, preference, vram_gb: float, blackwell: bool) -> str | None:
    """The one video model this machine should be told to download.

    "Required" cannot be a fixed alias: LTX-2.5 needs 24 GB, its NVFP4 build
    needs a Blackwell card, and the generic default needs 16 GB. Marking any of
    them required unconditionally either wastes a download on a card that will
    decline every job for it, or hides the best model the card can actually run.
    So we pick the best *fitting* one and mark only that.
    """
    fitting = {
        s.alias
        for s in specs
        if s.min_vram_gb <= vram_gb and (blackwell or not s.requires_blackwell)
    }
    for alias in preference:
        if alias in fitting:
            return alias
    return None


def video_fit_report() -> dict[str, Any]:
    """Can this card run any video model, and if not, what would it take?

    `required_total == 0` is not one condition, it is three, and the panel drew
    the same conclusion from all of them:

      * every required model is already present -- genuinely ready;
      * `nvidia-smi` could not be read, so `_gpu_profile` returns 0.0 GB and
        marks nothing required on purpose rather than guessing wrong;
      * the card is real and below every video model's floor.

    Only the first is readiness. The third is a card that will poll forever and
    win no video job, and the worker said "Everything is set up" to it.

    Deliberately scoped to video. An 8 GB card still serves image_gen through
    the t2i runtime, which advertises VRAM-fitting aliases, plus LLM and
    embeddings on the CPU runtimes. "No video" is not "cannot earn", and saying
    the stronger thing would be its own false alarm.
    """
    try:
        from app.services import video_models
    except Exception:  # noqa: BLE001 - the panel must still render without it
        return {"known": False, "vram_gb": 0.0, "fits_any": False, "min_required_gb": 0}

    specs = list(video_models.all_specs())
    vram_gb, blackwell = _gpu_profile()
    if not specs:
        return {"known": False, "vram_gb": vram_gb, "fits_any": False, "min_required_gb": 0}

    fits_any = any(
        s.min_vram_gb <= vram_gb and (blackwell or not s.requires_blackwell) for s in specs
    )
    # The floor a non-Blackwell card has to clear; a Blackwell card may clear a
    # lower one, which is why the flag is part of the fitting test above and not
    # of this number.
    reachable = [s.min_vram_gb for s in specs if blackwell or not s.requires_blackwell]
    return {
        "known": vram_gb > 0,
        "vram_gb": vram_gb,
        "fits_any": fits_any,
        "min_required_gb": min(reachable) if reachable else 0,
    }


def _video_model_entries() -> list[dict[str, Any]]:
    """Downloadable entries for every alias the runtime advertises."""
    try:
        from app.services import video_models
    except Exception:  # noqa: BLE001 - catalog must still load without the app package
        return []

    specs = list(video_models.all_specs())
    vram_gb, blackwell = _gpu_profile()
    required_alias = _default_video_alias(
        specs,
        getattr(video_models, "DEFAULT_DOWNLOAD_PREFERENCE", ()),
        vram_gb,
        blackwell,
    )

    # Which alias speaks for a checkpoint several aliases share.
    #
    # `t2v`, `i2v` and `ltx2.5` are now three names for one file. Listing the
    # download three times would be wrong, so exactly one alias represents it —
    # but it must be the alias `required_alias` can actually name. Taking the
    # first DECLARED one (which is what this did) silently broke that the moment
    # `t2v` was repointed at LTX-2.5: `t2v` came first in the table, `ltx2.5`
    # got no entry, and `required` was therefore False on every entry in the
    # catalog. The panel would have shown a full list and told the worker to
    # download nothing at all — no error, no empty list, just a fleet that never
    # fetched a model.
    #
    # So the representative is the one the download preference ranks highest,
    # and declaration order only breaks ties among aliases it does not mention.
    preference = list(getattr(video_models, "DEFAULT_DOWNLOAD_PREFERENCE", ()))

    def _rank(spec) -> tuple[int, int]:  # noqa: ANN001 - VideoModelSpec
        try:
            return (preference.index(spec.alias), 0)
        except ValueError:
            return (len(preference), specs.index(spec))

    representative = {}
    for spec in specs:
        current = representative.get(spec.model_type)
        if current is None or _rank(spec) < _rank(current):
            representative[spec.model_type] = spec

    entries: list[dict[str, Any]] = []
    seen_model_types: set[str] = set()
    for spec in specs:
        if spec.model_type in seen_model_types:
            continue
        if representative[spec.model_type] is not spec:
            continue
        seen_model_types.add(spec.model_type)

        # The complete list when the snapshot can supply it, the transformer
        # alone when it cannot. The entry is emitted either way — the panel must
        # still be able to fetch the checkpoint for a model we cannot fully
        # enumerate — but `files_exhaustive` records which of the two it is, so
        # nothing downstream mistakes a short list for a satisfied one.
        required = _engine_required_files(spec.model_type)
        if required is None:
            urls = _engine_urls(spec.model_type)
            if not urls:
                continue
            files = [{"path": _engine_local_path(u), "url": u, "kind": "file"} for u in urls]
        else:
            files = required

        note = ""
        if spec.requires_blackwell:
            note = " Requires a Blackwell GPU (RTX 50-series or newer)."
        elif spec.min_vram_gb > vram_gb > 0:
            note = f" Needs about {spec.min_vram_gb} GB of VRAM."

        entries.append(
            {
                "id": spec.alias,
                "name": spec.label,
                "category": "generation",
                "description": spec.description + note,
                "required": spec.alias == required_alias,
                "size_bytes": int(spec.weights_gb * 1_000_000_000),
                "files_exhaustive": required is not None,
                "files": [{**f, "sha256": "", "size": 0} for f in files],
            }
        )

    shared = _engine_shared_entry(needed=required_alias is not None)
    if shared is not None:
        entries.append(shared)
    return entries


def _engine_shared_entry(*, needed: bool) -> dict[str, Any] | None:
    """The preprocessors every video generation loads, as one downloadable.

    `download_models` opens with `process_files_def(**query_core_shared_model_files())`
    (wgp.py:3586) before it has even looked at which model was asked for, so
    these files are not a per-feature extra: pose, depth, flow, scribble,
    wav2vec, roformer, pyannote and the face detector are fetched on the way to
    *any* generation, on every machine, once.

    We were pre-fetching each model's own weights and then leaving the engine
    twenty-one files to go and get for itself, which cost three things:

    - Our downloader tries the R2 mirror before HuggingFace (`_download_sources`).
      The engine only knows the HuggingFace URL.
    - Ours runs at setup, where a slow fetch is just a slow setup. The engine's
      runs inside a job that is already being timed, where the same fetch is a
      failed job.
    - "Download everything you need in order to earn" was quietly missing
      twenty-one files, so an operator who had done exactly what the panel asked
      still had a first generation that stopped to download.

    What it does *not* cost is a restart from zero, and an earlier version of
    this docstring said otherwise. There are two unrelated download functions in
    `Wan2GP/shared/utils/download.py`, and only one of them is the notorious
    one: `download_file` (line 212) stages under `_temp{time.time()}`, a fresh
    directory per call, so its resume state can never be found twice -- that is
    the checkpoint path, and the measured 3h04m LTX-2 text-encoder failure was
    on it. These files go through `process_files_def` (line 111), which hands
    `hf_hub_download` a stable `local_dir` and does resume. Worth moving for the
    three reasons above; not an emergency.

    One entry rather than twenty-one appended to each model, because that is
    what they are: shared. Seven copies of the same list would download the same
    bytes under seven names and misreport every model's size.

    `needed` tracks the video models themselves. Where no model fits this card
    there is nothing to preprocess for, and a required entry would be several
    gigabytes downloaded for a capability the worker cannot offer either way.

    None when the snapshot cannot vouch for the list -- no entry at all rather
    than a partial one. That is the behaviour we already had, and a short list
    presented as complete would be worse than no list.
    """
    files = _engine_required_files(_SHARED_GROUP)
    if not files:
        return None
    return {
        "id": "engine-shared",
        "name": "Engine shared preprocessors",
        "category": "generation",
        "description": (
            "Pose, depth, optical flow, scribble, face detection and the audio "
            "models. The engine loads these before any video generation, "
            "whichever model is used."
        ),
        "required": needed,
        # Left unset rather than estimated: the snapshot records no sizes, and
        # `size_display` renders 0 as "unknown", which is the true answer.
        "size_bytes": 0,
        "files_exhaustive": True,
        "files": [{**f, "sha256": "", "size": 0} for f in files],
    }


# These entries are `files_exhaustive` and the video ones mostly are not, which
# looks backwards until you look at what they declare: each one is a whole
# repository or tarball unpacked into a single directory. There is no second
# file to have been forgotten — the entry *is* the model — so "the directory has
# real content" is the complete answer for them in a way it never was for a
# checkpoint whose text encoder lives somewhere else entirely.
DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "id": "molmo2-4b",
        "name": "Molmo2 4B (Vision)",
        "category": "vision",
        "description": "Quality analysis, artifact detection, face detection. 9GB VRAM.",
        "required": False,
        "size_bytes": 8_500_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/molmo2-4b",
                "kind": "dir",
                "url": "hf://allenai/Molmo2-4B",
                "sha256": "",
                "size": 8_500_000_000,
            },
        ],
    },
    {
        "id": "videomind-2b",
        "name": "VideoMind 2B (Temporal)",
        "category": "vision",
        "description": "Temporal consistency, script compliance analysis. 4GB VRAM.",
        "required": False,
        "size_bytes": 4_000_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/videomind-2b",
                "kind": "dir",
                "url": "hf://yeliudev/VideoMind-2B",
                "sha256": "",
                "size": 4_000_000_000,
            },
        ],
    },
    {
        "id": "sdxl-inpaint",
        "name": "Stable Diffusion XL Inpainting",
        "category": "inpaint",
        "description": "Image inpainting and editing. Required for inpaint endpoints.",
        "required": False,
        "size_bytes": 6_500_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/sdxl-inpaint",
                "kind": "dir",
                "url": "hf://diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                "sha256": "",
                "size": 6_500_000_000,
            },
        ],
    },
    {
        "id": "sam2-base",
        "name": "SAM2 (Segment Anything 2)",
        "category": "segment",
        "description": "Image and video segmentation. Required for masking tools.",
        "required": False,
        "size_bytes": 350_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/sam2",
                "kind": "dir",
                "url": "hf://facebook/sam2-hiera-base-plus",
                "sha256": "",
                "size": 350_000_000,
            },
        ],
    },
    {
        "id": "rife-4.22",
        "name": "RIFE (Frame Interpolation)",
        "category": "enhance",
        "description": "Increase video FPS via AI frame interpolation.",
        "required": False,
        "size_bytes": 30_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/rife",
                "kind": "dir",
                "url": "",
                "sha256": "",
                "size": 30_000_000,
            },
        ],
    },
    {
        "id": "esrgan-4x",
        "name": "Real-ESRGAN (Upscaling)",
        "category": "enhance",
        "description": "AI video upscaling 2x-4x resolution.",
        "required": False,
        "size_bytes": 67_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": ".hf_cache/esrgan",
                "kind": "dir",
                "url": "",
                "sha256": "",
                "size": 67_000_000,
            },
        ],
    },
    # ────────────────────────────────────────────
    # UE Worlds models (3D generation)
    # ────────────────────────────────────────────
    {
        "id": "hunyuan3d-dit-v2-mini",
        "name": "Hunyuan3D DiT v2 Mini",
        "category": "3d_generation",
        "runtime": "ue_worlds",
        "description": "Text/image to 3D mesh generation. Fast turbo variant.",
        "required": False,
        "size_bytes": 30_000_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/hunyuan3d/hunyuan3d-dit-v2-mini",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/hunyuan3d-dit-v2-mini.tar",
                "sha256": "",
                "size": 30_000_000_000,
            },
        ],
    },
    {
        "id": "hunyuan3d-paint-v2",
        "name": "Hunyuan3D Paint v2",
        "category": "3d_texture",
        "runtime": "ue_worlds",
        "description": "High-resolution PBR texture synthesis for 3D meshes.",
        "required": False,
        "size_bytes": 5_000_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/hunyuan3d/hunyuan3d-paint-v2-0",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/hunyuan3d-paint-v2.tar",
                "sha256": "",
                "size": 5_000_000_000,
            },
        ],
    },
    {
        "id": "trellis-image-large",
        "name": "TRELLIS Image Large",
        "category": "3d_generation",
        "runtime": "ue_worlds",
        "description": "Microsoft TRELLIS: Image to 3D with structured latents. 12GB VRAM.",
        "required": False,
        "size_bytes": 3_100_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/trellis/trellis-image-large",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/trellis-image-large.tar",
                "sha256": "",
                "size": 3_100_000_000,
            },
        ],
    },
    {
        "id": "partcrafter",
        "name": "PartCrafter (Structured 3D)",
        "category": "3d_generation",
        "runtime": "ue_worlds",
        "description": "Structured 3D mesh with part-level decomposition. 10GB VRAM.",
        "required": False,
        "size_bytes": 3_800_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/partcrafter/partcrafter-weights",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/partcrafter.tar",
                "sha256": "",
                "size": 3_800_000_000,
            },
        ],
    },
    {
        "id": "rmbg-1.4",
        "name": "RMBG 1.4 (Background Removal)",
        "category": "3d_preprocess",
        "runtime": "ue_worlds",
        "description": "Background removal for image preprocessing. Required for image-to-3D.",
        "required": False,
        "size_bytes": 802_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/rmbg/rmbg-1.4",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/rmbg-1.4.tar",
                "sha256": "",
                "size": 802_000_000,
            },
        ],
    },
    {
        "id": "florence2-base",
        "name": "Florence-2 Base (Vision)",
        "category": "3d_preprocess",
        "runtime": "ue_worlds",
        "description": "Microsoft vision foundation model. Captioning, detection, segmentation.",
        "required": False,
        "size_bytes": 500_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/florence2/florence-2-base",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/florence2-base.tar",
                "sha256": "",
                "size": 500_000_000,
            },
        ],
    },
    {
        "id": "pbrify",
        "name": "PBRify (Texture Upscaler)",
        "category": "3d_texture",
        "runtime": "ue_worlds",
        "description": "PBR map generation: normal, roughness, height maps.",
        "required": False,
        "size_bytes": 151_000_000,
        "files_exhaustive": True,
        "files": [
            {
                "path": "models/pbrify/pbrify-weights",
                "kind": "dir",
                "url": "https://models.nal.digital/ue-worlds/pbrify.tar",
                "sha256": "",
                "size": 151_000_000,
            },
        ],
    },
    # ────────────────────────────────────────────
    # Music generation (ACE-Step 1.5) is deliberately NOT listed here.
    #
    # The entry that used to sit at this spot described ACE-Step **v1** and
    # pointed `model_manager` at `hf://ACE-Step/ACE-Step-v1-3.5B`. The music
    # runtime no longer loads that: it runs the ACE-Step 1.5 engine out of its
    # own Python 3.12 venv (`thirdparty/ACE-Step-1.5`, see
    # `runtimes/ace_step_runtime.py`), and that engine downloads its own DiT and
    # LM weights from HuggingFace on the first generation via
    # `acestep.model_downloader`. Two downloaders racing for one runtime's
    # weights is worse than none, and the 7.5 GB this used to fetch would now be
    # fetched and never read.
    #
    # The consequence is deliberate and worth stating: the model manager's
    # "MUSIC GENERATION (ACE-Step)" section is now empty, so it does not render.
    # Installing the music runtime is a separate step and does not go through
    # this catalog.
    # ────────────────────────────────────────────
]


# ---------------------------------------------------------------------------
# Manifest management
# ---------------------------------------------------------------------------

def _fetch_remote_manifest() -> list[dict]:
    """The R2 manifest, stripped of the one claim it is not entitled to make.

    `files_exhaustive` means "this list is everything the engine loads for this
    model". That is a fact about *this* checkout's engine — which handler
    version, which `text_encoder_URLs` — and it is answered locally by
    `engine-model-files.json`. A bucket on the internet cannot know it, the
    fetch is unauthenticated and unsigned, and believing a remote `true` over a
    short list is exactly the failure this whole file was rewritten to stop.
    So the flag is forced off for anything that arrives this way; the entry is
    still usable, it is just not treated as a satisfied one.
    """
    if not REMOTE_MANIFEST_URL:
        return []
    try:
        with urllib.request.urlopen(REMOTE_MANIFEST_URL, timeout=5) as req:
            data = json.loads(req.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - no manifest is a normal offline case
        return []
    models = data.get("models") or []
    if not isinstance(models, list):
        return []
    out: list[dict] = []
    for entry in models:
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        if entry.get("files_exhaustive"):
            _emit(
                f"  {C.YELLOW}remote manifest claims files_exhaustive for "
                f"{entry['id']} — ignoring, that is a local fact{C.RESET}"
            )
        out.append({**entry, "files_exhaustive": False})
    return out


def load_manifest() -> list[ModelDef]:
    """Load the model manifest.

    Built-in first, and that ordering is deliberate. The video entries are
    generated from the engine's own definitions (`_video_model_entries`), so for
    those models the local answer *is* ground truth and nothing remote can
    improve on it. Letting the remote list win outright — which is what this did
    — meant one stale file in a bucket replaced every engine-derived entry with
    a non-exhaustive one, every video alias read `unknown`, and every worker in
    the fleet quietly stopped advertising video. Safe, but a kill switch nobody
    meant to build.

    So: remote and the local cache *add* models and may override entries the
    engine cannot enumerate here; they never displace one it can. That keeps the
    point of a remote manifest — shipping a new model without shipping a new
    worker — without giving it authority over what this machine can see for
    itself.
    """
    builtin = _video_model_entries() + DEFAULT_MODELS
    by_id: dict[str, dict] = {}

    for entry in _fetch_remote_manifest():
        by_id[entry["id"]] = entry

    if MANIFEST_FILE.exists():
        try:
            with open(MANIFEST_FILE, encoding="utf-8") as f:
                cached = json.load(f).get("models") or []
        except (OSError, ValueError):
            cached = []
        for entry in cached:
            if isinstance(entry, dict) and "id" in entry:
                by_id.setdefault(entry["id"], entry)

    for entry in builtin:
        # Authoritative only where it is derived from the engine. A built-in
        # entry that is itself non-exhaustive carries no more weight than a
        # remote one, so it does not evict it.
        if entry.get("files_exhaustive") or entry["id"] not in by_id:
            by_id[entry["id"]] = entry

    order = [e["id"] for e in builtin]
    order += [i for i in by_id if i not in order]
    raw = [by_id[i] for i in order if i in by_id]

    models = []
    for m in raw:
        models.append(ModelDef(
            id=m["id"],
            name=m["name"],
            category=m.get("category", "other"),
            description=m.get("description", ""),
            size_bytes=m.get("size_bytes", 0),
            required=m.get("required", False),
            files=m.get("files", []),
            runtime=m.get("runtime", "wan2gp"),
            files_exhaustive=m.get("files_exhaustive", False),
        ))
    return models


def load_state() -> dict:
    """Load models download state (what's been downloaded and verified)."""
    if MODELS_STATE_FILE.exists():
        with open(MODELS_STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"downloaded": {}}


def save_state(state: dict) -> None:
    MODELS_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MODELS_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# File verification
# ---------------------------------------------------------------------------

def verify_file(path: Path, expected_sha256: str = "", expected_size: int = 0) -> bool:
    """Check if a file exists and matches expected hash/size."""
    if not path.exists():
        return False

    # Size check (fast)
    if expected_size > 0:
        actual_size = path.stat().st_size
        # Allow 5% tolerance for slightly different model versions
        if actual_size < expected_size * 0.95:
            return False

    # SHA256 check (slow but definitive)
    if expected_sha256:
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(_CHUNK)
                if not chunk:
                    break
                sha.update(chunk)
        if sha.hexdigest() != expected_sha256:
            return False

    return True


def check_model_status(model: ModelDef) -> str:
    """'ok', 'partial', 'missing' or 'unknown' for `model`'s files on disk.

    'unknown' is not a soft 'missing'. It means the question cannot be answered:
    either there are no declared files, or the declaration does not claim to be
    complete (`files_exhaustive`). Callers must not read it as either presence or
    absence — the runtime, which routes real jobs on the answer, declines to
    advertise on it.

    'ok' is presence at the final path, and nothing more. Both downloaders stage
    then rename — `download_file` writes `<name>.part`, and
    `Wan2GP/shared/utils/download.py` moves out of `_temp*` — so a file at its
    final name is a finished file, and that is a sound completeness signal. There
    is deliberately no size or hash check: no sizes or hashes exist for these
    entries (`_video_model_entries` writes `"sha256": "", "size": 0`), and a
    fabricated one would imply an assurance we do not have.
    """
    if not model.files:
        return "unknown"
    if not model.files_exhaustive:
        return "unknown"

    base_dir = RUNTIME_DIRS.get(model.runtime, ROOT)

    declared = [f for f in model.files if f.get("path")]
    if not declared:
        return "unknown"

    found = 0
    for fdef in declared:
        # A download in flight leaves `<name>.part`, or a directory holding only
        # `_temp*` scaffolding. Either way the model is on its way in, not here:
        # the panel used to say "required model installed" while the progress
        # bar was still moving.
        if _entry_is_mid_download(base_dir, fdef):
            return "partial"
        if _entry_is_present(base_dir, fdef):
            found += 1

    if found == 0:
        return "missing"
    if found < len(declared):
        return "partial"
    return "ok"


# ---------------------------------------------------------------------------
# Download with progress
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _checksums() -> dict[str, dict]:
    """path -> {"sha256", "size"}, or empty when the file is absent."""
    try:
        data = json.loads(CHECKSUMS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    files = data.get("files")
    return files if isinstance(files, dict) else {}


def _engine_rel(dest: Path) -> str:
    """`dest` as a manifest path (`ckpts/...`), or "" if it is not one."""
    try:
        return dest.resolve().relative_to(ENGINE_DIR.resolve()).as_posix()
    except (ValueError, OSError):
        return ""


def _expected_sha256(dest: Path) -> str:
    rel = _engine_rel(dest)
    return (_checksums().get(rel) or {}).get("sha256", "") if rel else ""


def _download_sources(url: str, dest: Path) -> list[tuple[str, str]]:
    """(url, where) to try, in order. Our mirror first, then the origin.

    A `hf://` URL is a repo reference handled by huggingface_hub rather than a
    file fetch, so it has no mirror form and is passed straight through.
    """
    if not url or url.startswith("hf://"):
        return [(url, "origin")]
    rel = _engine_rel(dest)
    out: list[tuple[str, str]] = []
    if rel and MIRROR_BASE_URL:
        out.append((f"{MIRROR_BASE_URL}/{rel}", "mirror"))
    out.append((url, "origin"))
    return out


def download_file(url: str, dest: Path, expected_size: int = 0,
                  label: str = "") -> bool:
    """Download a file, preferring our mirror, and verify it when we can.

    Each source is tried in turn. A source that produces the wrong bytes is not
    retried and does not poison the next one: the partial file is removed
    first, because resuming a fetch from a different origin would splice two
    files together and the result would fail the digest check with no clue as
    to why.

    Verification happens only where `model-checksums.json` has an entry. Most
    of the catalogue has none yet, and for those this behaves exactly as it did
    before -- presence at the final path is the whole check. That is the honest
    position: `engine-model-files.json` carries `"sha256": ""` for every file,
    and a hash we did not compute ourselves would be an assurance we do not
    have.
    """
    sources = _download_sources(url, dest)
    expected = _expected_sha256(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for index, (candidate, where) in enumerate(sources):
        if index and tmp.exists():
            tmp.unlink()
        if not _download_one(candidate, dest, expected_size, label):
            continue
        if not expected:
            return True
        actual = _sha256(dest)
        if actual == expected:
            return True
        _emit(
            f"  {C.BRED}x {label or dest.name} from {where} does not match its "
            f"recorded digest{C.RESET}"
        )
        dest.unlink(missing_ok=True)

    if expected and len(sources) > 1:
        _emit(f"  {C.BRED}x No source produced the expected {label or dest.name}{C.RESET}")
    return False


def _download_one(url: str, dest: Path, expected_size: int = 0,
                  label: str = "") -> bool:
    """Download from one URL with progress bar and resume support.

    Returns True on success.
    """
    if url.startswith("hf://"):
        # HuggingFace download — delegate to huggingface_hub if available
        return _download_hf(url[5:], dest, label)

    if not url:
        _emit(f"  {C.BYELLOW}⚠ No download URL for {label or dest.name}{C.RESET}")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    resume_from = 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        resume_from = tmp.stat().st_size

    headers = {}
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"

    try:
        req = urllib.request.Request(url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=30)

        total = expected_size or int(resp.headers.get("Content-Length", 0))
        if resp.status == 206:  # Partial content (resume)
            total = resume_from + int(resp.headers.get("Content-Length", 0))
        current = resume_from

        start_time = time.monotonic()
        last_print = 0

        mode = "ab" if resume_from > 0 else "wb"
        with open(tmp, mode) as f:
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                current += len(chunk)

                # Update progress bar (max 10 times/sec)
                now = time.monotonic()
                if now - last_print >= 0.1:
                    elapsed = now - start_time
                    speed = (current - resume_from) / elapsed if elapsed > 0 else 0
                    eta = (total - current) / speed if speed > 0 and total > 0 else 0
                    bar = _progress_bar(current, total, width=30, speed=speed,
                                        eta=eta, label=label)
                    _emit(bar, percent=_percent_of(current, total), transient=True)
                    last_print = now

        # Final progress
        elapsed = time.monotonic() - start_time
        speed = (current - resume_from) / elapsed if elapsed > 0 else 0
        bar = _progress_bar(current, total, width=30, speed=speed, eta=0, label=label)
        _emit(bar, percent=_percent_of(current, total), transient=True)
        _emit("")

        # A dropped connection ends `resp.read()` with an empty chunk and no
        # exception, so "the loop finished" is NOT the same as "we got the
        # file". Without this check a truncated checkpoint was moved into place
        # and reported as a success -- and the engine would only find out when
        # it tried to load it. The `.part` is kept so the next attempt resumes
        # from where this one stopped rather than starting over.
        if total > 0 and current < total:
            _emit("")
            _emit(
                f"  {C.BRED}x Incomplete: {label or dest.name} got "
                f"{_human_size(current)} of {_human_size(total)}. "
                f"Run the download again to resume.{C.RESET}"
            )
            return False

        # Move to final destination
        if dest.exists():
            dest.unlink()
        shutil.move(str(tmp), str(dest))
        return True

    except (urllib.error.URLError, OSError) as exc:
        _emit(f"\n  {C.BRED}✗ Download failed: {exc}{C.RESET}")
        return False


def _download_hf(repo_id: str, dest: Path, label: str = "") -> bool:
    """Download from HuggingFace using huggingface_hub if available,
    otherwise print instructions.

    This is the one path whose progress we do not produce ourselves.
    `snapshot_download` counts it for us if handed a `tqdm_class`, so the
    percentage is real; everything else it writes -- deprecation warnings,
    per-file byte bars -- is only available by capturing the stream.

    Both of those are for a listening sink and nobody else. With no sink there
    is no redirect at all: `snapshot_download` draws on the terminal it was
    always drawing on, and the terminal front-end behaves exactly as it did
    before any of this. Capturing there would route the console back into
    itself for no gain.

    The capture is still `redirect_stdout`, and `redirect_stdout` is still
    process-wide. What changed is how long it lasts: the panel used to hold it
    across an entire multi-gigabyte download, and it now covers one call on the
    `hf://` entries alone. Narrower, and honestly still not thread-safe -- there
    is no callback in `huggingface_hub` to do better with.
    """
    try:
        from huggingface_hub import snapshot_download

        _emit(f"  {C.BCYAN}Downloading {label or repo_id} from HuggingFace...{C.RESET}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        sink = _progress_sink.get()
        extra: dict[str, Any] = {}
        with contextlib.ExitStack() as stack:
            if sink is not None:
                forwarded = _EmitWriter(sink)
                stack.enter_context(contextlib.redirect_stdout(forwarded))
                stack.enter_context(contextlib.redirect_stderr(forwarded))
                counter = _hf_progress_class(sink)
                if counter is not None:
                    extra["tqdm_class"] = counter
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(dest),
                local_dir_use_symlinks=False,
                **extra,
            )
        _emit(f"  {C.BGREEN}✓ {label or repo_id} downloaded{C.RESET}")
        return True

    except ImportError:
        _emit(f"  {C.BYELLOW}⚠ huggingface_hub not installed. Install with:{C.RESET}")
        _emit("    pip install huggingface_hub")
        return False
    except Exception as exc:
        _emit(f"  {C.BRED}✗ HuggingFace download failed: {exc}{C.RESET}")
        return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_DISK_CACHE: tuple[float, int, list[str]] | None = None
_DISK_CACHE_TTL = 60.0


def _model_trees() -> list[Path]:
    """The directories the models actually live in.

    Derived from the manifest rather than hardcoded, so a new runtime does not
    quietly stop being counted. For each declared file we take the FIRST path
    segment under its runtime's base — `ckpts/...`, `.hf_cache/...` — because
    what we want to measure is the tree, not the listed files. The gap between
    the two is the whole point: an engine pulls tokenizers, VAEs, configs and
    alternate quantisations that no manifest entry names, and those are on the
    disk whether or not anything declared them.
    """
    trees: dict[str, Path] = {}
    for m in load_manifest():
        base = RUNTIME_DIRS.get(m.runtime, ROOT)
        for fdef in m.files:
            rel = (fdef.get("path") or "").replace("\\", "/").strip("/")
            if not rel:
                continue
            top = rel.split("/", 1)[0]
            candidate = base / top
            # A file sitting directly in the runtime base would make the tree
            # the whole engine checkout, code included. Measure the base itself
            # only when it IS a dedicated cache directory.
            if candidate.is_file():
                candidate = base
            trees[str(candidate)] = candidate
    return sorted(trees.values(), key=str)


def disk_usage(force: bool = False) -> tuple[int, list[str]]:
    """Bytes actually occupied by the model trees, and which trees were counted.

    Cached: on a fleet machine this walks tens of thousands of files, and the
    status panel polls. `force` is for the case where somebody just finished a
    download and wants to see it.
    """
    global _DISK_CACHE
    now = time.time()
    if not force and _DISK_CACHE is not None and now - _DISK_CACHE[0] < _DISK_CACHE_TTL:
        return _DISK_CACHE[1], _DISK_CACHE[2]

    total = 0
    counted: list[str] = []
    seen: set[str] = set()
    for tree in _model_trees():
        # `Path.is_dir()` is only forgiving about *absent*: it swallows ENOENT,
        # ENOTDIR, EBADF and ELOOP and re-raises everything else. `RUNTIME_DIRS`
        # points at whole drives (`D:/Developer/AI/ML_Models/nalworlds-gen`), so
        # the errors it re-raises are the ordinary ones — a disconnected
        # external disk, a dead network mount, a directory the service account
        # cannot read. Any of those took `disk_usage` down, and the panel polls
        # it for the status page. A tree we cannot look at contributes nothing;
        # it does not end the measurement of the trees we can.
        try:
            if not tree.is_dir():
                continue
        except OSError as e:
            logger.warning("Skipping model tree %s: %s", tree, e)
            continue
        counted.append(str(tree))
        for dirpath, _dirnames, filenames in os.walk(tree):
            for name in filenames:
                fp = os.path.join(dirpath, name)
                try:
                    st = os.stat(fp)
                except OSError:
                    # Vanished mid-walk, or a symlink to nowhere. A missing file
                    # is worth zero bytes, not a failed measurement.
                    continue
                # Hardlinks and junctions are how a shared HF cache is laid out;
                # counting one twice would inflate the number we are fixing.
                key = f"{st.st_dev}:{st.st_ino}"
                if st.st_ino and key in seen:
                    continue
                if st.st_ino:
                    seen.add(key)
                total += st.st_size

    _DISK_CACHE = (now, total, counted)
    return total, counted


def get_models_summary() -> dict[str, Any]:
    """Quick summary for the launcher UI status panel."""
    models = load_manifest()
    total = len(models)
    ok = sum(1 for m in models if check_model_status(m) == "ok")
    required_ok = sum(1 for m in models if m.required and check_model_status(m) == "ok")
    required_total = sum(1 for m in models if m.required)
    total_size = sum(m.size_bytes for m in models)
    installed_size = sum(m.size_bytes for m in models if check_model_status(m) == "ok")

    # The panel said "On disk" and showed `installed_size` -- the sum of the
    # sizes the MANIFEST declares for models it believes are present. On a real
    # machine that read 12.7 GB while the model trees held 40.35 GB, because an
    # engine pulls plenty the manifest never named. Both numbers are useful and
    # they are not the same number, so report both and label them honestly.
    try:
        on_disk_bytes, trees = disk_usage()
    except OSError:
        on_disk_bytes, trees = 0, []

    return {
        "total": total,
        "installed": ok,
        "required_installed": required_ok,
        "required_total": required_total,
        "total_size": _human_size(total_size),
        "declared_size": _human_size(installed_size),
        # Retained under the old key so an older panel keeps rendering; new
        # callers should read `declared_size` / `on_disk_size`.
        "installed_size": _human_size(installed_size),
        "on_disk_size": _human_size(on_disk_bytes) if on_disk_bytes else "",
        "on_disk_bytes": on_disk_bytes,
        "measured_trees": trees,
    }


def print_models_status() -> None:
    """Print detailed model status table."""
    models = load_manifest()

    _print()
    _print(f"  {C.BOLD}Model Status{C.RESET}")
    _print(f"  {'─' * 70}")

    # Group by runtime first, then category
    by_runtime: dict[str, list[ModelDef]] = {}
    for m in models:
        by_runtime.setdefault(m.runtime, []).append(m)

    runtime_names = {
        "wan2gp": "VIDEO GENERATION (Wan2GP)",
        "ue_worlds": "3D GENERATION (UE Worlds)",
        "ace_step": "MUSIC GENERATION (ACE-Step)",
        "ollama": "LLM (Ollama)",
    }

    for rt_id in ["wan2gp", "ue_worlds", "ace_step", "ollama"]:
        rt_models = by_runtime.get(rt_id, [])
        if not rt_models:
            continue

        _print(f"\n  {C.BCYAN}{C.BOLD}{runtime_names.get(rt_id, rt_id.upper())}{C.RESET}")

        for m in rt_models:
            status = check_model_status(m)

            if status == "ok":
                icon = f"{C.BGREEN}✓{C.RESET}"
                status_text = f"{C.BGREEN}installed{C.RESET}"
            elif status == "partial":
                icon = f"{C.BYELLOW}◐{C.RESET}"
                status_text = f"{C.BYELLOW}partial{C.RESET}"
            else:
                icon = f"{C.DIM}○{C.RESET}"
                status_text = f"{C.DIM}not installed{C.RESET}"

            req = f" {C.BRED}*{C.RESET}" if m.required else "  "
            _print(f"    {icon}{req} {m.name:<35} {m.size_human:>8}  {status_text}")
            if m.description:
                _print(f"         {C.DIM}{m.description}{C.RESET}")

    _print(f"\n  {C.DIM}{C.BRED}*{C.RESET}{C.DIM} = required for basic operation{C.RESET}")
    _print()


def download_model(model: ModelDef) -> bool:
    """Download all files for a single model. Returns True on success."""
    _emit(f"\n  {C.BOLD}Downloading: {model.name}{C.RESET} ({model.size_human})")

    state = load_state()
    success = True

    # The same base directory `check_model_status` reads. It used to be
    # `ENGINE_DIR` unconditionally, which ignored `model.runtime`: every
    # ue_worlds and ace_step model downloaded into the wan2gp tree and was then
    # looked for in its own, so none of them could ever read "ok" however many
    # times they were fetched.
    base_dir = RUNTIME_DIRS.get(model.runtime, ROOT)

    for fdef in model.files:
        rel_path = fdef.get("path", "")
        url = fdef.get("url", "")
        size = fdef.get("size", 0)
        sha = fdef.get("sha256", "")

        if not rel_path:
            continue

        full_path = base_dir / rel_path

        # Check if already downloaded. A directory holding only `_temp*` scraps
        # is a download that died, not a present model — skipping it here is how
        # a resumed download silently did nothing.
        if full_path.exists():
            if full_path.is_dir() and _dir_has_real_content(full_path):
                _emit(f"  {C.BGREEN}✓{C.RESET} {rel_path} (already present)")
                continue
            elif full_path.is_file() and verify_file(full_path, sha, size):
                _emit(f"  {C.BGREEN}✓{C.RESET} {rel_path} (verified)")
                continue

        # Download
        ok = download_file(url, full_path, expected_size=size,
                           label=Path(rel_path).name)
        if not ok:
            success = False

    # Update state
    if success:
        state["downloaded"][model.id] = {
            "name": model.name,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "size_bytes": model.size_bytes,
        }
        save_state(state)

    return success


def download_required() -> bool:
    """Download all required models. Returns True if all succeeded."""
    models = load_manifest()
    required = [m for m in models if m.required]

    if not required:
        _emit(f"  {C.DIM}No required models defined.{C.RESET}")
        return True

    _emit(f"\n  {C.BOLD}Downloading {len(required)} required model(s)...{C.RESET}")

    all_ok = True
    for m in required:
        status = check_model_status(m)
        if status == "ok":
            _emit(f"  {C.BGREEN}✓{C.RESET} {m.name} (already installed)")
            continue
        if not download_model(m):
            all_ok = False

    return all_ok


def download_all() -> bool:
    """Download all models. Returns True if all succeeded."""
    models = load_manifest()
    _emit(f"\n  {C.BOLD}Downloading {len(models)} model(s)...{C.RESET}")
    total_size = sum(m.size_bytes for m in models)
    _emit(f"  {C.DIM}Total size: {_human_size(total_size)}{C.RESET}")

    all_ok = True
    for m in models:
        status = check_model_status(m)
        if status == "ok":
            _emit(f"  {C.BGREEN}✓{C.RESET} {m.name} (already installed)")
            continue
        if not download_model(m):
            all_ok = False

    return all_ok


def verify_all() -> dict[str, str]:
    """Verify all model files. Returns {model_id: status} dict."""
    models = load_manifest()
    results = {}
    for m in models:
        results[m.id] = check_model_status(m)
    return results
