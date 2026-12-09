"""Self-update for the worker_agent code itself.

Community PCs run a portable bundle that contains our PRIVATE worker_agent/
code baked into the zip at build time. The launcher's git-pull only refreshes
the PUBLIC upstream engine (Wan2GP/), never worker_agent/. Since the worker
repo is private GitLab and community PCs have no credentials, a worker_agent
bugfix can otherwise never reach installed workers.

This module provides an authenticated-HTTP, manifest-based self-update:

    manifest (JSON) = {
        "version": "x.y.z",
        "url": "<https url to a worker_agent .tar.gz>",
        "sha256": "<hex digest of the tarball>"
    }

The entry point ``check_and_update`` is FULLY FAIL-OPEN: any error (network,
parse, checksum, IO, traversal) is logged and swallowed, returning a status
dict. It must never raise and never block worker startup. The launcher calls
it BEFORE spawning the ``python -m worker_agent`` subprocess, so overlaying
files onto worker_agent/ is safe (no worker_agent code is executing yet).

Dependency-light by design: httpx (already a dep), hashlib, tarfile,
tempfile, shutil, pathlib.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

from worker_agent import bootguard
from worker_agent.config import machine_id

logger = logging.getLogger("worker-agent.self_update")

# Directory containing this module IS the worker_agent package dir.
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
VERSION_FILE = ROOT / ".worker" / "version.json"

# Files that must be present in an extracted payload for it to be accepted as
# a genuine worker_agent package (guards against unpacking garbage over our code).
_REQUIRED_FILES = ("__init__.py", "auth.py")

# The panel is the product's front door, and until 25.08.2026 no update could
# ever reach it: this module overlaid `worker_agent/` and nothing else, so a
# fix to `worker_gui/` -- the browser UI every user actually operates -- could
# only be delivered by making people download the whole 7 GB package again.
# That is how the entire offline-groups section of the panel would have shipped
# to nobody. `worker_gui/` is now carried too, optionally: a manifest built
# before this simply has no such directory and the update proceeds as before.
_GUI_DIR = "worker_gui"
_GUI_REQUIRED_FILES = ("server.py", "localgroup.py")


def _status(updated: bool, reason: str, from_ver: str = "", to_ver: str = "") -> dict:
    return {"updated": updated, "from": from_ver, "to": to_ver, "reason": reason}


def _parse_version(ver: str) -> tuple[int, ...] | None:
    """Parse a dotted version into an int tuple, or None if non-numeric."""
    try:
        return tuple(int(p) for p in ver.strip().split("."))
    except (ValueError, AttributeError):
        return None


def _is_newer(candidate: str, current: str) -> bool:
    """Return True if ``candidate`` is strictly newer than ``current``.

    Uses numeric tuple comparison when both parse; otherwise falls back to a
    plain string-inequality check (treat any difference as an update).
    """
    cand_t = _parse_version(candidate)
    cur_t = _parse_version(current)
    if cand_t is not None and cur_t is not None:
        return cand_t > cur_t
    return candidate.strip() != current.strip()


def _current_version() -> str:
    """Resolve the currently installed worker_agent version.

    version.json first, `worker_agent.__version__` only as a fallback.

    The order used to be the other way round, and it made every update
    permanent homework. `__version__` is a constant in `__init__.py` that
    nothing maintains -- neither the build nor this module bumps it, and it has
    read "0.2.2" throughout 0.3.x. So an installed worker asked "what version am
    I?", answered 0.2.2 forever, and re-downloaded and re-applied the same
    bundle on every single start. Measured on a second machine 25.08.2026: two
    consecutive updates both reported `from: 0.2.2` while version.json advanced
    0.3.3 -> 0.3.4 correctly underneath.

    version.json is the right answer anyway. It is the install record: the build
    stamps it and `_bump_version_file` maintains it. `__version__` survives here
    only for a source checkout, which has no install record at all.
    """
    try:
        if VERSION_FILE.exists():
            data = json.loads(VERSION_FILE.read_text(encoding="utf-8-sig"))
            v = str(data.get("version", "")).strip()
            if v:
                return v
    except Exception:
        pass
    try:
        from worker_agent import __version__ as v

        if v:
            return str(v)
    except Exception:
        pass
    return "0.0.0"


def _release_key() -> bytes | None:
    """The public key releases are signed with, or None if none is configured.

    Returned as raw 32 bytes. `AGENT_RELEASE_KEY` holds it base64url-encoded so
    it can sit in a config file and be swapped without touching code.
    """
    try:
        from worker_agent import config

        raw = str(getattr(config, "AGENT_RELEASE_KEY", "") or "").strip()
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    try:
        key = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    except Exception:  # noqa: BLE001
        logger.error("self-update: AGENT_RELEASE_KEY is not valid base64 - refusing updates")
        return b""  # not None: a configured-but-broken key must not mean "unsigned"
    if len(key) != 32:
        logger.error("self-update: AGENT_RELEASE_KEY is not 32 bytes - refusing updates")
        return b""
    return key


def _signed_bytes(manifest: dict) -> bytes:
    """The exact bytes a signature covers.

    Every field except `signature` itself, canonically serialised. Signing the
    raw response body instead would be simpler and wrong: a CDN is free to
    re-encode JSON, and then a genuine release stops verifying.
    """
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def _verify_manifest(manifest: dict) -> str:
    """"" if the manifest may be trusted, else a reason to refuse it.

    The channel downloads code and the launcher then runs it, so `sha256` alone
    is not enough: it is a digest of a payload named by that same manifest, so
    anyone who can serve the manifest can serve a matching tarball. It proves
    integrity in transit and says nothing about authorship.

    Signing is opt-in by the presence of a public key in the build. With no key
    configured this behaves exactly as before -- otherwise turning signing on
    would brick every worker already installed, which is the opposite of the
    intent. With a key configured, an unsigned or badly signed manifest is
    REFUSED. That is not a hole in the fail-open guarantee: refusing an update
    means the worker keeps running the code it already has.
    """
    key = _release_key()
    if key is None:
        return ""
    if not key:
        return "release key is configured but unusable"
    sig_b64 = str(manifest.get("signature") or "").strip()
    if not sig_b64:
        return "manifest is not signed and this build requires a signature"
    try:
        sig = base64.urlsafe_b64decode(sig_b64 + "=" * (-len(sig_b64) % 4))
    except Exception:  # noqa: BLE001
        return "signature is not valid base64"
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except Exception as exc:  # noqa: BLE001
        # Refuse rather than silently downgrade to unsigned.
        return f"cannot verify signatures here ({exc})"
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(sig, _signed_bytes(manifest))
    except InvalidSignature:
        return "signature does not match this release key"
    except Exception as exc:  # noqa: BLE001
        return f"signature check failed ({exc})"
    return ""


def _resolve_update_url(update_url: str | None) -> str:
    """Resolve the manifest URL from the arg or config; "" means disabled."""
    if update_url:
        return update_url
    try:
        from worker_agent import config

        if not getattr(config, "AGENT_UPDATE_ENABLED", True):
            return ""
        return getattr(config, "AGENT_UPDATE_URL", "") or ""
    except Exception:
        return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_within(base: Path, target: Path) -> bool:
    """True if ``target`` resolves to inside ``base`` (path-traversal guard)."""
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    """Extract ``tar`` into ``dest`` rejecting any path-traversal members.

    On Python 3.12+ also applies the stdlib ``filter="data"`` hardening.
    """
    members = tar.getmembers()
    for m in members:
        name = m.name
        # Reject absolute paths and parent-dir escapes outright.
        if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
            raise ValueError(f"unsafe tar member: {name!r}")
        # Reject links pointing outside dest.
        if (m.issym() or m.islnk()) and (
            m.linkname.startswith("/") or ".." in Path(m.linkname).parts
        ):
            raise ValueError(f"unsafe tar link: {name!r} -> {m.linkname!r}")
        if not _is_within(dest, dest / name):
            raise ValueError(f"tar member escapes dest: {name!r}")

    if sys.version_info >= (3, 12):
        tar.extractall(dest, members=members, filter="data")
    else:
        tar.extractall(dest, members=members)


def _locate_payload(extract_dir: Path) -> Path | None:
    """Find the worker_agent payload root inside an extracted archive.

    Handles two layouts:
      - archive contains a top-level ``worker_agent/`` dir -> use it
      - archive root IS the worker_agent contents -> use the root
    Returns the payload dir or None if it doesn't look like worker_agent.
    """
    nested = extract_dir / "worker_agent"
    candidates = [nested, extract_dir]
    for cand in candidates:
        if cand.is_dir() and all((cand / f).is_file() for f in _REQUIRED_FILES):
            return cand
    return None


def _locate_gui_payload(extract_dir: Path) -> Path | None:
    """Find an optional ``worker_gui/`` payload in the extracted archive.

    Optional on purpose. Returning None means "this bundle does not carry the
    panel", which is a normal older manifest, NOT a failure -- treating it as
    one would turn every existing bundle into a broken update.
    """
    for cand in (extract_dir / _GUI_DIR, extract_dir.parent / _GUI_DIR):
        if not cand.is_dir():
            continue
        if not all((cand / f).is_file() for f in _GUI_REQUIRED_FILES):
            # A directory by that name that is not the panel is worth a line in
            # the log: silently skipping it would hide a mis-built bundle.
            logger.warning("self-update: %s does not look like the panel, skipping", cand)
            continue
        if not (cand / "static" / "index.html").is_file():
            logger.warning("self-update: panel payload has no static/index.html, skipping")
            continue
        return cand
    return None


def _overlay(src: Path, dst: Path) -> None:
    """Copy every file/dir under ``src`` over ``dst`` (overwriting)."""
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def _bump_version_file(new_version: str) -> None:
    """Update version.json 'version' field, preserving its utf-8-sig (BOM) format."""
    try:
        if VERSION_FILE.exists():
            data = json.loads(VERSION_FILE.read_text(encoding="utf-8-sig"))
        else:
            VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {}
        data["version"] = new_version
        VERSION_FILE.write_text(
            json.dumps(data, indent=2), encoding="utf-8-sig"
        )
    except Exception as exc:  # noqa: BLE001 - version bump is best-effort
        logger.warning("Could not update version.json: %s", exc)


def check_and_update(
    update_url: str | None = None,
    *,
    current_version: str | None = None,
    target_dir: Path | None = None,
    timeout: float = 15.0,
) -> dict:
    """Check the manifest and, if newer, update worker_agent/ in place.

    Fully fail-open: returns a status dict and never raises. Status dict shape:
    ``{"updated": bool, "from": str, "to": str, "reason": str}``.
    """
    target = target_dir or PACKAGE_DIR
    current = current_version if current_version is not None else _current_version()

    try:
        url = _resolve_update_url(update_url)
        if not url:
            return _status(False, "disabled", from_ver=current)

        # a/b. Fetch manifest.
        try:
            resp = httpx.get(url, timeout=timeout, follow_redirects=True)
            resp.raise_for_status()
            manifest = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("self-update: manifest fetch failed: %s", exc)
            return _status(False, "manifest-fetch-failed", from_ver=current)

        if not isinstance(manifest, dict):
            return _status(False, "bad-manifest", from_ver=current)

        # b2. Authorship, before anything is downloaded.
        refusal = _verify_manifest(manifest)
        if refusal:
            logger.error("self-update: REFUSED - %s", refusal)
            return _status(False, "untrusted-manifest", from_ver=current)

        new_version = str(manifest.get("version", "")).strip()
        bundle_url = str(manifest.get("url", "")).strip()
        expected_sha = str(manifest.get("sha256", "")).strip().lower()
        if not new_version or not bundle_url or not expected_sha:
            return _status(False, "bad-manifest", from_ver=current)

        # c. Version compare.
        if new_version in bootguard.blocked_versions():
            # Otherwise a machine that rolled back finds the same manifest on
            # its next launch, downloads the same broken build, rolls back
            # again, and never runs anything.
            logger.info(
                "self-update: %s was rolled back on this machine; not installing it again",
                new_version,
            )
            return _status(False, "blocked", from_ver=current, to_ver=new_version)

        rollout = manifest.get("rollout")
        if isinstance(rollout, int) and not isinstance(rollout, bool) and 0 <= rollout < 100:
            # Staged rollout with no staging service. The percentage rides
            # inside the signed bytes, so it cannot be edited in flight, and
            # each machine works out its own answer from a stable id -- which
            # is what makes raising 25 to 50 *add* machines instead of
            # reshuffling them.
            bucket = bootguard.rollout_bucket(new_version, machine_id())
            if bucket >= rollout:
                logger.info(
                    "self-update: %s is at %d%% rollout and this machine is in bucket %d",
                    new_version,
                    rollout,
                    bucket,
                )
                return _status(False, "not-in-rollout", from_ver=current, to_ver=new_version)

        if not _is_newer(new_version, current):
            return _status(False, "up-to-date", from_ver=current, to_ver=new_version)

        # Work in a scratch dir we fully control.
        with tempfile.TemporaryDirectory(prefix="wa_update_") as td:
            tmp = Path(td)
            bundle = tmp / "bundle.tar.gz"

            # d. Stream the bundle to disk + checksum.
            try:
                with httpx.stream(
                    "GET", bundle_url, timeout=timeout, follow_redirects=True
                ) as r:
                    r.raise_for_status()
                    with open(bundle, "wb") as fh:
                        for chunk in r.iter_bytes(1024 * 256):
                            fh.write(chunk)
            except Exception as exc:  # noqa: BLE001
                logger.warning("self-update: bundle download failed: %s", exc)
                return _status(
                    False, "download-failed", from_ver=current, to_ver=new_version
                )

            actual_sha = _sha256_file(bundle)
            if actual_sha != expected_sha:
                logger.warning(
                    "self-update: checksum mismatch (want %s got %s)",
                    expected_sha,
                    actual_sha,
                )
                return _status(
                    False, "checksum-mismatch", from_ver=current, to_ver=new_version
                )

            # e. Extract safely + validate payload.
            extract_dir = tmp / "extracted"
            extract_dir.mkdir()
            try:
                with tarfile.open(bundle, "r:*") as tar:
                    _safe_extract(tar, extract_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("self-update: extraction failed: %s", exc)
                return _status(
                    False, "extract-failed", from_ver=current, to_ver=new_version
                )

            payload = _locate_payload(extract_dir)
            if payload is None:
                logger.warning("self-update: payload does not look like worker_agent")
                return _status(
                    False, "invalid-payload", from_ver=current, to_ver=new_version
                )

            # f. Apply atomically-ish: back up, overlay, restore on failure.
            backup = target.parent / (target.name + ".bak")
            try:
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
                shutil.copytree(target, backup)
            except Exception as exc:  # noqa: BLE001
                logger.warning("self-update: backup failed: %s", exc)
                return _status(
                    False, "backup-failed", from_ver=current, to_ver=new_version
                )

            try:
                target.mkdir(parents=True, exist_ok=True)
                _overlay(payload, target)
            except Exception as exc:  # noqa: BLE001
                logger.error("self-update: overlay failed, restoring backup: %s", exc)
                try:
                    if target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    shutil.copytree(backup, target)
                except Exception as restore_exc:  # noqa: BLE001
                    logger.error(
                        "self-update: RESTORE ALSO FAILED: %s", restore_exc
                    )
                shutil.rmtree(backup, ignore_errors=True)
                return _status(
                    False, "apply-failed", from_ver=current, to_ver=new_version
                )

            # g. The panel, if this bundle carries it. Deliberately AFTER the
            # worker_agent overlay and with its own backup: the two are
            # independent, and a panel that fails to apply must not roll back an
            # agent update that already succeeded. The caller is told whether
            # the panel moved, because a running panel keeps serving the code it
            # imported at start-up until it is restarted.
            gui_updated = False
            gui_payload = _locate_gui_payload(extract_dir)
            if gui_payload is not None:
                gui_target = target.parent / _GUI_DIR
                gui_backup = target.parent / (_GUI_DIR + ".bak")
                try:
                    if gui_backup.exists():
                        shutil.rmtree(gui_backup, ignore_errors=True)
                    if gui_target.exists():
                        shutil.copytree(gui_target, gui_backup)
                    gui_target.mkdir(parents=True, exist_ok=True)
                    _overlay(gui_payload, gui_target)
                    gui_updated = True
                except Exception as exc:  # noqa: BLE001 - never fail the update over the UI
                    logger.error("self-update: panel overlay failed, restoring: %s", exc)
                    try:
                        if gui_backup.exists():
                            if gui_target.exists():
                                shutil.rmtree(gui_target, ignore_errors=True)
                            shutil.copytree(gui_backup, gui_target)
                    except Exception as restore_exc:  # noqa: BLE001
                        logger.error("self-update: PANEL RESTORE ALSO FAILED: %s", restore_exc)
                finally:
                    shutil.rmtree(gui_backup, ignore_errors=True)

            # Success. The scratch backup goes, but a copy of the version that
            # was running is kept: this backup only ever covered the copy going
            # wrong, and the failure that actually strands a machine is a
            # release that unpacks perfectly and then will not start.
            shutil.rmtree(backup, ignore_errors=True)
            bootguard.keep_as_good(current)
            _bump_version_file(new_version)
            # On probation until the worker itself says otherwise. `_bump`
            # first, because `record_installed` reads the file it writes.
            bootguard.record_installed(new_version, current)
            logger.info(
                "self-update: worker_agent updated %s -> %s%s",
                current,
                new_version,
                " (panel too)" if gui_updated else "",
            )
            out = _status(True, "updated", from_ver=current, to_ver=new_version)
            # Only on the success path, and only as an extra key: the failure
            # statuses are asserted for exact equality elsewhere, and a caller
            # that predates the panel keeps reading the same four fields.
            out["panel"] = gui_updated
            return out

    except Exception as exc:  # noqa: BLE001 - absolute fail-open guarantee
        logger.warning("self-update: unexpected error (ignored): %s", exc)
        return _status(False, "error", from_ver=current)
