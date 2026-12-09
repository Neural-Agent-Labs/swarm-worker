"""Writing a file that holds a secret, on both operating systems.

Three files under `.worker/` are secrets: `config.json` carries the account's
API key and refresh token, `groups.json` carries an Ed25519 founder key and
every group's pre-shared key, and a downloaded update manifest is verified
against a key that lives beside them. They were written with a plain
`write_text`, which on Windows means "readable by every account on the
machine", and on POSIX means "whatever the umask happened to be".

`chmod(0o600)` is the POSIX answer and a near no-op on Windows: Python maps it
onto the read-only attribute, which is not an access control at all. The
Windows answer is an ACL -- drop inheritance, grant the current user, and
nobody else is on the list. That is what `icacls` does, and shelling out to it
is the only way to reach the API from the standard library.

Best-effort by design. A failure here must never stop a worker from saving its
own config: a machine where the ACL cannot be set is worse off than one where
it can, but a machine that refuses to save its credentials is worse off than
both. `restrict()` reports what happened so callers that want to say something
can -- and it reports it in three values, not two: `True` protected, `False`
not protected, `None` applied but not confirmed (the read-back was refused by a
sharing violation, which is not the same as being refused by the ACL). Callers
that collapse `None` into either of the others get one of the two wrong.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

try:  # pragma: no cover - present on Windows, absent on stripped builds
    import ctypes

    _CTYPES = True
except ImportError:  # pragma: no cover
    ctypes = None  # type: ignore[assignment]
    _CTYPES = False

logger = logging.getLogger(__name__)

__all__ = ["restrict", "write_secret", "write_secret_json"]

_WINDOWS = os.name == "nt"

# CREATE_NO_WINDOW: without it every save flashes a console window in the face
# of anyone running the packaged worker from the panel.
_NO_WINDOW = 0x08000000 if _WINDOWS else 0

# Windows error codes that mean "somebody else has this open", NOT "you may
# not have it". See `_readable_by_us`, where the difference decides whether a
# correctly protected file gets its inherited permissions handed back.
_ACCESS_DENIED = 5
_SHARING_VIOLATION = 32
_LOCK_VIOLATION = 33
# Anything else. Used for "the probe could not run", which must never be
# confused with "access denied" -- that answer authorises stripping an ACE.
_UNKNOWN_WIN32_ERROR = -1

# `CreateFileW` arguments for a read-back probe. `FILE_SHARE_*` all set so the
# probe never becomes the reason somebody else's open fails: this asks a
# question, it does not take a lock.
_GENERIC_READ = 0x80000000
_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004  # READ | WRITE | DELETE
_OPEN_EXISTING = 3
_INVALID_HANDLE = ctypes.c_void_p(-1).value if _CTYPES else -1

# How many times `write_secret` will stage a PROTECTED temporary before giving
# up, and how long it waits between them.
#
# The count is NOT the discriminator and an earlier version said it was: the
# ladder decides on `restrict`'s own answer about the file it just wrote, which
# is measured evidence about this host, not on how many times something failed.
# The retry is only for a transient hold, and the pause is what a transient
# hold needs -- a second uuid in the same instant does not escape an indexer
# that reacts to file creation. Two attempts and ~150ms is a rounding error on
# a path that should never be taken, and the loop does not run at all when
# `restrict` has already reported the ACL fault.
_PROTECTED_WRITE_ATTEMPTS = 2
_LOCKED_TEMP_BACKOFF_SECONDS = 0.15


def _current_sid() -> str:
    """This account's SID, as `*S-1-5-...`, or "" if it cannot be read.

    The only spelling of "me" that needs no name resolution at all: no domain,
    no locale, no ambiguity. `icacls` takes a SID directly when it is prefixed
    with `*`, which is why this is tried before any name.

    Read from the process token through ctypes rather than by shelling out to
    `whoami`: this runs on the path that saves a founder's private key, and
    that path should not depend on a console utility being present or on
    parsing its localised output.
    """
    if not _WINDOWS:
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)

        # Explicit signatures, and the one that is load-bearing is
        # `OpenProcessToken.argtypes`. Measured on this box rather than
        # reasoned about, because the first attempt at this comment blamed the
        # wrong half:
        #
        #   argtypes set                      -> works, either restype
        #   no argtypes, restype c_int        -> fails, ERROR_INVALID_HANDLE (6)
        #   no argtypes, restype HANDLE       -> raises OverflowError
        #
        # Without argtypes ctypes decides for itself how to pass the x64
        # pseudo-handle from `GetCurrentProcess`, and gets it wrong in both
        # directions -- quietly with the default `c_int` return, which is the
        # form the first version of this function had and why it silently
        # returned "" on a machine whose SID reads fine. Pinning the restype
        # without the argtypes makes it worse, not better. They go together.
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetCurrentProcess.argtypes = []
        kernel.LocalFree.argtypes = [wintypes.HANDLE]
        kernel.LocalFree.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        advapi.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        advapi.OpenProcessToken.restype = wintypes.BOOL
        advapi.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        advapi.GetTokenInformation.restype = wintypes.BOOL
        advapi.ConvertSidToStringSidW.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.LPWSTR),
        ]
        advapi.ConvertSidToStringSidW.restype = wintypes.BOOL

        TOKEN_QUERY = 0x0008
        TokenUser = 1
        token = wintypes.HANDLE()
        # Each of these logs before returning. `use_last_error=True` was set on
        # both DLLs and never read, and every one of these paths returned ""
        # in silence -- which is the same answer a non-Windows host gives, so a
        # machine that cannot read its own token was indistinguishable from one
        # that has no token to read. It then fell through to the name
        # candidates, which is the fail-open this function exists to avoid.
        if not advapi.OpenProcessToken(
            kernel.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)
        ):
            logger.debug("OpenProcessToken failed: %s", ctypes.get_last_error())
            return ""
        try:
            size = wintypes.DWORD()
            advapi.GetTokenInformation(token, TokenUser, None, 0, ctypes.byref(size))
            if not size.value:
                logger.debug(
                    "GetTokenInformation reported no size: %s", ctypes.get_last_error()
                )
                return ""
            buf = ctypes.create_string_buffer(size.value)
            if not advapi.GetTokenInformation(
                token, TokenUser, buf, size.value, ctypes.byref(size)
            ):
                logger.debug("GetTokenInformation failed: %s", ctypes.get_last_error())
                return ""
            # TOKEN_USER is a SID_AND_ATTRIBUTES: a PSID then a DWORD.
            psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p)).contents
            out = wintypes.LPWSTR()
            if not advapi.ConvertSidToStringSidW(psid, ctypes.byref(out)):
                logger.debug("ConvertSidToStringSidW failed: %s", ctypes.get_last_error())
                return ""
            try:
                return f"*{out.value}" if out.value else ""
            finally:
                kernel.LocalFree(out)
        finally:
            kernel.CloseHandle(token)
    except Exception as exc:  # pragma: no cover - depends on the host
        logger.debug("could not read this process's SID: %s", exc)
        return ""


def _principal_candidates() -> list[str]:
    """Every spelling of "this account" worth trying, best first.

    `USERDOMAIN\\USERNAME` alone was wrong, and wrong in the fail-open
    direction. The docstring that justified it reasoned only about domain
    membership; on a machine that is NOT domain-joined `USERDOMAIN` is
    typically the computer name, but it is `WORKGROUP` often enough -- and
    `WORKGROUP\\someone` resolves to nothing, so icacls answers 1332, "No
    mapping between account names and security IDs was done".

    That is the one failure mode that matters here, because it is silent: the
    file is still written, `restrict` returns False, and every caller prefers a
    saved-but-unprotected secret to no secret at all. So `groups.json` -- which
    holds a founder's private key, the group itself, with no copy anywhere --
    keeps its inherited BUILTIN\\Users entry and is readable by every other
    login on the PC. Nothing surfaces except a debug line.
    """
    user = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    out = []
    sid = _current_sid()
    if sid:
        out.append(sid)
    if user and domain:
        out.append(f"{domain}\\{user}")
    if user:
        out.append(user)
    return out


def _icacls(path: Path, *args: str) -> tuple[int, str]:
    """Run icacls and report `(returncode, detail)`. -1 means it did not run."""
    try:
        proc = subprocess.run(
            ["icacls", str(path), *args],
            capture_output=True,
            text=True,
            # `text=True` alone decodes with `locale.getpreferredencoding(False)`
            # -- the ANSI code page -- under `errors="strict"`. `icacls` is a
            # console utility and writes its localised strings, and the echoed
            # path, in the OEM code page. Those two disagree on every non-English
            # Windows, and the ANSI pages have undefined byte slots: cp1252 has
            # five (0x81 0x8D 0x8F 0x90 0x9D), cp1251 has 0x98. In cp850 those
            # are ordinary letters.
            #
            # So a German box with a user named `Müller` produced
            # `UnicodeDecodeError: 'charmap' codec can't decode byte 0x81` from
            # the echoed path -- and `UnicodeDecodeError` is a `ValueError`, not
            # an `OSError`, so it went straight past the handler below, out of
            # `restrict`, out of `write_secret`, and killed `group create` with
            # a traceback and no group made. The module contract three lines
            # into this file is that a failure here never stops a worker from
            # saving its own config.
            #
            # It landed hardest on the path the candidate loop exists for: the
            # German text for error 1332 ("no mapping between account names and
            # security IDs") contains `ü`, so on a German WORKGROUP machine the
            # documented fail-open -- try `DOMAIN\USER`, get 1332, move on --
            # became a hard crash.
            #
            # `errors="replace"` because this string is only ever logged. A
            # mangled diagnostic is strictly better than an exception, and the
            # return CODE, which is what every decision here is made from, is
            # not affected by the decode at all.
            encoding="oem" if _WINDOWS else "utf-8",
            errors="replace",
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError, ValueError, LookupError) as exc:
        # NOT a `return False` from the caller's loop, which is what this was.
        # `FileNotFoundError` is an `OSError`, so "icacls is not on PATH" --
        # Server Core, a stripped image, a PATH without System32, a policy that
        # blocks the spawn -- is the single most likely way for this to fail
        # completely, and it was the one path that skipped the warning below and
        # reported the failure at DEBUG. The commit that raised the log level
        # only raised it for names that fail to resolve.
        #
        # `ValueError` belts the braces on the decode above. `errors="replace"`
        # should mean nothing here can raise it, but "should" is what put the
        # crash in this function in the first place, and the cost of being
        # wrong twice is a worker that cannot save its own config.
        #
        # `LookupError` is the same lesson applied one step earlier: an
        # `encoding=` naming a codec that is not there raises
        # `LookupError: unknown encoding`, which is neither an `OSError` nor a
        # `ValueError` and would escape with the exact signature of the bug this
        # line was widened for. The `oem` codec ships today -- the portable
        # build copies `Lib` whole -- so this is unreachable in the current
        # package and one word cheaper than finding out when it is not.
        #
        # (Those last two lines about DEBUG were spliced into the middle of the
        # FileNotFoundError sentence when this paragraph was added, so as it
        # stood the DEBUG claim read as a statement about `LookupError`, which
        # returns -1 and is warned about at WARNING by `_warn_unrestricted`.)
        return -1, f"icacls did not run: {exc}"
    return proc.returncode, (proc.stderr or proc.stdout).strip()


def _readable_by_us(path: Path) -> bool | None:
    r"""Can this process still open the file it just locked down?

    The answer can be no, and the way there is not exotic. `icacls` resolves a
    bare account name through `LookupAccountName`, which searches the local SAM
    before the domain: on a domain-joined machine that could not read its own
    SID and whose `DOMAIN\USER` did not resolve, a LOCAL account with the same
    short name resolves happily. Inheritance is then stripped, sole full control
    goes to a different principal, icacls exits 0, and the honest-looking answer
    is True while somebody else's login owns the founder's private key.

    Reading the file back is the check that catches it, and it costs one open.

    Three answers, not two, and the third is why this does not just return a
    bool. `ERROR_SHARING_VIOLATION` (32) and `ERROR_LOCK_VIOLATION` (33) mean
    somebody else has the file open -- an indexer, an AV scanner, or the
    panel-and-worker-child read-modify-write this module already documents as a
    designed-for race. That is not evidence about the ACL, and treating it as
    such was worse than not checking at all: it rolled inheritance BACK onto a
    file that had just been correctly locked down, so `groups.json` returned to
    being readable by every login on the machine, with a warning naming a cause
    that had not happened.

    Only `ERROR_ACCESS_DENIED` (5) says the grant went somewhere else, and
    that is the only answer that may trigger the rollback -- which is why this
    returns three values rather than a bool. The previous version said all of
    this in prose and then returned `False` for every error that was not 32 or
    33, including `ENOENT` from the concurrent `os.replace` this very module
    documents. `False` is what runs `/remove:g`, so "the file vanished under
    us" was being answered with "strip the ACL and blame a duplicate username".

      * `True`  -- we opened it. The grant is ours.
      * `False` -- ERROR_ACCESS_DENIED. It is not ours. Roll back.
      * `None`  -- something else went wrong, and it says nothing about the
                   ACL. Do not roll back; leave what was set and report it.

    NOT `open()`, and that correction is why this function is written in ctypes.

    The previous version read `getattr(exc, "winerror", None)` off the
    `PermissionError` that `open()` raises. `open()` reaches the filesystem
    through CPython's `_wopen`, which raises from ERRNO, and on Windows both
    conditions collapse to the same one. MEASURED on a Windows 11 host,
    2026-08-29, with the file held by `CreateFileW(share=0)` and then with a
    `/deny` ACE for this account:

        share violation -> PermissionError errno=13 winerror=None
        ACL denies us   -> PermissionError errno=13 winerror=None

    So `code == _ACCESS_DENIED` could never be true, this function could never
    return `False`, and everything gated on `False` -- the `/remove:g` rollback,
    and the `trapped` report the caller's fail-open branches on -- was
    unreachable on every real host. Green tests throughout, because the ones
    that reach those branches either patch this function directly or synthesise
    a `winerror` attribute on a fake `open`. Nothing measured what a real open
    produces, which is the defect this whole branch is about, sitting under a
    comment that said the word MEASURED about the neighbouring function.

    `CreateFileW` does raise from the Win32 error, and the same measurement run
    says so:

        share violation -> ERROR_SHARING_VIOLATION (32)
        ACL denies us   -> ERROR_ACCESS_DENIED (5)
        file is gone    -> ERROR_FILE_NOT_FOUND (2)
        readable        -> a handle

    `FILE_SHARE_READ|WRITE|DELETE` on our side, so this probe never becomes the
    thing that makes somebody else's open fail -- it is a read-back check, not
    a lock. Note the share flags are OURS: a file already held with `share=0`
    still answers 32, which is what the third answer is for.
    """
    if not _WINDOWS:
        try:
            with open(path, "rb"):
                return True
        except PermissionError:
            # POSIX has no second code to consult, and does not need one: the
            # mode was set by `chmod` on a path we own, so a refusal here is
            # about the mode.
            return False
        except OSError as exc:
            logger.debug("could not read %s back to check its mode: %s", path, exc)
            return None

    code = _open_probe_error(path)
    if code == 0:
        return True
    if code == _ACCESS_DENIED:
        return False
    if code in (_SHARING_VIOLATION, _LOCK_VIOLATION):
        logger.debug("%s is open elsewhere, so its ACL could not be read back", path)
    else:
        # `ERROR_FILE_NOT_FOUND` most of the realistic time: `write_secret`
        # writes a temp file and renames it, and the panel and a worker child
        # both do that against the same path on purpose.
        logger.debug("could not read %s back to check its ACL (win32 error %s)", path, code)
    return None


def _open_probe_error(path: Path) -> int:
    """Open `path` for reading through Win32 and return the error code, 0 for ok.

    Separate from its caller so a test can drive the three answers without
    faking an exception type, and so the ctypes plumbing is not repeated inside
    a function whose subject is the decision.

    Any failure to even attempt the call -- no ctypes, a stub Windows, an
    unexpected type -- is reported as an error code this function's caller reads
    as "says nothing about the ACL". Never as `_ACCESS_DENIED`: this probe is
    what authorises a rollback that strips an ACE, and guessing that answer is
    the outcome the whole tri-state exists to prevent.
    """
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        ctypes.set_last_error(0)
        handle = kernel32.CreateFileW(
            str(path),
            _GENERIC_READ,
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            0,
            None,
        )
        if handle == _INVALID_HANDLE:
            return ctypes.get_last_error() or _UNKNOWN_WIN32_ERROR
        kernel32.CloseHandle(handle)
        return 0
    except Exception as exc:  # noqa: BLE001 - see the docstring: never guess DENIED
        logger.debug("could not probe %s through CreateFileW: %s", path, exc)
        return _UNKNOWN_WIN32_ERROR


def _restrict_windows(path: Path, report: dict | None = None) -> bool | None:
    """The Windows half of `restrict`. `report`, when given, is filled in.

    `report["trapped"]` is True only for the ACL trap in which the rollback
    ALSO failed -- the one state where this file may now have no usable entry
    at all, and therefore the one state in which re-running this sequence
    against a different path is worse than not trying. Every other `False` here
    means something more ordinary and far less dangerous: no `icacls` on the
    box, an `/inheritance:r` that was refused, a path that vanished. Those
    leave the file exactly as writable as it was.

    Split out because `write_secret` branched on `False` as though it named the
    trap, in a comment asserting "restrict answers False on exactly one path".
    It answers False from five, and on a host with no `icacls` at all -- the
    case the principal loop was widened for -- that mistake sent a transient
    lock straight past the retry ladder to a single unprotected write, told the
    operator at WARNING that the ACL had been left in a bad state, and if that
    one write also failed lost the secret entirely. Which is the outcome the
    ladder exists to prevent, arrived at by a diagnosis of a thing that had not
    happened.
    """
    if report is not None:
        report["trapped"] = False
    # Grant FIRST, strip inheritance SECOND, as two calls rather than one.
    #
    # As one call it was `/inheritance:r /grant:r <name>:F`, and icacls applies
    # those in order. A principal that does not resolve fails the call AFTER the
    # inheritance strip has already landed, so the file is left with an empty
    # DACL -- and `write_secret` writes the content on the very next line, which
    # then raises `PermissionError` out of a function whose entire contract is
    # that a secret is saved even when it cannot be protected. Granting first
    # inverts that: if the grant fails nothing has changed, and if the strip
    # fails the file still carries our ACE plus the inherited ones. Both are the
    # documented fail-open, and neither loses the file.
    #
    # Every spelling in turn, because a name that does not resolve fails the
    # whole call and leaves the secret under its inherited ACL. The SID comes
    # first and normally ends this loop on its first pass; the names are here
    # for a host where the token cannot be read at all.
    last = ""
    for principal in _principal_candidates():
        # `:r` replaces this principal's entry, it does not add to it.
        code, detail = _icacls(path, "/grant:r", f"{principal}:F")
        if code == 0:
            break
        last = f"{principal} -> {code}: {detail}"
        logger.debug("icacls on %s rejected %s", path, last)
        if code == -1:
            # icacls itself is unavailable; the next name will not fare better.
            break
    else:
        last = last or "no account name available"
        code = 1
    if code != 0:
        _warn_unrestricted(path, last)
        return False

    code, detail = _icacls(path, "/inheritance:r")  # stop inheriting Users/Everyone
    if code != 0:
        _warn_unrestricted(path, f"inheritance:r -> {code}: {detail}")
        return False

    readable = _readable_by_us(path)
    if readable is None:
        # We could not tell. Do NOT roll back on that: `/remove:g` on the
        # strength of a failed read is how a correctly protected file loses the
        # only ACE this process has, and `write_secret` writes into it on the
        # next line -- a `PermissionError` out of a function whose contract is
        # that the secret is saved even when it cannot be protected.
        #
        # Reporting it is not optional either. `restrict()` returning True here
        # would tell every caller the founder key is protected on a host where
        # that was never established, and the callers only warn on False.
        logger.warning(
            "%s: the ACL was set but could not be read back to confirm it, so this "
            "is unverified rather than protected. If it recurs, check whether the "
            "grant landed on this account",
            path,
        )
        # None, not False, and the difference is a caller that REFUSES on False.
        #
        # `workspace_keys.remember` raises `OSError` rather than store a content
        # key it believes is world-readable -- correct, and the reason this
        # function reports at all. But "the ACL is wrong" and "the ACL could not
        # be read back" arrived there as the same value, so a backup agent
        # holding the file open for the millisecond of the read-back failed the
        # join of a workspace whose key was, in fact, correctly protected. The
        # exception then said "could not store the content key with owner-only
        # permissions" and "refusing to leave a workspace key readable by other
        # users", and on that path both halves were false: it was stored, it was
        # owner-only, and nothing was refused.
        #
        # Collapsing three answers into two is what produced the round-21 bug in
        # `_readable_by_us` one level down. Doing it again at this boundary
        # would be the same mistake with a longer blast radius.
        return None
    if readable is False:
        # The grant went to an account that is not us. Undo it in the order
        # that matters: REMOVE the wrong entry first, then restore inheritance.
        #
        # Restoring inheritance alone -- which is all this used to do -- leaves
        # the foreign ACE sitting on top of the inherited ones. That is worse
        # than doing nothing at all: before, the file was readable by whoever
        # the parent ACL allowed; after, the same crowd can read it AND a
        # foreign local account holds Full Control, which includes WRITE_DAC
        # and WRITE_OWNER. It can overwrite the founder's private key, or take
        # ownership and lock this process out of it.
        removed, detail = _icacls(path, "/remove:g", principal)
        if removed != 0:
            _warn_dangerous(
                path,
                f"could not remove the misdirected grant to {principal} ({detail}) "
                "- that account still holds full control of this file",
            )
        restored, detail = _icacls(path, "/inheritance:e")
        if report is not None:
            # The distinction the caller acts on. `restored == 0` means the
            # inherited entries are back: the file is unprotected, and it is
            # perfectly writable. Only a failed restore can leave it with
            # nothing usable on it.
            report["trapped"] = restored != 0
        if restored != 0:
            # The only path that can leave a file with no usable entry at all,
            # and `write_secret` writes into it on the next line. Say so: the
            # caller gets False either way, and an operator needs to know which
            # of the two Falses this is.
            _warn_dangerous(
                path,
                f"could not restore inherited permissions ({detail}) - the file may "
                "now have no usable entry at all, and the next write to it will fail",
            )
        if principal.startswith("*"):
            # A SID, and `_principal_candidates` puts ours FIRST, so this is the
            # normal path on any host where the token reads. A SID does not go
            # through `LookupAccountName` and cannot resolve to someone else --
            # so the duplicate-username diagnosis, which is what this said
            # unconditionally, describes a state that cannot occur here and
            # sends the operator hunting for an account that does not exist.
            _warn_unrestricted(
                path,
                f"the grant to {principal} landed but this process still cannot "
                "open the file - the ACL was set on something other than the "
                "identity this process runs as",
            )
        else:
            _warn_unrestricted(
                path,
                "the granted account is not this process - the name resolved to "
                "someone else, most likely a local account sharing this username",
            )
        return False
    return True


# ASCII only in both of these, deliberately, and the reason written here first
# was wrong. It said a redirected stream on a Russian-locale box is cp866 and
# that an em dash therefore raises inside the logging handler. Measured: a
# redirected stream takes `locale.getpreferredencoding(False)`, which on ru-RU
# Windows is cp1251, and cp1251 encodes U+2014 fine (0x97). So that failure does
# not happen where it was claimed.
#
# It happens on the OEM pages -- cp866, cp437, cp850 all refuse U+2014 -- which
# is what a stream gets when PYTHONIOENCODING or PYTHONLEGACYWINDOWSSTDIO names
# one, or on locales whose ANSI page lacks it. A worker runs on machines nobody
# here configured, so ASCII is a cheap hedge; it is not a fix for a reproduced
# failure, and it was written as though it were.
#
# `group_cli._make_output_unbreakable` fixes the stream itself, which is the
# real answer and covers every message rather than the ones somebody
# remembered to write in ASCII. This stays because `secretfile` is reached by
# paths that never go through that CLI.


def _warn_dangerous(path: Path, why: str) -> None:
    """For the outcomes that are WORSE than fail-open, which is not what
    `_warn_unrestricted` says.

    That function always ends with "it keeps its inherited permissions, so any
    other login on this machine can read it". Hand it "the inheritance could
    not be restored" and the operator reads one line asserting the file may
    have no usable ACE and that it kept its inherited ACEs -- and the second
    half is the reassuring one, so that is the half that gets believed. The
    same class of unverified claim this round removed from the CLI banner.
    """
    logger.warning("%s is in a bad ACL state: %s", path, why)


def _warn_unrestricted(path: Path, why: str) -> None:
    """Loud, not debug.

    The file is on disk holding a secret with whatever ACL it inherited, and
    this was `logger.debug` -- which is to say, nowhere. The caller still gets
    False and still keeps the file.
    """
    logger.warning(
        "could not restrict %s to this account (%s) - it keeps its inherited "
        "permissions, so any other login on this machine can read it",
        path,
        why,
    )


def restrict(path: Path, report: dict | None = None) -> bool | None:
    """Make `path` readable by this account only.

    Three answers, because callers do three different things with them:

      * `True`  -- an owner-only ACL was applied AND this process could still
                   open the file afterwards.

                   Deliberately not "the file is owner-only". The read-back
                   proves that WE can open it, which is what catches a grant
                   landing on some other account -- the failure this check
                   exists for. It does not prove nobody else can:
                   `/inheritance:r` removes INHERITED entries and leaves
                   EXPLICIT ones, so a file that already carried an explicit
                   foreign ACE would keep it and still answer True. Not
                   reachable through `write_secret`, whose temp is created
                   fresh and therefore has inherited entries only, but
                   `restrict` is exported and the distinction belongs with the
                   value, not with one caller's luck.
      * `False` -- it is NOT owner-only. Saved, and less protected than we would
                   like, which every caller here prefers to not saving it.
      * `None`  -- the ACL was set and could not be read back to confirm it.
                   Nothing is known to be wrong; nothing was established either.

    `None` used to be reported as `False`, and `workspace_keys.remember` is a
    caller that REFUSES on `False` -- so a file whose ACL was correct failed a
    workspace join because something held it open for a millisecond, under an
    error message asserting the file had been left world-readable. Callers that
    only warn may keep treating `not True` as one case; a caller that acts
    destructively on the answer must test `is False`.

    `report`, when a caller passes a dict, is filled with `{"trapped": bool}`.
    A `False` is not one situation -- it is "no icacls on this host", "the
    inheritance strip was refused", "the path is gone", "chmod raised", and the
    ACL trap. Only the trap WITH a failed rollback can leave the file with no
    usable entry, and only that one makes re-running this sequence dangerous.
    A caller that branches destructively on `False` needs to know which; a
    caller that only warns can ignore it.
    """
    if not path.exists():
        return False
    if _WINDOWS:
        return _restrict_windows(path, report)
    try:
        path.chmod(0o600)
    except OSError as exc:
        logger.debug("chmod 0600 on %s failed: %s", path, exc)
        return False
    return True


def _write_or_clean_up(tmp: Path, text: str) -> None:
    """Write the secret to a staging file, or leave nothing behind.

    Every Windows write in `write_secret` goes through this -- the first
    attempt, the retries, and the deliberately unprotected fail-open. (It was
    added for the retries alone, one commit before the loop existed, and the
    docstring still said so afterwards.)

    If a write fails part-way -- a full disk, an IO error -- the exception
    leaves a `.new` file beside the target carrying whatever got through, under
    whatever permissions it was created with, which on the fail-open path is
    "whatever was inherited". Nothing in this module or the agent ever removes a
    `.new` file: `os.replace` consumes the one that succeeds, and that is the
    only reaper there is.

    "Or leave nothing behind" is the intent, not a guarantee: the unlink is
    suppressed, so a temp that failed because something HOLDS IT OPEN cannot be
    removed either and survives as an empty ACL'd orphan. Empty is the point --
    it never received the secret.

    The rename path below already had this care and said why.
    """
    try:
        tmp.write_text(text, encoding="utf-8")
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def write_secret(path: Path, text: str) -> bool | None:
    """Write text to `path` and restrict it.

    Returns `True` / `False` / `None` -- the tri-state `restrict` returns, where
    `None` means "applied but not confirmed"; see `restrict`. With ONE addition
    that is not `restrict`'s: the Windows ACL fail-open below returns `False`
    whatever `restrict` said about the temporary, because in that path the file
    is deliberately saved with no owner-only ACL at all.

    Two properties, and both matter for the file this exists to protect.

    *Permissions*: the file is created before it is written, so the window in
    which a secret sits on disk under default permissions is as short as we can
    make it. On POSIX that window is closed entirely with `os.open(..., 0o600)`;
    on Windows an ACL can only be set on a file that exists, so an empty file is
    created and locked down first.

    One Windows path deliberately breaks that, and it is entered on evidence
    rather than on a guess about the exception. If `restrict` reports through
    its `report` dict that the ACL trap fired AND its rollback failed -- the one
    state that can leave a file with no usable entry at all -- and the write then
    fails, the secret is written with no ACL. That is the fail-open this module
    is built on, and the function returns `False` saying so.

    Any other refusal is something holding the file open, which says nothing
    about the ACL: it is retried, protected, after a short pause. If the retries
    run out and NO attempt managed to protect its staging file, the same
    fail-open applies -- that is a host with no ACL machinery, which is the
    machine the whole ladder exists for. If any attempt DID protect one, the
    error is RAISED rather than failed open: the machine can set an ACL, so
    publishing without one would be inventing the outcome this module prevents.

    *Atomicity*: the content goes to a temporary file beside the target and is
    then renamed over it. `groups.json` holds the founder's private key, which
    is the group — there is no copy of it anywhere and nothing can reissue it.
    Truncating that file in place means a process killed mid-write, a full
    disk, or a crashed interpreter leaves an empty file or half a JSON
    document, and every group on the machine is gone. A rename is either
    finished or not. The cost is one extra inode for the duration of a write.

    An `OSError` from the rename propagates rather than being swallowed: the
    previous content survives, so the honest report is "this was not saved",
    not a silent success.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per write, and beside the target so the rename stays on one
    # filesystem. A fixed ".new" was safe against two writers to DIFFERENT
    # files and wrong about the case that happens: `groups.json` is
    # read-modify-written by the panel and by the spawned worker child, both
    # of which merge revocations. They collided on one temp path, so one
    # process published the other's content -- losing whatever it had just
    # recorded -- and the loser's rename then failed on a file that was no
    # longer there. This does not make the read-modify-write atomic; it stops
    # the two halves of it from corrupting each other's staging file.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.new")
    unprotected = False
    # Which of the two unprotected saves happened, for the report at the end.
    # Assigned in the Windows branch; the POSIX branch never sets `unprotected`.
    trapped = False
    # Did ANY attempt manage to protect its staging file?
    #
    # The fail-open below used to ask `protected is False`, which is the LAST
    # attempt's answer and not a statement about the host. Reachable: attempt 0
    # protects fine and the write loses a race with an indexer -- which this
    # module calls an ordinary Windows event -- then attempt 1's `restrict`
    # returns False for a transient reason of its own (`_icacls` answers -1 on
    # `TimeoutExpired`, and `restrict` answers False if the temp has been
    # quarantined out from under it). The founder key would then be written with
    # no ACL, under a WARNING telling the operator this host "cannot apply an
    # owner-only ACL at all" -- on a host that had just applied one.
    #
    # That is the failure the retry ladder was built to stop, re-entered behind
    # one extra condition.
    ever_protected = False
    if _WINDOWS:
        # Two attempts protected, then one unprotected -- and the ladder exists
        # because the two failures it has to tell apart are NOT distinguishable
        # from the exception.
        #
        # The failure that matters: `restrict` grants to a principal that is not
        # this account, `/remove:g` takes the grant off, and `/inheritance:e`
        # then fails to put the inherited entries back. The file is left with no
        # usable ACE and the write below raises out of a function whose
        # contract, stated at the top of this module, is that a machine which
        # cannot set an ACL still saves its config.
        #
        # The failure that does not: another process -- a backup agent, an
        # indexer, AV -- has the freshly created staging file open. An ordinary
        # event on Windows, saying nothing about the ACL.
        #
        # The first fix here caught bare `PermissionError` and assumed the
        # first, so an indexer touching the temp took a CORRECTLY protected file
        # and replaced it with an unrestricted one on a host where every icacls
        # call succeeds -- then skipped the final re-assertion that would have
        # caught that. The second fix branched on `exc.winerror`, 5 against
        # 32/33, the way `_readable_by_us` did at the time.
        #
        # That is not available here, and it was not available THERE either.
        # MEASURED on a Windows 11 host, 2026-08-29:
        #
        #     locked by CreateFileW(share=0) -> PermissionError errno=13 winerror=None
        #     ACL denies this account        -> PermissionError errno=13 winerror=None
        #
        # Both of those are `open()`, which raises from errno. The sentence that
        # used to sit here said `_readable_by_us` "calls `open()` through a path
        # that raises from the Win32 error" -- there is no such path; both go to
        # the same `_wopen`. So the neighbour could not do it either, and its
        # `False` branch was dead on every real host. It goes through
        # `CreateFileW` now, which does report 5 against 32. This function still
        # cannot, because the write is a write.
        #
        # `Path.write_text` opens through `_wopen`, which raises from errno with
        # no Win32 code attached at all. The discriminator would have matched
        # neither case, sent every failure down the retry branch, and broken the
        # fail-open the branch above exists for -- a fabricated mechanism under
        # a correct diagnosis, for the second time on this branch, in the
        # security decision itself.
        #
        # So: do not discriminate. A locked path is retried on a fresh one and
        # succeeds, protected. A host whose ACL machinery misdirects fails the
        # same way on every path, exhausts both protected attempts, and lands on
        # the documented fail-open -- a saved but unprotected secret, which
        # every caller here prefers to no secret. Neither outcome depends on
        # naming the cause, and the ladder costs one extra icacls round trip in
        # a case that should never happen.
        last_error: PermissionError | None = None
        for attempt in range(_PROTECTED_WRITE_ATTEMPTS):
            # `tmp` carries a fresh uuid on entry and is reassigned to another
            # one on every retry, so the `if tmp.exists(): tmp.unlink()` that
            # stood here could not fire on any path. It was also the only
            # unlink in this module outside a `suppress(OSError)`: on the one
            # input that would have reached it, it raised an unclassified
            # `PermissionError` out of the middle of the ladder and skipped the
            # fail-open the ladder exists to reach.
            #
            # Guarded, and it was not. A `PermissionError` from `touch` itself
            # -- a directory ACL, an on-access scanner holding the directory --
            # raised out of the middle of the ladder and past the fail-open,
            # which is the same "raises out of a function whose contract is that
            # the secret gets saved" this module documents twice elsewhere and
            # guards against there. Treated exactly like a refused write:
            # remember it, take the next rung.
            try:
                tmp.touch()
            except PermissionError as exc:
                last_error = exc
                if attempt + 1 < _PROTECTED_WRITE_ATTEMPTS:
                    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.new")
                    time.sleep(_LOCKED_TEMP_BACKOFF_SECONDS)
                continue
            # The return value is the evidence, and the first two versions of
            # this handler threw it away and then went looking for a
            # discriminator somewhere else.
            #
            # What the answers mean. `True`: we opened the file after applying
            # the ACL, so the machinery works on this host. `None`: the ACL was
            # applied and the read-back was refused by a sharing violation --
            # somebody has it open, and nothing is known to be WRONG with the
            # ACL. `False`: not owner-only, for one of five reasons.
            #
            # The five were read as one, in a comment on this line saying
            # "restrict answers False on exactly one path". They are: no
            # `icacls` on this host, an `/inheritance:r` that was refused, the
            # path vanishing, POSIX `chmod` raising, and the ACL trap -- and
            # only the trap whose ROLLBACK also failed can leave the file with
            # no usable entry, which is the only state that makes re-running
            # the sequence worse than not trying. `report["trapped"]` is that
            # one state, reported by the function that performs it.
            report: dict = {}
            protected = restrict(tmp, report)
            # `is not False`, so `None` -- "could not confirm" -- counts as
            # evidence the host has ACL machinery. It does: `None` comes from a
            # sharing violation or a vanished path, both of which mean icacls
            # ran and the grant may well have landed.
            ever_protected = ever_protected or protected is not False
            trapped = bool(report.get("trapped"))
            try:
                _write_or_clean_up(tmp, text)
                break
            except PermissionError as exc:
                last_error = exc
                if trapped:
                    # Evidence, not a count and not a guess. Save it with no ACL
                    # -- the documented fail-open, which every caller here
                    # prefers to no secret -- and remember that, because the
                    # final `restrict(path)` below must NOT run: re-running that
                    # same sequence against the RENAMED file would grant to the
                    # wrong principal again, strip inheritance again, and fail
                    # the restore again, leaving `groups.json` with an EMPTY
                    # DACL. That file holds the founder key, there is no copy of
                    # it anywhere, and nothing could open it again without an
                    # administrator taking ownership. Working around the trap on
                    # the temp and then walking into it on the real file is
                    # worse than never having tried.
                    logger.warning(
                        "%s could not be written after `restrict` reported it may have "
                        "been left with no usable entry at all, so the secret is being "
                        "saved WITHOUT an owner-only ACL rather than not at all",
                        tmp,
                    )
                    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.new")
                    _write_or_clean_up(tmp, text)
                    unprotected = True
                    break
                # Not the trap, so nothing is known to be wrong with this
                # file's permissions and the refusal is somebody holding it
                # open. Retry -- including when `restrict` returned `False`
                # for a reason like "no icacls on this host", which says this
                # machine cannot PROTECT the file and says nothing at all
                # about whether it can be written.
                #
                # The retry uses a fresh path AND a short pause, and the pause
                # is the half that matters -- stated as an assumption, because
                # unlike the branch above it is not measured. The temp was
                # locked BECAUSE it had just been created; an indexer or an
                # on-access scanner watching the directory reacts to the next
                # creation in the same instant, so a new uuid alone changes
                # nothing. Elapsed time is what a transient hold needs, and an
                # earlier draft of this loop had none and claimed
                # path-freshness as the mechanism.
                if attempt + 1 < _PROTECTED_WRITE_ATTEMPTS:
                    logger.warning(
                        "%s could not be written though its ACL is not at fault (%s) -- "
                        "something has it open. Retrying after %.2fs on a fresh path",
                        tmp,
                        exc,
                        _LOCKED_TEMP_BACKOFF_SECONDS,
                    )
                    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.new")
                    time.sleep(_LOCKED_TEMP_BACKOFF_SECONDS)
        else:
            # Every attempt refused. What to do about it depends on whether
            # this host can protect a file at all, which is a question
            # `restrict` has already answered about these very temps.
            if not ever_protected:
                # NO attempt protected anything -- no `icacls`, or an
                # inheritance strip it refuses every time. This is precisely
                # what the fail-open exists for, and it was unreachable from
                # here: the code before last took the fail-open only on the
                # trap, so a host with no ACL machinery plus a transient lock
                # raised and lost the secret. Save it unprotected, which every
                # caller here prefers to not saving it.
                #
                # And the message says what was observed rather than what it
                # concludes. The version that asked `protected is False` told
                # the operator the host "cannot apply an owner-only ACL at all"
                # on the strength of one attempt out of three.
                logger.warning(
                    "%s could not be written on any attempt, and no attempt managed to "
                    "apply an owner-only ACL to its staging file either, so the secret "
                    "is being saved WITHOUT one rather than not at all",
                    path,
                )
                tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.new")
                _write_or_clean_up(tmp, text)
                unprotected = True
            else:
                # At least one attempt protected its file, so the machine can.
                # The fail-open does NOT apply, and publishing a world-readable
                # founder key here would be inventing the one outcome this
                # module exists to avoid, on the evidence that we do not know
                # what is wrong.
                #
                # Raising is the truthful answer -- the file could not be
                # written -- and it is what the caller already handles:
                # `remember` and the config writers treat an exception as a
                # save that did not happen, which is exactly what this is.
                raise last_error  # noqa: B904 - the original error IS the answer
    else:
        # 0o600 at creation, so the secret is never on disk under the umask's
        # idea of a default even for an instant.
        #
        # Same cleanup as the Windows branch, and it was missing here for the
        # same reason it was missing there: the round that added
        # `_write_or_clean_up` was looking at the two Windows retries and did
        # not look at this one. A full disk mid-write leaves a 0600 `.new`
        # holding a partial secret, and `os.replace` -- which is not going to
        # run -- is the only thing that ever removes one.
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
    try:
        os.replace(tmp, path)
    except OSError:
        # Do not leave the staging file behind to be mistaken for real state.
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    if unprotected:
        # Reported as an unprotected save, which is what it is. Not `None`:
        # nothing here is unverified -- the ACL was deliberately not set, on
        # this file.
        #
        # TWO ways to reach this line, and the message has to say which,
        # because they send an operator to different places. The version that
        # stood here named the trap unconditionally and called that "the only
        # way to reach this line, which is what makes the sentence below a
        # statement rather than an inference" -- and the inference was the
        # wrong one on a host that simply has no `icacls`, where the message
        # sent someone hunting an ACL fault that had not occurred.
        if trapped:
            logger.warning(
                "%s was saved WITHOUT an owner-only ACL: `restrict` reported it may "
                "have left the staging file with no entry this account can use, so "
                "applying the same sequence here would risk an unopenable file. The "
                "secret is on disk and readable by other logins on this machine",
                path,
            )
        else:
            logger.warning(
                "%s was saved WITHOUT an owner-only ACL: this host cannot apply one at "
                "all (see the earlier warning for what `icacls` said), and every "
                "protected attempt was refused. The secret is on disk and readable by "
                "other logins on this machine",
                path,
            )
        return False
    # The renamed file carries the temporary's permissions, so this is a
    # re-assertion rather than the first attempt — and it is what reports.
    return restrict(path)


def write_secret_json(path: Path, data: Any, *, indent: int = 2) -> bool | None:
    """`write_secret` for the JSON these files actually hold."""
    return write_secret(path, json.dumps(data, indent=indent))
