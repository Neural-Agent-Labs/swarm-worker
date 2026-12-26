"""Files that hold a key, and who can read them.

Three files under `.worker/` are secrets -- the account config (API key and
refresh token), the group store (an Ed25519 founder key and every group PSK),
and the release key. All three were written with a plain `write_text`. On
Windows that means every account on the machine can read them; on POSIX it
means whatever the umask happened to be.

`chmod(0o600)` looked like the fix and was not: on Windows Python maps it onto
the read-only attribute, which is not an access control at all. So the
protection that existed was protection on the developer's Linux box and
nothing on the platform this product actually ships to.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from worker_agent import secretfile

WINDOWS = os.name == "nt"


# -- the promise, on whichever platform this runs ---------------------------


def test_the_secret_is_written(tmp_path):
    f = tmp_path / "config.json"
    secretfile.write_secret_json(f, {"api_key": "sekrit"})
    assert json.loads(f.read_text(encoding="utf-8")) == {"api_key": "sekrit"}


def test_writing_reports_whether_it_could_lock_the_file(tmp_path):
    """A bool, not an exception. A machine that cannot set an ACL is worse off
    than one that can; a machine that refuses to save its credentials is worse
    off than both."""
    assert secretfile.write_secret_json(tmp_path / "c.json", {"a": 1}) is True


def test_restricting_something_that_is_not_there_is_false_not_a_crash(tmp_path):
    assert secretfile.restrict(tmp_path / "absent.json") is False


def test_a_failure_to_restrict_still_leaves_the_file_written(tmp_path, monkeypatch):
    monkeypatch.setattr(secretfile, "restrict", lambda _p, _report=None: False)
    f = tmp_path / "config.json"
    assert secretfile.write_secret_json(f, {"api_key": "x"}) is False
    assert "x" in f.read_text(encoding="utf-8")


def test_a_failed_write_leaves_the_previous_secret_intact(tmp_path, monkeypatch):
    """The file this protects holds the founder's private key, and there is no
    copy of it anywhere and nothing that can reissue it. An interrupted write
    must lose the new content, never the old — so content goes beside the
    target and is renamed over it rather than truncating it in place."""
    path = tmp_path / "groups.json"
    secretfile.write_secret(path, '{"groups": "the only copy"}')

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(secretfile.os, "replace", boom)
    with pytest.raises(OSError):
        secretfile.write_secret(path, "a replacement that never lands")
    assert path.read_text(encoding="utf-8") == '{"groups": "the only copy"}'


def test_a_successful_write_leaves_no_temporary_behind(tmp_path):
    path = tmp_path / "groups.json"
    secretfile.write_secret(path, "x")
    assert [p.name for p in tmp_path.iterdir()] == ["groups.json"]


def test_an_existing_file_is_replaced_not_appended(tmp_path):
    f = tmp_path / "c.json"
    secretfile.write_secret_json(f, {"n": 1})
    secretfile.write_secret_json(f, {"n": 2})
    assert json.loads(f.read_text(encoding="utf-8")) == {"n": 2}


def test_the_parent_directory_is_created(tmp_path):
    f = tmp_path / "deep" / "er" / "c.json"
    secretfile.write_secret_json(f, {"n": 1})
    assert f.exists()


# -- POSIX ------------------------------------------------------------------


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
def test_posix_mode_is_600(tmp_path):
    f = tmp_path / "c.json"
    secretfile.write_secret_json(f, {"a": 1})
    assert oct(f.stat().st_mode)[-3:] == "600"


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
def test_posix_never_widens_an_existing_file(tmp_path):
    f = tmp_path / "c.json"
    f.write_text("{}", encoding="utf-8")
    f.chmod(0o644)
    secretfile.write_secret_json(f, {"a": 1})
    assert oct(f.stat().st_mode)[-3:] == "600"


# -- Windows ----------------------------------------------------------------


@pytest.mark.skipif(not WINDOWS, reason="Windows ACLs")
def test_windows_acl_names_only_this_account(tmp_path):
    """The actual bug: without this the ACL still carries the inherited
    BUILTIN Users entry, and any other login on the PC reads the API key."""
    f = tmp_path / "c.json"
    assert secretfile.write_secret_json(f, {"api_key": "x"}) is True
    out = subprocess.run(
        ["icacls", str(f)], capture_output=True, text=True, timeout=20
    ).stdout
    assert os.environ["USERNAME"].lower() in out.lower()
    for stranger in (r"BUILTIN\Users", "Everyone", "Authenticated Users"):
        assert stranger.lower() not in out.lower(), out


@pytest.mark.skipif(not WINDOWS, reason="Windows ACLs")
def test_a_missing_username_does_not_crash_the_save(tmp_path, monkeypatch):
    """The environment is not the only way to name this account any more.

    This used to assert False: no `USERNAME`, no principal, nothing to grant.
    The SID is read from the process token, so on Windows the file is still
    locked down and the honest answer is now True — which is the point of
    reading it from the token rather than from `os.environ`.

    What is pinned either way is the part that always mattered: the file is
    saved. Every caller here prefers a secret that is written and less protected
    than we would like to no secret at all.
    """
    monkeypatch.delenv("USERNAME", raising=False)
    monkeypatch.delenv("USERDOMAIN", raising=False)
    f = tmp_path / "c.json"
    locked = secretfile.write_secret_json(f, {"a": 1})
    assert f.exists()
    if secretfile._WINDOWS:
        assert locked is (secretfile._current_sid() != "")
    else:
        assert locked is True


@pytest.mark.skipif(not WINDOWS, reason="Windows ACLs")
def test_icacls_being_absent_is_survivable(tmp_path, monkeypatch):
    def no_icacls(*a, **kw):
        raise FileNotFoundError("icacls")

    monkeypatch.setattr(secretfile.subprocess, "run", no_icacls)
    f = tmp_path / "c.json"
    assert secretfile.write_secret_json(f, {"a": 1}) is False
    assert f.exists()


# -- the two callers --------------------------------------------------------


def test_the_account_config_goes_through_it(tmp_path, monkeypatch):
    from worker_agent.config import WorkerConfig, save_config

    seen: list = []
    monkeypatch.setattr(
        "worker_agent.config.write_secret_json",
        lambda p, d: seen.append(p) or True,
    )
    save_config(WorkerConfig(api_key="k", user_id=1, email="a@b"), tmp_path / "config.json")
    assert seen == [tmp_path / "config.json"]


def test_the_group_store_goes_through_it(tmp_path, monkeypatch):
    from worker_agent import group_cli

    seen: list = []
    monkeypatch.setattr(group_cli, "GROUPS_FILE", tmp_path / "groups.json")
    monkeypatch.setattr(
        "worker_agent.group_cli.write_secret_json",
        lambda p, d: seen.append(p) or True,
    )
    group_cli._save({"groups": {}, "membership": {}})
    assert seen == [tmp_path / "groups.json"]


@pytest.mark.skipif(not secretfile._WINDOWS, reason="ACLs are a Windows concern")
def test_a_workgroup_machine_can_still_lock_its_own_secrets(tmp_path):
    r"""The principal was `USERDOMAIN\USERNAME` and nothing else.

    That is right on a domain-joined machine and wrong, silently, on one that
    is not: `USERDOMAIN` is often the computer name but is `WORKGROUP` often
    enough, and `WORKGROUP\someone` resolves to no account at all. icacls
    answers 1332 — "No mapping between account names and security IDs was
    done" — the whole call fails, and `groups.json`, which holds a founder's
    private key with no copy anywhere, keeps the inherited BUILTIN\Users
    entry that lets every other login on the PC read it. Nothing said so above
    DEBUG.

    So the SID is tried first: no name, no domain, no locale, nothing to
    resolve. This forces the exact broken environment and requires the write to
    lock down anyway.
    """
    with mock.patch.dict(os.environ, {"USERDOMAIN": "WORKGROUP"}):
        f = tmp_path / "groups.json"
        assert secretfile.write_secret_json(f, {"private_key": "x"}) is True
        out = subprocess.run(
            ["icacls", str(f)], capture_output=True, text=True, timeout=20
        ).stdout
        # `(I)` marks an entry that came from the folder. An elevated process
        # (GitHub's runner) gives new files explicit SYSTEM and Administrators
        # entries; those accounts can read any file anyway and are not the leak.
        assert "(I)" not in out, out
        assert "BUILTIN\\Users" not in out and "Everyone" not in out, out

    sid = secretfile._current_sid()
    assert sid.startswith("*S-1-"), sid
    assert secretfile._principal_candidates()[0] == sid, (
        "a name is being tried before the SID, so a machine that cannot "
        "resolve the name fails open again"
    )


@pytest.mark.skipif(not secretfile._WINDOWS, reason="ACLs are a Windows concern")
def test_a_secret_that_could_not_be_locked_down_says_so_above_debug(tmp_path, caplog):
    """The failure this whole path exists to prevent has to be visible.

    `restrict` returning False is not an error to act on -- the file is saved,
    and every caller prefers that to losing a credential. But the machine is now
    holding a founder's private key under whatever ACL it inherited, and the
    only report of that was `logger.debug`, which in a normal run goes nowhere.
    The bug that motivated all of this sat in exactly that blind spot.

    Every candidate is forced to fail, which is the state a host reaches when it
    cannot name this account at all.
    """
    with mock.patch.object(secretfile, "_principal_candidates", return_value=["No\\Such"]):
        with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
            f = tmp_path / "groups.json"
            assert secretfile.write_secret_json(f, {"private_key": "x"}) is False
    assert f.exists(), "the secret was dropped rather than saved unprotected"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings, (
        "a secret was left on disk under inherited permissions and nothing said "
        "so above DEBUG"
    )
    assert "inherited" in warnings[-1].getMessage()


# -- the failure modes, on any platform -------------------------------------
#
# Not `skipif(not WINDOWS)`, deliberately, and that is the point of them being
# written this way. Every other Windows test in this file is skipped on the CI
# runner, so a green pipeline says nothing at all about the ACL path -- it is
# verified only by whatever was run on a Windows box by hand. `_restrict_windows`
# is ordinary logic around one subprocess call, so with `_WINDOWS` and
# `subprocess.run` faked it runs and reports everywhere.


def _force_windows(monkeypatch):
    """Put `secretfile` on its Windows path, on any host.

    The read-back probe is faked here too, and that is not convenience. Forcing
    `_WINDOWS = True` sends `_readable_by_us` into `_open_probe_error`, which is
    ctypes against `kernel32`. On a real Windows box that quietly did the honest
    thing -- it opened the file and answered 0 -- so every test using this
    helper passed while depending on a host fact it never stated. On Linux the
    same call finds no `windll`, reports "says nothing about the ACL", and
    `restrict` correctly answers `None` instead of `True`.

    Two tests failed in CI for exactly that and passed on the author's machine.
    The probe has its own tests (`_open_probe_error` is patched directly by
    every test whose subject is the probe, and those setattrs win over this one
    because they run later); for tests whose subject is the ORDER of the icacls
    calls, the honest stand-in is "the file reads back fine", which is what the
    Windows host was answering all along.
    """
    monkeypatch.setattr(secretfile, "_WINDOWS", True)
    monkeypatch.setattr(secretfile, "_principal_candidates", lambda: ["*S-1-5-21-1"])
    monkeypatch.setattr(
        secretfile,
        "_open_probe_error",
        lambda p: 0 if Path(p).exists() else 2,  # 2 == ERROR_FILE_NOT_FOUND
    )


def test_icacls_being_missing_is_loud_not_debug(tmp_path, monkeypatch, caplog):
    r"""The likeliest total failure was the one that stayed silent.

    Raising the log level covered the branch where a NAME fails to resolve. The
    `OSError` branch -- `icacls` not on PATH, a stripped image, Server Core, a
    policy blocking the spawn -- returned False from inside the loop and never
    reached the warning, and `FileNotFoundError` is an `OSError`. So on a host
    that cannot do ACLs at all, `groups.json` kept its inherited BUILTIN\Users
    entry, every other login on the PC could read the founder's private key, and
    the only report was one DEBUG line.
    """
    _force_windows(monkeypatch)

    def no_icacls(*a, **kw):
        raise FileNotFoundError("icacls")

    monkeypatch.setattr(secretfile.subprocess, "run", no_icacls)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "could not restrict" in said, said
    assert "icacls did not run" in said, said


def test_the_grant_comes_before_the_inheritance_strip(tmp_path, monkeypatch):
    """Order, because one of them can leave the file unwritable.

    As a single `icacls /inheritance:r /grant:r <name>:F` the arguments applied
    in order, so a principal that failed to resolve stripped inheritance and
    THEN failed -- leaving an empty DACL. `write_secret` writes the content on
    the next line, so that raised `PermissionError` out of a function whose
    whole contract is that the secret is saved even when it cannot be protected.
    Granting first means a failure changes nothing, or leaves our entry plus the
    inherited ones. Both are the documented fail-open.
    """
    _force_windows(monkeypatch)
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    assert secretfile.restrict(f) is True
    flags = [c[2] for c in calls]
    assert flags == ["/grant:r", "/inheritance:r"], calls
    assert all(c[0] == "icacls" and c[1] == str(f) for c in calls), calls


def test_a_grant_to_the_wrong_account_is_not_reported_as_success(
    tmp_path, monkeypatch, caplog
):
    r"""`icacls` exit 0 is not proof the file was locked down to US.

    A bare username is the last candidate, and `LookupAccountName` searches the
    local SAM before the domain: on a domain-joined machine that could not read
    its own SID, a LOCAL account with the same short name resolves happily.
    Inheritance is stripped, sole full control goes to somebody else, icacls
    exits 0 -- and returning True there would report a secured file while a
    different login owns the founder's private key. Reading it back is what
    catches it, and the inherited entries go back rather than leaving a file
    this process cannot open.
    """
    _force_windows(monkeypatch)
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_readable_by_us", lambda p: False)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False
    # The order is the finding. Restoring inheritance WITHOUT removing the
    # grant -- which is what this asserted for one round, and therefore pinned
    # -- leaves the foreign ACE on top of the inherited ones. That is worse
    # than doing nothing: the original crowd can still read the file AND a
    # foreign local account holds Full Control, which carries WRITE_DAC and
    # WRITE_OWNER, so it can overwrite the founder's private key or lock this
    # process out of it.
    assert [c[2] for c in calls] == [
        "/grant:r",
        "/inheritance:r",
        "/remove:g",
        "/inheritance:e",
    ], calls
    said = " ".join(r.getMessage() for r in caplog.records)
    # `_force_windows` makes the principal a SID, so the message must be the SID
    # one. "the name resolved to someone else" -- which this asserted for a
    # round, and therefore pinned -- describes a state that cannot occur for a
    # SID: `LookupAccountName` is never consulted for one. See
    # `test_a_sid_is_not_diagnosed_as_a_duplicate_username`.
    assert "identity this process runs as" in said, said
    # ASCII only. The reason first written here was wrong -- a redirected stream
    # on a ru-RU box is cp1251, which encodes an em dash fine -- but the OEM
    # pages (cp866, cp437, cp850) do refuse it, and a worker runs on machines
    # nobody here configured. `group_cli._make_output_unbreakable` is the actual
    # fix; this is the hedge for the paths that never reach that CLI.
    assert said.isascii(), said


def test_a_file_someone_else_has_open_keeps_its_protection(tmp_path, monkeypatch, caplog):
    """"Could not open" is not "not allowed to open", and it is not "protected" either.

    `ERROR_SHARING_VIOLATION` means an indexer, an AV scanner, or the
    panel-and-worker-child read-modify-write this module documents has the file
    open. Treating that as evidence the grant went to the wrong account rolled
    inheritance BACK onto a file that had just been correctly locked down --
    `groups.json` readable by every login on the machine again, under a warning
    naming a cause that had not happened. That half is unchanged: no rollback.

    What changed is the answer to the CALLER. This asserted `is True` and
    `not caplog.records`, i.e. it pinned "we could not check" being reported as
    "protected", silently. On a host where the grant misdirects AND something
    holds the file open, that tells every caller the founder key is safe when
    nothing established it -- and `config.py`, `group_cli.py` and
    `workspace_keys.py` all warn only on False.
    """
    _force_windows(monkeypatch)
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def busy(_path):
        return secretfile._SHARING_VIOLATION

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", busy)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.restrict(f)
    # The ACL is left exactly as it was set: no `/remove:g`, no `/inheritance:e`.
    assert [c[2] for c in calls] == ["/grant:r", "/inheritance:r"], calls
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "unverified rather than protected" in said, said
    # `None`, not `False`, and this line moved twice for the same reason.
    # It first asserted `is True`, which pinned "could not check" being reported
    # as "protected". Corrected to `is False`, it pinned the opposite error:
    # `workspace_keys.remember` REFUSES on False, so a workspace whose key was
    # correctly protected failed to join because a backup agent held the file
    # open for a millisecond -- under a message asserting the key had been left
    # world-readable. Three answers, because three different things are done
    # with them.
    assert result is None


def test_a_failed_rollback_is_reported(tmp_path, monkeypatch, caplog):
    """The one path that can leave a file with no usable entry at all.

    `write_secret` writes the content on the line after `restrict`, so if the
    grant went elsewhere AND the inheritance could not be put back, the next
    call raises `PermissionError` out of a function whose contract is that the
    secret is saved even when it cannot be protected. The caller gets False
    either way; an operator needs to know which False this is.
    """
    _force_windows(monkeypatch)

    def fake(cmd, **kw):
        bad = cmd[2] in ("/remove:g", "/inheritance:e")
        return SimpleNamespace(returncode=5 if bad else 0, stdout="", stderr="denied")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_readable_by_us", lambda p: False)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "still holds full control" in said, said
    assert "no usable entry at all" in said, said
    # And neither of those lines may also claim the file is merely
    # unprotected-but-readable, which is what `_warn_unrestricted`'s fixed tail
    # said. See `test_the_bad_state_warning_does_not_also_say_the_file_is_merely_unprotected`.
    for record in caplog.records:
        message = record.getMessage()
        if "no usable entry" in message or "still holds full control" in message:
            assert "keeps its inherited permissions" not in message, message


def test_a_name_that_does_not_resolve_moves_on_to_the_next(tmp_path, monkeypatch):
    r"""1332 on one spelling must not end the attempt.

    This is the WORKGROUP case that motivated the candidate list: `WORKGROUP\me`
    maps to no account, and the bare name that follows it is the one that works.
    """
    _force_windows(monkeypatch)
    monkeypatch.setattr(
        secretfile, "_principal_candidates", lambda: ["WORKGROUP\\me", "me"]
    )
    seen: list[str] = []

    def fake(cmd, **kw):
        # `/inheritance:r` takes no principal, so only the grants have a [3].
        grant = cmd[3] if len(cmd) > 3 else ""
        if grant:
            seen.append(grant)
        code = 1332 if grant.startswith("WORKGROUP") else 0
        return SimpleNamespace(returncode=code, stdout="", stderr="no mapping")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")
    assert secretfile.restrict(f) is True
    assert seen[:2] == ["WORKGROUP\\me:F", "me:F"], seen


def test_a_read_back_that_says_nothing_about_the_acl_does_not_roll_it_back(
    tmp_path, monkeypatch, caplog
):
    """`FileNotFoundError` is not `ERROR_ACCESS_DENIED`, and the difference is
    whether a correctly protected file keeps its only usable entry.

    `write_secret` writes a temp file and renames it, and the panel and a worker
    child both do that against the same path on purpose -- this module documents
    the race. So the read-back can fail for reasons that say nothing at all
    about who the grant landed on, and answering those with `/remove:g` strips
    the ACE this process depends on. `write_secret` then raises
    `PermissionError` out of a function whose contract is that the secret is
    saved even when it cannot be protected.
    """
    _force_windows(monkeypatch)
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def vanished(_path):
        return 2  # ERROR_FILE_NOT_FOUND

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", vanished)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.restrict(f)

    assert [c[2] for c in calls] == ["/grant:r", "/inheritance:r"], calls
    # Reported, not swallowed: `restrict` returning True here would tell every
    # caller the founder key is protected on a host where that was never
    # established. And not False either -- that is the answer a caller is
    # allowed to refuse on, and nothing here established a problem to refuse
    # over. See `test_an_unconfirmed_acl_is_not_reported_as_an_unprotected_one`.
    assert result is None
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "unverified rather than protected" in said, said


def test_a_definite_denial_still_rolls_back(tmp_path, monkeypatch, caplog):
    """The branch the tri-state must not have disabled."""
    _force_windows(monkeypatch)
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def denied(_path):
        return secretfile._ACCESS_DENIED

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False

    assert [c[2] for c in calls] == [
        "/grant:r",
        "/inheritance:r",
        "/remove:g",
        "/inheritance:e",
    ], calls


def test_a_sid_is_not_diagnosed_as_a_duplicate_username(tmp_path, monkeypatch, caplog):
    r"""The message on the NORMAL path described a state that cannot occur.

    `_principal_candidates` puts `_current_sid()` first, so on any host where
    the token reads, the grant went to `*S-1-5-21-...`. A SID does not go
    through `LookupAccountName` and cannot "resolve to someone else" -- yet that
    is what this said, unconditionally, sending an operator to hunt for a
    duplicate local account that does not exist.
    """
    _force_windows(monkeypatch)

    def fake(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def denied(_path):
        return secretfile._ACCESS_DENIED

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False

    said = " ".join(r.getMessage() for r in caplog.records)
    assert "resolved to" not in said, said
    assert "identity this process runs as" in said, said


def test_the_bad_state_warning_does_not_also_say_the_file_is_merely_unprotected(
    tmp_path, monkeypatch, caplog
):
    """Two clauses that cannot both be true, in one line, and the reassuring
    one is the half an operator acts on.

    `_warn_unrestricted` always ends "it keeps its inherited permissions, so any
    other login on this machine can read it". Feeding it "the inheritance could
    not be restored" produced exactly that contradiction -- the same class of
    unverified security claim this round removed from the CLI banner.
    """
    _force_windows(monkeypatch)

    def fake(cmd, **kw):
        bad = cmd[2] in ("/remove:g", "/inheritance:e")
        return SimpleNamespace(returncode=5 if bad else 0, stdout="", stderr="denied")

    def denied(_path):
        return secretfile._ACCESS_DENIED

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        assert secretfile.restrict(f) is False

    for record in caplog.records:
        message = record.getMessage()
        if "no usable entry" in message or "still holds full control" in message:
            assert "keeps its inherited permissions" not in message, message


def test_a_sharing_violation_is_named_as_one_and_not_as_an_unexpected_error(
    tmp_path, monkeypatch, caplog
):
    """The one thing left that separates the two inconclusive answers.

    After `_readable_by_us` grew its third answer, "somebody has it open" and
    "something unexpected happened" both return `None` and both leave the ACL
    alone -- correctly, since neither is evidence about the grant. The only
    surviving difference is what the operator is told, and it is the difference
    between "retry, this is an indexer" and "look at this, it should not
    happen". Collapsing the branch is invisible to every other test in this
    file, so it is pinned here rather than left to be tidied away as dead code.
    """
    _force_windows(monkeypatch)

    def raiser(winerror):
        # The probe RETURNS a code; it does not raise. That is the point of
        # splitting it out of `_readable_by_us`: the old version of this fake
        # built a `PermissionError` with a `winerror` attribute, which CPython
        # never produces on this path, so the branch it drove was one no host
        # could reach.
        def probe(_path):
            return winerror

        return probe

    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    for code in (secretfile._SHARING_VIOLATION, secretfile._LOCK_VIOLATION):
        caplog.clear()
        monkeypatch.setattr(secretfile, "_open_probe_error", raiser(code))
        with caplog.at_level("DEBUG", logger="worker_agent.secretfile"):
            assert secretfile._readable_by_us(f) is None
        said = " ".join(r.getMessage() for r in caplog.records)
        assert "open elsewhere" in said, said
        assert "unexpected" not in said, said

    # ERROR_INVALID_HANDLE: not a denial, not a sharing violation. Same answer
    # to the caller, deliberately different diagnosis.
    caplog.clear()
    monkeypatch.setattr(secretfile, "_open_probe_error", raiser(6))
    with caplog.at_level("DEBUG", logger="worker_agent.secretfile"):
        assert secretfile._readable_by_us(f) is None
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "win32 error 6" in said, said
    assert "open elsewhere" not in said, said


def test_icacls_output_that_the_ansi_page_cannot_decode_does_not_kill_the_save(
    tmp_path, monkeypatch
):
    r"""The crash that reached `group create` on every non-English Windows.

    `text=True` with no `encoding` decodes with `locale.getpreferredencoding
    (False)` -- the ANSI page -- under `errors="strict"`. `icacls` writes its
    localised strings and the echoed path in the OEM page. cp1252 leaves five
    bytes undefined (0x81 0x8D 0x8F 0x90 0x9D) and cp1251 leaves 0x98; in cp850
    those are ordinary letters. So a German box with a user named `Müller`
    decoded 0x81 from its own path and raised.

    `UnicodeDecodeError` is a `ValueError`, not an `OSError`, so it went past
    the handler, out of `restrict`, out of `write_secret`, and killed the
    command with a traceback and no group created -- against a module contract
    stated in the first paragraph of the file.

    Simulated by making the decode itself raise, which is what the real
    `subprocess.run` does internally: the assertion is about where the
    exception is allowed to reach, not about which byte produced it.
    """
    _force_windows(monkeypatch)

    def boom(*_a, **_kw):
        raise UnicodeDecodeError("charmap", b"\x81", 0, 1, "character maps to <undefined>")

    monkeypatch.setattr(secretfile.subprocess, "run", boom)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    # Not "returns False after logging" -- returns AT ALL.
    assert secretfile.restrict(f) is False

    # And through the whole public path, which is where the traceback surfaced.
    target = tmp_path / "store.json"
    assert secretfile.write_secret_json(target, {"a": 1}) is not True
    assert target.read_text(encoding="utf-8") == '{\n  "a": 1\n}', (
        "the secret was not saved, which is the failure the module contract forbids"
    )


def test_the_decode_is_told_which_code_page_icacls_writes(monkeypatch):
    """Structural, because the behavioural test above passes on `errors=replace`
    alone while still mojibaking every diagnostic.

    Getting the bytes is only half of it: decoding cp850 output as cp1252
    silently mangles the account names and error text that these warnings exist
    to carry to an operator.
    """
    seen: dict = {}

    def fake(cmd, **kw):
        seen.update(kw)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_WINDOWS", True)
    secretfile._icacls(Path("x"), "/grant:r", "me:F")

    assert seen.get("encoding") == "oem", seen
    assert seen.get("errors") == "replace", seen


def test_an_unconfirmed_acl_is_not_reported_as_an_unprotected_one(tmp_path, monkeypatch):
    """`restrict` returns three things now, and one caller REFUSES on one of them.

    Collapsing "the ACL is wrong" and "the ACL could not be read back" into
    `False` is what made `workspace_keys.remember` fail the join of a workspace
    whose key was correctly protected -- see the test beside it. This pins the
    producer end: the value must differ.
    """
    _force_windows(monkeypatch)

    def fake(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def busy(_path):
        return secretfile._SHARING_VIOLATION

    def denied(_path):
        return secretfile._ACCESS_DENIED

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(secretfile, "_open_probe_error", busy)
    assert secretfile.restrict(f) is None, "unverified must not be reported as unprotected"

    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    assert secretfile.restrict(f) is False, "a definite denial must still be False"


def test_a_file_left_unwritable_by_a_failed_rollback_is_still_saved(tmp_path, monkeypatch):
    """`write_secret` raised `PermissionError` out of its own fail-open.

    The one way `restrict` can leave a file this process cannot write: the grant
    landed elsewhere, `/remove:g` took it off, and `/inheritance:e` then failed
    to put the inherited entries back -- no usable ACE at all. `write_secret`
    creates the temp, restricts it, and writes on the NEXT line, so that outcome
    came back as an exception from a function whose contract is that a machine
    which cannot set an ACL still saves its config.

    The comments in `_restrict_windows` named this outcome twice. Naming it did
    not stop it.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    blocked: set = set()

    def fake(cmd, **kw):
        bad = cmd[2] in ("/remove:g", "/inheritance:e")
        if cmd[2] == "/remove:g":
            # The rollback took our entry off; from here the temp is unwritable.
            blocked.add(Path(cmd[1]))
        return SimpleNamespace(returncode=5 if bad else 0, stdout="", stderr="denied")

    def denied(_path):
        return secretfile._ACCESS_DENIED

    real_write_text = Path.write_text

    def guarded(self, *a, **kw):
        if self in blocked:
            raise PermissionError(5, "Access is denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    monkeypatch.setattr(Path, "write_text", guarded)

    result = secretfile.write_secret(target, "the founder key")

    assert result is not True, "an unprotected save must not be reported as protected"
    assert target.read_text(encoding="utf-8") == "the founder key", (
        "the secret was lost to an exception raised by its own protection step"
    )


def test_the_unprotected_fallback_does_not_re_apply_the_acl_that_broke_it(
    tmp_path, monkeypatch, caplog
):
    """Working around the trap on the temp and then walking into it on the real
    file is worse than never having tried.

    Reaching the fallback means two things are simultaneously true on this host:
    the grant misdirects, AND `/inheritance:e` cannot restore the inherited
    entries. Running `restrict(path)` on the renamed file then repeats that
    exact sequence against the file that matters -- grant to the wrong
    principal, strip inheritance, fail the restore -- and leaves `groups.json`
    with an EMPTY DACL. That file holds the founder key, there is no copy of it
    anywhere, and nothing could open it again without an administrator taking
    ownership.

    So the fallback is remembered and the final re-assertion is skipped. The
    caller is told `False`, which is exactly what happened: saved, not
    protected.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    blocked: set = set()
    calls: list[list[str]] = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        bad = cmd[2] in ("/remove:g", "/inheritance:e")
        if cmd[2] == "/remove:g":
            blocked.add(Path(cmd[1]))
        return SimpleNamespace(returncode=5 if bad else 0, stdout="", stderr="denied")

    def denied(_path):
        return secretfile._ACCESS_DENIED

    real_write_text = Path.write_text

    def guarded(self, *a, **kw):
        if self in blocked:
            raise PermissionError(5, "Access is denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    monkeypatch.setattr(Path, "write_text", guarded)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert result is False, "an unprotected save must not be reported as protected"
    assert target.read_text(encoding="utf-8") == "the founder key"
    # The real file was never handed to icacls. Every call names a temp.
    touched = {Path(c[1]) for c in calls}
    assert target not in touched, (
        f"the renamed file was restricted again after the fallback: {touched}"
    )
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "WITHOUT an owner-only ACL" in said, said


def test_a_missing_codec_does_not_escape_icacls(tmp_path, monkeypatch):
    """`LookupError` is the one class with the same shape as the original bug.

    `subprocess.run(encoding="oem")` raises `LookupError: unknown encoding` if
    the codec is not there -- neither an `OSError` nor a `ValueError`, so it
    would escape `_icacls`, `restrict` and `write_secret` and kill the command,
    which is precisely how the ANSI-decode bug reached `group create`.

    Unreachable in the current package (the portable build copies `Lib` whole),
    and one word cheaper than finding out when some future packaging step
    prunes `encodings`.
    """
    _force_windows(monkeypatch)

    def boom(*_a, **_kw):
        raise LookupError("unknown encoding: oem")

    monkeypatch.setattr(secretfile.subprocess, "run", boom)
    f = tmp_path / "groups.json"
    f.write_text("{}", encoding="utf-8")

    assert secretfile.restrict(f) is False


def test_the_oem_codec_the_product_names_actually_resolves():
    """The kwarg test asserts what is passed; this asserts it means something.

    `test_the_decode_is_told_which_code_page_icacls_writes` fakes
    `subprocess.run`, so it proves `encoding="oem"` is handed over and nothing
    about whether that name resolves on the interpreter this ships on.
    """
    if os.name != "nt":
        pytest.skip("the oem codec is a Windows codec")
    import codecs

    assert codecs.lookup("oem")


def test_a_locked_temp_does_not_downgrade_the_file_it_could_have_protected(
    tmp_path, monkeypatch, caplog
):
    """A held-open staging file must not cost the target its ACL.

    The fail-open is right when the ACL rollback left the temp with no entry
    this account can use: the retry is written without one and the final
    re-assertion is skipped, because repeating that sequence on the renamed file
    can leave `groups.json` with an empty DACL. Catching bare `PermissionError`
    extended that to a backup agent, indexer or AV opening the freshly created
    temp between `restrict(tmp)` and the write -- an ordinary event on Windows
    that says nothing at all about the ACL. The result was the opposite of the
    bug being fixed: a CORRECTLY protected file thrown away and replaced with an
    unrestricted one on a host where every icacls call succeeds, with the
    re-assertion that would have caught it skipped, and `remember` refusing the
    workspace join on the resulting `False`.

    Note what this test does NOT set, because the fix that did depend on it was
    wrong: no `winerror`. The obvious discriminator is `exc.winerror`, 5 against
    32/33, the way `_readable_by_us` splits them thirty lines up -- and it does
    not work here, measured rather than reasoned:

        locked by CreateFileW(share=0) -> PermissionError errno=13 winerror=None
        ACL denies this account        -> PermissionError errno=13 winerror=None

    BOTH go through `_wopen`, which raises from errno with no Win32 code at all.
    The sentence that stood here said `_readable_by_us` "opens through a path
    that raises from the Win32 error" -- there is no such path; `open()` and
    `Path.write_text` reach the same CPython function and differ only in flags.
    So `_readable_by_us` could not branch on `winerror` either: its `False`
    answer was unreachable on every real host, and with it the `/remove:g`
    rollback and the whole `trapped` report. It goes through `CreateFileW` now,
    which does distinguish 5 from 32 -- measured in the same run as the two
    lines above.

    Nothing changes for THIS test: a failed write still carries nothing to
    branch on, so it raises `PermissionError` with no `winerror` to keep it that
    way. What the product branches on is `restrict`'s own answer about the file
    it just wrote -- here `True`, since icacls succeeds throughout.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    calls: list[list[str]] = []
    locked: set = set()

    def fake(cmd, **kw):
        # Every icacls call succeeds. Nothing is wrong with the ACL here.
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    real_write_text = Path.write_text
    first: list[Path] = []

    def guarded(self, *a, **kw):
        if self != target and not first:
            # Exactly one temp is locked: the first one created.
            first.append(self)
            locked.add(self)
            # Deliberately no `winerror` -- see the docstring.
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(Path, "write_text", guarded)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert result is not False, (
        "a sharing violation on the temp was reported as an unprotected save"
    )
    assert target.read_text(encoding="utf-8") == "the founder key"
    # The retry temp was restricted like the first attempt, and the renamed
    # file was re-asserted at the end -- neither happens on the fail-open path.
    restricted = {Path(c[1]) for c in calls}
    assert target in restricted, (
        f"the saved file was never restricted: {sorted(map(str, restricted))}"
    )
    assert len(restricted - {target}) == 2, (
        f"the retry temp was written without an ACL: {sorted(map(str, restricted))}"
    )
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "WITHOUT an owner-only ACL" not in said, said
    assert "its ACL is not at fault" in said, said


def test_a_retry_that_cannot_be_written_leaves_no_secret_behind(tmp_path, monkeypatch):
    """A `.new` file holding the founder key that nothing ever sweeps.

    `os.replace` consumes the staging file that succeeds, and it is the only
    reaper there is -- nothing in this module or in the agent removes a `.new`
    on any other path. The rename failure below already knew that and unlinks;
    the two retry writes did not, so a retry that fails part-way (full disk, IO
    error) left the secret beside the target under whatever permissions the
    file was created with, for as long as the directory exists.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    attempts: list[Path] = []
    real_write_text = Path.write_text

    def fake(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def guarded(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts.append(self)
        if len(attempts) == 1:
            err = PermissionError(32, "The process cannot access the file")
            err.winerror = secretfile._SHARING_VIOLATION
            raise err
        # The retry gets far enough to create the file, then dies.
        real_write_text(self, "the found", **kw)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(Path, "write_text", guarded)

    with pytest.raises(OSError):
        secretfile.write_secret(target, "the founder key")

    leftovers = sorted(p.name for p in tmp_path.glob("*.new"))
    assert leftovers == [], f"a staging file holding the secret was left behind: {leftovers}"



def _acl_is_broken(calls):
    """An icacls stub for a host where `restrict` genuinely fails.

    The grant lands, the read-back says we cannot open the file, so
    `_restrict_windows` tries to roll back -- and both rollback calls fail. That
    is the one path on which `restrict` answers `False`, and it is the evidence
    `write_secret` now branches on.
    """

    def fake(cmd, **kw):
        calls.append(list(cmd))
        bad = cmd[2] in ("/remove:g", "/inheritance:e")
        return SimpleNamespace(returncode=5 if bad else 0, stdout="", stderr="denied")

    return fake


def test_the_fail_open_write_leaves_no_secret_behind_either(tmp_path, monkeypatch):
    """The other end of the ladder, and the half the first version did not reach.

    `test_a_retry_that_cannot_be_written_leaves_no_secret_behind` fails a write
    inside the loop, so it only exercises a protected retry. The fail-open --
    entered when `restrict` reports the ACL was left in a bad state -- writes
    through its own call, and that one was bare. It is the worse of the two to
    orphan: the staging file it leaves is deliberately unprotected, so a `.new`
    holding the founder key would sit there readable by every login on the
    machine, and nothing sweeps `.new` files.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    calls: list[list[str]] = []
    real_write_text = Path.write_text
    attempts: list = []

    def denied(_path):
        # `_readable_by_us` cannot open it -> restrict rolls back -> False.
        return secretfile._ACCESS_DENIED

    def guarded(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts.append(self)
        if len(attempts) == 1:
            raise PermissionError(13, "Permission denied")
        # The fail-open write gets far enough to create the file, then dies.
        real_write_text(self, "the found", **kw)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(secretfile.subprocess, "run", _acl_is_broken(calls))
    monkeypatch.setattr(secretfile, "_open_probe_error", denied)
    monkeypatch.setattr(Path, "write_text", guarded)

    with pytest.raises(OSError):
        secretfile.write_secret(target, "the founder key")

    assert len(attempts) == 2, attempts
    leftovers = sorted(p.name for p in tmp_path.glob("*.new"))
    assert leftovers == [], (
        f"an UNPROTECTED staging file holding the secret was left behind: {leftovers}"
    )


def test_a_host_that_can_set_an_acl_is_never_failed_open(tmp_path, monkeypatch, caplog):
    """The case the count-based ladder got wrong, and the reason it is gone.

    That version tried twice and then wrote the secret with no ACL, on the
    premise that "a lock is path-specific, so a fresh uuid gets past it" -- an
    unmeasured claim about third-party software, which is the shape of defect
    this branch keeps producing. It is also weak on its face: the temp was
    locked BECAUSE it had just been created, and an indexer or on-access scanner
    watching the directory reacts to the next creation in the same instant.

    So on a healthy host with a persistent hold, that ladder published a
    world-readable founder key and returned `False` -- which `remember` treats
    as a refusal, aborting the workspace join with a message blaming an ACL that
    was never at fault. Both halves wrong, in the two directions that matter.

    The fail-open exists for a machine that cannot set an owner-only ACL. This
    machine can, and `restrict` says so about each staging file. So the honest
    answer is the error: the file could not be written. The caller already
    treats an exception as a save that did not happen, which is what it is.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    target.write_text("the previous groups", encoding="utf-8")
    calls: list[list[str]] = []
    real_write_text = Path.write_text

    def fake(cmd, **kw):
        # Every icacls call succeeds: restrict answers True every time.
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    # The hold lasts exactly as long as the ladder does, and then lets go. That
    # is what makes this a test rather than a tautology: with a stub that
    # refuses every write, the fail-open ALSO fails, so "raise" and "fail open"
    # are indistinguishable and a mutant that swapped one for the other passed.
    # Here the third write would succeed -- so if the exhausted ladder ever
    # writes the secret unprotected, the target below is replaced and this test
    # says so.
    attempts = {"n": 0}

    def held_while_it_matters(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts["n"] += 1
        if attempts["n"] <= secretfile._PROTECTED_WRITE_ATTEMPTS:
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(Path, "write_text", held_while_it_matters)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        with pytest.raises(PermissionError):
            secretfile.write_secret(target, "the founder key")

    assert target.read_text(encoding="utf-8") == "the previous groups", (
        "a write that never succeeded replaced the previous secret"
    )
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "WITHOUT an owner-only ACL" not in said, (
        f"a host whose ACL machinery works was failed open: {said}"
    )
    assert sorted(tmp_path.glob("*.new")) == []


def test_an_acl_that_could_not_be_read_back_is_not_treated_as_a_broken_one(
    tmp_path, monkeypatch, caplog
):
    """`restrict`'s third answer, and the one the fail-open must NOT act on.

    `None` means the ACL was applied and the read-back was refused -- somebody
    has the file open for the millisecond of the check. Nothing is known to be
    wrong with the ACL; the file is very probably protected. `False` is the
    different, specific claim that the grant landed on the wrong principal and
    the rollback failed, which is the ACL trap the fail-open exists for.

    Collapsing the two -- `protected is not True` instead of `protected is
    False` -- writes the founder key with no owner-only ACL because a backup
    agent had a handle open for an instant. That mutant survived the suite: the
    same three-value confusion this module already fixed once in `remember`,
    reintroduced one function away, in the branch that decides whether to
    publish the key unprotected.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    target.write_text("the previous groups", encoding="utf-8")
    real_write_text = Path.write_text

    def fake(cmd, **kw):
        # icacls itself is fine everywhere; only the read-back cannot answer.
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    attempts = {"n": 0}

    def held_once(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_readable_by_us", lambda _p: None)
    monkeypatch.setattr(Path, "write_text", held_once)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert target.read_text(encoding="utf-8") == "the founder key"
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "WITHOUT an owner-only ACL" not in said, (
        f"an unconfirmed ACL was treated as a broken one and the key was published: {said}"
    )
    # `None`, not `False`: the retry succeeded on a file `restrict` applied an
    # ACL to and could not read back, and that is exactly what the caller has to
    # be told. `False` here would send `remember` down its refuse path.
    assert result is None, result
    assert sorted(tmp_path.glob("*.new")) == []


def _no_icacls(calls):
    """An icacls stub for a host that does not have icacls.

    `_icacls` answers `-1` when the executable is missing, and
    `_restrict_windows` breaks out of the principal loop on it and returns
    `False` at the grant. That is one of the five Falses -- and NOT the ACL
    trap: nothing was granted, nothing was stripped, and the file is exactly as
    writable as it was a moment ago.
    """

    def fake(cmd, **kw):
        calls.append(list(cmd))
        raise FileNotFoundError("icacls")

    return fake


def test_a_host_with_no_acl_machinery_is_not_diagnosed_as_the_acl_trap(
    tmp_path, monkeypatch, caplog
):
    """`False` from `restrict` is five situations, and the ladder read it as one.

    The comment on the branch said "restrict answers False on exactly one path,
    and it is THE path" -- the ACL trap. It answers False from five: no
    `icacls` on this host, an `/inheritance:r` that was refused, a path that
    vanished, POSIX `chmod` raising, and the trap. Only the trap with a FAILED
    rollback can leave a file with no usable entry, and that is the only state
    in which re-running the sequence is worse than not trying.

    On a Server Core box, a stripped image, or a PATH without System32 -- the
    case `_principal_candidates` was widened for -- the old code therefore took
    a transient hold on the freshly-touched temp, jumped straight past the
    retry ladder to a single unprotected write with no backoff, and told the
    operator at WARNING that `restrict` had left the file in a bad state. If
    that one write also failed, half a millisecond later against the same hold,
    the exception propagated and the secret was not saved at all -- which is
    exactly what the ladder and `_LOCKED_TEMP_BACKOFF_SECONDS` exist to
    prevent, reached by diagnosing something that had not happened.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    target.write_text("the previous groups", encoding="utf-8")
    calls: list[list[str]] = []
    real_write_text = Path.write_text
    attempts = {"n": 0}

    def held_once(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", _no_icacls(calls))
    monkeypatch.setattr(Path, "write_text", held_once)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert target.read_text(encoding="utf-8") == "the founder key", (
        "the retry was skipped and the single unprotected write failed too, so the "
        "secret was lost on a host where nothing was wrong with the file"
    )
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "no entry this account can use" not in said, (
        f"a host with no icacls was reported as having left the file unopenable: {said}"
    )
    # Unprotected is the honest answer -- this host genuinely cannot apply an
    # ACL -- but it is reached by the retry succeeding, not by a fail-open.
    assert result is False, result
    assert sorted(tmp_path.glob("*.new")) == []


def test_a_host_with_no_acl_machinery_saves_the_secret_rather_than_raising(
    tmp_path, monkeypatch, caplog
):
    """The exhausted ladder on a host that cannot protect anything.

    The raise at the end of the ladder is correct when `restrict` says the
    machinery WORKS here: publishing a world-readable founder key on the
    evidence that we do not know what is wrong would be inventing the outcome
    this module exists to avoid. It is wrong when `restrict` has said, about
    these very staging files, that this host cannot apply an owner-only ACL at
    all -- that is the case the documented fail-open is FOR, and it was
    unreachable from here, because the fail-open was gated on the trap.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    target.write_text("the previous groups", encoding="utf-8")
    calls: list[list[str]] = []
    real_write_text = Path.write_text
    attempts = {"n": 0}

    def held_while_it_matters(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts["n"] += 1
        if attempts["n"] <= secretfile._PROTECTED_WRITE_ATTEMPTS:
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", _no_icacls(calls))
    monkeypatch.setattr(Path, "write_text", held_while_it_matters)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert target.read_text(encoding="utf-8") == "the founder key", (
        "a host that cannot protect a file was told to lose the secret instead"
    )
    assert result is False
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "cannot apply one at all" in said, said
    assert "no entry this account can use" not in said, said
    assert sorted(tmp_path.glob("*.new")) == []


def test_a_trap_whose_rollback_succeeded_is_not_the_dangerous_one(
    tmp_path, monkeypatch, caplog
):
    """The trap has two endings and only one of them is the dangerous state.

    `/remove:g` takes the misdirected grant off and `/inheritance:e` puts the
    inherited entries back. When the restore SUCCEEDS the file is unprotected
    and perfectly writable -- there is nothing to fail open around, and the
    ladder should behave exactly as it does for any other unprotected host.
    Only a failed restore can leave the file with no usable entry, which is the
    reasoning the fail-open rests on, and `_restrict_windows` is the only place
    that knows which happened. It used to discard that and return the same
    `False` for both.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"
    target.write_text("the previous groups", encoding="utf-8")
    real_write_text = Path.write_text

    def fake(cmd, **kw):
        # The grant lands, the read-back says we cannot open it, `/remove:g`
        # and `/inheritance:e` BOTH succeed: the trap, cleanly rolled back.
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    attempts = {"n": 0}

    def held_once(self, *a, **kw):
        if self == target:
            return real_write_text(self, *a, **kw)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError(13, "Permission denied")
        return real_write_text(self, *a, **kw)

    monkeypatch.setattr(secretfile.subprocess, "run", fake)
    monkeypatch.setattr(secretfile, "_readable_by_us", lambda _p: False)
    monkeypatch.setattr(Path, "write_text", held_once)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with caplog.at_level("WARNING", logger="worker_agent.secretfile"):
        result = secretfile.write_secret(target, "the founder key")

    assert target.read_text(encoding="utf-8") == "the founder key"
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "no entry this account can use" not in said, (
        f"a cleanly rolled-back trap was reported as the unopenable one: {said}"
    )
    assert result is False
    assert sorted(tmp_path.glob("*.new")) == []


# ---------------------------------------------------------------------------
# The probe that decides whether an ACE gets stripped
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="the ACL trap and its probe are Windows-only")
def test_the_readback_probe_tells_a_locked_file_from_a_denied_one_on_this_host():
    """The one test in this file that touches a real Windows ACL.

    Everything else here patches `_readable_by_us` or synthesises a `winerror`
    on a fake `open` -- which is how a probe that could NEVER return `False`
    stayed green through several rounds while the rollback it authorises was
    dead code. A guard whose input is fabricated by every one of its tests is
    not gated.

    So this one asks the operating system. Three answers, three real states:

      * an ordinary file            -> True
      * held by CreateFileW(share=0)-> None  (ERROR_SHARING_VIOLATION, 32)
      * a /deny ACE for this account-> False (ERROR_ACCESS_DENIED, 5)

    `False` is the only one that runs `/remove:g`, so it is the only one worth a
    real ACL to test.
    """
    import ctypes
    import subprocess

    from worker_agent import secretfile

    with tempfile.TemporaryDirectory() as raw:
        home = pathlib.Path(raw)

        ordinary = home / "ordinary.txt"
        ordinary.write_text("x", encoding="utf-8")
        assert secretfile._readable_by_us(ordinary) is True

        held = home / "held.txt"
        held.write_text("x", encoding="utf-8")
        handle = ctypes.windll.kernel32.CreateFileW(
            str(held), 0x80000000, 0, None, 3, 0, None
        )
        assert handle != ctypes.c_void_p(-1).value, "could not take the share lock"
        try:
            assert secretfile._readable_by_us(held) is None, (
                "a file somebody else has open was reported as an ACL problem, "
                "which is what runs the rollback that strips an ACE"
            )
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

        denied = home / "denied.txt"
        denied.write_text("x", encoding="utf-8")
        me = os.environ.get("USERNAME", "")
        deny = subprocess.run(
            ["icacls", str(denied), "/inheritance:r", "/deny", f"{me}:(R)"],
            capture_output=True,
            text=True,
        )
        assert deny.returncode == 0, deny.stdout + deny.stderr
        try:
            assert secretfile._readable_by_us(denied) is False, (
                "a file this account genuinely cannot read was not reported as "
                "such, so the misdirected-grant rollback can never fire"
            )
            assert secretfile._open_probe_error(denied) == secretfile._ACCESS_DENIED
        finally:
            subprocess.run(
                ["icacls", str(denied), "/remove:d", me], capture_output=True
            )

        assert secretfile._readable_by_us(home / "not-here.txt") is None

        # And the probe does not become the lock it is measuring. An ordinary
        # reader holds this one with FILE_SHARE_READ; a probe that asked for an
        # exclusive share would collide with it and report a sharing violation
        # on a file it can perfectly well read -- turning "somebody is reading
        # your config" into "the ACL could not be confirmed", every time.
        shared = home / "shared.txt"
        shared.write_text("x", encoding="utf-8")
        with shared.open("rb"):
            assert secretfile._readable_by_us(shared) is True, (
                "the probe cannot read a file that an ordinary reader has open, "
                "so it is taking an exclusive share rather than asking a question"
            )
            assert secretfile._open_probe_error(shared) == 0


def test_the_probe_never_guesses_denied_when_it_cannot_run(monkeypatch):
    """`_ACCESS_DENIED` is what authorises stripping an ACE. Never guess it.

    Any failure to make the call at all -- no ctypes, a stub Windows, an
    unexpected type out of the DLL -- has to come back as "says nothing about
    the ACL". Coming back as `_ACCESS_DENIED` would roll inheritance back onto a
    file that had just been correctly locked down, which is the failure the
    tri-state was introduced for in the first place.
    """
    from worker_agent import secretfile

    def _no_ctypes(*_a, **_k):
        raise OSError("no kernel32 here")

    monkeypatch.setattr(secretfile, "_WINDOWS", True)
    monkeypatch.setattr(
        "ctypes.WinDLL" if os.name == "nt" else "ctypes.CDLL", _no_ctypes, raising=False
    )
    code = secretfile._open_probe_error(pathlib.Path("anything"))
    assert code != secretfile._ACCESS_DENIED, (
        "a probe that could not run answered DENIED, which strips an ACE"
    )
    assert secretfile._readable_by_us(pathlib.Path("anything")) is not False


# ---------------------------------------------------------------------------
# The fail-open decides on the host, not on the last attempt
# ---------------------------------------------------------------------------


def test_one_transient_restrict_failure_does_not_publish_an_unprotected_secret(
    monkeypatch, tmp_path
):
    """`protected` is the LAST attempt's answer, not the host's capability.

    Reachable without anything exotic: attempt 0 protects its staging file fine
    and then loses the write to an indexer -- which this module calls an
    ordinary Windows event -- and attempt 1's `restrict` returns False for a
    transient reason of its own (`_icacls` answers -1 on `TimeoutExpired`, and
    `restrict` answers False if the temp was quarantined out from under it).

    Asking `protected is False` there wrote the founder key with no ACL, under a
    WARNING telling the operator this host "cannot apply an owner-only ACL at
    all" -- on a host that had just applied one twice. That is the failure the
    retry ladder exists to prevent, re-entered behind one extra condition.

    THE WRITE HAS TO BE ABLE TO SUCCEED for this to be a test. The first version
    of it patched `_write_or_clean_up` to raise unconditionally, so the fail-open
    branch -- which writes through the same function -- raised too, and the
    mutant that restored `protected is False` produced a `PermissionError` and no
    file on disk, exactly like the correct code. It went green against a defect
    it was written for. Here the refusals stop after the protected attempts are
    exhausted, so taking the fail-open leaves an unprotected founder key on disk
    and declining it raises: two outcomes that are actually different.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"

    answers = [True, False, False]

    def _restrict(path, report=None):
        if report is not None:
            report["trapped"] = False
        return answers.pop(0) if answers else False

    monkeypatch.setattr(secretfile, "restrict", _restrict)

    attempts = {"n": 0}
    real_write = secretfile._write_or_clean_up

    def _locked_then_fine(path, text):
        attempts["n"] += 1
        if attempts["n"] <= secretfile._PROTECTED_WRITE_ATTEMPTS:
            raise PermissionError(13, "an indexer has it")
        real_write(path, text)

    monkeypatch.setattr(secretfile, "_write_or_clean_up", _locked_then_fine)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with pytest.raises(PermissionError):
        secretfile.write_secret(target, "the founder key")

    assert not target.exists(), (
        "a host that protected a staging file on its first attempt published "
        "the secret unprotected because its LAST attempt reported False"
    )


def test_an_unconfirmed_acl_still_counts_as_a_host_that_can_protect(monkeypatch, tmp_path):
    """`restrict` has three answers and the fail-open must read all three.

    `None` is "the ACL was applied and the read-back could not confirm it" --
    a sharing violation, or the temp vanishing under us. icacls ran; the grant
    may very well have landed. So `ever_protected` asks `is not False`, and the
    comment on that line says so.

    Nothing tested it. `ever_protected = ... or protected is True` -- one word
    narrower -- leaves every other test in this file green, and turns a host
    whose staging files are being touched by a backup agent into a host that
    "cannot apply an owner-only ACL at all": the founder key goes to disk
    world-readable, with a warning naming a cause that did not happen.

    That is the same misreading as the test above, moved from `False` to `None`.
    Both halves of the tri-state now have to be read correctly for this file to
    be green.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"

    def _unconfirmed(path, report=None):
        if report is not None:
            report["trapped"] = False
        return None

    monkeypatch.setattr(secretfile, "restrict", _unconfirmed)

    attempts = {"n": 0}
    real_write = secretfile._write_or_clean_up

    def _locked_then_fine(path, text):
        attempts["n"] += 1
        if attempts["n"] <= secretfile._PROTECTED_WRITE_ATTEMPTS:
            raise PermissionError(13, "an indexer has it")
        real_write(path, text)

    monkeypatch.setattr(secretfile, "_write_or_clean_up", _locked_then_fine)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    with pytest.raises(PermissionError):
        secretfile.write_secret(target, "the founder key")

    assert not target.exists(), (
        "`restrict` answered None -- applied but unconfirmed -- on every attempt "
        "and the fail-open read that as a host with no ACL machinery, so the "
        "founder key was published with no ACL on a host that has one"
    )


def test_a_host_that_can_never_protect_still_saves_the_secret(monkeypatch, tmp_path):
    """The other half, and the reason the fail-open exists at all.

    A machine with no `icacls` answers False on every attempt. Before this it
    took the fail-open only on the ACL trap -- which, per the probe defect
    above, could never be reported -- so a host with no ACL machinery plus one
    transient lock raised and lost the secret entirely.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"

    def _cannot(path, report=None):
        if report is not None:
            report["trapped"] = False
        return False

    monkeypatch.setattr(secretfile, "restrict", _cannot)

    attempts = {"n": 0}
    real_write = secretfile._write_or_clean_up

    def _locked_then_fine(path, text):
        attempts["n"] += 1
        if attempts["n"] <= secretfile._PROTECTED_WRITE_ATTEMPTS:
            raise PermissionError(13, "an indexer has it")
        real_write(path, text)

    monkeypatch.setattr(secretfile, "_write_or_clean_up", _locked_then_fine)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    assert secretfile.write_secret(target, "the founder key") is False
    assert target.read_text(encoding="utf-8") == "the founder key"


def test_a_directory_that_refuses_touch_does_not_escape_the_ladder(monkeypatch, tmp_path):
    """`tmp.touch()` sat outside the `try` that catches a refused write.

    A `PermissionError` from `touch` itself -- a directory ACL, an on-access
    scanner holding the directory -- raised straight out of `write_secret`, past
    the retries and past the fail-open, which is the "raises out of a function
    whose contract is that the secret gets saved" this module guards against in
    two other places and not in this one.
    """
    _force_windows(monkeypatch)
    target = tmp_path / "groups.json"

    monkeypatch.setattr(secretfile, "restrict", lambda p, report=None: True)
    monkeypatch.setattr(secretfile, "_LOCKED_TEMP_BACKOFF_SECONDS", 0.0)

    touches = {"n": 0}
    real_touch = pathlib.Path.touch

    def _refuse_first(self, *a, **k):
        touches["n"] += 1
        if touches["n"] == 1:
            raise PermissionError(13, "the directory is held")
        return real_touch(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "touch", _refuse_first)

    assert secretfile.write_secret(target, "the founder key") is True
    assert target.read_text(encoding="utf-8") == "the founder key"
    assert touches["n"] >= 2, "the ladder did not retry after a refused touch"
