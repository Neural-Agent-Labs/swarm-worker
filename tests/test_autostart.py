"""Start-with-Windows, and the ways it lies.

The feature itself is a `schtasks` call and needs no test. What needed one is
the case where it is registered and points somewhere else: the package was
moved, or a second copy installed itself. Nothing errors — the worker simply
does not come up at sign-in, while the panel says autostart is on.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import PurePosixPath

import pytest

from worker_gui import autostart

# Grabbed at import time, before the autouse fixture below can replace it —
# one test needs to ask the real platform gate rather than the pretend one.
_real_supported = autostart.supported


@pytest.fixture(autouse=True)
def _pretend_windows(request, monkeypatch):
    """These are Windows mechanics; the tests are not.

    `_backend` as well as `supported` since the Linux path landed: the two
    public entry points gate on `supported()` (which several tests below flip on
    its own) and then dispatch on `_backend()`. Pinning only the first would let
    a Windows test fall into the systemd branch on a developer's Linux box.

    Steps aside entirely for anything that asked for `fake_systemd` — that
    fixture brings its own platform, and a test that has to decide which
    mechanism it is on cannot have the answer pre-empted here.
    """
    if "fake_systemd" in request.fixturenames:
        return
    monkeypatch.setattr(autostart, "supported", lambda: True)
    monkeypatch.setattr(autostart, "_backend", lambda: "windows")


def _elsewhere() -> str:
    return r'"C:\Elsewhere\python.exe" "C:\Elsewhere\launcher_gui.py" --no-browser'


def _here() -> str:
    return autostart._run_command(start_worker=True)


# -- does this entry start us? ---------------------------------------------


def test_our_own_command_is_recognised():
    assert autostart._points_here(_here()) is True


def test_another_installation_is_not():
    assert autostart._points_here(_elsewhere()) is False


def test_slashes_do_not_decide_it():
    """A path written with forward slashes is the same path."""
    assert autostart._points_here(_here().replace("\\", "/")) is True


def test_case_does_not_decide_it():
    assert autostart._points_here(_here().upper()) is True


def test_a_different_interpreter_in_the_same_folder_still_counts():
    """`pythonw.exe` when it exists, `python.exe` when it did not at install
    time. Same installation either way, and treating that as stale would tell
    people to fix something that works."""
    entry = autostart._entry_point()
    # Spelled out rather than `_here().replace("pythonw.exe", "python.exe")`:
    # on the Linux CI the interpreter is `python3.11`, that replace matches
    # nothing, and this test quietly degrades into a copy of the one above.
    for exe in ("C:/Here/pythonw.exe", "C:/Here/python.exe", "/usr/local/bin/python3.11"):
        assert autostart._points_here(f'"{exe}" "{entry}" --no-browser') is True


def test_a_posix_install_recognises_its_own_entry(monkeypatch):
    """The needle and the haystack have to be folded the same way.

    `_points_here` used to fold only the command (`replace("/", "\\")`) and
    leave the entry point as `Path` rendered it. Invisible on Windows, fatal
    anywhere else: the needle kept its forward slashes, the haystack lost them,
    and no POSIX command could ever match. This is the exact string the Linux
    CI job produced, and the exact assertion that failed there while passing
    here — the same install, judged foreign because of the host's separator.

    Not reachable in the shipped product (`supported()` is `nt`-only, `status()`
    returns before this, and the panel hides the card), but this helper is pure
    path arithmetic, so it is tested as such rather than skipped off the one
    platform CI actually runs on.
    """
    entry = PurePosixPath("/builds/nal-common-team/nal-brain-team/wan2gp/launcher_gui.py")
    monkeypatch.setattr(autostart, "_entry_point", lambda: entry)
    ci = f'"/usr/local/bin/python3.11" "{entry}" --no-browser --autostart'

    assert autostart._points_here(ci) is True
    # And it still says no to a genuinely different copy — the fix must not be
    # "match everything", which would silently retire stale detection.
    assert autostart._points_here(ci.replace("/wan2gp/", "/wan2gp-old/")) is False


def test_when_we_cannot_tell_we_do_not_cry_wolf(monkeypatch):
    def boom():
        raise RuntimeError("no idea where we are")

    monkeypatch.setattr(autostart, "_entry_point", boom)
    assert autostart._points_here(_elsewhere()) is True


# -- what status reports ---------------------------------------------------


def test_a_task_pointing_elsewhere_is_reported_stale(monkeypatch):
    monkeypatch.setattr(
        autostart,
        "_task_status",
        lambda: {
            "supported": True,
            "installed": True,
            "method": "task",
            "restarts_on_crash": True,
            "state": "Ready",
            "task": autostart.TASK_NAME,
            "command": _elsewhere(),
        },
    )
    st = autostart.status()
    assert st["installed"] is True
    assert st["stale"] is True
    assert "different copy" in st["error"]
    # The fix has to be actionable, so say where it points.
    assert "Elsewhere" in st["points_at"]


def test_a_task_pointing_here_is_not_stale(monkeypatch):
    monkeypatch.setattr(
        autostart,
        "_task_status",
        lambda: {"supported": True, "installed": True, "method": "task", "command": _here()},
    )
    st = autostart.status()
    assert st["installed"] is True
    assert "stale" not in st


def test_a_registry_entry_pointing_elsewhere_is_reported_stale(monkeypatch):
    monkeypatch.setattr(autostart, "_task_status", lambda: {"installed": False, "error": ""})
    monkeypatch.setattr(autostart, "_reg_read", _elsewhere)
    st = autostart.status()
    assert st["method"] == "registry"
    assert st["stale"] is True


def test_nothing_registered_is_not_stale(monkeypatch):
    monkeypatch.setattr(autostart, "_task_status", lambda: {"installed": False, "error": ""})
    monkeypatch.setattr(autostart, "_reg_read", lambda: None)
    st = autostart.status()
    assert st["installed"] is False
    assert "stale" not in st


def test_a_non_windows_box_says_so_rather_than_failing(monkeypatch):
    monkeypatch.setattr(autostart, "supported", lambda: False)
    st = autostart.status()
    assert st["supported"] is False and st["installed"] is False


def test_windows_is_always_supported_and_the_gate_is_a_probe_elsewhere():
    """The gate every other function checks first, pinned on its own.

    It used to read `os.name == "nt"` and this test used to assert exactly
    that — which was true, and was the gap: a Linux worker had no autostart at
    all, so `launch-swarm-worker.sh` in the foreground was the whole story and
    the box stopped earning the moment the SSH session dropped.

    What replaced it is *not* `platform == "linux"`. Half the Linux installs
    this ships to cannot hold a user unit — a container whose PID 1 is not
    systemd, WSL without `systemd=true`, a musl distro on OpenRC — and claiming
    support there would put a button on the panel that fails with a bus error.
    So off Windows the gate is a live probe, and this pins the one half that
    stays a constant: Windows always has Task Scheduler.
    """
    if os.name == "nt":
        assert _real_supported() is True
    else:
        # No assertion on the value — that is the probe's job, and it is
        # simulated in full below. Only that asking cannot blow up, because
        # every public function calls it first.
        assert isinstance(_real_supported(), bool)


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_writing_autostart_is_refused_where_it_is_not_supported(monkeypatch, action):
    """Refusal has to name a mechanism, not just say no.

    The message used to be "Autostart is Windows-only", which stopped being
    true when the systemd path landed. It is asserted rather than ignored
    because this string is the only thing a user on an unsupported box ever
    sees about the feature, and "no" without "why" sends them to look for a
    setting that does not exist.
    """
    monkeypatch.setattr(autostart, "supported", lambda: False)
    result = getattr(autostart, action)()
    assert result["ok"] is False

    # Per-platform, because the message is. Asserting that one string names
    # both mechanisms is how this test passed on Windows and failed in CI: the
    # Linux refusal talks about systemd and containers and has no business
    # mentioning Windows, which is correct behaviour and a red build.
    error = result["error"]
    if sys.platform == "darwin":
        expected = ("macOS", "launchd")
    elif os.name == "posix":
        expected = ("systemd", "supervisor")
    else:
        expected = ("Windows", "systemd")
    for word in expected:
        assert word in error, f"{word!r} missing from the refusal on {sys.platform}: {error}"


# -- reading the task back -------------------------------------------------


def test_the_task_command_is_read_from_xml_not_from_a_localised_label(monkeypatch):
    """`/FO LIST /V` labels the field in the console's own language, so parsing
    it works here and returns nothing on a Russian or German machine — where it
    would mean never detecting a stale entry at all."""
    calls: list[list[str]] = []

    def fake_run(args):
        calls.append(args)
        return 0, (
            "<Task><Actions><Exec>"
            "<Command>C:\\Here\\pythonw.exe</Command>"
            "<Arguments>C:\\Here\\launcher_gui.py --no-browser</Arguments>"
            "</Exec></Actions></Task>"
        )

    monkeypatch.setattr(autostart, "_run", fake_run)
    cmd = autostart._task_command()
    assert "/XML" in calls[0]
    assert "pythonw.exe" in cmd and "launcher_gui.py" in cmd


def test_an_unreadable_task_is_an_empty_command_not_a_crash(monkeypatch):
    monkeypatch.setattr(autostart, "_run", lambda args: (1, "ERROR: cannot find"))
    assert autostart._task_command() == ""


def test_junk_from_schtasks_is_survived(monkeypatch):
    monkeypatch.setattr(autostart, "_run", lambda args: (0, "not xml at all"))
    assert autostart._task_command() == ""


# -- Linux: the systemd user unit ------------------------------------------
#
# None of this can be exercised for real from the machine that develops it, and
# a CI runner is a container — which is precisely one of the boxes that must be
# *refused*. So systemd is simulated: `os.name`, `sys.platform` and
# `subprocess.run` are replaced, and the unit file is written for real into a
# tmp_path. What that proves is the arithmetic and the shape of every command,
# which is where the bugs in this file have historically been (see the fold
# above). What it cannot prove is that systemd accepts the unit; that is a
# manual check on a real box, and the unit is written whole and quoted rather
# than assembled so there is one artefact to read when doing it.


class _FakeSystemd:
    """A box that has a systemd user session, and answers like one.

    The defaults are deliberately the *awkward* real answers rather than the
    tidy ones: `is-system-running` says `degraded` with exit code 1, which is
    what any machine with one unrelated failed unit says and would have been
    read as "no systemd here" by a probe that trusted the exit code.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.no_binaries = False
        self.linger: str | None = "yes"
        self.system_running = (1, "degraded\n")
        self.enabled = (0, "enabled\n")
        self.active = (3, "inactive\n")
        self.enable = (0, "Created symlink /home/gpuowner/.config/systemd/user/…\n")

    def run(self, args, **_kwargs):
        args = list(args)
        self.calls.append(args)
        if self.no_binaries:
            raise FileNotFoundError(args[0])
        code, out = self._answer(args)
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="")

    def _answer(self, args: list[str]) -> tuple[int, str]:
        if args[0] == "loginctl":
            if self.linger is None:
                return 1, "Failed to get user: No such file or directory"
            return 0, f"Linger={self.linger}\n"
        if args[:2] != ["systemctl", "--user"]:
            return 1, f"unexpected command: {args}"
        verb = args[2]
        return {
            "is-system-running": self.system_running,
            "is-enabled": self.enabled,
            "is-active": self.active,
            "enable": self.enable,
            "disable": (0, "Removed /home/gpuowner/.config/systemd/user/default.target.wants/…\n"),
            "daemon-reload": (0, ""),
        }.get(verb, (1, f"unknown verb {verb}"))

    def verbs(self) -> list[str]:
        """The systemctl subcommands run, in order."""
        return [c[2] for c in self.calls if c[:2] == ["systemctl", "--user"]]


@pytest.fixture
def fake_systemd(monkeypatch, tmp_path):
    fake = _FakeSystemd()
    # `autostart._os_name`, not `os.name`. Patching the real attribute is not a
    # usable seam: on Python 3.13+ `pathlib.Path.__new__` reads `os.name` and
    # refuses to build a PosixPath on Windows, so the simulation dies inside
    # pathlib with `UnsupportedOperation` before reaching a line of this module.
    monkeypatch.setattr(autostart, "_os_name", lambda: "posix")
    monkeypatch.setattr(sys, "platform", "linux")
    # The seam the whole install is redirected through, and the reason
    # `_unit_dir` reads the env var instead of hardcoding `~/.config`.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("USER", "gpuowner")
    # The probe is answered once per process and cached; a stale answer from a
    # previous test would make these pass or fail for the wrong reason.
    monkeypatch.setattr(autostart, "_SYSTEMD_PROBE", None)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def test_a_systemd_box_is_supported(fake_systemd):
    assert autostart.supported() is True
    assert autostart._backend() == "systemd"


def test_a_degraded_system_still_counts(fake_systemd):
    """`is-system-running` exits non-zero for `degraded` and for `starting`.

    Neither says anything about whether a user unit can be installed. A probe
    that checked the exit code would refuse autostart on any machine with one
    unrelated failed unit — which, on a box that has been up a while, is most
    of them.
    """
    fake_systemd.system_running = (1, "starting\n")
    assert autostart.supported() is True


def test_the_probe_is_asked_once_not_once_per_poll(fake_systemd):
    """`status()` is behind a page that polls. One `systemctl` fork per poll,
    forever, to answer a question whose answer cannot change while the process
    lives, is a cost with nothing on the other side of it."""
    autostart.status()
    autostart.status()
    assert fake_systemd.verbs().count("is-system-running") == 1


# -- install -> status -> uninstall, end to end ----------------------------


def test_install_writes_a_user_unit_and_asks_nobody_for_root(fake_systemd):
    """The constraint that shapes the whole Linux path.

    A distributable that a stranger installs on their gaming PC does not get to
    ask for sudo to run a background process, and does not need to: the Windows
    side registers a *logon* task for the current user, and this is the exact
    parallel. If this test ever fails it means something started reaching for
    /etc, and the answer is not to update the assertion.
    """
    result = autostart.install(start_worker=True)
    assert result["ok"] is True and result["method"] == "systemd"

    path = autostart._unit_path()
    assert path.exists()
    assert path.as_posix().endswith("/systemd/user/nal-worker.service")
    assert "/etc/" not in path.as_posix()

    for call in fake_systemd.calls:
        assert call[0] != "sudo" and call[0] != "pkexec"
        if call[0] == "systemctl":
            # A system unit would be `systemctl` with no `--user`, and that is
            # one forgotten flag away at every call site.
            assert call[1] == "--user"


def test_the_unit_says_the_things_that_make_it_survive(fake_systemd):
    autostart.install(start_worker=True)
    text = autostart._unit_path().read_text(encoding="utf-8")

    # on-failure, not always: the panel exiting 0 is a person closing it, and
    # the panel applies the same rule to its own worker child. `always` would
    # make "stop earning and quit" impossible to express.
    assert "Restart=on-failure" in text
    assert "RestartSec=30" in text
    # default.target is the *user* manager's login target. multi-user.target is
    # a system target and would silently never be reached here.
    assert "WantedBy=default.target" in text
    assert "multi-user.target" not in text
    # A user unit inherits nothing from the shell, so what launch-swarm-worker.sh
    # exports has to be restated or the panel starts without its import path.
    assert 'Environment="PYTHONPATH=' in text
    assert "NAL_WAN2GP_PORT=8050" in text
    assert "--no-browser" in text and "--autostart" in text


def test_not_earning_automatically_is_carried_into_the_unit(fake_systemd):
    autostart.install(start_worker=False)
    assert "--autostart" not in autostart._unit_path().read_text(encoding="utf-8")
    assert autostart.status()["starts_worker"] is False


def test_install_does_not_start_the_unit_it_just_registered(fake_systemd):
    """`enable --now` would launch a second panel next to the one that asked.

    The request comes from the running panel. A second instance loses the race
    for the port, exits non-zero, and — because of `Restart=on-failure` — is
    brought back by systemd every thirty seconds for as long as the machine is
    up. The Windows task is not started at install time either.
    """
    autostart.install()
    for call in fake_systemd.calls:
        assert "--now" not in call
    assert "start" not in fake_systemd.verbs()


def test_a_reload_happens_or_systemd_never_sees_the_file(fake_systemd):
    autostart.install()
    verbs = fake_systemd.verbs()
    assert verbs.index("daemon-reload") < verbs.index("enable")


def test_status_after_install_reports_it_installed_and_not_stale(fake_systemd):
    autostart.install()
    st = autostart.status()
    assert st["supported"] is True
    assert st["installed"] is True
    assert st["platform"] == "systemd"
    assert st["restarts_on_crash"] is True
    assert "stale" not in st
    assert st["unit"] == autostart.UNIT_NAME


def test_uninstall_removes_the_unit_and_leaves_no_dangling_link(fake_systemd):
    autostart.install()
    fake_systemd.calls.clear()

    assert autostart.uninstall()["ok"] is True
    assert not autostart._unit_path().exists()

    verbs = fake_systemd.verbs()
    # `disable` before the unlink: it removes the symlink in
    # default.target.wants by resolving the unit it names, and can only do that
    # while the file still exists. Deleting first leaves a broken link that
    # warns on every daemon-reload afterwards.
    assert verbs.index("disable") < verbs.index("daemon-reload")
    # And it does not stop the running panel, which may well be the process
    # serving the request that asked. "Do not start with the machine" is not
    # "kill me now".
    assert "stop" not in verbs


def test_uninstall_with_nothing_installed_is_still_ok(fake_systemd):
    assert autostart.uninstall()["ok"] is True


def test_a_failed_enable_does_not_leave_half_an_install(fake_systemd):
    """A unit file with no link is worse than no unit file: it does not start,
    and our own `status()` would find it next poll and call it installed."""
    fake_systemd.enable = (1, "Failed to enable unit: Unit is masked.")
    result = autostart.install()
    assert result["ok"] is False and "masked" in result["error"]
    assert not autostart._unit_path().exists()


# -- the stale case, on the Linux side -------------------------------------


def test_a_unit_pointing_at_another_copy_is_reported_stale(fake_systemd):
    """The same failure the Windows task has, and the same detector.

    The package was moved or a second copy installed itself; the unit still
    exists, still enabled, still says `active` — and starts a directory that may
    not be there any more. `_points_here` is reused rather than reimplemented,
    so a fix to the folding fixes both platforms at once.
    """
    autostart.install()
    path = autostart._unit_path()
    moved = path.read_text(encoding="utf-8").replace(
        str(autostart._entry_point()), "/opt/nal-worker-old/launcher_gui.py"
    )
    path.write_text(moved, encoding="utf-8")

    st = autostart.status()
    assert st["installed"] is True
    assert st["stale"] is True
    assert "different copy" in st["error"]
    assert "nal-worker-old" in st["points_at"]


def test_a_disabled_unit_is_not_reported_as_a_confident_on(fake_systemd):
    fake_systemd.enabled = (1, "disabled\n")
    autostart.install()
    st = autostart.status()
    assert st["installed"] is True
    assert "will not start" in st["error"]


# -- linger: the honest half-capability ------------------------------------


def test_lingering_means_it_starts_at_boot(fake_systemd):
    autostart.install()
    st = autostart.status()
    assert st["linger"] is True
    assert st["starts_at_boot"] is True


def test_without_linger_the_panel_is_told_the_truth(fake_systemd):
    """The reason `status()` has a field for this at all.

    A user unit that is installed, enabled and correct still does not come back
    after a reboot unless the user is lingering — the user manager is torn down
    at logout. Every other signal on the box says everything is fine. A headless
    worker that reboots at 04:00 would simply be gone until somebody SSHed in,
    and the panel would have said "On" the whole time.

    Enabling lingering needs privilege, so it is *reported*, never done. A
    silent sudo here would be a worse bug than the missing capability.
    """
    fake_systemd.linger = "no"
    autostart.install()
    st = autostart.status()

    assert st["installed"] is True
    assert st["linger"] is False
    assert st["starts_at_boot"] is False
    # Actionable: the exact command, with the user's actual name in it.
    assert st["linger_command"] == "loginctl enable-linger gpuowner"
    assert "log in" in st["linger_note"]

    # And nothing anywhere tried to fix it on the user's behalf.
    for call in fake_systemd.calls:
        assert "enable-linger" not in call


def test_the_linger_caveat_is_shown_before_the_click_not_after(fake_systemd):
    """It decides what the button is about to promise, so it is reported with
    nothing installed too — otherwise the only way to learn the caveat is to
    have already taken the option."""
    fake_systemd.linger = "no"
    st = autostart.status()
    assert st["installed"] is False
    assert st["starts_at_boot"] is False
    assert "enable-linger" in st["linger_command"]


def test_unknown_linger_is_not_reported_as_off(fake_systemd):
    """`loginctl` unreachable is not the same fact as `Linger=no`, and turning
    one into the other tells the user to run a command that may already have
    been run."""
    fake_systemd.linger = None
    autostart.install()
    st = autostart.status()
    assert st["linger"] is None
    assert st["starts_at_boot"] is None
    assert "Could not tell" in st["linger_note"]


# -- boxes that look like Linux and are not ---------------------------------


def test_a_container_without_a_user_bus_is_refused(fake_systemd):
    """Docker with a PID 1 that is not systemd, and WSL2 without
    `systemd=true`. Both are Linux; neither can hold a user unit. This is the
    exact message they produce."""
    fake_systemd.system_running = (1, "Failed to connect to bus: No such file or directory\n")

    assert autostart.supported() is False
    st = autostart.status()
    assert st["supported"] is False and st["installed"] is False
    assert "systemd user session" in st["reason"]
    # And the refusal names something to do instead of a dead end.
    assert "supervisor" in st["reason"] or "multiplexer" in st["reason"]


def test_a_distro_with_no_systemctl_at_all_is_refused(fake_systemd):
    """Alpine and the other musl/OpenRC distributions: the binary is not there,
    and `_run` turns that into a message rather than an exception."""
    fake_systemd.no_binaries = True
    assert autostart.supported() is False
    assert autostart.status()["supported"] is False


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_no_systemd_refuses_to_write_the_same_way_windows_does(fake_systemd, action):
    fake_systemd.system_running = (1, "Failed to connect to bus: No such file or directory\n")
    result = getattr(autostart, action)()
    assert result["ok"] is False and result["error"]
    # Nothing was written on the way to saying no.
    assert not autostart._unit_path().exists()


def test_macos_is_refused_on_purpose_and_says_why(fake_systemd, monkeypatch):
    """A decision, not an oversight — and the reason is worth keeping in the
    string. launchd is a different mechanism, and the packaged worker installs
    CUDA-only PyTorch, so an autostart on a Mac would be keeping alive something
    with no job it can take. If an MPS runtime ever lands, this test is the
    marker for the sentence to delete."""
    monkeypatch.setattr(sys, "platform", "darwin")
    fake_systemd.no_binaries = True

    assert autostart.supported() is False
    reason = autostart.status()["reason"]
    assert "macOS" in reason and "launchd" in reason


# -- quoting ---------------------------------------------------------------


def test_a_percent_in_a_path_is_escaped(fake_systemd):
    """`%` is systemd's specifier sigil. An unescaped one in a home directory
    turns into whatever systemd thinks `%o` means, at start time rather than at
    install time, and the unit launches a path nobody ever wrote."""
    assert autostart._sd_quote("/home/50%off/worker") == '"/home/50%%off/worker"'
    assert autostart._sd_escape("/home/50%off") == "/home/50%%off"


def test_the_single_value_settings_are_not_quoted(fake_systemd):
    """systemd unquotes only the settings it word-splits.

    `ExecStart=` and `Environment=` are split, so quoting is both allowed and
    required for paths with spaces. `WorkingDirectory=` is not: it takes the
    rest of the line verbatim, so a quoted value is a path that literally starts
    with `"`, and the unit dies at boot with "Not an absolute path". The first
    version of this file quoted all three, which would have shipped a unit that
    installs cleanly, reports installed, and never starts — on the user's
    machine only, since nothing here runs systemd.
    """
    autostart.install()
    lines = autostart._unit_path().read_text(encoding="utf-8").splitlines()
    workdir = next(x for x in lines if x.startswith("WorkingDirectory="))
    assert '"' not in workdir

    # The word-split ones keep their quotes, and Environment= wraps the whole
    # NAME=value pair rather than just the value -- the other spelling drops
    # everything after the first space.
    env = [x for x in lines if x.startswith("Environment=")]
    assert all(x.startswith('Environment="') and x.endswith('"') for x in env)
    assert any('Environment="PYTHONPATH=' in x for x in env)


def test_the_unit_still_recognises_its_own_quoted_execstart(fake_systemd):
    """Quoting and stale-detection have to agree.

    `_sd_quote` deliberately leaves backslashes alone; escaping them would
    survive systemd and then break `_points_here`, which folds `\\` to `/` on
    both sides — the unit would stop recognising its own installation and a
    perfectly healthy worker would be reported stale forever.
    """
    autostart.install()
    assert autostart._points_here(autostart.status()["command"]) is True


# -- the launcher banner points at the same switch ---------------------------


def test_the_launcher_banner_names_the_switch_this_platform_actually_has(monkeypatch):
    """The banner printed at startup and the card in the panel are the only two
    places this feature is named, and they were named differently.

    The line said "turn on 'Start with Windows' in the panel" on every platform,
    including a Linux box where the card is titled "Start with this computer" --
    so the instruction pointed at a switch with another name. Untested banner
    strings are exactly how that happens.
    """
    import launcher_gui

    monkeypatch.setattr(autostart, "supported", lambda: True)

    monkeypatch.setattr(launcher_gui.sys, "platform", "win32")
    assert launcher_gui._autostart_label() == "Start with Windows"

    monkeypatch.setattr(launcher_gui.sys, "platform", "linux")
    assert launcher_gui._autostart_label() == "Start with this computer"


def test_the_launcher_banner_advertises_nothing_where_there_is_no_switch(monkeypatch):
    """Where no backend works the panel hides the card entirely, so naming it
    sends the user looking for something that is not on the screen. Empty
    string, and the caller drops the line."""
    import launcher_gui

    monkeypatch.setattr(autostart, "supported", lambda: False)
    assert launcher_gui._autostart_label() == ""
