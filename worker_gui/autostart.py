"""Keep the worker running after the window closes.

The launcher prints "Keep this window open while the worker runs", and it means
it: the panel is the parent of the engine and the agent, so closing the console,
logging out of RDP, or dropping the SSH session that started it takes the whole
worker down with it. A machine that only earns while somebody is looking at it
is not supply.

There are two mechanisms here and the difference matters:

  * **A scheduled task** with a logon trigger and `RestartOnFailure`. This is
    the one worth having — it brings the worker back after a crash, an OOM kill
    or a driver reset, with nobody present. Task Scheduler rather than NSSM: it
    is on every Windows box and needs no binary in the distribution.
  * **The per-user `Run` registry key**, used only when the first is refused.
    It starts the panel at logon and nothing more; a crash stays crashed until
    the next sign-in.

The fallback is not hypothetical. Creating a task with a **logon trigger**
requires elevation on a default Windows install — `schtasks /Create /SC ONCE`
succeeds unelevated on the same machine where `/SC ONLOGON` returns "Access is
denied". Most people will run the panel by double-clicking it, so most people
get the registry path. Saying so plainly beats a button that fails with a
Windows error code, and the panel supervises its own worker child either way,
which covers the common crash without Task Scheduler at all.

Two more deliberate choices:

  * **At logon, as the user, with an interactive token** — not `ONSTART` as
    SYSTEM. A service in session 0 has no reliable access to the GPU driver's
    user-session state, and CUDA on a consumer driver is not something to test
    that theory with. The tradeoff is honest: the machine has to be logged in.
  * **`pythonw.exe` when it exists** — the thing that starts must not be a
    console window somebody can close by accident, because closing it is the
    failure being fixed.

Nothing here touches the model files, the config or the account. Removing it is
one `schtasks /Delete` (or one deleted registry value) and leaves no trace.

Linux: a **systemd user unit**
------------------------------

`~/.config/systemd/user/nal-worker.service`, never `/etc/systemd/system`. That
is the exact parallel of the Windows side, which installs a *logon* task for the
current user with an interactive token: same scope, same blast radius, same
"remove it and nothing is left". A GPU worker does not need root, and a
distributable that asks a stranger for sudo to install a background process has
earned every bit of the suspicion it gets. The same reasoning that kept the
Windows task out of session 0 keeps this out of the system manager — a system
unit runs before and outside the graphical session that owns the display and,
with some driver stacks, the usable GPU context.

The honest catch, and the reason `status()` grew a field:

  * **A user unit does not start at boot unless the user is lingering.** Without
    `loginctl enable-linger <user>` the user manager is torn down at logout and
    started again at the next login, so the unit means "starts when you log in",
    not "starts with the machine". A headless box that reboots comes back with
    no worker on it until somebody SSHes in.
  * Enabling lingering **needs privilege**, which is precisely what this module
    refuses to take. So it is detected (`loginctl show-user --property=Linger`)
    and reported as `linger`, with the one command that changes it. The panel
    says which of the two the user actually has. A silent `sudo` would be a
    worse bug than the missing capability: partial and named beats total and
    invisible.

`Restart=on-failure`, not `always`. Two things restart this worker and they must
not fight:

  * The panel supervises its own worker child (`worker_gui/server.py`
    `_pump`/`_RESTART_BACKOFF`), and deliberately does *not* restart a child
    that exited 0 — a clean exit is the engine deciding to stop. `on-failure`
    gives systemd the same rule one level up: quitting the panel stays quit.
  * The self-updater (`worker_agent/self_update.py`) never restarts the process.
    It overlays files on disk and tells the caller the panel moved; the running
    panel keeps serving the code it imported until it next starts. So there is
    no exec-into-itself for systemd to race. The one interesting interaction is
    a *bad* update: the new code fails at import, the panel exits non-zero,
    systemd brings it back in `RestartSec`, and `worker_agent/bootguard.py`
    rolls the update back on that next start. That is a loop that converges,
    which is the argument for on-failure rather than none at all.

`WantedBy=default.target` — the user manager's own login target. Not
`multi-user.target`, which is a system target and means nothing here.

macOS is deliberately **not** implemented; see `_unsupported_reason()`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

TASK_NAME = "NAL HIVE Worker"
UNIT_NAME = "nal-worker.service"

# CREATE_NO_WINDOW: these run from a GUI process, and a console flashing on
# every status poll is its own kind of bug.
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _run(args: list[str]) -> tuple[int, str]:
    tool = args[0] if args else "the command"
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
            timeout=30,
        )
    except FileNotFoundError:
        # Named rather than hardcoded to `schtasks`: the same helper now runs
        # `systemctl` and `loginctl`, and "schtasks is not available" on a Linux
        # box is the kind of message that sends someone down the wrong path for
        # an hour.
        return 1, f"{tool} is not available on this system"
    except subprocess.TimeoutExpired:
        return 1, f"{tool} did not answer within 30s"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


# ---------------------------------------------------------------------------
# Which mechanism this machine has
# ---------------------------------------------------------------------------


def _os_name() -> str:
    """`os.name`, behind one function so the Linux path can be simulated.

    Not vanity indirection: `monkeypatch.setattr(os, "name", "posix")` is not a
    usable seam on Python 3.13+, because `pathlib.Path.__new__` reads `os.name`
    to decide which concrete class to build and raises `UnsupportedOperation:
    cannot instantiate 'PosixPath' on your system`. The simulation dies inside
    pathlib before it ever reaches this module — including on the *import* of
    the module under test. This is the one place that reads it, so this is the
    one place a test has to replace.
    """
    return os.name


# The systemd probe shells out, and `status()` is polled by a web page. Answered
# once per process: a box does not grow a user bus while the panel is open, and
# if it somehow does, restarting the panel is the same gesture as everything
# else here. `None` means "not asked yet"; tests reset it.
_SYSTEMD_PROBE: tuple[bool, str] | None = None


def _probe_systemd() -> tuple[bool, str]:
    """Is there a systemd **user** manager on this box that answers us?

    A real probe, not `sys.platform == "linux"`. The distribution runs on
    whatever a stranger has: a Docker container with PID 1 that is not systemd,
    WSL1 or a WSL2 install without `systemd=true`, Alpine or another musl distro
    on OpenRC, a chroot. All of those are Linux and none of them can hold a user
    unit. `systemctl --user` on them fails with "Failed to connect to bus",
    which is the string this looks for, or is not installed at all.

    `is-system-running` rather than `--version`: `--version` answers from the
    binary alone and would call a container supported. This one has to reach the
    per-user bus, which is the thing actually being asked about. Its exit code
    is deliberately ignored — it is non-zero for `degraded` (one unrelated unit
    failed) and for `starting`, neither of which stops a unit being installed.
    """
    if _os_name() != "posix":
        return False, ""
    code, out = _run(["systemctl", "--user", "is-system-running"])
    lowered = out.lower()
    if "failed to connect to bus" in lowered or "is not available on this system" in lowered:
        return False, out.strip().splitlines()[0][:200] if out.strip() else ""
    if not out.strip():
        return False, "systemctl --user answered nothing"
    if code != 0 and "offline" in lowered:
        # The user manager exists but is not running this session at all.
        return False, "the systemd user manager is offline"
    return True, out.strip().splitlines()[0]


def _systemd_ok() -> bool:
    global _SYSTEMD_PROBE
    if _SYSTEMD_PROBE is None:
        _SYSTEMD_PROBE = _probe_systemd()
    return _SYSTEMD_PROBE[0]


def _backend() -> str:
    """`"windows"`, `"systemd"`, or `""` when this machine has neither."""
    if _os_name() == "nt":
        return "windows"
    if _systemd_ok():
        return "systemd"
    return ""


def supported() -> bool:
    return bool(_backend())


def _unsupported_reason() -> str:
    """Why the card is hidden, in words the person reading them can act on.

    macOS is a decision, not an oversight. launchd is a genuinely different
    mechanism — a plist plus `launchctl bootstrap gui/$UID` — and implementing
    it halfway is worse than not having it. It is also, today, autostart for a
    worker that cannot work: `scripts/build-portable.sh` installs the CUDA
    build of PyTorch and the README requires an NVIDIA 525+ driver, so a Mac
    keeping the panel alive across reboots would keep alive something with no
    jobs it can take. If the worker ever grows an MPS runtime, this is the file
    to come back to and the sentence to delete.
    """
    if sys.platform == "darwin":
        return (
            "Autostart is not implemented on macOS. It would be a launchd agent, "
            "and the packaged worker is CUDA-only, so there would be nothing for "
            "it to keep running."
        )
    if _os_name() == "posix":
        detail = (_SYSTEMD_PROBE or (False, ""))[1]
        return (
            "Autostart needs a systemd user session, and this system has none"
            + (f" ({detail})" if detail else "")
            + ". Containers, WSL without systemd, and non-systemd distributions "
            "land here. Start the worker from a terminal multiplexer or your own "
            "supervisor instead."
        )
    return "Autostart is implemented for Windows and systemd Linux only"


def _panel_interpreter() -> Path:
    """The interpreter the task should launch the panel with.

    `pythonw.exe` sits next to `python.exe` in both the embedded package and a
    normal CPython install, and it is the difference between a task that runs
    quietly and one that puts a closable console on the user's desktop — the
    exact thing this feature exists to remove.

    On Linux the replace matches nothing and this is just `sys.executable`,
    which in the packaged tree is the vendored `python/bin/python3` — an
    absolute path, which is what a systemd unit requires.
    """
    exe = Path(sys.executable)
    windowless = exe.with_name(exe.name.replace("python.exe", "pythonw.exe"))
    if windowless != exe and windowless.exists():
        return windowless
    return exe


def _entry_point() -> Path:
    """`launcher_gui.py`, which is what the .bat starts today."""
    return Path(__file__).resolve().parent.parent / "launcher_gui.py"


def _task_xml(*, start_worker: bool) -> str:
    """A task definition Task Scheduler will accept verbatim.

    Written out rather than assembled from `schtasks /Create` flags because the
    restart policy — the entire point — has no command-line equivalent.
    """
    user = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    principal = f"{domain}\\{user}" if domain and user else user

    args = f'"{_entry_point()}" --no-browser'
    if start_worker:
        args += " --autostart"

    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Starts the NAL HIVE worker control panel at logon and keeps it running.</Description>
    <URI>\\{escape(TASK_NAME)}</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{escape(principal)}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <!-- A GPU box is a desktop. None of these are reasons to stop earning. -->
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <!-- The whole reason for using Task Scheduler. A crashed engine, a driver
         reset, an OOM kill: back in a minute, without anyone present. -->
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>999</Count>
    </RestartOnFailure>
    <!-- PT0S means no limit. The default is 72 hours, after which Task
         Scheduler would quietly kill a perfectly healthy worker. -->
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(str(_panel_interpreter()))}</Command>
      <Arguments>{escape(args)}</Arguments>
      <WorkingDirectory>{escape(str(_entry_point().parent))}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


_RUN_KEY = "Software\\Microsoft\\Windows\\CurrentVersion\\Run"
_RUN_VALUE = "NAL HIVE Worker"


def _run_command(*, start_worker: bool) -> str:
    args = f'"{_entry_point()}" --no-browser'
    if start_worker:
        args += " --autostart"
    return f'"{_panel_interpreter()}" {args}'


def _reg_read() -> str | None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
            value, _kind = winreg.QueryValueEx(key, _RUN_VALUE)
            return str(value)
    except FileNotFoundError:
        return None
    except OSError:
        # A locked-down or unreadable hive reads as "not installed" rather than
        # taking the panel down with it.
        return None


def _reg_write(command: str) -> dict[str, Any]:
    import winreg

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
            winreg.SetValueEx(key, _RUN_VALUE, 0, winreg.REG_SZ, command)
    except OSError as exc:
        return {"ok": False, "error": f"Could not write the startup entry: {exc}"}
    return {"ok": True, "method": "registry"}


def _reg_delete() -> None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _RUN_VALUE)
    except FileNotFoundError:
        pass
    except OSError:
        # Nothing to undo, or no permission to. Either way the caller's intent
        # -- do not start with Windows -- is met as far as we can act on it.
        pass


def _fold(text: str) -> str:
    """One spelling for a path, so two of them can be compared."""
    return text.replace("\\", "/").lower()


def _points_here(command: str) -> bool:
    """Does this logon entry start THIS copy of the worker?

    It usually does, and when it does not the failure is silent: the package
    was moved, or a second copy was installed elsewhere and registered itself,
    and the entry now launches a path that may not exist at all. Nothing
    reports an error — the user simply finds the worker did not come up, while
    the panel cheerfully says autostart is on.

    Compared on the entry point rather than the whole command line, because the
    interpreter legitimately differs (`python.exe` when `pythonw.exe` was absent
    at install time) without meaning a different installation.

    Both sides are folded the same way, and that is the whole subtlety. The
    first version folded only the haystack — `command.replace("/", "\\")` —
    and left the needle as `Path` had rendered it. On Windows that is invisible
    because `Path` writes backslashes anyway; on any POSIX box the needle keeps
    its forward slashes while the haystack loses them, so *every* command reads
    as "some other copy". CI (Linux) caught it: `_points_here` said False for
    `"/usr/local/bin/python3.11" "/builds/.../launcher_gui.py" --no-browser
    --autostart`, an entry this very module would have written. Nothing shipped
    hits that — `supported()` is `nt`-only and `status()` returns before here —
    but this is pure path arithmetic and has no business knowing which
    separator the host prefers.

    Folding is deliberately generous (separator *and* case, everywhere). The
    two outcomes are not symmetric: a missed match tells someone their working
    install is broken and to go re-register it, a loose match merely fails to
    warn. Same bias as the `except` below.
    """
    try:
        here = _fold(str(_entry_point()))
    except Exception:  # noqa: BLE001
        return True  # cannot tell: do not cry wolf
    return here in _fold(command)


def _stale(entry: dict[str, Any], command: str) -> dict[str, Any]:
    """Annotate a status with where it actually points, when that is not here."""
    if not command or _points_here(command):
        return entry
    return {
        **entry,
        "stale": True,
        "points_at": command,
        "error": (
            "Autostart is registered, but it starts a different copy of the "
            "worker — this one was moved, or another install claimed it. "
            "Turn it off and on again here to point it at this folder."
        ),
    }


# ---------------------------------------------------------------------------
# Linux: a systemd user unit
# ---------------------------------------------------------------------------


def _unit_dir() -> Path:
    """`$XDG_CONFIG_HOME/systemd/user`, falling back to the documented default.

    The env var is honoured because it is the rule, and because it is the seam
    the tests write a whole install into a temp directory through.
    """
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "systemd" / "user"


def _unit_path() -> Path:
    return _unit_dir() / UNIT_NAME


def _systemctl(args: list[str]) -> tuple[int, str]:
    return _run(["systemctl", "--user", *args])


def _sd_escape(text: str) -> str:
    """`%` doubled, which every value in a unit file needs.

    `%` is systemd's specifier sigil. An unescaped one in a path — `50%off` is a
    directory name a person can plausibly have — turns into whatever systemd
    thinks `%o` means, silently, at *start* time rather than install time. The
    unit then launches a path nobody ever wrote and the panel says it is on.
    """
    return text.replace("%", "%%")


def _sd_quote(text: str) -> str:
    """One argument for a setting systemd parses as a **word list**.

    Only some settings unquote: `ExecStart=` and `Environment=` do, because they
    are split into words. A single-value setting such as `WorkingDirectory=`
    does not — it takes the rest of the line verbatim, so quoting it hands
    systemd a path that literally begins with `"` and the unit fails to start
    with "Not an absolute path". That failure appears on the user's machine, at
    boot, and nowhere else; hence `_sd_escape` for those and this for the rest.

    Backslashes are deliberately *not* escaped. On the platform this runs on
    they do not appear in paths, and escaping them would break `_points_here`,
    which folds `\\` to `/` on both sides: the unit would stop recognising its
    own installation and report a healthy worker as stale.
    """
    return '"' + _sd_escape(text) + '"'


def _panel_args(*, start_worker: bool) -> str:
    args = f"{_sd_quote(str(_entry_point()))} --no-browser"
    if start_worker:
        args += " --autostart"
    return args


def _exec_start(*, start_worker: bool) -> str:
    return f"{_sd_quote(str(_panel_interpreter()))} {_panel_args(start_worker=start_worker)}"


def _unit_text(*, start_worker: bool) -> str:
    """The unit file, written whole rather than assembled by `systemctl set-property`.

    Same reason as the Windows task XML: the restart policy is the point, and
    there is no command-line way to express it at install time.
    """
    workdir = _entry_point().parent
    return f"""[Unit]
Description=NAL HIVE worker control panel
Documentation=https://nal.digital/hive
# The panel binds a local port and the agent polls NAL NET. Neither is fatal to
# get wrong -- the agent retries -- but starting after the network is up saves a
# minute of red in the log on every boot.
Wants=network-online.target
After=network-online.target
# systemd gives up permanently after 5 starts in 10s by default. With
# RestartSec below that can never trigger, but a rate limit that quietly
# disables autostart forever is not a failure mode worth leaving armed on a
# machine nobody is sitting at.
StartLimitIntervalSec=0

[Service]
Type=simple
# Unquoted on purpose: systemd unquotes only the settings it splits into words,
# and this is not one of them. A quoted path here fails to start with "Not an
# absolute path", on the user's machine, at boot.
WorkingDirectory={_sd_escape(str(workdir))}
# A user unit inherits nothing from the shell, so everything
# `launch-hive-worker.sh` exports has to be said again here. Environment= *is*
# word-split, and the quotes go around the whole NAME=value pair.
Environment="PYTHONPATH={_sd_escape(str(workdir))}"
Environment="NAL_WAN2GP_PORT=8050"
ExecStart={_exec_start(start_worker=start_worker)}
# on-failure, not always: the panel exiting 0 is somebody closing it on purpose,
# and resurrecting that is the bug, not the feature. Matches the panel's own
# rule for its worker child.
Restart=on-failure
RestartSec=30
# The panel spawns the engine and the agent as children. Kill the group, or a
# restart leaves an orphaned engine holding the GPU and the new one cannot load.
KillMode=control-group
TimeoutStopSec=30

[Install]
WantedBy=default.target
"""


def _unit_command() -> str:
    """The `ExecStart=` of the installed unit, read from the file we wrote.

    From disk rather than `systemctl --user show -p ExecStart`, which renders it
    as a `{{ path=... ; argv[]=... }}` struct that has to be unpicked, and which
    needs a live daemon to answer a question the file already answers. The unit
    is ours and nothing else writes it; if a human edited it, reading the file
    is exactly what tells us so.
    """
    try:
        text = _unit_path().read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.startswith("ExecStart="):
            return line.split("=", 1)[1].strip()
    return ""


def _linger_user() -> str:
    """Who to ask about, and who the user has to name in `enable-linger`."""
    name = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if name:
        return name
    try:
        return str(os.getuid())  # type: ignore[attr-defined]
    except AttributeError:
        return ""


def _linger() -> bool | None:
    """Will this user's units survive a logout — i.e. do they start at boot?

    `None` when `loginctl` cannot be reached at all, which is not the same as
    `False` and must not be reported as one. "Off" tells the user to run a
    command; "unknown" tells them we could not look.
    """
    user = _linger_user()
    if not user:
        return None
    code, out = _run(["loginctl", "show-user", user, "--property=Linger"])
    if code != 0 or "Linger=" not in out:
        return None
    return "Linger=yes" in out


def _linger_fields() -> dict[str, Any]:
    """The linger state as its own fields, never folded into `installed`.

    This is the whole honesty argument for the Linux path. A user unit that is
    installed and enabled still does not come back after a reboot unless the
    user lingers, and every other signal on the box says everything is fine.
    Reporting `installed: true` and stopping there would be exactly the silent
    lie the stale check exists to prevent, one layer down.
    """
    linger = _linger()
    user = _linger_user()
    fields: dict[str, Any] = {
        "linger": linger,
        "linger_user": user,
        "linger_command": f"loginctl enable-linger {user}" if user else "",
    }
    if linger is True:
        fields["starts_at_boot"] = True
    elif linger is False:
        fields["starts_at_boot"] = False
        fields["linger_note"] = (
            "This starts the worker when you log in, not when the machine boots. "
            f"To make it survive a reboot with nobody signed in, run: "
            f"loginctl enable-linger {user} — that one needs sudo, which is why "
            "it is not done for you."
        )
    else:
        fields["starts_at_boot"] = None
        fields["linger_note"] = (
            "Could not tell whether your user is lingering, so it may or may not "
            "start before you log in."
        )
    return fields


def _unit_status() -> dict[str, Any]:
    if not _unit_path().exists():
        return {"supported": True, "platform": "systemd", "installed": False, "error": ""}

    enabled_code, enabled = _systemctl(["is-enabled", UNIT_NAME])
    _active_code, active = _systemctl(["is-active", UNIT_NAME])
    enabled = enabled.strip().splitlines()[0].strip() if enabled.strip() else "unknown"
    active = active.strip().splitlines()[0].strip() if active.strip() else "unknown"

    command = _unit_command()
    entry: dict[str, Any] = {
        "supported": True,
        "platform": "systemd",
        "installed": True,
        "method": "systemd",
        "restarts_on_crash": True,
        "state": f"{enabled}, {active}",
        "unit": UNIT_NAME,
        "unit_path": str(_unit_path()),
        "command": command,
        "starts_worker": "--autostart" in command,
        **_linger_fields(),
    }
    if enabled_code != 0 and enabled not in ("enabled", "enabled-runtime"):
        # The file is there but nothing links it into default.target, so it will
        # not start. Someone ran `systemctl --user disable`, or daemon-reload
        # never happened. Say it rather than showing a confident "On".
        entry["error"] = (
            f"The unit is installed but {enabled} — it will not start. "
            "Turn it off and on again here to re-enable it."
        )
    return entry


def _systemd_install(*, start_worker: bool) -> dict[str, Any]:
    path = _unit_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_unit_text(start_worker=start_worker), encoding="utf-8")
    except OSError as exc:
        return {"ok": False, "error": f"Could not write {path}: {exc}"}

    code, out = _systemctl(["daemon-reload"])
    if code != 0:
        return {"ok": False, "error": f"systemctl --user daemon-reload failed: {out.strip()[:200]}"}

    code, out = _systemctl(["enable", UNIT_NAME])
    if code != 0:
        # Leave nothing half-installed: a unit file with no link is invisible in
        # `systemctl --user list-unit-files` output the user is likely to check,
        # and would be picked up as "installed" by our own status next poll.
        try:
            path.unlink()
        except OSError:
            pass
        _systemctl(["daemon-reload"])
        return {"ok": False, "error": f"systemctl --user enable failed: {out.strip()[:200]}"}

    # Deliberately no `--now`. The panel asking for this *is* the running panel;
    # starting the unit immediately would launch a second one, which loses the
    # race for the port, exits non-zero, and gets restarted by systemd every
    # thirty seconds forever. The Windows side does not start its task at
    # install time either, for the same reason.
    return {
        "ok": True,
        "method": "systemd",
        "platform": "systemd",
        "restarts_on_crash": True,
        "unit": UNIT_NAME,
        "unit_path": str(path),
        "starts_worker": start_worker,
        **_linger_fields(),
    }


def _systemd_uninstall() -> dict[str, Any]:
    path = _unit_path()
    if path.exists():
        # Disable before deleting: `disable` removes the symlink in
        # `default.target.wants`, and it can only find it while the unit file it
        # names still exists. Delete first and the dangling link stays behind,
        # producing a warning on every subsequent daemon-reload.
        _systemctl(["disable", UNIT_NAME])
        try:
            path.unlink()
        except OSError as exc:
            return {"ok": False, "error": f"Could not remove {path}: {exc}"}
    _systemctl(["daemon-reload"])
    # No `stop`. The user asked not to start with the machine, not to be killed
    # mid-click -- and if the panel they are talking to *is* this unit, stopping
    # it would end the request that asked.
    return {"ok": True}


# ---------------------------------------------------------------------------
# The public surface, dispatched per backend
# ---------------------------------------------------------------------------


def status() -> dict[str, Any]:
    """Which mechanism, if any, currently starts this worker at sign-in."""
    if not supported():
        return {
            "supported": False,
            "installed": False,
            "reason": _unsupported_reason(),
        }
    if _backend() == "systemd":
        unit = _unit_status()
        if unit.get("installed"):
            return _stale(unit, unit.get("command", ""))
        # Linger is reported even with nothing installed: it decides what the
        # button is about to promise, so the caveat belongs before the click.
        return {**unit, **_linger_fields()}
    task = _task_status()
    if task.get("installed"):
        return _stale({**task, "platform": "windows"}, task.get("command", ""))
    command = _reg_read()
    if command:
        return _stale(
            {
                "supported": True,
                "platform": "windows",
                "installed": True,
                "method": "registry",
                "restarts_on_crash": False,
                "starts_worker": "--autostart" in command,
                "command": command,
            },
            command,
        )
    return {
        "supported": True,
        "platform": "windows",
        "installed": False,
        "error": task.get("error", ""),
    }


def _task_command() -> str:
    """What the registered task actually runs.

    Read from `/XML`, not from `/FO LIST /V`. The list format labels the field
    in the console's own language ("Task To Run", "Задача для выполнения"), so
    parsing it works on the developer's machine and silently returns nothing on
    a user's — which here would mean never detecting a stale entry.
    """
    code, out = _run(["schtasks", "/Query", "/TN", TASK_NAME, "/XML"])
    if code != 0:
        return ""
    try:
        import re

        cmd = re.search(r"<Command>(.*?)</Command>", out, re.S)
        arg = re.search(r"<Arguments>(.*?)</Arguments>", out, re.S)
        return " ".join(m.group(1).strip() for m in (cmd, arg) if m)
    except Exception:  # noqa: BLE001 - a status call must not raise
        return ""


def _task_status() -> dict[str, Any]:
    code, out = _run(["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "LIST"])
    if code != 0:
        # `schtasks /Query` returns non-zero both for "no such task" and for a
        # real failure. Only the first is normal, so say which one it was.
        missing = "cannot find" in out.lower() or "не найдено" in out.lower()
        return {
            "supported": True,
            "installed": False,
            "error": "" if missing else out.strip()[:300],
        }
    state = ""
    for line in out.splitlines():
        if line.lower().startswith(("status:", "состояние:")):
            state = line.split(":", 1)[1].strip()
            break
    return {
        "supported": True,
        "installed": True,
        "method": "task",
        "restarts_on_crash": True,
        "state": state,
        "task": TASK_NAME,
        "command": _task_command(),
    }


def install(*, start_worker: bool = True) -> dict[str, Any]:
    """Register (or replace) the logon task, or the systemd user unit."""
    if not supported():
        return {"ok": False, "error": _unsupported_reason()}
    backend = _backend()
    if not _entry_point().exists():
        return {"ok": False, "error": f"Cannot find {_entry_point().name} to launch"}
    if backend == "systemd":
        return _systemd_install(start_worker=start_worker)

    # UTF-16 with a BOM: schtasks /XML rejects anything else, with an error
    # message that says nothing about encoding.
    xml_path = Path(os.environ.get("TEMP", ".")) / "nal-hive-worker-task.xml"
    try:
        xml_path.write_bytes(_task_xml(start_worker=start_worker).encode("utf-16"))
        code, out = _run(["schtasks", "/Create", "/TN", TASK_NAME, "/XML", str(xml_path), "/F"])
    finally:
        try:
            xml_path.unlink()
        except OSError:
            # A leftover temp file is not worth failing an install over.
            pass

    if code == 0:
        # The task owns startup now; a leftover Run entry would launch a second
        # panel that loses the port race and confuses everyone.
        _reg_delete()
        return {
            "ok": True,
            "method": "task",
            "restarts_on_crash": True,
            "task": TASK_NAME,
            "starts_worker": start_worker,
        }

    # A logon trigger needs elevation on a default install, and the panel is
    # normally started by double-clicking. Fall back rather than fail: starting
    # at sign-in is most of the value, and the panel supervises its own worker
    # child, so an ordinary crash is still covered.
    result = _reg_write(_run_command(start_worker=start_worker))
    if not result.get("ok"):
        return {"ok": False, "error": out.strip()[:200] + " / " + str(result.get("error"))}
    return {
        "ok": True,
        "method": "registry",
        "restarts_on_crash": False,
        "starts_worker": start_worker,
        "note": (
            "Started at sign-in from the startup registry. Run the panel as "
            "administrator once to register a scheduled task instead, which "
            "also brings the worker back after a crash."
        ),
    }


def uninstall() -> dict[str, Any]:
    """Remove whichever mechanism is present."""
    if not supported():
        return {"ok": False, "error": _unsupported_reason()}
    if _backend() == "systemd":
        return _systemd_uninstall()
    _reg_delete()
    code, out = _run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"])
    lowered = out.lower()
    if code != 0 and "cannot find" not in lowered and "не найдено" not in lowered:
        return {"ok": False, "error": out.strip()[:400]}
    return {"ok": True}
