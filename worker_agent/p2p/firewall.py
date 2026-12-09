"""Getting through the host firewall, and saying so when we cannot.

## Why this file exists

Groups worked perfectly between two processes on one machine and not at all
between two machines, and nothing anywhere said why. Measured on a real pair
(25.08.2026, Windows 11 both ends, same Wi-Fi):

* The access point forwards multicast fine — the beacon arrived intact once the
  receiver stopped dropping it.
* **Windows Firewall was the entire failure.** Inbound UDP 47901 was blocked on
  the listening machine, so it never saw a beacon; inbound TCP 47900 would have
  been blocked on the node had an unrelated allow-rule for `python.exe` not
  already existed on the developer box from some earlier prompt.

That last clause is the whole problem with testing on one machine: it passed
*because of local history a new user does not have*.

## Why the usual "Windows will prompt" answer is wrong here

It prompts, and the prompt makes it worse. The dialog has two checkboxes —
private networks and public networks — and **public is unchecked by default**.
Home and café Wi-Fi is routinely classified Public (it was on the test machine:
profile `Public`, on a home network). So the user clicks "Allow access",
believes they have allowed it, and the group still does not form. A silent
failure produced by the user doing the right thing is worse than no prompt.

There is also no prompt at all for a listening UDP socket in some
configurations, and none whatsoever when the process is started by a service
wrapper or over SSH.

## What this does

Creates two narrow inbound rules, and refuses to be broader than it needs:

* scoped to `LocalSubnet` — the group is LAN-only by construction (the beacon
  is TTL 1), so nothing here should ever be reachable from outside it;
* named predictably, so a second run updates rather than piles up duplicates;
* all profiles, because the profile is exactly what the interactive dialog gets
  wrong.

Creating a rule needs Administrator. When we do not have it, this **does not
fail silently and does not pretend**: it reports what is missing and the one
command to fix it. That is the difference between a user who is stuck and a
user who is stuck and knows why.

Non-Windows hosts are left alone. Linux firewalls are not discoverable enough
to touch safely — a worker on a locked-down Linux box is an operator's problem,
and `doctor` still reports what is unreachable.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("worker-agent.p2p.firewall")

# The rule name carries the port, because one machine holds one queue per
# group and each queue gets its own port. Port-blind names made
# `rules_present` answer about the wrong rule: serving a second group asked to
# open 47901, saw the 47900 rule, and reported "already in place" -- so the
# second group was invisible from the LAN while the panel showed a tick.
RULE_TCP = "NAL Group Node (TCP)"
RULE_UDP = "NAL Group Discovery (UDP)"


def rule_tcp(port: int) -> str:
    return f"{RULE_TCP} {int(port)}"


def rule_udp(port: int) -> str:
    return f"{RULE_UDP} {int(port)}"


def _ps_quote(text: str) -> str:
    """Escape for a PowerShell single-quoted string, where '' is a literal '.

    `sys.executable` goes into one of these, and an account called O'Brien is
    a legal Windows account: without this the string ends early, the command
    does not parse, and the user is told "could not ask for permission" with
    nowhere to go.
    """
    return str(text).replace("'", "''")


# `_run_ps` return code for "the deadline passed", which no real process exit
# code can be.
TIMED_OUT = -9001


def is_windows() -> bool:
    return os.name == "nt"


def is_admin() -> bool:
    """True if this process can create a firewall rule."""
    if not is_windows():
        return os.geteuid() == 0 if hasattr(os, "geteuid") else False
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001 - any failure here means "assume not"
        return False


def _run_ps(script: str, timeout: float = 20.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            # Never pop a console window when the launcher runs us windowless.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        # Distinct from any other failure: it is the only one where the thing
        # we launched may still be running, and the only one a caller can be
        # right to describe as "no answer yet" rather than "it went wrong".
        return TIMED_OUT, str(e)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)


def rules_present(tcp_port: int, udp_port: int) -> dict[str, bool]:
    """Which of our rules already exist and are enabled, for THESE ports."""
    if not is_windows():
        return {"tcp": True, "udp": True}
    script = (
        f"$t = Get-NetFirewallRule -DisplayName '{rule_tcp(tcp_port)}' "
        "-ErrorAction SilentlyContinue; "
        f"$u = Get-NetFirewallRule -DisplayName '{rule_udp(udp_port)}' "
        "-ErrorAction SilentlyContinue; "
        "Write-Output ('tcp=' + [bool]($t -and $t.Enabled -eq 'True')); "
        "Write-Output ('udp=' + [bool]($u -and $u.Enabled -eq 'True'))"
    )
    _rc, out = _run_ps(script)
    return {
        "tcp": "tcp=True" in out,
        "udp": "udp=True" in out,
    }


def ensure_rules(tcp_port: int, udp_port: int) -> tuple[bool, str]:
    """Create the two inbound rules. Returns (ok, human-readable explanation).

    Idempotent per port: the rule for this port is removed and recreated, so a
    changed setting cannot leave two rules disagreeing about the same name.

    Rules for OTHER ports are deliberately left alone. A machine serving two
    groups holds two queues on two ports at once, and sweeping the old rule
    away here would close a port another group is listening on. The cost is a
    stale allow-rule for a port nothing binds any more, scoped to LocalSubnet;
    the alternative was cutting a live group off mid-session.
    """
    if not is_windows():
        return True, "not Windows — no firewall rules managed here"

    present = rules_present(tcp_port, udp_port)
    if present["tcp"] and present["udp"]:
        return True, "firewall rules already in place"

    if not is_admin():
        return False, (
            "Windows Firewall will block group traffic and this process is not "
            "elevated, so the rules cannot be created.\n"
            "    Run once, in an Administrator PowerShell:\n"
            f"        {elevated_command(tcp_port, udp_port)}"
        )

    script = "; ".join(
        [
            f"Remove-NetFirewallRule -DisplayName '{rule_tcp(tcp_port)}' "
            "-ErrorAction SilentlyContinue",
            f"Remove-NetFirewallRule -DisplayName '{rule_udp(udp_port)}' "
            "-ErrorAction SilentlyContinue",
            (
                f"New-NetFirewallRule -DisplayName '{rule_tcp(tcp_port)}' -Direction Inbound "
                f"-Protocol TCP -LocalPort {tcp_port} -RemoteAddress LocalSubnet "
                "-Action Allow -Profile Any | Out-Null"
            ),
            (
                f"New-NetFirewallRule -DisplayName '{rule_udp(udp_port)}' -Direction Inbound "
                f"-Protocol UDP -LocalPort {udp_port} -RemoteAddress LocalSubnet "
                "-Action Allow -Profile Any | Out-Null"
            ),
            "Write-Output 'created'",
        ]
    )
    rc, out = _run_ps(script, timeout=40.0)
    if rc != 0 or "created" not in out:
        return False, f"could not create firewall rules: {out.strip()[:300]}"
    return True, (
        f"opened TCP {tcp_port} and UDP {udp_port} inbound, LocalSubnet only, all profiles"
    )


def elevated_command(tcp_port: int, udp_port: int) -> str:
    """The exact one-liner to paste into an admin shell.

    Printed verbatim rather than described, because "add a firewall rule" is
    advice and this is a fix.

    The same `-I` + absolute path the panel's own elevation uses, and for the
    same reason: `-m worker_agent` takes its code from the shell's working
    directory, and this line is pasted into a shell running as Administrator,
    which is the worst place to be flexible about which copy answers.
    """
    exe = str(sys.executable).replace('"', '`"')
    entry = str(Path(__file__).resolve().with_name("_elevate.py")).replace('"', '`"')
    return f'& "{exe}" -I "{entry}" {int(tcp_port)} {int(udp_port)}'


# Below Windows' own ~120 s auto-dismiss, so an unanswered dialog resolves the
# same way every time: we give up first and say nobody answered. At 120 s the
# two deadlines race and the same non-answer reports "declined" or "could not
# ask" depending on which fired first.
ELEVATION_TIMEOUT = 90.0


def request_elevation(
    tcp_port: int, udp_port: int, timeout: float = ELEVATION_TIMEOUT
) -> tuple[bool, str]:
    """Re-run `group firewall` elevated, via the Windows consent dialog.

    `ensure_rules` printed the exact command to paste into an Administrator
    PowerShell, which is honest and is also where a consumer stops. Opening a
    terminal is not a step a person who downloaded a .zip is going to take,
    and the whole feature is behind it: without these rules two machines in
    one room never see each other.

    `-Verb RunAs` raises the standard consent dialog on the user's desktop --
    the same one an installer raises. Nothing here can bypass it, and this
    process gains nothing: a separate elevated process makes the two rules and
    exits.

    Safe to expose from the panel because the panel listens on 127.0.0.1 only,
    so the request can only come from this machine; and because a person still
    has to say yes. Declining is a normal outcome, and it is reported as a
    decline rather than as a failure.
    """
    if not is_windows():
        return True, "not Windows -- no firewall rules managed here"
    if is_admin():
        return ensure_rules(tcp_port, udp_port)

    exe = _ps_quote(sys.executable)
    # An absolute path to a file inside this package, run with -I. See
    # `_elevate.py` for why: without it the elevated child takes its code from
    # the working directory or PYTHONPATH, both of which are user-writable, so
    # a consent dialog naming the bundled python.exe would run somebody else's
    # `worker_agent`.
    #
    # Two integer arguments and nothing else, because `-ArgumentList` joins on
    # spaces: a `-c` payload arrived at the child in pieces and died on
    # `import` alone. Verified by running this exact command line unelevated
    # from a directory holding a shadow package.
    entry = _ps_quote(str(Path(__file__).resolve().with_name("_elevate.py")))
    root = _ps_quote(str(Path(__file__).resolve().parents[2]))
    args = f"'-I','{entry}','{int(tcp_port)}','{int(udp_port)}'"
    # -Wait, so the answer this returns describes what actually happened rather
    # than the fact that a dialog was shown. -WindowStyle Hidden, because the
    # console it would otherwise flash is not information. -WorkingDirectory,
    # so the child does not inherit whatever directory the panel was started
    # from -- with -I that is belt and braces, and it costs nothing.
    script = (
        "try { "
        f"Start-Process -FilePath '{exe}' -ArgumentList {args} "
        f"-WorkingDirectory '{root}' "
        "-Verb RunAs -Wait -WindowStyle Hidden -ErrorAction Stop; "
        "Write-Output 'elevated' "
        "} catch { Write-Output ('declined:' + $_.Exception.Message) }"
    )
    rc, out = _run_ps(script, timeout=timeout)
    if rc == TIMED_OUT:
        # Killing powershell.exe does not take the dialog away: the elevated
        # child is started by the AppInfo service, in a tree we do not own. Say
        # so, rather than reporting a failure the user can still turn into a
        # success by clicking Yes.
        return False, (
            "the permission dialog was not answered. If it is still on screen, "
            "answering it will still create the rules -- press this again "
            "afterwards to check."
        )
    if "elevated" in out:
        # Trust the rules, not the exit code: the elevated child reports to its
        # own hidden console, so this is the only way to know it worked.
        present = rules_present(tcp_port, udp_port)
        if present["tcp"] and present["udp"]:
            return True, (
                f"opened TCP {tcp_port} and UDP {udp_port} inbound, "
                "LocalSubnet only, all profiles"
            )
        return False, "Windows granted permission but the rules did not appear"
    if "declined" in out:
        return False, (
            "Windows asked for permission and it was not given, so the rules "
            "were not created. Nothing else changed."
        )
    return False, f"could not ask for permission: {out.strip()[:200] or f'rc={rc}'}"


def network_profiles() -> list[tuple[str, str]]:
    """(interface name, category) for connected networks.

    `Public` is worth surfacing: it is what makes the interactive firewall
    prompt leave the box unchecked, and it is what home Wi-Fi usually gets.
    """
    if not is_windows():
        return []
    _rc, out = _run_ps(
        "Get-NetConnectionProfile | ForEach-Object "
        "{ Write-Output ($_.Name + '|' + $_.NetworkCategory) }"
    )
    profiles = []
    for line in out.splitlines():
        line = line.strip()
        if "|" in line:
            name, _, category = line.partition("|")
            profiles.append((name, category))
    return profiles
