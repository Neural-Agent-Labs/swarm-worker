"""`group doctor` — answering "why is my group not forming" without a capture.

This exists because of a measured failure, not a hypothetical one. Groups
worked between two processes on one machine and not at all between two
machines, and every layer stayed silent about it: the beacon happily announced
into a void, the joining machine saw no peers, and "no peers" is also what a
perfectly healthy idle group looks like.

The checks run in the order things actually break in — credential, then host
firewall, then discovery, then a real handshake — and each failure prints the
one command that fixes it rather than a description of the problem. The last
check is the only one that proves anything end to end, which is why it is a
genuine encrypted round trip and not a TCP connect.

A doctor that can itself crash is worthless, so nothing here raises: every
probe is wrapped, and an unexpected exception becomes a reported failure.
"""

from __future__ import annotations

import asyncio
import sys

from worker_agent.group import TicketError, verify


class _Report:
    """Verdicts plus the ordered list of things to do about them."""

    def __init__(self) -> None:
        self.fixes: list[str] = []

    def ok(self, label: str, detail: str = "") -> None:
        print(f"  [ ok ] {label}" + (f" — {detail}" if detail else ""))

    def warn(self, label: str, detail: str) -> None:
        print(f"  [warn] {label} — {detail}")

    def bad(self, label: str, detail: str, fix: str) -> None:
        print(f"  [FAIL] {label} — {detail}")
        self.fixes.append(fix)

    def finish(self) -> int:
        print()
        if not self.fixes:
            print("  Everything this machine needs is in place.\n")
            return 0
        print(f"  {len(self.fixes)} thing(s) to fix, in order:\n")
        for i, fix in enumerate(self.fixes, 1):
            print(f"      {i}. {fix}")
        print()
        return 1


def run_doctor(membership: dict | None, port: int, wait: int) -> int:
    from worker_agent.p2p.beacon import GROUP_ADDR, GROUP_PORT
    from worker_agent.p2p.discovery import for_ticket as discovery_for
    from worker_agent.p2p.firewall import (
        elevated_command,
        is_admin,
        is_windows,
        network_profiles,
        rules_present,
    )

    r = _Report()
    print("\n  Checking this machine's ability to work in a group.\n")

    # 1. The credential.
    if membership is None:
        r.bad("group membership", "this machine is in no group",
              "python -m worker_agent group join <ticket>")
        return r.finish()
    try:
        ticket = verify(membership["ticket"])
    except (TicketError, KeyError) as e:
        r.bad("group ticket", str(e), "ask the founder for a fresh ticket, then group join")
        return r.finish()

    r.ok("group ticket", f"{ticket.name!r}, {', '.join(sorted(ticket.caps))}, "
                         f"{ticket.seconds_remaining() // 3600}h left")
    if not ticket.psk:
        r.bad("transport key", "this ticket predates group networking",
              "ask the founder to issue a new ticket")
        return r.finish()
    if ticket.seconds_remaining() < 24 * 3600:
        r.warn("ticket expiry", "under a day left — reissue before it bites")

    # 2. The host firewall. On the two machines this was measured on, it was
    #    the entire failure, and nothing else came close.
    if is_windows():
        public = [n for n, c in network_profiles() if c == "Public"]
        if public:
            r.warn(
                "network profile",
                f"{', '.join(public)} classified Public — Windows leaves the "
                "public box UNCHECKED in its allow dialog, so clicking Allow "
                "on the prompt is not enough",
            )
        rules = rules_present(port, GROUP_PORT)
        if rules["udp"]:
            r.ok("firewall: discovery", f"inbound UDP {GROUP_PORT} allowed")
        else:
            r.bad(
                "firewall: discovery",
                f"inbound UDP {GROUP_PORT} is blocked — peers on OTHER machines "
                f"are invisible from here (a node on this machine still shows up, "
                f"because loopback does not pass the firewall — which is exactly "
                f"how this stays hidden until you try a second computer)",
                elevated_command(port, GROUP_PORT),
            )
        if rules["tcp"]:
            r.ok("firewall: node", f"inbound TCP {port} allowed")
        else:
            r.warn(
                "firewall: node",
                f"inbound TCP {port} not allowed — harmless if this machine only "
                "runs work, required if it holds the queue",
            )
        if not is_admin() and not rules["udp"]:
            r.warn("privileges", "not elevated, so the rule cannot be created from here")
    else:
        r.warn("firewall", "not Windows — check the host firewall yourself")

    # 3 and 4: discovery, then a real encrypted round trip.
    async def probe() -> None:
        beacon = discovery_for(
            ticket, node_id="doctor", static_peers=list(membership.get("peers") or [])
        )
        if await beacon.start():
            r.ok("multicast", f"joined {GROUP_ADDR}:{GROUP_PORT}")
        else:
            r.bad("multicast", "could not join the group on any interface",
                  "join with --peer HOST:PORT; this network cannot do discovery")

        print(f"  [ .. ] listening {wait}s for a peer holding work ...")
        await asyncio.sleep(wait)
        peers = beacon.peers()
        await beacon.stop()

        if not peers:
            r.bad(
                "peers",
                "nobody is announcing work",
                "on the machine that should hold the queue: "
                "python -m worker_agent group serve",
            )
            return
        for peer in peers:
            r.ok("peer", f"{peer.endpoint} "
                         f"({'configured' if peer.static else 'discovered'})")

        from worker_agent.p2p.client import GroupTransport

        transport = GroupTransport(
            membership["ticket"],
            require_cap="",  # doctor checks reachability, not what we may do
            static_peers=[p.endpoint for p in peers],
        )
        try:
            await transport.status("doctor-probe")
            r.ok("handshake", "encrypted session established and answered")
        except Exception as e:  # noqa: BLE001 - a doctor must never traceback
            r.bad(
                "handshake",
                f"{type(e).__name__}: {e}",
                "the peer is visible but would not talk to us — check both sides "
                "are the same version and the ticket is for this group",
            )
        finally:
            await transport.aclose()

    try:
        asyncio.run(probe())
    except Exception as e:  # noqa: BLE001
        r.bad("probe", f"{type(e).__name__}: {e}", "report this — the doctor itself failed")

    return r.finish()


def run_firewall(port: int, discovery_port: int) -> int:
    from worker_agent.p2p.firewall import elevated_command, ensure_rules, is_admin

    ok, message = ensure_rules(port, discovery_port)
    print(f"\n  {message}")
    if not ok and not is_admin():
        print("\n  This needs Administrator. Open an admin PowerShell and run:\n")
        print(f"      {elevated_command(port, discovery_port)}")
    print()
    return 0 if ok else 1


def main_doctor(membership: dict | None, port: int, wait: int) -> None:
    sys.exit(run_doctor(membership, port, wait))


def main_firewall(port: int, discovery_port: int) -> None:
    sys.exit(run_firewall(port, discovery_port))
