"""Finding the other members of a group on a LAN, with no server anywhere.

This is the `lan` discovery profile — the default, and the studio-with-a-switch
case the whole feature exists for. A member announces "I am holding work, reach
me here" to a multicast group; other members listen. Nothing is registered
anywhere, so there is nothing to take down and nobody to ask permission from.

## Why not mDNS

mDNS would be the obvious answer and it is the wrong one here. It means either
a dependency that speaks the DNS wire format, or re-implementing enough of it
to be wrong in interesting ways — and its whole value, a name other software
can also resolve, is value we do not want: a group's members should be visible
to the group, not advertised to every device on the network. A 60-line signed
beacon has no such surface.

## What is on the wire

    NALB1.<base64url(payload json)>.<base64url(hmac-sha256)>

The MAC is keyed with the group's pre-shared key, so:

* A listener that is not in the group sees UDP packets that decode to nothing
  it can check. It learns that *a* group exists on this segment — the payload
  is not encrypted, since a beacon has to be readable by whoever can verify it
  and there is nothing secret in a LAN address — but it cannot join, and it
  cannot forge a member.
* Nobody can point a member at an endpoint they do not control. Spoofing "the
  queue moved to my machine" is the attack a beacon invites, and the MAC is
  what closes it.

`t` (the sender's clock) is checked for freshness so a captured beacon cannot
be replayed weeks later to steer members at an address that has changed hands.

## Reach

`IP_MULTICAST_TTL = 1`: the packets physically cannot leave the local segment.
That is the honest boundary for a profile named `lan`, and it means enabling
this can never announce anything to the internet by accident.

Multicast is blocked on plenty of corporate networks and most guest Wi-Fi, and
when it is, this finds nothing and says nothing — which is indistinguishable
from "no peers yet". `--peer host:port` exists for that case and is not a
lesser path: a static peer skips discovery entirely and is what a fixed studio
machine should use anyway.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import socket
import struct
import time
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

logger = logging.getLogger("worker-agent.p2p.beacon")

MAGIC = "NALB1"
GROUP_ADDR = "239.192.79.1"  # administratively-scoped (RFC 2365) organisation-local
GROUP_PORT = 47901
ANNOUNCE_INTERVAL = 5.0
# A peer that has not announced for this long is treated as gone. Three missed
# announcements, so one dropped packet does not evict a healthy peer.
PEER_TTL = ANNOUNCE_INTERVAL * 3 + 1.0
# Tolerance on a peer's clock. Machines in a trusted group are not NTP-synced;
# this is only a replay bound, not a correctness requirement.
MAX_SKEW = 300


# Bind addresses, which are never addresses to announce. `0.0.0.0` means
# "every interface" to `bind` and "this machine" to `connect`.
_UNROUTABLE = ("0.0.0.0", "::", "", "*")


def lan_address() -> str:
    """This machine's address on the network it would reach a peer over.

    The UDP connect is the standard trick: no packet is sent, but the kernel
    picks the interface it would route through and `getsockname` reports the
    source address it would use. That is the right one on a machine with a
    VPN, a docker bridge and a WiFi adapter, where `gethostbyname(hostname)`
    routinely picks the wrong one.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 9))  # TEST-NET-1, guaranteed unrouted
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def advertised_endpoint(host: str, port: int) -> str:
    """What to announce for a node bound to `host:port`.

    A bind host is not an address. `group serve` binds `0.0.0.0` and used to
    announce `http://0.0.0.0:47900` verbatim; the multicast path survived that
    because it takes the host from the packet's source address and only the
    port from the frame, but the rendezvous carries the whole thing. Every
    remote member then resolved it to *itself* — and on a machine also running
    a worker, the handshake to itself SUCCEEDED, since it is the same group
    with the same PSK. The worker attached to its own local queue, the panel
    showed a healthy connection, and the remote node was never contacted.
    """
    return f"http://{lan_address() if host in _UNROUTABLE else host}:{port}"


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass
class Peer:
    """A group member that announced itself, or was configured by hand."""

    node_id: str
    endpoint: str
    last_seen: float
    static: bool = False
    # Every way this peer can be reached, best first. `endpoint` stays the
    # first of them so nothing that only knows about one address breaks; a
    # peer behind a NAT has a direct address that works on its own LAN and a
    # relay address that works from anywhere, and which one applies depends
    # on who is asking.
    endpoints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.endpoints:
            self.endpoints = (self.endpoint,)
        elif self.endpoint not in self.endpoints:
            self.endpoint = self.endpoints[0]

    @property
    def age(self) -> float:
        return time.monotonic() - self.last_seen


def encode(payload: dict[str, Any], psk: bytes) -> bytes:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    mac = hmac.new(psk, body, sha256).digest()
    return f"{MAGIC}.{_b64e(body)}.{_b64e(mac)}".encode("ascii")


def decode(raw: bytes, psk: bytes, *, now: float | None = None) -> dict[str, Any] | None:
    """Return the payload of a beacon we can verify, else None.

    Never raises: this is fed by whatever arrives on a multicast port, most of
    which is not ours, and a parse error is not an event worth a traceback.
    """
    try:
        parts = raw.decode("ascii").split(".")
    except UnicodeDecodeError:
        return None
    if len(parts) != 3 or parts[0] != MAGIC:
        return None
    try:
        body, mac = _b64d(parts[1]), _b64d(parts[2])
    except Exception:
        return None
    if not hmac.compare_digest(hmac.new(psk, body, sha256).digest(), mac):
        return None
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    stamp = payload.get("t")
    if not isinstance(stamp, (int, float)):
        return None
    if abs((now if now is not None else time.time()) - stamp) > MAX_SKEW:
        return None
    return payload


class _Listener(asyncio.DatagramProtocol):
    def __init__(self, beacon: Beacon):
        self._beacon = beacon

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._beacon._absorb(data, addr)

    def error_received(self, exc: Exception) -> None:
        logger.debug("beacon socket error: %s", exc)


class Beacon:
    """Announce this node, and keep a live list of the peers announcing back.

    Both halves are optional. A worker that only executes jobs never announces
    (it has nothing to offer a queue); a node holding a queue does both, so it
    can find other queues too.
    """

    def __init__(
        self,
        gid: str,
        psk: bytes,
        *,
        node_id: str,
        endpoint: str | None = None,
        static_peers: list[str] | None = None,
    ):
        self.gid = gid
        self.psk = psk
        self.node_id = node_id
        self.endpoint = endpoint
        self._peers: dict[str, Peer] = {}
        self._transport: asyncio.DatagramTransport | None = None
        self._task: asyncio.Task | None = None
        self._new_peer = asyncio.Event()

        for spec in static_peers or []:
            url = spec if "://" in spec else f"http://{spec}"
            # Static peers never expire: they were configured, not discovered,
            # and dropping one because it went quiet would silently turn a
            # working setup into an empty one.
            self._peers[url] = Peer(node_id=url, endpoint=url, last_seen=0.0, static=True)

    # -- peers -------------------------------------------------------------
    def peers(self) -> list[Peer]:
        """Live peers, freshest first. Static peers sort last — a peer that is
        actually announcing is a better bet than one that was written down."""
        now = time.monotonic()
        live = [
            p for p in self._peers.values() if p.static or (now - p.last_seen) < PEER_TTL
        ]
        return sorted(live, key=lambda p: (p.static, -p.last_seen))

    async def wait_for_peer(self, timeout: float) -> bool:
        if self.peers():
            return True
        self._new_peer.clear()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._new_peer.wait(), timeout)
        return bool(self.peers())

    def _absorb(self, data: bytes, addr: tuple[str, int]) -> None:
        payload = decode(data, self.psk)
        if payload is None:
            return
        if payload.get("gid") != self.gid:
            # Verified by our PSK but naming another group: not possible in
            # practice, and if it happens the packet is not for us.
            return
        node_id = payload.get("nid")
        endpoint = payload.get("ep")
        if not isinstance(node_id, str) or not isinstance(endpoint, str):
            return
        if node_id == self.node_id:
            return  # our own announcement, looped back

        # The advertised host is ignored in favour of the packet's real source
        # address: a member behind a misconfigured interface otherwise
        # advertises an address nobody can reach, and it takes a packet capture
        # to work out why. Only the port is taken from the payload.
        try:
            port = int(endpoint.rsplit(":", 1)[1])
        except (IndexError, ValueError):
            return
        resolved = f"http://{addr[0]}:{port}"

        known = self._peers.get(node_id)
        now = time.monotonic()
        # Whether this peer was in `peers()` a moment ago — which is the only
        # question `wait_for_peer` is asking. Entries are never removed from
        # `self._peers`; `peers()` filters them by `PEER_TTL`. So a peer that
        # went quiet for seventeen seconds is invisible to every caller while
        # still being `known` here, and waking only on `known is None` meant its
        # return woke nobody at all.
        #
        # That is the ordinary case, not an exotic one: a machine that sleeps,
        # a Wi-Fi roam, one dropped multicast packet on a busy switch. The
        # waiter then sat out its whole timeout — up to `DISCOVERY_GRACE`, and
        # on the poll path that time comes straight out of the hub's long poll —
        # next to a peer that was already announcing again.
        was_live = known is not None and (known.static or (now - known.last_seen) < PEER_TTL)
        self._peers[node_id] = Peer(node_id=node_id, endpoint=resolved, last_seen=now)
        if not was_live:
            if known is None:
                logger.info("Group peer appeared: %s at %s", node_id[:12], resolved)
            else:
                logger.info("Group peer is back: %s at %s", node_id[:12], resolved)
            self._new_peer.set()

    # -- lifecycle ---------------------------------------------------------
    def _make_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # SO_REUSEPORT does not exist on Windows, and the workers are mostly
        # Windows. SO_REUSEADDR is enough for multicast there.
        if hasattr(socket, "SO_REUSEPORT"):
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind(("", GROUP_PORT))
        mreq = struct.pack("4s4s", socket.inet_aton(GROUP_ADDR), socket.inet_aton("0.0.0.0"))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        # TTL 1: cannot cross a router. See the module docstring.
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        sock.setblocking(False)
        return sock

    async def start(self) -> bool:
        """Join the multicast group and start announcing.

        Returns False if multicast is unavailable — a blocked port, a network
        with IGMP snooping off, a container with no multicast route. That is
        not fatal and not an error: static peers still work, and the caller
        decides whether to complain.
        """
        loop = asyncio.get_running_loop()
        try:
            sock = self._make_socket()
            transport, _ = await loop.create_datagram_endpoint(
                lambda: _Listener(self), sock=sock
            )
        except OSError as e:
            logger.warning(
                "LAN beacon unavailable (%s). Discovery is off; --peer still works.", e
            )
            return False

        self._transport = transport
        if self.endpoint:
            self._task = asyncio.create_task(self._announce_loop())
        logger.info(
            "LAN beacon on %s:%d%s",
            GROUP_ADDR,
            GROUP_PORT,
            f", announcing {self.endpoint}" if self.endpoint else " (listen only)",
        )
        return True

    async def _announce_loop(self) -> None:
        while True:
            try:
                packet = encode(
                    {
                        "gid": self.gid,
                        "nid": self.node_id,
                        "ep": self.endpoint,
                        "t": int(time.time()),
                    },
                    self.psk,
                )
                if self._transport is not None:
                    self._transport.sendto(packet, (GROUP_ADDR, GROUP_PORT))
            except (OSError, RuntimeError) as e:
                logger.debug("beacon announce failed: %s", e)
            await asyncio.sleep(ANNOUNCE_INTERVAL)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None


@dataclass
class StaticOnly:
    """A stand-in for `Beacon` when discovery is off entirely.

    Used by the `dht` and `nal` profiles, which are declared but have no
    implementation yet — better a peer list that is honestly empty than a
    beacon that silently does nothing under a profile that promised more.
    """

    endpoints: list[str] = field(default_factory=list)

    def peers(self) -> list[Peer]:
        return [Peer(node_id=e, endpoint=e, last_seen=0.0, static=True) for e in self.endpoints]

    async def wait_for_peer(self, timeout: float) -> bool:
        return bool(self.endpoints)

    async def start(self) -> bool:
        return bool(self.endpoints)

    async def stop(self) -> None:
        return None
