"""Finding group members when they are not on the same wire.

The LAN beacon only reaches a broadcast domain. Two machines in different
buildings are a normal case and it cannot serve them at all, which is why the
ticket format has named `custom` and `nal` since the beginning and neither did
anything.

What a rendezvous is here
-------------------------
A mailbox for sealed envelopes, and nothing else.

Inside each envelope is **exactly the frame the multicast beacon already sends**
— `NALB1.<payload>.<hmac>`, HMAC'd under the group's PSK. Keeping that inner
frame identical is deliberate beyond saving code: one verification path means a
weakness found in either place is found once, and a member's announcement is
literally the same bytes whether it goes out over multicast or over HTTPS.

The envelope around it is AES-256-GCM under a key derived from the same PSK, and
it exists because a rendezvous is a **third party on the internet**, which the
multicast group is not. The beacon frame is signed, not encrypted: its body is
base64 of plain JSON, so anyone holding one can read the group id, the node id
and the address. On a LAN, everyone who could read it could already watch the
traffic. A server in someone else's datacenter is a different proposition, and
handing it a plaintext list of "which machines are in which group, at which
address" would be a real thing to hand over.

So the server holds ciphertext it cannot open, cannot forge — the same HMAC that
keeps a stranger off the multicast group keeps a hostile server out of the peer
list — and cannot attribute, since entries are keyed by `sha256(gid)` and the
group id now only exists inside the sealed part.

That makes the rendezvous **untrusted by construction**, and that is the point.
The promise made to users is that a group needs no central service; a phone book
that cannot read, forge or route anything keeps that promise, where a server that
assigns work would not. A hostile or broken rendezvous can waste a member's time
— it cannot join the group, see a prompt, or move a job.

What it does not solve
----------------------
Reachability. A rendezvous tells you where a peer says it is; if that address is
behind a NAT nobody can dial, the answer is useless and the group still needs a
relay. `relays` in the ticket is still just a field.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import logging
import os
import time
from hashlib import sha256
from typing import Any

import httpx
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from worker_agent.p2p.beacon import (
    MAX_SKEW,
    Peer,
    decode,
    encode,
)

logger = logging.getLogger("worker-agent.p2p.rendezvous")

# HTTP costs more than a multicast packet, so announce far less often than the
# beacon's 5s. Members are long-lived; a minute of staleness is not a problem a
# faster loop is worth solving.
ANNOUNCE_INTERVAL = 30.0
PEER_TTL = ANNOUNCE_INTERVAL * 3 + 5.0

# What a server keeps. Long enough that a member announcing on schedule is never
# dropped, short enough that a machine switched off in the night is gone by
# morning rather than sending everyone to an address that stopped answering.
SERVER_TTL = 180.0

# One group cannot fill a server's memory with an unbounded member list, and one
# server cannot be turned into a database by announcing millions of groups.
MAX_PER_TOPIC = 64
MAX_TOPICS = 4096

_T_HTTP = 10.0


# Envelope marker. Versioned separately from the beacon's NALB1 because the two
# can change independently: this one wraps, that one is wrapped.
SEAL_MAGIC = "NALR1"
_SEAL_INFO = b"nal-group-rendezvous-v1"
_NONCE = 12


def _seal_key(psk: bytes) -> bytes:
    """A key for the envelope, separate from anything else the PSK is used for.

    The PSK is also the HKDF salt in the session handshake and the HMAC key for
    beacon frames. Using it directly as a cipher key as well would tie three
    unrelated jobs to one secret; a distinct `info` string keeps them apart for
    the price of one hash.
    """
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_SEAL_INFO).derive(psk)


def slot_for(psk: bytes, node_id: str) -> str:
    """A stable, opaque name for one member's entry on a server.

    Needed because the ciphertext cannot be it: the nonce is fresh every round,
    so keying on the envelope would file a brand-new entry every 30 seconds and
    one laptop would occupy every slot the group has. Keying on the node id in
    clear would hand the server a membership list. An HMAC of it under the PSK
    is stable for the member, meaningless to the server, and unforgeable by
    anyone outside the group.
    """
    return base64.urlsafe_b64encode(
        hmac.new(psk, node_id.encode("utf-8"), sha256).digest()[:16]
    ).decode().rstrip("=")


def seal(frame: bytes, psk: bytes, node_id: str) -> str:
    """Wrap a beacon frame so only the group can read it."""
    nonce = os.urandom(_NONCE)
    ct = AESGCM(_seal_key(psk)).encrypt(nonce, frame, None)
    body = base64.urlsafe_b64encode(nonce + ct).decode().rstrip("=")
    return f"{SEAL_MAGIC}.{slot_for(psk, node_id)}.{body}"


def unseal(envelope: str, psk: bytes) -> bytes | None:
    """The frame inside, or None for anything we cannot open.

    Never raises. This is fed by whatever a server chose to hand back, which
    includes other groups' envelopes and outright junk, and neither is an event
    worth a traceback.
    """
    parts = envelope.split(".")
    if len(parts) != 3 or parts[0] != SEAL_MAGIC:
        return None
    try:
        raw = base64.urlsafe_b64decode(parts[2] + "=" * (-len(parts[2]) % 4))
    except Exception:  # noqa: BLE001
        return None
    if len(raw) <= _NONCE:
        return None
    try:
        return AESGCM(_seal_key(psk)).decrypt(raw[:_NONCE], raw[_NONCE:], None)
    except (InvalidTag, ValueError):
        return None


def topic(gid: str) -> str:
    """The key a group is stored under.

    Hashed rather than the group id itself. The id is a public key, so this is
    not secrecy against someone who already has it — it means an operator running
    a rendezvous holds no list of the groups using it. That only holds because
    the id is inside the sealed envelope too; with a plaintext frame the server
    could simply read it back out and the hashing would be decoration.
    """
    return sha256(gid.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------


class Rendezvous:
    """Discovery over one or more rendezvous servers.

    Interchangeable with `Beacon`: same `start / peers / wait_for_peer / stop`,
    so `GroupTransport` neither knows nor cares which one found a peer.
    """

    def __init__(
        self,
        gid: str,
        psk: bytes,
        nodes: list[str],
        *,
        node_id: str = "",
        endpoint: str = "",
        relays: list[str] | None = None,
        static_peers: list[str] | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        if not nodes:
            raise ValueError("a rendezvous needs at least one server address")
        self.gid = gid
        self.psk = psk
        self.node_id = node_id or f"node-{gid[:8]}"
        self.endpoint = endpoint
        # Relay addresses for this node, when it has any. They travel HERE and
        # nowhere else: the multicast frame is signed but not encrypted, and a
        # LAN peer is directly reachable by definition, so putting a slot on
        # the wire in the clear would hand a squatter a target for nothing.
        # This envelope is sealed, so a slot inside it is only readable by
        # members.
        self.relays = list(relays or [])
        self.nodes = [n if "://" in n else f"https://{n}" for n in nodes]
        self.topic = topic(gid)
        self._client = client or httpx.AsyncClient(timeout=_T_HTTP)
        self._owns_client = client is None
        self._peers: dict[str, Peer] = {}
        self._static = [p if "://" in p else f"http://{p}" for p in (static_peers or [])]
        self._new_peer = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # -- the same surface Beacon offers ------------------------------------
    def peers(self) -> list[Peer]:
        now = time.monotonic()
        fresh = [p for p in self._peers.values() if now - p.last_seen <= PEER_TTL]
        return [
            Peer(node_id=f"static-{i}", endpoint=e, last_seen=now, static=True)
            for i, e in enumerate(self._static)
        ] + fresh

    async def wait_for_peer(self, timeout: float) -> bool:
        if self.peers():
            return True
        self._new_peer.clear()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._new_peer.wait(), timeout)
        return bool(self.peers())

    async def start(self) -> bool:
        """Returns whether any server accepted us.

        False is not fatal — static peers still work — but it is the difference
        between "nobody is holding work" and "we never told anyone we are here",
        and a caller that cannot tell those apart reports the wrong thing.
        """
        if self._task is not None:
            return True
        reached = await self._round()
        self._task = asyncio.create_task(self._loop())
        return reached

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._owns_client:
            await self._client.aclose()

    # -- internals ---------------------------------------------------------
    def _frame(self) -> bytes:
        # `ep` carries a full host:port here, unlike the multicast case where
        # only the port is used and the host comes from the packet's source
        # address. Across the internet there is no such relationship to lean on:
        # the source address a server observes is a NAT's, not the member's.
        return encode(
            {
                "gid": self.gid,
                "nid": self.node_id,
                "ep": self.endpoint,
                # Additive: a member running an older build reads `ep` and gets
                # the direct address, which is the right answer for a peer it
                # can reach directly anyway.
                "eps": [self.endpoint, *self.relays] if self.endpoint else self.relays,
                "t": time.time(),
            },
            self.psk,
        )

    async def _round(self) -> bool:
        reached = False
        frame = self._frame() if self.endpoint else None
        for node in self.nodes:
            url = f"{node.rstrip('/')}/r/{self.topic}"
            try:
                if frame is not None:
                    r = await self._client.post(
                        url,
                        content=seal(frame, self.psk, self.node_id).encode("ascii"),
                        headers={"content-type": "text/plain"},
                    )
                    r.raise_for_status()
                    reached = True
                got = await self._client.get(url)
                got.raise_for_status()
                self._absorb(got.json(), node)
                reached = True
            except Exception as exc:  # noqa: BLE001 - one bad server is not an outage
                logger.debug("rendezvous %s unusable: %s", node, exc)
        return reached

    def _absorb(self, body: Any, node: str) -> None:
        entries = body.get("peers") if isinstance(body, dict) else None
        if not isinstance(entries, list):
            return
        for raw in entries[:MAX_PER_TOPIC]:
            if not isinstance(raw, str):
                continue
            # Opened, then verified, both with OUR psk. Anything a hostile
            # server injected, and any other group's envelope that ended up
            # under this topic, dies at one of the two steps.
            frame_in = unseal(raw, self.psk)
            if frame_in is None:
                continue
            payload = decode(frame_in, self.psk)
            if payload is None or payload.get("gid") != self.gid:
                continue
            nid, ep = payload.get("nid"), payload.get("ep")
            if not isinstance(nid, str) or not isinstance(ep, str) or not ep:
                continue
            if nid == self.node_id:
                continue
            offered = payload.get("eps")
            raw_addresses = (
                [str(a) for a in offered if isinstance(a, str) and a]
                if isinstance(offered, list) and offered
                else [ep]
            )
            # A bare host:port is a direct address and gets a scheme; anything
            # already carrying a scheme and a path is a relay prefix and is
            # taken verbatim, because its path is what identifies the slot.
            resolved_all = tuple(
                a if "://" in a else f"http://{a}" for a in raw_addresses[:8]
            )
            resolved = resolved_all[0]
            known = self._peers.get(nid)
            self._peers[nid] = Peer(
                node_id=nid,
                endpoint=resolved,
                last_seen=time.monotonic(),
                endpoints=resolved_all,
            )
            if known is None:
                logger.info("Group peer via %s: %s at %s", node, nid[:12], resolved)
                self._new_peer.set()

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(ANNOUNCE_INTERVAL)
            try:
                await self._round()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - discovery must not die
                logger.debug("rendezvous round failed: %s", exc)


class Both:
    """LAN and rendezvous at once, presented as one discovery.

    Not an optimisation. A group typically has some machines on one wire and
    some elsewhere, and making the user choose a profile per machine would be
    asking them to model their own network. Multicast answers in milliseconds
    when it works, so the local half is never slowed down by the remote one.
    """

    def __init__(self, lan: Any, remote: Any):
        self._lan = lan
        self._remote = remote

    def peers(self) -> list[Peer]:
        seen: dict[str, Peer] = {}
        # LAN first: a peer reachable both ways should be reached directly.
        for p in list(self._lan.peers()) + list(self._remote.peers()):
            seen.setdefault(p.node_id, p)
        return list(seen.values())

    async def wait_for_peer(self, timeout: float) -> bool:
        done, pending = await asyncio.wait(
            [
                asyncio.create_task(self._lan.wait_for_peer(timeout)),
                asyncio.create_task(self._remote.wait_for_peer(timeout)),
            ],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
        return bool(self.peers()) or any(t.result() for t in done if not t.cancelled())

    async def start(self) -> bool:
        lan_ok = await self._lan.start()
        remote_ok = await self._remote.start()
        return bool(lan_ok or remote_ok)

    async def stop(self) -> None:
        for d in (self._lan, self._remote):
            with contextlib.suppress(Exception):
                await d.stop()


# ---------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------


def build_app(*, ttl: float = SERVER_TTL) -> Any:
    """A rendezvous server. Anyone can run one; that is the `custom` profile.

    It holds a dict of topic -> frames with a TTL and serves two routes. There
    is no database on purpose: everything here is re-announced every 30s by its
    owner, so persistence would only preserve stale addresses across a restart.
    """
    # fastapi is imported at module level, exactly as `node.py` does it. It is
    # not stylistic: with `from __future__ import annotations` every annotation
    # is a string, and FastAPI resolves them against the function's module
    # globals. A function-local `Request` import is invisible there, so the
    # request parameter was silently treated as a QUERY parameter and every
    # announce came back 422.
    app = FastAPI(title="NAL group rendezvous", docs_url=None, redoc_url=None)
    store: dict[str, dict[str, tuple[str, float]]] = {}

    def _sweep() -> None:
        # Expire first, THEN drop the topics that expiring emptied. The other
        # order leaves every abandoned topic occupying a slot until some later
        # call happens to look at it again, which is how MAX_TOPICS fills up
        # with groups that stopped existing.
        now = time.monotonic()
        for entries in store.values():
            for k in [k for k, (_f, ts) in entries.items() if now - ts > ttl]:
                entries.pop(k, None)
        for t in [t for t, e in store.items() if not e]:
            store.pop(t, None)

    @app.get("/health")
    async def health() -> Response:
        # Says nothing about who is using it: a count would let anyone watch a
        # group's size, and the operator has the process for real diagnostics.
        return JSONResponse({"ok": True, "service": "nal-group-rendezvous"})

    @app.post("/r/{topic_id}")
    async def announce(topic_id: str, request: Request) -> Response:
        if len(topic_id) != 64 or not all(c in "0123456789abcdef" for c in topic_id):
            return JSONResponse({"error": "bad topic"}, status_code=400)
        raw = (await request.body())[:4096]
        try:
            frame = raw.decode("ascii")
        except UnicodeDecodeError:
            return JSONResponse({"error": "bad frame"}, status_code=400)

        # The server cannot open the envelope, let alone verify what is inside
        # -- it has no PSK, and giving it one would make it a member. What it
        # can do is refuse anything not shaped like an envelope, which is enough
        # to keep it from being used as a general-purpose pastebin.
        parts = frame.split(".")
        if len(parts) != 3 or parts[0] != SEAL_MAGIC or not 8 <= len(parts[1]) <= 64:
            return JSONResponse({"error": "bad frame"}, status_code=400)

        _sweep()
        if topic_id not in store and len(store) >= MAX_TOPICS:
            return JSONResponse({"error": "busy"}, status_code=503)
        entries = store.setdefault(topic_id, {})
        # Keyed by the slot the member chose: an HMAC of its node id under a
        # key the server does not have. Stable across that member's rounds, so
        # re-announcing replaces rather than accumulates, and meaningless to
        # whoever is holding it. The ciphertext could not serve as the key --
        # the nonce is fresh every round, so one laptop would file a new entry
        # every 30 seconds until it owned every slot the group has.
        if parts[1] not in entries and len(entries) >= MAX_PER_TOPIC:
            return JSONResponse({"error": "topic full"}, status_code=503)
        entries[parts[1]] = (frame, time.monotonic())
        return JSONResponse({"ok": True, "ttl": ttl})

    @app.get("/r/{topic_id}")
    async def lookup(topic_id: str) -> Response:
        _sweep()
        entries = store.get(topic_id, {})
        return JSONResponse({"peers": [f for f, _ts in entries.values()]})

    return app


__all__ = [
    "ANNOUNCE_INTERVAL",
    "SEAL_MAGIC",
    "MAX_SKEW",
    "PEER_TTL",
    "SERVER_TTL",
    "Both",
    "Rendezvous",
    "build_app",
    "seal",
    "slot_for",
    "topic",
    "unseal",
]
