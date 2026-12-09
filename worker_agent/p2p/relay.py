"""A relay for group members who cannot reach each other directly.

## The problem it solves

Everything else in `p2p/` assumes a member can open a TCP connection to the
machine holding the queue. On a studio LAN that is true. Between two people on
ordinary home routers it is false, and no amount of discovery fixes it: the
rendezvous can tell you exactly where a peer is and you still cannot get there.
That is a product-level "does not work", not a documentation gap.

`doctor.py` should still recommend a port forward first — direct beats relay on
latency and leaks nothing to a third party. This is for the case where that is
not available.

## The central design decision: no destinations

**This relay has no concept of a destination.** It knows opaque *slots*, and it
moves bytes between the one node side and the N client sides of the same slot.
There is no hostname, no port, no URL and no CONNECT anywhere in its input.

That is the whole answer to "what stops it becoming an open proxy". Not a
blocklist, not a rate limit, not a heuristic: there is no configuration under
which it forwards anything anywhere else, because nothing in the protocol names
a where. A slot exists only while a node is holding a tunnel open for it.

## What it can and cannot see

It carries every byte, so it sees sizes, counts and timing, and it sees the IP
addresses at both ends. It cannot read or forge a single RPC — those are
AES-GCM under a key derived from an ephemeral DH salted with the group PSK,
which it does not have. It cannot read an artifact — the body is sealed under
`HKDF(psk, salt=token)`, and it holds the token and the ciphertext but never
the key. Since `wire.py` version 2 it cannot learn which group a slot belongs
to: the `gid` is inside the sealed hello, and a node volunteers nothing else
that names its group. That last clause was false for one commit — the bind
frame carried `sha256(gid)`, which is *also the rendezvous topic*, so one
operator running both services could join the two views up. Nothing may go in
a bind frame that a group's own members could recognise.

It can drop, delay, reorder and refuse. None of that is fatal — a client that
cannot get through a relay falls through to the next endpoint.

## What it cannot verify, said out loud

The relay cannot check that whoever binds a slot is entitled to it, because
checking would mean holding a group secret, which is precisely what makes it
non-attributing. Binding is first-writer-wins while a tunnel is live.

**A slot is not a secret**, and pretending otherwise would be the wrong
mitigation: it appears in the clear in every relayed URL, so it is in every
`upload_url` and `result_url`, in `job.result` on disk, and in the output of
`group status`. A member who has since been revoked still knows it. What
bounds squatting is therefore not obscurity but time: `IDLE_DEADLINE` reaps a
tunnel that has gone quiet, so a squatter must hold a live socket for as long
as it wants to deny the slot, and a legitimate node locked out by a *zombie*
of its own previous connection gets back in within a minute rather than
waiting out the kernel's TCP keepalive — which on Linux is 2h11m, and which is
how long that lockout used to last.

A squatter still gains nothing but denial: it cannot produce a `confirm`, so
every handshake through it fails and the client moves on. Inventing an identity
check here would cost the property that makes this safe to run for other
people's groups.

## Who runs one

Anybody. `python -m worker_agent group relay` on the studio's always-on box is
the intended deployment, and a group points at it with
`--discovery custom --relay https://host:47903`. A relay carries every byte of
every render, which is real bandwidth that somebody pays for — so this ships
with no NAL default. If one ever exists its caps must be published, and it must
stay optional.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import logging
import re
import secrets
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger("worker-agent.p2p.relay")

DEFAULT_PORT = 47903

# Frame types on the node<->relay tunnel. One byte, then a uint32 stream id
# allocated by the relay -- nodes never allocate, so two clients arriving at
# once cannot collide.
BIND, BOUND = 0x11, 0x12
OPEN, DATA, END, HEAD, RESET, WINDOW, PING = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x10

_HEADER = 5  # type + stream id
MAX_FRAME = 64 * 1024
# Per-stream credit, enforced on the node side (`relay_client._Credit`) and
# replenished from here as the client consumes. Not optional, and not
# decorative: without it a 4 GB artifact either sits in this process's memory
# or head-of-line-blocks every RPC sharing the tunnel -- one slow reader
# filling `_Stream.inbox` stops `_pump_tunnel`, and then nobody else on that
# slot gets so much as a HEAD until they time out.
WINDOW_INITIAL = 4 * 1024 * 1024
# WINDOW_INITIAL/MAX_FRAME **plus one**, so that a node which honours its credit
# and frames at MAX_FRAME cannot fill this -- which is what the rest of the
# design assumes and what `_pump_tunnel`'s QueueFull branch is written against.
#
# Without the `+ 1` the bound was off by exactly one frame, in the direction
# that matters: `relay_client._Credit` is spent on DATA frames only, and the END
# that closes the body takes an inbox slot without taking credit. A body of
# exactly WINDOW_INITIAL bytes is INBOX_FRAMES puts, and its END is one more.
#
# The framing clause is load-bearing and used to be missing, which made the
# sentence say something it does not prove. Credit is denominated in BYTES and
# this queue in FRAMES, so credit alone bounds the queue only if frames have a
# minimum size -- and the protocol gives them none. A peer sending one-byte
# DATA frames spends sixty-five bytes of a four-megabyte window and fills this,
# entirely "within its credit".
#
# That is fine against a hostile node, which `_pump_tunnel` resets and should.
# It is NOT fine as a description, because the honest node is honest for a
# reason that lives in another file: `relay_client._serve` reads its upstream
# through `resp.aiter_bytes(MAX_FRAME)`, and httpx's chunker emits full
# MAX_FRAME blocks with only the last one short. Change that call to hand
# through whatever the socket produced and a legitimate small-chunk response --
# an SSE stream, a slow generator -- overruns a queue its credit says it is
# entitled to fill, and gets reset. `test_the_node_frames_at_MAX_FRAME` pins
# the framing this constant is sized against.
INBOX_FRAMES = WINDOW_INITIAL // MAX_FRAME + 1
MAX_STREAMS = 32
# A control body is a few hundred bytes, and this is enforced as the body
# streams past rather than after it has all arrived. The blob routes are
# larger and bounded by `max_bytes_per_slot` and by the node.
MAX_CONTROL_BODY = 1 << 20
# h11 forbids a body after either of these, and enforces it while writing the
# response -- past the point `_carry` can still return an error. See `_carry`.
_BODYLESS_STATUSES = frozenset({204, 304})
_CONTROL = ("g/hello", "g/rpc", "g/health")
# A BIND frame is a few hundred bytes. uvicorn's own ws_max_size is 16 MiB and
# would otherwise let an unauthenticated connection hand that much to
# json.loads before anything has been checked.
MAX_BIND = 4096
# The node pings every KEEPALIVE seconds (`relay_client.KEEPALIVE`), so silence
# for three times that is a tunnel whose far end is gone in a way TCP has not
# noticed -- a suspended laptop, an expired NAT mapping, a pulled cable. Those
# are the normal cases for the machines this feature exists for.
KEEPALIVE = 20.0
IDLE_DEADLINE = 60.0
# And the same deadline one level down, on a single stream rather than on the
# tunnel. `IDLE_DEADLINE` cannot stand in for it: it bounds silence on the
# SOCKET: `_pump_tunnel`'s `wait_for(receive_bytes, IDLE_DEADLINE)` is restarted
# by the loop on every frame, and a `PING` `continue`s before anything looks at
# a stream -- so a node that PINGs every KEEPALIVE seconds keeps its tunnel
# genuinely alive while every stream on it waits for a body that never starts.
#
# That is the exact hole `relay_client.CREDIT_IDLE_DEADLINE` closed on the
# other side of the wire, and closing one end while calling it "the only
# unbounded wait left" is how a symmetric protocol ends up defended in one
# direction. Here the untrusted party is the NODE: it answers OPEN, answers
# HEAD -- which satisfies `_carry`'s 120s head guard and hands off -- and then
# sends no DATA and no END. `_drain` parks on `inbox.get()` holding a stream
# slot, an ASGI task and a TCP socket, released by nothing. `MAX_TUNNELS *
# MAX_STREAMS` is 16384 of those, and binding a slot needs no credential
# unless a token is set.
#
# Idle time between frames, not total: the relay only reads what the node has
# already been granted credit to send, so a slow CLIENT stalls `yield chunk`
# rather than this. Silence here means the node stopped producing. Matched to
# the node's own credit deadline so neither side reaps a transfer the other
# still considers live.
STREAM_IDLE_DEADLINE = 300.0
# And silence is not the only way to hold a stream for free.
#
# `STREAM_IDLE_DEADLINE` on its own is refreshed by ANY frame, including a
# one-byte DATA -- which is the same shape as the `IDLE_DEADLINE` bypass it was
# written to supplement, reproduced one level down. Costed: 512 tunnels x 32
# streams, each answered with a HEAD and then one 1-byte DATA every 299s, is
# ~55 bytes/second to hold 16384 stream slots, ASGI tasks and client sockets
# indefinitely. `max_bytes_per_slot` is off by default and would take decades at
# that rate anyway.
#
# So progress, not silence: over each deadline window a stream must deliver at
# least one frame's worth of bytes, or it is reaped. That is 218 bytes/second,
# which no real transfer is below -- a 4 MB artifact over a 256 kbit/s uplink
# moves 64 KiB in two seconds -- and it multiplies the attacker's cost by
# MAX_FRAME: ~3.5 MB/s for the same 16384 slots, sustained, from one host.
#
# (Both of those numbers used to be stated as 3.5 kB/s and 3.5 MB/s, 64x apart
# in the same paragraph, which is arithmetic nobody had done: one 1-byte frame
# per 299 seconds across 16384 streams is 55 B/s, not 3.5 kB/s. A cost claim
# that is wrong by 64x is the kind of thing that gets quoted in the next
# review as a reason not to look further.)
#
# And it is a bandwidth argument, which is the WRONG CURRENCY for the attack
# that matters. See `MAX_INFLIGHT_BYTES`: an attacker who controls both ends
# does not stall the node at all -- it stalls the CLIENT, and then every stream
# is making full progress by this rule while `_drain` parks on `yield chunk`
# and the inbox fills to the window. The floor below is still worth having; it
# is simply not the bound on memory it reads as.
#
# Deliberately not a total lifetime cap. The blobs here go to MAX_BLOB_BYTES,
# and any absolute ceiling either cuts an honest slow download or is so large it
# stops being a bound.
STREAM_MIN_PROGRESS_BYTES = MAX_FRAME
# The aggregate the per-stream window cannot see.
#
# `WINDOW_INITIAL` bounds ONE stream's unacknowledged bytes at 4 MiB, and
# `INBOX_FRAMES` is sized so a node honouring its credit cannot exceed it. Both
# are per stream. `MAX_TUNNELS * MAX_STREAMS` is 16384 streams, so every one of
# them can sit at its window simultaneously, every one of them legitimately:
# 16384 streams at a 4 MiB credit window is 64 GiB of resident body in this
# process (65 x 64 KiB is the QUEUE ceiling; the 65th frame is the END and
# carries no payload, so the credit window is the tighter of the two), and
# nothing in the file added those numbers up.
#
# Reaching it needs no misbehaviour a per-stream rule can name. An attacker
# binds slots, requests a large blob down each one, and simply does not READ:
# `_drain` blocks in `yield chunk`, the node keeps sending inside its credit,
# and `STREAM_MIN_PROGRESS_BYTES` is satisfied on every window because the node
# IS making progress. The stall is on the client side, which is the side no
# deadline here watches -- deliberately, because a slow client is ordinary.
#
# TWO numbers, because one global ceiling denies the wrong tenant.
#
# The first edition of this was a single 256 MiB budget shared by every tunnel,
# with a comment promising that an overrun "resets the offending stream". The
# credit protocol makes that promise impossible to keep. `_drain` sends its
# WINDOW frame only after `yield chunk` returns, so a stalled client parks
# `_drain`, no credit goes back, the node's `_Credit.spend` blocks, and the
# node STOPS SENDING for that sid. A stream sitting on its full window
# therefore never reaches `take` again. The stream that does reach it -- and is
# therefore the one reset -- is by construction a stream that is BELOW its
# window: a new request, or one whose client is reading normally.
#
# So the budget refused exactly the honest traffic and never touched the
# hoarder. Two tunnels of 32 stalled readers each is 64 x 4 MiB = 256 MiB held
# indefinitely (the "KNOWN OPEN" the node's own module docstring already
# names), after which every other group's next DATA frame is refused and its
# stream reset with a 502 blaming its own node. Before the budget existed the
# same denial cost 64 GiB. Adding it divided the attacker's cost by 256.
#
# `TUNNEL_INFLIGHT_RESERVED` is what a tunnel can always have, whatever every
# other tunnel is doing. One full window, so a single transfer per slot is
# never at anyone else's mercy. `MAX_INFLIGHT_BYTES` is the surplus above the
# reservations, drawn first-come and refunded first, so a tunnel that has
# hoarded falls back to its reservation as its client reads.
#
# The honest aggregate is `MAX_TUNNELS * TUNNEL_INFLIGHT_RESERVED +
# MAX_INFLIGHT_BYTES` = 2 GiB + 256 MiB, not 256 MiB. Stated here because the
# previous number was quoted in review as the bound and it was not one.
TUNNEL_INFLIGHT_RESERVED = WINDOW_INITIAL
MAX_INFLIGHT_BYTES = 256 * 1024 * 1024
# One socket each, so this is a much scarcer resource than the rendezvous'
# dict entries. `/t` is open to anyone unless a token is set.
MAX_TUNNELS = 512

# The complete set of paths this relay will carry, and the methods each accepts.
# Four shapes, one anonymous destination -- see the module docstring.
_ALLOWED: dict[str, set[str]] = {
    r"g/hello": {"POST"},
    r"g/rpc": {"POST"},
    r"g/health": {"GET"},
    r"g/blob/[A-Za-z0-9_-]{1,128}": {"PUT", "GET"},
}
# `\Z`, not `$`: `$` also matches before a trailing newline, so a path of
# `g/health\n` passed the allowlist.
_ALLOWED_RE = [(re.compile(rf"\A{p}\Z"), methods) for p, methods in _ALLOWED.items()]
# Everything else is dropped. No cookies, no authorization headers, no Host
# games -- a relayed request carries only what a body needs to be understood.
_HEADERS_KEPT = {"content-type", "content-length"}
# What survives on the way BACK, which is a shorter list than the way out, and
# has to be: a response header is handed to h11, and h11 raises on anything it
# dislikes at a point where this process can no longer catch it. See `_carry`.
#
# `content-length` is gone from this direction on purpose. The relay re-frames
# the body into its own DATA frames and has no way to check the node's declared
# length against what it actually carries, so forwarding it buys nothing and a
# mismatch desynchronises the response mid-stream. Without it Starlette frames
# the reply chunked, which cannot disagree with itself.
_RESPONSE_HEADERS_KEPT = frozenset({"content-type"})
# h11's `field_value`: a value must begin and end with a visible character and
# may contain spaces and tabs in between (`h11/_abnf.py`, applied with
# `fullmatch`). A leading space, a trailing space, a vertical tab or a form feed
# is refused -- none of which the CR/LF/NUL blocklist that stood here caught.
# Restricted further to printable ASCII, because Starlette encodes header values
# as latin-1 and a Cyrillic content-type would raise `UnicodeEncodeError` inside
# the response constructor instead.
_SAFE_HEADER_VALUE = re.compile(r"\A[\x21-\x7e](?:[\x20-\x7e\t]*[\x21-\x7e])?\Z")
_SLOT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _allowed(method: str, path: str) -> bool:
    for pattern, methods in _ALLOWED_RE:
        if pattern.match(path):
            return method.upper() in methods
    return False


def pack(kind: int, stream: int, payload: bytes = b"") -> bytes:
    return struct.pack(">BI", kind, stream) + payload


def unpack(frame: bytes) -> tuple[int, int, bytes]:
    if len(frame) < _HEADER:
        raise ValueError("short frame")
    kind, stream = struct.unpack(">BI", frame[:_HEADER])
    return kind, stream, frame[_HEADER:]


# The two ways a body can stop, told apart.
#
# Both used to be `None`. `_drain` read that as "the node said END", set
# `delivered = True` and returned -- so a RESET, a dead tunnel, a window overrun
# and a byte-cap cut all produced a 200 with a valid chunked terminator, because
# `content-length` is deliberately stripped upstream. The client could not
# distinguish a truncated artifact from a complete one at the HTTP layer, and
# the symptom that reached the user was a `blobcrypt` corruption error on a
# transfer that had simply been cut.
#
# `_END` still means the node finished. `_ABORT` means it did not, and `_drain`
# raises on it so uvicorn tears the connection down without a terminator, which
# is what every HTTP client already knows how to report.
_END = None
_ABORT = object()


class _InflightPool:
    """The surplus above every tunnel's reservation, shared first-come.

    Separate object rather than a number on the relay so a tunnel can hold a
    reference to it and hand bytes back from a teardown that no longer has the
    relay in scope.
    """

    def __init__(self, limit: int = MAX_INFLIGHT_BYTES):
        self.limit = limit
        self.used = 0

    def take(self, size: int) -> bool:
        if self.used + size > self.limit:
            return False
        self.used += size
        return True

    def give(self, size: int) -> None:
        # Clamped rather than asserted: refunds run in `finally` blocks and on
        # teardown paths, and a bookkeeping slip there must cost a slightly
        # tight budget, never an exception that skips the rest of the teardown.
        self.used = max(0, self.used - size)


class _Inflight:
    """One tunnel's share of resident body bytes: a reservation, then the pool.

    Not a semaphore. Refusing has to be non-blocking: blocking `_pump_tunnel`
    is the head-of-line stall the credit window exists to prevent, and one
    stream could then stop every other request on its slot. So `take` answers
    False and the caller drops that one stream.

    The reservation is the part that makes the refusal land on the right
    tenant. Up to `reserved` bytes this tunnel cannot be refused by anything
    another tunnel is doing; above it, it competes. A tunnel full of stalled
    readers therefore exhausts the pool and then refuses ITSELF, while every
    other slot keeps its window. See `TUNNEL_INFLIGHT_RESERVED`.
    """

    def __init__(
        self,
        pool: _InflightPool | None = None,
        reserved: int = TUNNEL_INFLIGHT_RESERVED,
    ):
        self.pool = pool if pool is not None else _InflightPool()
        self.reserved = reserved
        self.used = 0
        # How much of `used` came from the shared pool rather than from the
        # reservation. Tracked so refunds can return pool bytes FIRST: a tunnel
        # draining back to its reservation releases the contended resource as
        # early as possible.
        self.from_pool = 0

    @property
    def own(self) -> int:
        """Bytes charged against this tunnel's own reservation."""
        return self.used - self.from_pool

    def take(self, size: int) -> bool:
        room = self.reserved - self.own
        if size <= room:
            self.used += size
            return True
        need = size - max(0, room)
        if not self.pool.take(need):
            return False
        self.used += size
        self.from_pool += need
        return True

    def give(self, size: int) -> None:
        size = min(max(0, size), self.used)
        self.used -= size
        back = min(size, self.from_pool)
        if back:
            self.from_pool -= back
            self.pool.give(back)


class _StreamAborted(Exception):
    """Raised out of `_drain` when a body stops without an END.

    Its own type so it can be re-raised past `_drain`'s broad "a broken client
    is not an error here" handler, which is correct for a client that hung up
    and exactly wrong for a body that was cut: swallowing it there finishes the
    response cleanly and the client sees a short 200.
    """


@dataclass
class _Stream:
    """One in-flight request being carried between a client and a node."""

    inbox: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=INBOX_FRAMES))
    head: asyncio.Future = field(default_factory=asyncio.Future)
    # The chunk `_drain` has taken off the queue and is holding across its
    # `yield`. Refunding before the yield -- which is what the previous edition
    # did, for the good reason that Starlette may never resume the generator --
    # made the budget read zero while that byte range was still held by the
    # generator frame, by Starlette's `stream_response` local and by uvicorn's
    # write buffer. One MAX_FRAME per live stream; at this file's own stated
    # ceiling of MAX_TUNNELS * MAX_STREAMS that is 1 GiB uncounted against a
    # 256 MiB budget, and an attacker who lets each of 16384 streams receive
    # exactly one frame and then stalls holds it all while the counter says
    # empty. Refunded after the yield now, with this field so the abandoned
    # case is still returned -- by `close_stream`, which every exit runs.
    in_hand: int = 0
    # No `gone` flag. There was one, written in `close_stream` and in the
    # tunnel teardown and read by nothing -- `tunnel.streams` pops the entry in
    # both places, so the only reference left is a local in a coroutine that is
    # already unwinding, and "is this stream dead" is answered by the pop.
    # A field that records a fact nobody consults reads as a guard on review.


@dataclass
class _Tunnel:
    """A node's live connection, and the streams running over it."""

    slot: str
    ws: WebSocket
    streams: dict[int, _Stream] = field(default_factory=dict)
    next_stream: int = 1
    bytes_carried: int = 0
    # Required, with a default that is a real budget rather than `None`. It was
    # `_Inflight | None = None`, so a `_Tunnel` built without one skipped every
    # refund in `close_stream` silently while `_serve_tunnel`'s teardown
    # refunded against the relay's -- two references to what is meant to be one
    # budget, and the divergence had no symptom.
    inflight: _Inflight = field(default_factory=_Inflight)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # No `last_heard`, no `bound_at`, no `base`. All three were assigned at
    # BIND, one of them re-assigned per frame, and none was ever read -- the
    # whole tree, tests included. (`base` looked used: it is in the BOUND frame
    # two lines below the constructor, built from the LOCAL of the same name.)
    # `last_heard` was worse than unused: the comment on
    # `STREAM_IDLE_DEADLINE` named it as the reason `IDLE_DEADLINE` cannot reap
    # a starving stream, which made a field with no behaviour the stated cause
    # of a real defect. The real reason is two lines in `_pump_tunnel`, and it
    # is written there.

    async def send(self, kind: int, stream: int, payload: bytes = b"") -> None:
        # One writer at a time: WebSocket frames must not interleave, and
        # several client requests share this socket by construction.
        #
        # The timeout is what stops a node that has stopped reading its socket
        # from wedging every other request on the slot: without it `_carry`
        # blocks here forever, upstream of its own 120s head guard, and the
        # only limit left is the caller's httpx timeout.
        async with self.lock:
            await asyncio.wait_for(self.ws.send_bytes(pack(kind, stream, payload)), timeout=30)

    def open_stream(self) -> tuple[int, _Stream]:
        if len(self.streams) >= MAX_STREAMS:
            raise RuntimeError("too many concurrent streams on this slot")
        sid = self.next_stream
        for _ in range(MAX_STREAMS + 1):
            self.next_stream = (self.next_stream + 1) % (2**32 - 1) or 1
            if sid not in self.streams:
                break
            sid = self.next_stream
        else:  # pragma: no cover - unreachable under the guard above
            # Not "needs 2**32 requests", which is what stood here and is a
            # different claim about a different mechanism. The counter wrapping
            # is not the reason: this loop tries MAX_STREAMS + 1 consecutive
            # ids, and the check at the top of the function guarantees at most
            # MAX_STREAMS - 1 are in use, so one of them is free by counting.
            raise RuntimeError("no free stream id")
        stream = _Stream()
        self.streams[sid] = stream
        return sid, stream

    def close_stream(self, sid: int, why: str = "") -> None:
        """Drop a stream, telling anyone waiting on its head WHY.

        `why` is not decoration. The waiter is `_carry`, and what it does with
        the head future decides what the client sees:

        * `set_exception(ConnectionError(...))` is caught by `_carry`'s
          `except Exception` and answered as a 502 naming the reason.
        * `cancel()` raises `CancelledError`, which is a `BaseException` and is
          therefore NOT caught there -- it leaves the handler as an unhandled
          error, so Starlette answers 500 with an empty body and the traceback
          goes in the log as though the relay had a bug.

        The RESET path already passed a reason; the two overrun paths called
        this bare and got the 500. Cancelling remains correct for the case
        there is nothing to say -- a tunnel teardown where the future is
        retrieved by nobody -- so it stays as the default.
        """
        stream = self.streams.pop(sid, None)
        if stream is not None:
            # Whatever this stream was still holding goes back, or the relay's
            # budget leaks on every reset and every hung-up client until it
            # refuses streams while holding nothing at all. Draining the queue
            # is also what lets the frames themselves be collected: the
            # `_Stream` is popped above, but a `_drain` task suspended on
            # `yield chunk` keeps its own reference for as long as it takes
            # Starlette to notice the client is gone.
            while True:
                try:
                    piece = stream.inbox.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if isinstance(piece, bytes):
                    self.inflight.give(len(piece))
            # And the chunk `_drain` is holding across its `yield`, which is
            # not in the queue and not yet handed to anyone. See `in_hand`.
            if stream.in_hand:
                self.inflight.give(stream.in_hand)
                stream.in_hand = 0
            if not stream.head.done():
                if why:
                    stream.head.set_exception(ConnectionError(why))
                else:
                    # Retrieved by nobody otherwise, which surfaces as "Future
                    # exception was never retrieved" at GC -- the only symptom a
                    # leaked stream used to have.
                    stream.head.cancel()


def parse_trusted_proxy(value: str) -> list[str]:
    """The `--trusted-proxy` list, or `ValueError` naming what is wrong with it.

    Validated rather than passed through, because uvicorn does not validate it
    and cannot fail on it. `_TrustedHosts` compares against `scope["client"][0]`
    -- always a numeric address for a TCP connection -- and quietly files
    anything that is not an IP under `trusted_literals`, where it can never
    match. So a hostname, a bracketed IPv6 (`[::1]`, the form an operator copies
    out of an nginx config), or a typo would switch `proxy_headers` ON while
    trusting nobody: the middleware loads, does nothing, and the CLI prints
    "Trusting X-Forwarded-For from <that> and nowhere else" -- an affirmative
    statement about a security identity, with no way for the operator to notice
    it is false.

    Addresses only -- no networks, and this refuses the CIDR it used to
    recommend. Uvicorn walks the header from the RIGHT and returns the first
    entry that is not trusted; if every entry is trusted it falls through to
    the leftmost, peer-supplied value. So a trusted range that can contain a
    MEMBER hands that member unlimited identities:

        --trusted-proxy 10.9.0.0/24, member at 10.9.0.50 sends
        `X-Forwarded-For: 1.2.3.4`, nginx appends -> `1.2.3.4, 10.9.0.50`.
        Rightmost is trusted, so it is skipped; `1.2.3.4` is returned. The
        member named itself, through the flag meant to stop exactly that.

    `0.0.0.0/0` is the same thing with nothing left out, and uvicorn's `*`
    check tests the literal `"*"` only, so the wildcard refusal below does not
    cover it. Measured through the middleware rather than reasoned about:
    trusting `0.0.0.0/0` and sending `1.2.3.4, 203.0.113.9` yields `1.2.3.4` on
    0.41.0 and 0.52.4.

    Which of the two failures a network gives you depends on the version, and
    that is its own reason to refuse them. Up to 0.30.2 the all-trusted
    fallback returns `None` rather than the leftmost entry, so there a trusted
    network is merely useless -- `scope["client"]` becomes `(None, 0)`, which
    `_peer_label` collapses to `relay-anon`. From 0.41 it is the leftmost, and
    that is the identity hole. An operator does not get to choose which.

    A range is also where the strict/non-strict question bit. `10.9.0.1/24` --
    the terminator's address written with its netmask, which is how people
    write these -- passes `ip_network(..., strict=False)` and is then filed by
    uvicorn under `trusted_literals`, because uvicorn parses it with
    `strict=True` and it raises. A numeric client is never compared against
    literals, so it matches NOTHING while `proxy_headers` is on: header trust
    enabled, nobody trusted, and the CLI printing "and nowhere else".

    Naming addresses one by one removes the RANGE version of that failure. It
    does not remove the failure, and the sentence here used to say it did.

    The invariant is "no trusted value may be one a MEMBER can connect from",
    and any address of THIS HOST -- `127.0.0.1` most obviously, but equally the
    LAN address the terminator connects from -- is such a value in the
    deployment this command documents: the relay serves plain HTTP with a
    terminator in front of it, the obvious place to run both is one always-on
    box, and a member process on that box reaches the terminator from an address
    of this host too. Its forwarded entry is then trusted and skipped, and the
    relay falls back to what the member wrote.

    That cannot be closed by validating the value, because from here the
    terminator and a co-resident member are the same address. What closes it is
    a deployment where the terminator reaches the relay from an address no
    member can use, and `warn_if_a_member_could_use_these` says so at every
    start when the configuration is not that. `_peer_label` handles the one
    per-request shape that is detectable.
    """
    entries = [p.strip() for p in value.split(",") if p.strip()]
    if "*" in entries:
        # Refused rather than warned about. `*` trusts the header from
        # anywhere, which is not a laxer version of naming a proxy -- it is the
        # absence of the check, spelled as though it were configuration.
        raise ValueError(
            "--trusted-proxy '*' would let any peer choose its own identity; "
            "name the terminator's address instead"
        )
    for entry in entries:
        if "/" in entry:
            raise ValueError(
                f"--trusted-proxy {entry!r} is a network, and a network is not "
                "safe here: if it can contain a MEMBER, that member's forwarded "
                "entry is trusted and skipped, and the relay falls back to the "
                "value the member itself supplied. List the terminator's "
                "addresses instead, comma-separated, e.g. 127.0.0.1 or "
                "10.9.0.1,10.9.0.2"
            )
        try:
            parsed = ipaddress.ip_address(entry)
        except ValueError:
            raise ValueError(
                f"--trusted-proxy {entry!r} is not an IP address. uvicorn "
                "compares it against the socket peer's numeric address, so a "
                "hostname or a bracketed IPv6 matches nothing and silently "
                "trusts no one while turning header trust on. Use the address "
                "the terminator connects FROM, e.g. 10.9.0.2"
            ) from None
        if parsed.is_unspecified:
            # `0.0.0.0` and `::` parse, and match no peer that ever connects.
            # An operator copying their own `--host 0.0.0.0` across is the way
            # this happens, and the result is the `10.9.0.1/24` failure in
            # address form: header trust on, nobody trusted, under a banner
            # saying "and nowhere else".
            raise ValueError(
                f"--trusted-proxy {entry!r} is a wildcard bind address, not an "
                "address anything connects from, so it matches no peer and "
                "trusts no one while turning header trust on. Name the address "
                "the terminator reaches this relay from"
            )
        if parsed.version == 6 and parsed.ipv4_mapped is not None:
            # uvicorn compares parsed objects, and `IPv4Address("127.0.0.1")`
            # is neither equal to nor hash-equal with
            # `IPv6Address("::ffff:127.0.0.1")`. Whichever form the socket
            # reports, the other never matches -- and which form that is
            # depends on whether the relay bound a dual-stack socket, which is
            # not something to discover in production.
            raise ValueError(
                f"--trusted-proxy {entry!r} is an IPv4-mapped IPv6 address. "
                "uvicorn compares address objects, and the mapped form never "
                "equals the plain one, so this matches only if the socket "
                f"happens to report the same form. Write it as "
                f"{parsed.ipv4_mapped} instead"
            )
    return entries


# The two-entry header the probe below sends, and the answer each selection
# rule gives for it. `6.6.6.6` is what a peer put there; `9.9.9.9` is what the
# terminator appended, which is the peer's real address.
_PROBE_XFF = b"6.6.6.6, 9.9.9.9"
_PROBE_TRUSTED = "127.0.0.1"
_PROBE_RIGHTMOST = "9.9.9.9"
_PROBE_LEFTMOST = "6.6.6.6"


def _this_hosts_own_addresses() -> set:
    """Every address that resolves to this machine, as parsed objects.

    Best-effort and deliberately so: it feeds a warning, never a refusal. A
    machine with an address this cannot see gets the old behaviour -- silence --
    which is what it had for every address before this existed.

    TWO sources, because the obvious one is not enough on the deployment this
    warning exists for. `getaddrinfo(gethostname())` is what most code reaches
    for, and on a Debian/Ubuntu box the distro `/etc/hosts` maps the hostname to
    `127.0.1.1` -- so the relay's own `10.9.0.2` is not in the answer, and
    `--trusted-proxy 10.9.0.2` on the machine that owns `10.9.0.2` went
    unwarned. That is precisely the co-residency case this function was added
    for, missed by the function added for it.

    The second source is a UDP socket `connect`ed to a documentation address.
    `connect` on a datagram socket sends nothing; it only asks the kernel to
    pick a route, and `getsockname()` then reports the source address it would
    use. That is the address a co-resident member's traffic to the terminator
    actually carries, which is the thing the warning is about.

    An earlier version also looped over `""` (i.e. `getaddrinfo(None, None)`).
    That call is required to fail -- POSIX says so and both glibc and Winsock
    agree -- so the iteration could contribute nothing and only ever emitted a
    debug line. Measured, not assumed: `gaierror [Errno 11001]`.
    """
    found = {ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            with contextlib.suppress(ValueError):
                found.add(ipaddress.ip_address(info[4][0]))
    except OSError as exc:
        logger.debug("could not resolve this host's own name: %s", exc)

    # TEST-NET-1 and the v6 documentation prefix: reserved, unroutable, and
    # never actually contacted.
    for family, probe in (
        (socket.AF_INET, "192.0.2.1"),
        (socket.AF_INET6, "2001:db8::1"),
    ):
        sock = None
        try:
            sock = socket.socket(family, socket.SOCK_DGRAM)
            sock.connect((probe, 1))
            with contextlib.suppress(ValueError):
                found.add(ipaddress.ip_address(sock.getsockname()[0]))
        except OSError as exc:
            # No route for that family is the ordinary answer on a host with no
            # IPv6, and says nothing is wrong.
            logger.debug("no source address for %s: %s", probe, exc)
        finally:
            if sock is not None:
                sock.close()
    return found


def warn_if_a_member_could_use_these(allow: list[str]) -> list[str]:
    """Say the part `parse_trusted_proxy` cannot enforce. Returns what it warned about.

    The invariant is "no trusted value may be one a MEMBER can connect from".
    A range is refusable because it obviously can contain one. An address on
    THIS host is not, because it is genuinely correct when the terminator is the
    only thing here that can reach the relay -- and it is exactly wrong in the
    deployment `group relay` documents: plain HTTP with a terminator in front,
    the obvious place for both being one always-on box, where a member process
    on that box also reaches the terminator from an address of this host. Its
    forwarded entry is then trusted, skipped, and the relay hands back whatever
    the member wrote.

    From here those two are the same address, so this warns rather than
    refuses. It is the honest half of a check that cannot be completed in
    process, and it fires every start rather than once, because the thing it
    describes is a property of the deployment and not of this run.

    **Loopback was not the special case it was written as.** The first version
    of this checked `is_loopback` only -- and the failure is not about loopback,
    it is about co-residency. Terminator and relay on one box at `10.9.0.2`, an
    operator setting `--trusted-proxy 10.9.0.2` because that is the address the
    terminator connects from, and a member process on the same box connecting to
    `10.9.0.2`: the kernel sources it from `10.9.0.2`, the terminator appends
    `10.9.0.2`, every entry is trusted, and the member named itself. Identical
    hole, no warning -- and the loopback warning's own advice ("prefer an
    address the terminator connects from") pointed straight at it.

    Link-local is the third spelling of the same thing and was equally silent.
    """
    parsed = {a: ipaddress.ip_address(a) for a in allow}
    mine = _this_hosts_own_addresses()

    # `or ip.is_loopback`, and dropping it was a real narrowing. `mine` is
    # seeded with 127.0.0.1 and ::1 only, and neither the resolver nor the UDP
    # probe returns any OTHER address in 127.0.0.0/8 -- so `--trusted-proxy
    # 127.0.0.2`, which is what an operator writes when several terminators bind
    # distinct loopback addresses, passed in silence. It is an address of this
    # host, which is the invariant stated above, and the predicate stopped
    # matching the sentence when the check was widened from loopback to
    # co-residency. Widening should have kept it.
    same_host = [a for a, ip in parsed.items() if ip in mine or ip.is_loopback]
    if same_host:
        logger.warning(
            "relay: %s belongs to THIS machine, so any process here that reaches the "
            "terminator can name itself -- the terminator appends the same address a "
            "co-resident member connects from, every entry is trusted, and the relay "
            "returns what the member wrote. Safe only if no group MEMBER runs on this "
            "host. Prefer an address that only the terminator has",
            ", ".join(same_host),
        )

    link_local = [
        a for a, ip in parsed.items() if ip.is_link_local and a not in same_host
    ]
    if link_local:
        logger.warning(
            "relay: %s is link-local, so it names whoever is on the same segment "
            "rather than one machine. Trusting it lets anything on that segment "
            "supply a forwarded entry the relay will believe",
            ", ".join(link_local),
        )

    return same_host + link_local


async def require_forwarded_for_support() -> None:
    """Refuse to trust `X-Forwarded-For` on a uvicorn that reads it wrong.

    A terminator configured the ordinary way APPENDS -- `proxy_set_header
    X-Forwarded-For $proxy_add_x_forwarded_for;` -- so the header arrives as
    `<whatever the peer sent>, <the real client>`. Taking the LEFTMOST entry
    hands the relay the peer-supplied value: unlimited identity minting, the
    exact laundering `_peer_label` exists to deny, re-opened by the flag meant
    to preserve it.

    So: run the middleware once, on a two-entry header where the two rules
    disagree, and read which entry came back.

    **This docstring used to say older uvicorn takes the leftmost entry, and
    that was invented.** Measured against 0.11.8, 0.13.4, 0.15.0, 0.17.6,
    0.20.0, 0.24.0, 0.29.0, 0.30.0, 0.30.1, 0.30.2, 0.41.0 and 0.52.4: every
    one returns the rightmost untrusted entry for this header. The fabrication
    had already grown a version floor in `pyproject.toml`, an error message
    telling operators to upgrade, and a paragraph in `P2P_GROUPS.md`, so it is
    corrected in place rather than quietly deleted.

    Two things the measurement did turn up, and both are real. The all-trusted
    fallback CHANGED SHAPE: up to 0.30.2 it returns `None`, from 0.41 the
    leftmost -- which is why a trusted network is an identity hole on current
    uvicorn and merely useless on old. And `*` returns the leftmost on every
    version back to 0.11.8, which is why that is refused rather than warned
    about.

    So this is a tripwire, not a version test: no released uvicorn fails it
    today. It stays because the selection rule is the security property the
    whole flag rests on, because it has already changed shape once underneath
    us, and because asking the installed library costs one call. The branch
    that earns its keep is the third -- a middleware whose shape we do not
    recognise fails closed rather than being assumed good.

    An earlier version asked whether `_TrustedHosts.get_trusted_client_host`
    existed. CI caught what that costs: uvicorn 0.52.4 renamed the method to
    `get_trusted_client_address`, so a version that reads the header CORRECTLY
    was refused. A private name is not a behaviour.

    Cheap enough to run at start-up: one middleware instance and one call
    against a synthetic scope, no socket, no server.
    """
    seen: dict = {}

    async def _probe(scope, receive, send) -> None:
        seen["client"] = scope.get("client")

    try:
        # Inside the guard, not above it. The whole argument of the docstring
        # above is that this module's grip on uvicorn's internals is the thing
        # most likely to break; an import that moves is the cheapest way for it
        # to break, and out here it raises `ImportError`, which `_cmd_relay`
        # does not catch -- the raw traceback the ordering fix was made to
        # prevent, one layer further down again.
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        middleware = ProxyHeadersMiddleware(_probe, trusted_hosts=[_PROBE_TRUSTED])
        await middleware(
            {
                "type": "http",
                "client": (_PROBE_TRUSTED, 0),
                "headers": [(b"x-forwarded-for", _PROBE_XFF)],
            },
            None,
            None,
        )
    except Exception as exc:
        # Fail closed, and say which failure this is. A constructor or call
        # signature we do not recognise is not evidence of leftmost selection,
        # and reporting it as such would send an operator to upgrade something
        # that is already new enough -- which is the mistake this replaced.
        raise RuntimeError(
            "could not check how this uvicorn reads X-Forwarded-For "
            f"({type(exc).__name__}: {exc}). Refusing --trusted-proxy rather "
            "than guessing: an unverified proxy-header setup is the one that "
            "lets a peer name itself"
        ) from exc

    picked = (seen.get("client") or ("",))[0]
    if picked == _PROBE_RIGHTMOST:
        return
    if picked == _PROBE_LEFTMOST:
        raise RuntimeError(
            "this uvicorn picks the leftmost X-Forwarded-For entry, so a peer "
            "behind the terminator could name itself anything. No released "
            "version measured (0.11.8 through 0.52.4) does this, so this is an "
            "unknown build rather than an old one: run without --trusted-proxy"
        )
    raise RuntimeError(
        f"this uvicorn resolved a forwarded client to {picked!r}, which is "
        "neither entry of the probe header. Refusing --trusted-proxy: the "
        "relay's peer identity would come from a rule this does not understand"
    )


class Relay:
    """The server. Holds tunnels by slot and moves frames between the sides."""

    def __init__(
        self,
        *,
        public_base: str = "",
        max_bytes_per_slot: int = 0,
        token: str = "",
    ):
        # The path a node is served under, which it needs because it never sees
        # the address a client reached it on. It is a *suggestion*: the node
        # composes its own public URL from the address it dialled and takes
        # only the path from here. See `relay_client._accept_base` -- a relay
        # that could name the host would be choosing where every worker in the
        # group PUTs its artifacts, which is precisely the "no destination"
        # property this whole design exists to keep.
        self.public_base = public_base.rstrip("/")
        # Optional caps. Both are things this can enforce while knowing nothing
        # whatsoever about groups. There is deliberately no group allowlist:
        # the only value that could express one is derived from the gid, and
        # any such value here is the leak described in the module docstring.
        # A private relay uses `token`, which names a person, not a group.
        self.max_bytes_per_slot = max_bytes_per_slot
        self.token = token
        self._tunnels: dict[str, _Tunnel] = {}
        # The shared surplus. Each tunnel gets its own `_Inflight` over this,
        # carrying a reservation no other tunnel can take. See
        # `TUNNEL_INFLIGHT_RESERVED` for why one global counter denied the
        # wrong tenant.
        self._inflight_pool = _InflightPool()
        # Sockets accepted on `/t` that have not yet bound. See `_serve_tunnel`.
        self._pending = 0
        # Salts the peer label below. Random per process, so the label is
        # opaque, unlinkable across relays, and not a rainbow table away from
        # the address it stands for. The node needs to tell its relayed members
        # APART; it has no business learning where they are.
        self._peer_salt = secrets.token_bytes(16)
        # Set by `serve`, read by `_peer_label`. Empty means header
        # trust is off, which is the case that needs no guard.
        self._trusted: frozenset = frozenset()
        self.app = self._build_app()

    def _peer_label(self, request: Request) -> str:
        """A stable, opaque name for whoever is making this request.

        The node buckets eviction candidates on this string, so it has to mean
        "one peer" for the whole time that peer is connected. It used to be
        `relay-{sid}` from the per-REQUEST stream counter, which meant "one
        HTTP request" -- and the comment beside it called that a per-connection
        id, which is where the mistake lived. Handing a node a fresh identity
        on every request turns the relay into a laundry for exactly the flood
        the node's session cap exists to bound: 512 handshakes arrive as 512
        distinct peers, every eviction bucket holds one session, and the one
        measure that charges a holder for its size stops seeing anything.

        A peer that reconnects from a new address gets a new label. That is
        correct -- it is a new connection -- and it is the same cost a
        direct-connected peer pays.

        The one exploit shape visible PER REQUEST is handled below: a
        resolved client that is itself a trusted address. (The other one --
        trusting an address of this host, where a co-resident member is
        indistinguishable from the terminator -- is visible at START-UP, and
        `warn_if_a_member_could_use_these` reports it there.) Uvicorn only returns
        one of those when EVERY entry in `X-Forwarded-For` was trusted, and it
        gets there by falling through to the leftmost -- the value the peer
        supplied. It is not proof of an attack (a terminator can legitimately
        originate a request), but it is never a value worth labelling a peer by,
        and collapsing it is free.

        What this does NOT catch, and cannot, is a member co-resident with the
        terminator: its own address is appended by the terminator, is trusted,
        is skipped, and the entry it wrote is returned looking exactly like an
        honest client. That is a deployment property -- see `parse_trusted_proxy`
        and the warning in `serve`.
        """
        host = request.client.host if request.client else ""
        # Compared as PARSED ADDRESSES, not as strings, so that this test is the
        # same test uvicorn made when it decided to trust the entry.
        #
        # Measured against the installed uvicorn (0.41.0,
        # `middleware/proxy_headers.py`) rather than reasoned about:
        # `_parse_raw_hosts` is `[item.strip() for item in value.split(",")]` --
        # a split and a strip, no normalisation of any kind -- and
        # `get_trusted_client_host` returns one of those items verbatim, whether
        # it took the rightmost-untrusted branch or the all-trusted fallback.
        # `_TrustedHosts.__contains__` meanwhile parses with
        # `ipaddress.ip_address` before comparing.
        #
        # So uvicorn trusts `::1` and `0:0:0:0:0:0:0:1` alike and hands back
        # whichever spelling arrived, while `"0:0:0:0:0:0:0:1" in {"::1"}` is
        # False: a co-resident member picking the long spelling walked past this
        # collapse with an attacker-chosen label and no warning. IPv4 hid it for
        # the dull reason that there is only one way to spell an IPv4 address.
        #
        # (An earlier version of this comment credited a uvicorn helper called
        # `_parse_host_port` with normalising `10.9.0.2:80`. No such symbol
        # exists in 0.41.0 or in the pinned floor -- it was invented to explain
        # a real observation. Recorded, not deleted: a fabricated mechanism
        # under a correct conclusion is the defect this branch has spent three
        # rounds removing, and it went straight back in on the next commit.)
        try:
            resolved = ipaddress.ip_address(host) if host else None
        except ValueError:
            # Not an address at all. Nothing uvicorn produces looks like this,
            # so treat it the way the no-address branch below treats an unknown
            # rather than trusting a string comparison to be meaningful.
            logger.warning(
                "relay: a request resolved to %r, which is not an IP address -- "
                "refusing to label a peer by it",
                host,
            )
            return "relay-anon"
        if resolved is not None and resolved in self._trusted:
            # "That only happens when..." was one cause stated for a condition
            # with at least three. Read off the installed middleware rather than
            # recalled: `scope["client"]` is also left as the socket peer when
            # there is NO `x-forwarded-for` header at all, and when
            # `get_trusted_client_host` answers "" and the `if host:` below it
            # is false. So a co-resident process connecting DIRECTLY to the
            # relay port from a trusted address trips this, having supplied no
            # forwarded entry at all -- and was told one had been believed.
            #
            # The refusal is right in every one of those cases, which is why
            # this is a wording fix: the address cannot distinguish a peer from
            # the terminator, so it cannot be a peer label. Only the diagnosis
            # was overstated, and the docstring three screens up already hedges
            # it correctly -- the log line, which is the part an operator reads,
            # did not.
            logger.warning(
                "relay: a request resolved to %s, which is a trusted proxy address, so it "
                "cannot identify a peer -- refusing to label one by it. This happens when "
                "every X-Forwarded-For entry was trusted and uvicorn fell back to the "
                "leftmost, peer-supplied one, and equally when something connects to the "
                "relay directly from that address",
                host,
            )
            return "relay-anon"
        if not host:
            # No address at all: one shared label rather than a unique one.
            # Collapsing unknowns together makes them look like ONE holder to
            # the node, which is the safe direction -- they are charged as one.
            #
            # Reachable, not theoretical: up to uvicorn 0.30.2, a header whose
            # every entry is trusted sets `scope["client"]` to `(None, 0)`, so
            # `host` is None here rather than "". `not None` is also True, and
            # that is why this reads as a truth test rather than a comparison
            # against "".
            return "relay-anon"
        digest = hashlib.blake2s(host.encode(), key=self._peer_salt, digest_size=6)
        return f"relay-{digest.hexdigest()}"

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="NAL group relay", docs_url=None, redoc_url=None)

        @app.get("/health")
        async def health() -> dict[str, Any]:
            # Says how many slots are live, never which. A slot is the only
            # identifier here and handing them out would let anyone enumerate
            # what to squat on.
            return {
                "status": "ok",
                "service": "nal-group-relay",
                "slots": len(self._tunnels),
            }

        @app.websocket("/t")
        async def tunnel(ws: WebSocket) -> None:
            await self._serve_tunnel(ws)

        @app.api_route(
            "/x/{slot}/{path:path}",
            methods=["GET", "POST", "PUT", "HEAD", "OPTIONS", "DELETE", "PATCH"],
        )
        async def carry(slot: str, path: str, request: Request) -> Response:
            return await self._carry(slot, path, request)

        return app

    # -- the node side ----------------------------------------------------
    async def _serve_tunnel(self, ws: WebSocket) -> None:
        await ws.accept()
        tunnel: _Tunnel | None = None
        # Counted from `accept`, not from BIND, and this is the whole point.
        # `self._tunnels` only gains an entry once a valid BIND has arrived, so
        # a caller that connects to `/t` and sends NOTHING held a socket, an
        # ASGI task and a `WebSocket` object for the full ten-second grace and
        # was counted by nothing at all -- which is exactly the file-descriptor
        # exhaustion primitive the check below is written to close, reached by
        # not speaking rather than by speaking. At a few hundred connections a
        # second that is thousands of sockets on a relay whose stated ceiling
        # is `MAX_TUNNELS`.
        self._pending += 1
        counted_as_pending = True
        try:
            if len(self._tunnels) + self._pending > MAX_TUNNELS:
                # One socket each, bound or not.
                await ws.close(code=1013)
                return
            first = await asyncio.wait_for(ws.receive_bytes(), timeout=10)
            if len(first) > MAX_BIND:
                # Checked before `unpack`, because MAX_FRAME is enforced in
                # `_pump_tunnel` and nothing has reached that yet.
                await ws.close(code=1009)
                return
            kind, _sid, payload = unpack(first)
            if kind != BIND:
                await ws.close(code=1002)
                return
            request = json.loads(payload or b"{}")
            slot = str(request.get("slot") or "")
            if not _SLOT_RE.match(slot):
                await ws.close(code=1008)
                return
            if self.token and str(request.get("token") or "") != self.token:
                # A private relay. It learns a token, not a group.
                await ws.close(code=1008)
                return
            if slot in self._tunnels:
                # First writer wins while a tunnel is live. See the docstring:
                # this cannot be verified, and pretending otherwise would mean
                # holding a group secret here. `IDLE_DEADLINE` is what keeps a
                # dead incumbent from holding the slot for hours.
                await ws.close(code=1013)
                return

            base = f"{self.public_base}/x/{slot}" if self.public_base else f"/x/{slot}"
            tunnel = _Tunnel(slot=slot, ws=ws, inflight=_Inflight(self._inflight_pool))
            self._tunnels[slot] = tunnel
            # Handed over from one budget to the other in the same breath, so a
            # bound tunnel is never counted twice and the ceiling stays
            # `MAX_TUNNELS` rather than quietly becoming half of it.
            self._pending -= 1
            counted_as_pending = False
            await tunnel.send(
                BOUND,
                0,
                json.dumps(
                    {
                        "base": base,
                        "max_streams": MAX_STREAMS,
                        "max_frame": MAX_FRAME,
                        "window": WINDOW_INITIAL,
                    }
                ).encode(),
            )
            logger.info("Slot %s bound", slot[:12])
            await self._pump_tunnel(tunnel)
        except (WebSocketDisconnect, asyncio.TimeoutError, ValueError, json.JSONDecodeError):
            pass
        except Exception as e:  # noqa: BLE001 - one bad tunnel must not stop the relay
            logger.warning("Tunnel error: %s", e)
        finally:
            if counted_as_pending:
                self._pending -= 1
            if tunnel is not None:
                self._tunnels.pop(tunnel.slot, None)
                # Through `close_stream`, not a second copy of its body.
                #
                # This used to repeat the head-exception, the inbox drain and
                # the refund inline, which meant the budget had two accounting
                # paths that had to be kept in step by hand -- and the refund
                # arrived in only one of them when it was added. One of the two
                # is the one a reviewer reads; the other is the one that runs.
                for sid in list(tunnel.streams):
                    stream = tunnel.streams.get(sid)
                    if stream is None:
                        continue
                    # Wakes anything waiting rather than leaving a client
                    # hanging until its own timeout, and hands back every byte
                    # this stream was still holding.
                    tunnel.close_stream(sid, "relay tunnel closed")
                    # `_ABORT`: the tunnel died mid-body. See `_END` / `_ABORT`.
                    with contextlib.suppress(asyncio.QueueFull):
                        stream.inbox.put_nowait(_ABORT)
                tunnel.streams.clear()
                logger.info("Slot %s gone", tunnel.slot[:12])

    async def _pump_tunnel(self, tunnel: _Tunnel) -> None:
        while True:
            # An application-level deadline, because TCP's is 2h11m on Linux
            # and the machines behind these tunnels are laptops and VMs that
            # vanish without closing anything. Until this existed, a node
            # locked out by its own zombie retried on a 2->60s backoff for the
            # whole of those two hours, logging one indistinguishable line.
            #
            # And this `wait_for` is the whole of `IDLE_DEADLINE`. It is
            # restarted by the loop on EVERY frame, and `PING` `continue`s three
            # lines down -- so the tunnel counts as alive on traffic that carries
            # nothing, which is why a stream on it needs a deadline of its own.
            # See `STREAM_IDLE_DEADLINE`. (A previous comment attributed that to
            # a `last_heard` field being refreshed "before it decides what the
            # frame was". The field existed and was never read by anything.)
            try:
                frame = await asyncio.wait_for(tunnel.ws.receive_bytes(), timeout=IDLE_DEADLINE)
            except asyncio.TimeoutError:
                logger.info("Slot %s went quiet — reaping", tunnel.slot[:12])
                await tunnel.ws.close(code=1001)
                return
            if len(frame) > MAX_FRAME + _HEADER:
                await tunnel.ws.close(code=1009)
                return
            kind, sid, payload = unpack(frame)
            # Counted BEFORE the PING branch as well. M5 moved this above the
            # unknown-sid `continue` and stopped one `continue` short:
            # `pack(PING, 0, b"z" * 65536)` is a legal frame, it passes the
            # length check above, it costs the relay a socket read, a decode
            # and the uplink, it refreshes `IDLE_DEADLINE` so the tunnel never
            # reaps -- and `bytes_carried` did not move. An operator's
            # `--max-gb 1` still bounded a subset of the traffic, and the
            # subset was still the honest part. The node only ever sends
            # `pack(PING, 0)`, so this costs a well-behaved peer nothing.
            tunnel.bytes_carried += len(payload)
            if kind == PING:
                continue
            stream = tunnel.streams.get(sid)
            if stream is None:
                continue
            if kind == HEAD:
                if not stream.head.done():
                    head = json.loads(payload or b"{}")
                    # A node that answers with a JSON scalar would otherwise
                    # blow up `_carry` outside its except and leak the stream.
                    stream.head.set_result(head if isinstance(head, dict) else {})
            elif kind in (DATA, END):
                # `put_nowait`, never `await put`: a blocking put here is the
                # head-of-line bug the window exists to prevent. One client
                # reading slowly fills its inbox in WINDOW_INITIAL bytes and
                # then NOBODY on this slot gets a HEAD until they time out.
                # A node honouring its credit can never fill the queue, so a
                # full queue means a node that is not, and the right answer is
                # to drop that one stream rather than the whole tunnel.
                #
                # It did the whole tunnel. `close_stream` pops from
                # `tunnel.streams`; it does not touch the queue, and there is no
                # await between the two lines, so the inbox was still at
                # `maxsize` and the sentinel `put_nowait` below raised
                # `QueueFull` EVERY time this branch was reached. `QueueFull` is
                # an `Exception` and not in `_serve_tunnel`'s narrow tuple, so it
                # landed in the broad handler and the `finally` destroyed the
                # tunnel and every other client's stream on it -- the exact
                # outcome the comment above promises to avoid, produced by the
                # code written to avoid it.
                #
                # And the honest node was off by one frame. `INBOX_FRAMES` is
                # `WINDOW_INITIAL // MAX_FRAME`, and `relay_client._Credit` is
                # spent on DATA only -- the END that follows takes an inbox slot
                # and no credit. So a body of exactly `INBOX_FRAMES` frames plus
                # its END is one put too many whenever `_drain` has not started
                # consuming, which is an ordinary member on a slow link pulling
                # a ~4 MB artifact. `+ 1` makes the sentence true rather than
                # nearly true.
                # Charged before the put and refunded if it is refused, so
                # the counter never runs ahead of what is actually resident.
                # An END carries no payload and costs nothing.
                charged = kind == DATA and bool(payload)
                room = not charged or tunnel.inflight.take(len(payload))
                try:
                    if not room:
                        raise asyncio.QueueFull
                    stream.inbox.put_nowait(_END if kind == END else payload)
                except asyncio.QueueFull:
                    if room and charged:
                        tunnel.inflight.give(len(payload))
                    # Two different conditions, and they used to reach the
                    # client as one sentence. `room` false means the RELAY ran
                    # out of budget; the node was inside its credit and did
                    # nothing wrong, and telling its operator "the node overran
                    # the stream's window" sends them to debug a peer that is
                    # behaving. The log line already distinguished them; the
                    # 502 body did not.
                    why = (
                        "the node overran the stream's window"
                        if room
                        else "the relay is out of buffer for this slot"
                    )
                    logger.warning("Slot %s: %s — resetting a stream", tunnel.slot[:12], why)
                    tunnel.close_stream(sid, why)
                    # `_ABORT`, not `_END`: the body was cut mid-flight and the
                    # client must be told by a broken connection rather than by
                    # a well-formed short reply.
                    #
                    # Suppressed because a put can still fail, not because the
                    # queue is necessarily full: `close_stream` above has just
                    # DRAINED this inbox to refund it, and the `not room`
                    # branch arrives here through a synthetic `QueueFull` with
                    # the queue possibly near-empty. The previous comment
                    # asserted "the queue is full by construction here", which
                    # this same round falsified twice.
                    with contextlib.suppress(asyncio.QueueFull):
                        stream.inbox.put_nowait(_ABORT)
            elif kind == RESET:
                if not stream.head.done():
                    stream.head.set_exception(ConnectionError("node reset the stream"))
                # `close_stream` too. Without it the entry survived a node-side
                # RESET for as long as `_drain` stayed suspended -- and `_drain`
                # suspends in `yield chunk` with no bound, so a stalled reader
                # plus a node RESET held a slot until TCP gave up on it.
                tunnel.close_stream(sid)
                with contextlib.suppress(asyncio.QueueFull):
                    stream.inbox.put_nowait(_ABORT)

    # -- the client side --------------------------------------------------
    async def _carry(self, slot: str, path: str, request: Request) -> Response:
        tunnel = self._tunnels.get(slot)
        if tunnel is None:
            # An unbound slot is a 404 immediately: a slot exists only while
            # somebody is holding it.
            return JSONResponse({"error": "no such slot"}, status_code=404)
        if not _allowed(request.method, path):
            return JSONResponse({"error": "not carried"}, status_code=403)
        if self.max_bytes_per_slot and tunnel.bytes_carried > self.max_bytes_per_slot:
            return JSONResponse({"error": "slot is over its byte cap"}, status_code=429)

        try:
            sid, stream = tunnel.open_stream()
        except RuntimeError:
            return JSONResponse({"error": "too many streams"}, status_code=429)

        # `handed_off` rather than a narrow `except`: a client that aborts
        # mid-body raises ClientDisconnect, a client that hangs up while we
        # await the head raises CancelledError, and a closed tunnel raises
        # RuntimeError from send_bytes. None of those are in any tuple worth
        # enumerating, and each one that escaped used to leak a stream --
        # thirty-two of which bricked the slot until the node reconnected,
        # which it had no reason to do.
        handed_off = False
        try:
            await tunnel.send(
                OPEN,
                sid,
                json.dumps(
                    {
                        "m": request.method,
                        "p": path,
                        "q": request.url.query,
                        # Only what a body needs to be understood. Everything
                        # else -- cookies, authorization, Host -- is dropped.
                        "h": {
                            k: v
                            for k, v in request.headers.items()
                            if k.lower() in _HEADERS_KEPT
                        },
                        # An opaque per-PEER id, so the node can tell its
                        # relayed members apart. Without it every one of them
                        # collapses into a single row in `members()` -- and
                        # with the old per-REQUEST version, each of them
                        # arrived as a stranger. See `_peer_label`.
                        "c": self._peer_label(request),
                    }
                ).encode(),
            )
            # Counted as it passes, not after. The old version added the total
            # once the whole body was through, so a single request of any size
            # sailed past a cap that was already 99% spent -- and the printed
            # promise of "at most N GB per member" bounded nothing an adversary
            # had to respect.
            cap = MAX_CONTROL_BODY if path in _CONTROL else 0
            carried = 0
            async for chunk in request.stream():
                for i in range(0, len(chunk), MAX_FRAME):
                    piece = chunk[i : i + MAX_FRAME]
                    carried += len(piece)
                    tunnel.bytes_carried += len(piece)
                    if cap and carried > cap:
                        await tunnel.send(RESET, sid, b'{"why":"control body too large"}')
                        return JSONResponse({"error": "body too large"}, status_code=413)
                    if (
                        self.max_bytes_per_slot
                        and tunnel.bytes_carried > self.max_bytes_per_slot
                    ):
                        await tunnel.send(RESET, sid, b'{"why":"slot over its byte cap"}')
                        return JSONResponse({"error": "slot is over its byte cap"}, status_code=429)
                    await tunnel.send(DATA, sid, piece)
            await tunnel.send(END, sid)

            head = await asyncio.wait_for(asyncio.shield(stream.head), timeout=120)
            # Everything the node supplied is validated HERE, before
            # `handed_off` is set, and the ordering is the point.
            #
            # `handed_off = True` used to sit above the `StreamingResponse(...)`
            # call, so any exception raised while evaluating its ARGUMENTS
            # escaped `_carry` with the flag already true and the `finally`
            # below skipping `close_stream` and the RESET -- the exact leak the
            # comment at the top of this block says is closed. Two one-line
            # reachable examples, from a party this module's own docstring says
            # is not trusted: `{"s": "ok"}` makes `int(...)` raise ValueError,
            # `{"h": []}` makes `.items()` raise AttributeError. Neither is in
            # the except tuple. `MAX_STREAMS` is 32, so thirty-two malformed
            # heads brick the slot until the node reconnects, which it has no
            # reason to do.
            #
            # The isinstance guard on the HEAD frame stopped only the top-level
            # scalar; the fields inside the dict were still whatever the node
            # felt like sending.
            try:
                status_code = int(head.get("s") or 502)
            except (TypeError, ValueError):
                status_code = 502
            if not 200 <= status_code <= 599:
                # Out of range does not raise here -- Starlette stores it -- it
                # raises in the ASGI server while writing the response, which is
                # after the hand-off and therefore in the same leaking shape.
                # There is no catching it there: `stream_response` sends
                # `http.response.start` BEFORE it iterates the body, so `_drain`
                # has never been started and a generator that was never started
                # does not run its `finally`. The stream stays in
                # `tunnel.streams` for the life of the tunnel, and nothing
                # reaps it.
                #
                # 200, not 100, and the first version of this clamp had it
                # wrong. `h11.Response.__post_init__` requires
                # `200 <= status_code < 1000`; uvicorn's `STATUS_PHRASES` is
                # `range(100, 600)`. Both are consulted, in that order, so the
                # window where NEITHER complains is the intersection. `{"s": 100}`
                # is a one-word head that leaked a stream past a clamp written
                # to stop exactly that.
                status_code = 502
            raw_headers = head.get("h")
            headers = {
                k: str(v)
                for k, v in (raw_headers.items() if isinstance(raw_headers, dict) else ())
                if k.lower() in _RESPONSE_HEADERS_KEPT
                # Everything h11 refuses, refused HERE instead -- see
                # `_SAFE_HEADER_VALUE`, and see the note on the status above for
                # why "there" is not a place this process can recover from.
                #
                # The blocklist that stood here dropped CR, LF and NUL, which is
                # the response-splitting case and only that. h11 also refuses a
                # leading or trailing space, a vertical tab and a form feed, and
                # `content-length` unless it is digits -- so `{"h": {"content-
                # length": "abc"}}` and `{"h": {"content-type": " text/plain"}}`
                # both walked through a filter written to make this safe.
                # Allowlist, because the set of things h11 dislikes is not a
                # list this file should be trying to keep in step with.
                and _SAFE_HEADER_VALUE.fullmatch(str(v)) is not None
            }
            if status_code in _BODYLESS_STATUSES:
                # These two pass the window check above and then raise in h11:
                # a `Response` with 204 or 304 may not be followed by `Data`,
                # and `StreamingResponse` sends `http.response.start` and then
                # iterates. So the raise lands in the ASGI server AFTER the
                # hand-off -- the same place, and for the same reason, as the
                # out-of-range status above -- and it is a `{"s":204}` head from
                # the party this module says it does not trust. Unlike that one
                # it does not leak the stream (the body iteration has begun, so
                # `_drain`'s `finally` runs), but it is an unhandled traceback
                # per request, at will.
                #
                # Not clamped to 502: "no content" and "not modified" are honest
                # answers and the client should see them. There is simply no
                # body to carry, so the stream closes here and the node is told
                # -- `handed_off` stays False, and the `finally` below does
                # both.
                return Response(status_code=status_code, headers=headers)
            response = StreamingResponse(
                self._drain(tunnel, sid, stream),
                status_code=status_code,
                headers=headers,
            )
            handed_off = True
            return response
        except (asyncio.TimeoutError, ConnectionError, WebSocketDisconnect) as e:
            return JSONResponse({"error": f"relay could not reach the node ({e})"}, status_code=502)
        finally:
            if not handed_off:
                tunnel.close_stream(sid)
                # Tell the node, or it goes on producing for a client that is
                # not there. Without this, `GET` a 4 GB artifact, read one byte
                # and hang up: the node reads the whole file off disk and
                # pushes it up its uplink into nothing, thirty-two at a time.
                with contextlib.suppress(Exception):
                    await tunnel.send(RESET, sid, b'{"why":"client went away"}')

    async def _drain(self, tunnel: _Tunnel, sid: int, stream: _Stream):
        """Hand the node's reply body to the client, replenishing its credit."""
        delivered = False
        # See STREAM_IDLE_DEADLINE and STREAM_MIN_PROGRESS_BYTES. Bytes since
        # the last checkpoint, and when the checkpoint was taken: silence is
        # bounded by the `wait_for`, and a trickle is bounded by comparing these
        # two at the end of every window.
        window_started = time.monotonic()
        window_bytes = 0
        try:
            while True:
                # The `finally` below already does the right thing with a raise
                # or an early return -- `delivered` stays False, so the stream is
                # closed and the node is told with a RESET.
                try:
                    chunk = await asyncio.wait_for(
                        stream.inbox.get(), timeout=STREAM_IDLE_DEADLINE
                    )
                except asyncio.TimeoutError:
                    # Louder than the generic handler below, which logs at
                    # DEBUG because a client hanging up mid-download is
                    # ordinary. This is not: the node accepted the request and
                    # then stopped, which is either a broken peer or one
                    # holding slots deliberately.
                    logger.warning(
                        "Slot %s: stream %d had no frame for %.0fs — reaping it",
                        tunnel.slot[:12],
                        sid,
                        STREAM_IDLE_DEADLINE,
                    )
                    # Raised, not returned. Three lines below, the `_ABORT`
                    # branch says why in as many words: a `return` out of a
                    # `StreamingResponse` body ends the response NORMALLY, and
                    # the status line and its headers went out before the first
                    # chunk. So this reaped a half-delivered render and handed
                    # the member a clean 200 over a truncated file, which
                    # surfaces later as a `blobcrypt` corruption error and
                    # sends somebody to debug the crypto, the disk and the
                    # model before the transport.
                    #
                    # This is the cut the byte-cap fix called "the stalled-node
                    # cut two hundred lines up" while counting itself "the
                    # second of the two places that needed it". There were
                    # four, this is one of the two that were missed, and the
                    # count is what failed.
                    raise _StreamAborted("the node stopped sending mid-body") from None
                if chunk is _ABORT:
                    # The node reset it, the tunnel died, or it overran its
                    # window. Raising rather than returning is the point: a
                    # return here would finish the response cleanly and the
                    # client would see a short 200. See `_END` / `_ABORT`.
                    #
                    # Its own exception type, and re-raised past the broad
                    # handler below. The first version raised `ConnectionError`,
                    # which `except Exception` two lines down caught and logged
                    # at DEBUG as an ordinary hung-up client -- so the generator
                    # returned normally, Starlette wrote its terminator, and the
                    # clean-200 defect this is written to close survived the fix
                    # for it. Caught by the test, which is the only reason this
                    # sentence is not another claim.
                    raise _StreamAborted("the node stopped sending mid-body")
                if chunk is _END:
                    delivered = True
                    return
                # Refunded on the way OUT: the budget measures what is
                # resident, and a frame stops being resident once the client
                # has it. Before the `yield` rather than after, because
                # Starlette may never resume this generator -- a refund that
                # only happened on resumption would leak the last frame of
                # every abandoned download.
                # `bytes_carried` is NOT incremented here any more.
                # `_pump_tunnel` charges every frame it reads, which is both
                # earlier and wider (it counts frames for streams that no
                # longer exist, which used to be free); adding it again here
                # would double-count every downloaded byte against the cap.
                window_bytes += len(chunk)
                now = time.monotonic()
                if now - window_started >= STREAM_IDLE_DEADLINE:
                    if window_bytes < STREAM_MIN_PROGRESS_BYTES:
                        logger.warning(
                            "Slot %s: stream %d moved %d bytes in %.0fs — reaping it",
                            tunnel.slot[:12],
                            sid,
                            window_bytes,
                            now - window_started,
                        )
                        # The fourth mid-body cut, and the one that needs this
                        # most: the progress floor is 218 bytes/second, so a
                        # genuinely congested uplink trips it with no attacker
                        # anywhere. Returning handed that member a 200 over a
                        # partial render.
                        raise _StreamAborted("the node fell below the progress floor mid-body")
                    window_started = now
                    window_bytes = 0
                if self.max_bytes_per_slot and tunnel.bytes_carried > self.max_bytes_per_slot:
                    # The cap, in the direction that actually carries the
                    # renders, which is where it was missing. `_carry` counts
                    # the UPLOAD as it streams and checks the total BEFORE a
                    # request -- so a single download of any size sailed
                    # straight past a budget that was already spent, and only
                    # the NEXT request got a 429. `node.py` will serve a blob
                    # of up to `MAX_BLOB_BYTES` (16 GB), so `--max-gb 1` bought
                    # the operator a 16 GB transfer and then a refusal.
                    #
                    # Cut mid-body rather than refuse up front: the length is
                    # not knowable before the node starts sending, and a
                    # truncated download the client can see fail is the honest
                    # outcome of a budget that ran out.
                    logger.warning(
                        "Slot %s hit its byte cap mid-transfer — cutting the stream",
                        tunnel.slot[:12],
                    )
                    # NOT a bare `return`. This is the body of a
                    # `StreamingResponse`: the 200 and its headers went out
                    # before the first chunk, the transfer is chunked, and a
                    # generator that returns ends the response NORMALLY. So the
                    # client gets a complete-looking short download of a
                    # truncated render -- a corrupt file with a 200 on it, which
                    # is worse than the refusal the operator asked for, because
                    # nothing anywhere says it happened.
                    #
                    # Raising past the broad handler below drops the connection
                    # mid-chunk instead, which is the only signal HTTP has once
                    # the status line is gone. Same reasoning as the
                    # stalled-node cut two hundred lines up; this is the second
                    # of the two places that needed it and did not have it.
                    raise _StreamAborted("the slot's byte cap was reached mid-body")
                # Recorded across the yield, and refunded after it.
                #
                # The refund used to sit BEFORE the yield, with an honest
                # reason -- Starlette may never resume this generator, and a
                # refund that only ran on resumption would leak the last frame
                # of every abandoned download. The consequence was that the
                # budget read as free while the bytes were still held by this
                # frame, by Starlette's `stream_response` local and by
                # uvicorn's write buffer: one MAX_FRAME per live stream,
                # 1 GiB at this file's stated ceiling, against a 256 MiB
                # budget that was supposed to be the bound.
                #
                # `in_hand` keeps the abandoned case covered without the blind
                # spot: `close_stream` refunds it, and `close_stream` runs from
                # this function's own `finally` on every exit including a
                # generator that is never resumed and is finalised by GC.
                stream.in_hand = len(chunk)
                yield chunk
                stream.in_hand = 0
                tunnel.inflight.give(len(chunk))
                # Credit is returned only once the client has actually taken
                # the bytes, which is what makes the window mean anything: the
                # node may have WINDOW_INITIAL in flight and no more.
                with_room = pack(WINDOW, sid, struct.pack(">I", len(chunk)))
                async with tunnel.lock:
                    await asyncio.wait_for(tunnel.ws.send_bytes(with_room), timeout=30)
        except _StreamAborted:
            # Past the handler below, deliberately. This is not a broken client
            # -- it is the body being cut, and the client has to find out.
            raise
        except Exception as e:  # noqa: BLE001 - a broken client is not an error here
            logger.debug("Stream %d ended early: %s", sid, e)
        finally:
            tunnel.close_stream(sid)
            if not delivered:
                with contextlib.suppress(Exception):
                    await tunnel.send(RESET, sid, b'{"why":"client went away"}')

    async def serve(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        trusted_proxy: str = "",
    ) -> None:
        """Run the relay. `trusted_proxy` is the one deployment decision here.

        The label minted above is derived from `request.client.host`, so
        whatever decides that value decides the node-side eviction identity of
        every relayed member. There are exactly two correct answers and uvicorn
        picks neither by default:

          * **No terminator.** `proxy_headers=False`. `request.client.host` is
            the socket peer and nothing a peer sends can change it. Uvicorn's
            default is `proxy_headers=True` with `forwarded_allow_ips`
            `127.0.0.1`, so any other process on this host -- and, via a
            terminator that forwards the client's own header, any peer --
            mints unlimited identities, which is exactly the laundering
            `_peer_label` exists to deny.
          * **A terminator, named.** Then every request genuinely arrives
            from loopback and `X-Forwarded-For` is the only thing that can tell
            two peers apart.

        Say what the second one buys, because an earlier version of this
        docstring claimed far more and the code it cited says otherwise. It
        claimed that without the flag every relayed member "lands in one
        eviction bucket" and an honest group is "charged as one enormous
        holder". Neither is true: `_evict_sessions` buckets on
        `(ticket nonce, address)` and `_holder_rank`'s primary score is
        `by_ticket[nonce]`, which is address-independent. Distinct honest
        members carry distinct nonces, so collapsing every address to one label
        leaves them in distinct buckets of one, with unchanged ticket totals and
        a bit-for-bit identical ranking. `members()` is keyed `(addr, nonce)`
        too, so they do not merge there either.

        With one premise nothing enforces, and it belongs here rather than only
        in `node._evict_sessions` where it was written first: `jti` is fresh per
        ISSUANCE, not per member (`group.py`). "Distinct honest members carry
        distinct nonces" holds only while each was invited with its own ticket.
        Copy one invite to five machines -- an ordinary shortcut -- and behind
        one terminator those five share a nonce AND an address, so they really
        do become one bucket of five and `len(held)` charges them as one holder.

        What the collapse actually costs is one narrower thing: an attacker
        holding the VICTIM'S OWN ticket shares the victim's bucket for free
        rather than having to share an address with them. That is the residual
        `_evict_sessions` already names, and naming the terminator is what
        keeps it from being handed out by the deployment. Worth doing, and not
        worth turning header trust on for anything less deliberate.

        It must be an address, never a blanket trust, because
        `forwarded_allow_ips="*"` hands the choice back to the peer.

        And it must be an address no MEMBER can connect from, which is the part
        this process cannot check. See the warning below for the case it can at
        least name.
        """
        import uvicorn

        # A list, built here rather than handed to uvicorn as a string. Uvicorn
        # stores a string as-is in some versions and splits it on commas in
        # others, so the same argument can mean one address or several
        # depending on the version underneath -- not a thing to leave to
        # discovery for the value that decides who is allowed to name a peer.
        allow = parse_trusted_proxy(trusted_proxy)
        if allow:
            await require_forwarded_for_support()
            warn_if_a_member_could_use_these(allow)
        # Parsed once here rather than per request. `parse_trusted_proxy` has
        # already refused everything that does not parse, so this cannot raise.
        self._trusted = frozenset(ipaddress.ip_address(a) for a in allow)
        config = uvicorn.Config(
            self.app,
            host=host,
            port=port,
            log_level="warning",
            proxy_headers=bool(allow),
            forwarded_allow_ips=allow or None,
            # `MAX_FRAME` is enforced in `_pump_tunnel`, which runs AFTER
            # uvicorn has already buffered the whole message. Its defaults are
            # `ws_max_size=16 MiB` and `ws_max_queue=32` (`uvicorn/config.py`),
            # so every bound tunnel could hold half a gigabyte before the
            # length check this file relies on was reached, times `MAX_TUNNELS`.
            # `MAX_BIND` closes that for the FIRST frame only, and its comment
            # names `ws_max_size` as the hazard -- while nothing here set it.
            #
            # The node pins its own side to the same value (`relay_client`,
            # `max_size=MAX_FRAME + _HEADER`) -- NOT `MAX_FRAME * 2`, which is
            # what this sentence still said after that cushion was removed. A
            # reader auditing "do the two sides frame identically?" would have
            # read it and concluded the node accepts 128 KiB, which is the
            # reasoning error the cushion caused in the first place.
            ws_max_size=MAX_FRAME + _HEADER,
            # And no deflate on this side either. The node declines the
            # extension (`compression=None`) because permessage-deflate EXPANDS
            # incompressible sealed payloads, so a frame packed at exactly
            # `MAX_FRAME + _HEADER` arrives measured over the limit and the
            # tunnel dies with 1009 on its first full-size body frame. Today
            # that is prevented only because the CLIENT declines to offer it,
            # and `websockets.connect` defaults to offering it -- so one node
            # build that loses that argument re-breaks every full-size transfer
            # against a relay that had no opinion. This file's stated doctrine
            # is that the two ends make the same check; here it was on one end.
            ws_per_message_deflate=False,
            ws_max_queue=4,
        )
        await uvicorn.Server(config).serve()
