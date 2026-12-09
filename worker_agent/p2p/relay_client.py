"""The node's end of a relay tunnel.

A `GroupNode` normally listens on a port. A machine behind NAT cannot, so this
turns the relationship around: the node dials *out* to a relay, holds one
WebSocket open, and serves requests that arrive down it. Nothing listens
locally at all, which is the point — a fully NATed machine can hold a queue.

## Why the node's own ASGI app is driven directly

`GroupNode.app` is a FastAPI application. Rather than run a server and connect
to it over loopback, this feeds requests straight into it through
`httpx.ASGITransport`. No socket, no port, nothing for a firewall to have an
opinion about.

Two things have to be synthesised into that call, and both were discovered by
getting them wrong:

* **The base URL** must be the relay's public prefix for this slot, because
  `node.py` mints blob URLs from `request.base_url`. Get it wrong and a worker
  is handed an upload URL pointing at a host nobody can reach.
* **The client identity** is minted by the relay, one label per PEER, and
  becomes `request.client.host` on the node. It is not cosmetic: the node
  buckets sessions by it when it decides whose session to evict under
  `MAX_SESSIONS`. It used to be per REQUEST, which made a flood through a relay
  look like hundreds of strangers and disarmed the only measure that charges a
  holder for its size.

## The relay is not trusted with a hostname

`_accept_base` takes only the *path* out of what the relay says, and composes
the public URL from the address this node dialled. It matters more than it
looks: the node hands `request.base_url` to `node.py`, which mints every
`upload_url` and `result_url` from it — so a relay that could name a host
would be choosing where every worker in the group PUTs its multi-gigabyte
renders. That turns N GPU boxes nobody controls into a bandwidth cannon aimed
wherever the relay operator likes, without the relay carrying a byte of it.

For the same reason `_serve` re-checks the method and path against
`relay._ALLOWED` before touching the app. That gate also runs on the relay,
which is exactly why it cannot be the only copy: it runs on the untrusted
party's machine. Anything added to `GroupNode.app` later — `/openapi.json` is
already there — would otherwise be reachable by any relay a node dials.

## The slot

    k_relay = HKDF(psk, info="nal-group-relay-v1", len=32)
    slot    = b64url(HMAC(k_relay, "slot|" + node_id)[:16])

Derived from the group key, so only members can compute it, and under a
different `info` from the rendezvous topic so an operator running both learns
nothing by comparing them. The relay cannot verify it — see `relay.py` — and
that is deliberate.

**Nothing else that names the group may go in a bind frame.** The frame used
to carry `sha256(gid)` for an operator allowlist; that value is byte-identical
to the rendezvous topic, so it handed one operator running both services the
whole `slot ↔ group ↔ member IPs` mapping that deriving the slot separately
was meant to withhold. A private relay uses a token, which names a person.

## What travels where

Relay endpoints go in the **sealed rendezvous envelope only, never in a
multicast beacon frame**. A LAN peer is directly reachable by definition, so
publishing a slot on the wire in a frame that is signed but not encrypted would
hand squatters a target for nothing at all.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import struct
from hashlib import sha256
from typing import Any

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from worker_agent.p2p.relay import (
    _HEADER,
    BIND,
    BOUND,
    DATA,
    END,
    HEAD,
    MAX_FRAME,
    MAX_STREAMS,
    OPEN,
    PING,
    RESET,
    WINDOW,
    WINDOW_INITIAL,
    _allowed,
    pack,
    unpack,
)

logger = logging.getLogger("worker-agent.p2p.relay-client")

_INFO = b"nal-group-relay-v1"
# Must stay below the relay's IDLE_DEADLINE, which is what reaps a tunnel whose
# far end has gone away without closing anything.
KEEPALIVE = 20.0
RECONNECT_MIN = 2.0
RECONNECT_MAX = 60.0
# How many frames one relayed request may have waiting for the app.
#
# This was `MAX_BUFFERED = 8 MiB`, checked inside `_body` against a counter
# that was decremented on the line after it was incremented -- so the value
# compared was one frame, `websockets` already caps a frame at `MAX_FRAME`, and
# `65536 > 8388608` is not a condition that occurs. The check was dead on every
# input, and it was the only thing the docstring pointed at when it said a
# hostile relay could no longer OOM a node that dialled it.
#
# The real buffer was `bodies[sid]`, an `asyncio.Queue` with no `maxsize`,
# filled by `put_nowait` with no backpressure in this direction at all --
# `_Credit` governs node->relay only. A GET is the sharp case: `_serve` sets
# `content = None` for it, so `_body` is never invoked and NOTHING ever drains
# that queue, while the relay is free to keep sending DATA on the same sid.
#
# So the bound goes where the bytes actually accumulate. Frames rather than
# bytes, because frames are what the queue holds, and a stream that overruns is
# dropped on its own -- exactly as `relay._pump_tunnel` drops the mirror-image
# overrun -- rather than taking the connection with it.
#
# Two sizes, because the two cases are not alike:
#
# A method with no body will never have this queue read. `_serve` passes
# `content=None` for a GET, so `_body` is not invoked at all, and the only
# frame the queue should ever see is the END that follows the OPEN. Anything
# past that is a relay sending a body to a request that has none, and there is
# no honest reason for it -- so the ceiling is tight and tripping it is
# diagnostic rather than a judgement call. This is the case that was an OOM
# primitive: nothing drains, nothing bounds, the relay sends at line rate.
#
# A method WITH a body has a real reader, and the ceiling is a cushion rather
# than a protocol guarantee: there is no credit window in the request direction
# (`_Credit` is node->relay only), so the queue's depth is just however far the
# network is ahead of the app. 64 MiB is about half a second of gigabit
# (67.1 MB at 125 MB/s is 0.54s, not the "about a second" this said) against an
# app writing to disk, which is a wide margin for a legitimately slow consumer
# and still a finite number. A window in this direction is the real answer and
# it is a protocol change; this is the bound that stops the unbounded case
# today.
MAX_BODY_FRAMES = 64 * 1024 * 1024 // MAX_FRAME + 1
MAX_BODYLESS_FRAMES = 2

# And the same number again, in the unit the ceiling above is DERIVED from and
# does not enforce.
#
# `MAX_BODY_FRAMES` is 1025, computed by dividing 64 MiB by `MAX_FRAME`. That
# arithmetic is only a byte bound if a frame is at most `MAX_FRAME`, and
# nothing on this side checked: `websockets.connect` was called with
# `max_size=MAX_FRAME * 2`, and `unpack` slices whatever arrives. So a relay
# could send 1025 frames of 128 KB -- 128.1 MiB on one stream, twice the stated
# ceiling -- and the frame count would report the queue as half full. The
# `max_size` above is now `MAX_FRAME + _HEADER` and the length is re-checked in
# `_session`, which closes that.
#
# This exists because the per-stream number is still per stream. `max_streams`
# is 32, so 32 x 64 MiB is 2 GiB of resident body on a machine whose whole job
# is to hold a model in VRAM -- and every one of those streams is legitimate by
# the per-stream rule. A frame count cannot see an aggregate; only bytes can.
#
# Deliberately equal to the per-stream ceiling rather than a multiple of it:
# one slow consumer may use the whole budget, and thirty-two may not have one
# each. Overrun resets the offending stream, never the session, which is the
# same answer `relay._pump_tunnel` gives its mirror image.
SESSION_BUFFER_BYTES = 64 * 1024 * 1024
# How long `_Credit.spend` will wait for a window that never comes. See there.
CREDIT_IDLE_DEADLINE = 300.0
# The only methods `relay._ALLOWED` carries that can have one.
_METHODS_WITH_A_BODY = frozenset({"POST", "PUT", "PATCH"})


class _Buffered:
    """Bytes parked in this session's body queues, across every stream.

    Charged when a DATA frame is queued and refunded when the app takes it or
    the stream dies, so the number tracks residency rather than throughput.

    Not a semaphore: refusal here must not block the read loop -- that is the
    head-of-line stall the credit window exists to prevent, and blocking on it
    would let one hostile stream stop every other request on the tunnel. So
    `take` answers False and the caller resets that one stream.
    """

    def __init__(self, limit: int = SESSION_BUFFER_BYTES):
        self.limit = limit
        self.used = 0

    def take(self, size: int) -> bool:
        if self.used + size > self.limit:
            return False
        self.used += size
        return True

    def give(self, size: int) -> None:
        # Clamped rather than asserted. A refund is best-effort bookkeeping on
        # a teardown path, and the failure mode of getting it wrong must be a
        # slightly tight budget, never an exception out of a `finally`.
        self.used = max(0, self.used - size)


class _Credit:
    """The node's half of the per-stream window.

    Without it the relay's `_Stream.inbox` is the only backpressure, and it is
    the wrong one: filling it blocks the relay's read loop, so one client
    reading a blob slowly stops every other request on the slot.
    """

    def __init__(self):
        # Read off the module rather than defaulted in the signature: a default
        # is bound once at import, so the knobs could not be moved for a test
        # without reaching into the instance -- and an unbounded wait is
        # exactly the property a test has to be able to shorten to observe.
        #
        # No parameters. The first version took `initial` and `idle` overrides
        # that both construction sites -- one here, one in the suite -- left at
        # None, so they advertised a configuration surface nobody had, while
        # the mechanism that actually lets a test move these is the module read
        # above.
        self.left = WINDOW_INITIAL
        self._idle = CREDIT_IDLE_DEADLINE
        self._room = asyncio.Event()
        self._room.set()

    async def spend(self, n: int) -> None:
        while self.left <= 0:
            self._room.clear()
            # Bounded. WINDOW frames come from the relay, and the relay is the
            # untrusted end of this socket: one that answers OPEN, takes the
            # HEAD and then simply never grants left this task parked forever,
            # holding its stream slot, its queue, its `_Credit`, its
            # `ASGITransport` and its `AsyncClient`. Thirty-two of those is the
            # node's whole `max_streams`, bought with no traffic at all and
            # released by nothing.
            #
            # The first version of this said it was "the only unbounded wait
            # left in this file", which was true of the file and beside the
            # point: the hazard is symmetric, and the relay's own `_drain` sat
            # on an unbounded `inbox.get()` with the roles reversed. That one is
            # bounded now -- `relay.STREAM_IDLE_DEADLINE` plus
            # `STREAM_MIN_PROGRESS_BYTES`.
            #
            # NOT "both ends are bounded", which the second version said and
            # which is still false. `relay._drain` has a second suspension point
            # holding the same stream slot: `yield chunk`, which resolves through
            # Starlette and uvicorn's flow control and has no timeout. A client
            # that reads one byte and then stalls its TCP window without closing
            # parks it there. KNOWN OPEN, and written down here rather than
            # closed, because bounding it means putting a deadline on an ASGI
            # send and that is a change to how every response on this relay is
            # written. Partly mitigated: a node-side RESET now calls
            # `close_stream`, so the slot is released even while `_drain` is
            # still suspended.
            #
            # Also not a claim about every wait in THIS file: `ws.send`, and the
            # `async for` over the socket, are bounded only by the websockets
            # library's own ping keepalive, which this file neither configures
            # nor mentions.
            #
            # The timeout is idle time, not total time: a client reading a 16 GB
            # render slowly returns credit the whole way down and never comes
            # near it. Five minutes with no byte taken is a peer that has
            # stopped. `_serve`'s handler turns the raise into a RESET, which
            # frees everything the wait was holding.
            await asyncio.wait_for(self._room.wait(), timeout=self._idle)
        self.left -= n

    def grant(self, n: int) -> None:
        self.left += n
        if self.left > 0:
            self._room.set()


def relay_key(psk: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_INFO).derive(psk)


def slot_for(psk: bytes, node_id: str) -> str:
    """The opaque name this node's tunnel is known by.

    Sixteen bytes of an HMAC: long enough that guessing one is hopeless, short
    enough to sit in a URL without being the reason a beacon frame fragments.
    """
    mac = hmac.new(relay_key(psk), f"slot|{node_id}".encode(), sha256).digest()
    return base64.urlsafe_b64encode(mac[:16]).decode("ascii").rstrip("=")


def normalise(relay_url: str) -> str:
    """A relay address with a scheme, defaulting to https.

    `rendezvous.py` already does this for its own node list; without the same
    treatment here a bare `relay.example:47903` produced a URL `websockets`
    cannot dial, and the tunnel retried it forever with an opaque message.
    """
    url = relay_url.strip().rstrip("/")
    return url if "://" in url else f"https://{url}"


def _ws_url(relay_url: str) -> str:
    url = normalise(relay_url)
    if url.startswith("https://"):
        return "wss://" + url[len("https://") :] + "/t"
    if url.startswith("http://"):
        return "ws://" + url[len("http://") :] + "/t"
    return url + "/t"


class RelayTunnel:
    """Holds one WebSocket to one relay and serves the node's app over it."""

    def __init__(
        self,
        relay_url: str,
        node,  # GroupNode; not annotated to avoid a cycle
        *,
        token: str = "",
    ):
        self.relay_url = normalise(relay_url)
        self.node = node
        self.token = token
        self.slot = slot_for(node.psk, node.node_id)
        # The address to hand out for this node, learned from the relay's BOUND
        # frame. Empty until the tunnel is up — a caller that advertises before
        # then would advertise nothing.
        self.public_url = ""
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._connected = asyncio.Event()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def wait_ready(self, timeout: float = 10.0) -> bool:
        with_timeout = asyncio.wait_for(self._connected.wait(), timeout)
        try:
            await with_timeout
        except asyncio.TimeoutError:
            return False
        return True

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            task, self._task = self._task, None
            task.cancel()
            # Only the task's own cancellation is swallowed. Catching
            # CancelledError broadly here ate a cancellation aimed at the
            # CALLER -- and `group serve` calls this during shutdown.
            with contextlib.suppress(Exception):
                await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        """Keep the tunnel up. A relay going away is an outage, not an error.

        The node it serves may be a machine somebody is sitting at for weeks,
        and the relay may be restarted, redeployed, or briefly unreachable.
        Backing off and reconnecting is the difference between "the group works
        again in a minute" and "somebody has to notice".
        """
        delay = RECONNECT_MIN
        while not self._stop.is_set():
            try:
                await self._session()
                delay = RECONNECT_MIN
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - reconnect, whatever it was
                self._connected.clear()
                self.public_url = ""
                logger.info("Relay %s unavailable (%s) — retrying in %.0fs", self.relay_url, e, delay)
                await asyncio.sleep(delay)
                delay = min(RECONNECT_MAX, delay * 2)

    async def _session(self) -> None:
        try:
            import websockets
        except ImportError as e:  # pragma: no cover - declared in pyproject
            raise RuntimeError(
                "relays need the `websockets` package; reinstall the worker"
            ) from e

        # One frame, not two. `MAX_FRAME * 2` was a cushion with no reason
        # attached, and it silently doubled every byte bound on this side:
        # `MAX_BODY_FRAMES` is 64 MiB divided by `MAX_FRAME`, so a relay sending
        # 128 KB frames put 128 MiB on one stream while the count said 1025. The
        # relay holds its own socket to exactly this (`relay.py`,
        # `ws_max_size=MAX_FRAME + _HEADER`); the two sides frame identically,
        # so there is nothing for a cushion to absorb.
        async with websockets.connect(
            _ws_url(self.relay_url),
            max_size=MAX_FRAME + _HEADER,
            # No permessage-deflate, which is not a performance note.
            #
            # `max_size` is measured against the frame the extension produces,
            # and every byte on this tunnel is either a sealed artifact or
            # random-looking ciphertext -- incompressible, so deflate EXPANDS
            # it. A frame packed at exactly `MAX_FRAME + _HEADER` arrived as
            # 65562 bytes and the cap rejected it, which killed the tunnel on
            # the first full-size body frame of a real transfer. Negotiating it
            # away costs nothing we had, removes a 32 KB window per connection
            # from a machine that is holding a model in VRAM, and -- the point
            # here -- makes the cap mean exactly what it says.
            compression=None,
        ) as ws:
            await ws.send(
                pack(BIND, 0, json.dumps(self._bind_request()).encode())
            )
            kind, _sid, payload = unpack(await ws.recv())
            if kind != BOUND:
                raise RuntimeError("relay did not accept the slot")
            info = json.loads(payload or b"{}")
            self.public_url = self._accept_base(info.get("base"))
            # Taken from the relay, but never ABOVE our own ceiling: a limit
            # supplied by the party it constrains is a suggestion. The relay
            # has sent this all along and this side decoded it and dropped it,
            # which reads as a negotiation and was not one.
            try:
                max_streams = min(int(info.get("max_streams") or MAX_STREAMS), MAX_STREAMS)
            except (TypeError, ValueError):
                max_streams = MAX_STREAMS
            max_streams = max(max_streams, 1)
            self._connected.set()
            logger.info("Reachable through %s", self.public_url)

            # Per SESSION, not per tunnel. The relay allocates stream ids from
            # 1 again on every new connection, so a dict that outlived a
            # reconnect let a cancelled task's `finally` delete the *new*
            # stream's queue -- after which its frames were silently dropped
            # and the request hung until the relay's head timeout.
            bodies: dict[int, asyncio.Queue] = {}
            credits: dict[int, _Credit] = {}
            buffered = _Buffered()
            streams: dict[int, asyncio.Task] = {}
            def _refund(queue: asyncio.Queue | None) -> None:
                if queue is None:
                    return
                while True:
                    try:
                        piece = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    if piece is not None:
                        buffered.give(len(piece))

            keepalive = asyncio.create_task(self._keepalive(ws))
            try:
                async for frame in ws:
                    # Re-checked here as well as by `max_size`, for the reason
                    # this module's docstring gives about `_ALLOWED`: a limit
                    # enforced only by the library's configuration is one
                    # `websockets` upgrade or one refactor away from being
                    # absent, and every byte bound below is derived from it.
                    # `relay._pump_tunnel` makes the same check on frames from
                    # this side. Symmetry is the point.
                    if len(frame) > MAX_FRAME + _HEADER:
                        logger.warning("Relay sent an oversized frame — dropping the session")
                        await ws.close(code=1009)
                        return
                    kind, sid, payload = unpack(frame)
                    if kind == OPEN:
                        # Every limit the relay states is re-checked HERE, for
                        # the reason this module's docstring gives about
                        # `_ALLOWED`: the relay's copy of a gate runs on the
                        # untrusted party's machine. That argument was applied
                        # to the method/path gate and to nothing else --
                        # `max_streams` was decoded out of the BOUND frame and
                        # thrown away, and nothing in this file referenced
                        # `MAX_STREAMS` at all. A relay could open a million
                        # streams at ~40 bytes each, and each one cost a Task,
                        # a Queue, a `_Credit`, an `ASGITransport` and an
                        # `AsyncClient`.
                        if len(streams) >= max_streams:
                            await ws.send(pack(RESET, sid, b'{"why":"too many streams"}'))
                            continue
                        if sid in streams:
                            # A repeat of a LIVE sid. Left alone, the second
                            # OPEN overwrites all three registrations, the
                            # first task becomes unreachable and is never
                            # cancelled -- and when it eventually ends, its
                            # done-callback pops the SECOND stream's entries by
                            # key. That request's frames are then dropped, it
                            # hangs on `_body`'s 1800s timeout, and it is no
                            # longer in `streams` for the teardown to cancel.
                            # Which is the same "a finished task deletes a live
                            # stream's queue" defect the per-session dicts were
                            # introduced to fix, reached from the other side.
                            await ws.send(pack(RESET, sid, b'{"why":"stream id already open"}'))
                            continue
                        # The queue is registered HERE, not inside the task.
                        # A GET has no body, so its END arrives immediately
                        # after the OPEN -- before a freshly created task has
                        # had a chance to run -- and would be dropped on the
                        # floor, leaving the request hanging until the relay
                        # timed it out.
                        #
                        # Bounded, because nothing else in this direction is,
                        # and sized by whether this request can have a body at
                        # all: see `MAX_BODY_FRAMES`.
                        head = json.loads(payload or b"{}")
                        method = str(head.get("m") or "").upper()
                        body: asyncio.Queue = asyncio.Queue(
                            maxsize=MAX_BODY_FRAMES
                            if method in _METHODS_WITH_A_BODY
                            else MAX_BODYLESS_FRAMES
                        )
                        bodies[sid] = body
                        credits[sid] = _Credit()
                        task = asyncio.create_task(
                            self._serve(ws, sid, head, body, credits[sid], buffered)
                        )
                        streams[sid] = task
                        # Without this the dict only ever grows: a worker polls
                        # every ten seconds for weeks, and each finished Task
                        # is retained with its result forever. That part is a
                        # live leak and the reason the callback exists.
                        #
                        # `is _t` rather than a bare pop is load-bearing, and
                        # the paragraph that used to stand here said the
                        # opposite. It argued that the QueueFull branch below
                        # `await`s a RESET before this loop reads another
                        # frame, so the cancelled task has certainly run and
                        # this callback has certainly fired by the time a
                        # second OPEN for the sid arrives -- "the window is
                        # closed by the ordering, not by the guard".
                        #
                        # asyncio promises none of that. `await ws.send(...)`
                        # yields to the loop; it does not promise that a
                        # cancelled task is scheduled before this coroutine
                        # resumes, nor that a done-callback -- which
                        # `call_soon`s onto the NEXT loop iteration -- has run
                        # by then. Both are true in practice today and neither
                        # is guaranteed, and the failure if they stop being
                        # true is silent: a finished task's callback pops the
                        # SECOND stream's registrations, its frames go on the
                        # floor, and the request hangs to `_body`'s 1800s
                        # timeout with nothing logged.
                        #
                        # So it stays because it is the thing that makes the
                        # invariant hold, not because it is a cheap ornament on
                        # an invariant something else guarantees. The invariant
                        # -- a finished task must never
                        # delete a live stream's registrations -- is the one
                        # this file has already got wrong twice, once per
                        # session-scoped dict and once per duplicate sid. Add an
                        # `await` between the pop and the cancel below, or move
                        # the RESET after the next read, and the ordering stops
                        # helping at all. It is pinned structurally for that
                        # reason; a behavioural test here would be pinning the
                        # scheduler, and a test that pins the scheduler passes
                        # until the day the thing it is protecting against
                        # actually happens.
                        def _forget(_t, s=sid):
                            if streams.get(s) is _t:
                                streams.pop(s, None)
                                # Refunded, or the budget leaks whatever the
                                # app had not read when its request ended --
                                # and a session that serves enough cancelled
                                # uploads eventually refuses every stream while
                                # holding nothing at all.
                                _refund(bodies.pop(s, None))
                                credits.pop(s, None)

                        task.add_done_callback(_forget)
                    elif kind == WINDOW:
                        # A control frame, and it must NOT go in the body
                        # queue: a relay that interleaved it before END would
                        # otherwise inject its bytes into the request the app
                        # sees.
                        credit = credits.get(sid)
                        if credit is not None and len(payload) >= 4:
                            credit.grant(struct.unpack(">I", payload[:4])[0])
                    elif kind == RESET:
                        task = streams.get(sid)
                        if task is not None:
                            task.cancel()
                    elif kind in (DATA, END):
                        queue = bodies.get(sid)
                        if queue is not None:
                            # Charged BEFORE the put, refunded if the put is
                            # refused, so the counter never runs ahead of what
                            # is actually resident. An END carries no payload
                            # and costs nothing.
                            charged = kind == DATA and len(payload) > 0
                            room = not charged or buffered.take(len(payload))
                            try:
                                if not room:
                                    raise asyncio.QueueFull
                                queue.put_nowait(None if kind == END else payload)
                            except asyncio.QueueFull:
                                if room and charged:
                                    buffered.give(len(payload))
                                # The relay is sending a request body faster
                                # than the app reads it -- or, the case that
                                # made an unbounded queue an OOM primitive,
                                # sending one for a method that has no body,
                                # where nothing will EVER read it. Drop this
                                # stream, not the connection: the same answer
                                # `relay._pump_tunnel` gives for the
                                # mirror-image overrun.
                                logger.warning(
                                    "Relay overran stream %d's %s - resetting it",
                                    sid,
                                    "body queue" if room else "share of the session buffer",
                                )
                                offender = streams.pop(sid, None)
                                _refund(bodies.pop(sid, None))
                                credits.pop(sid, None)
                                if offender is not None:
                                    offender.cancel()
                                with contextlib.suppress(Exception):
                                    await ws.send(
                                        pack(RESET, sid, b'{"why":"body queue overrun"}')
                                    )
            finally:
                keepalive.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await keepalive
                for task in streams.values():
                    task.cancel()
                self._connected.clear()
                self.public_url = ""

    def _accept_base(self, base: Any) -> str:
        """The public URL for this node, built from the relay we DIALLED.

        Only the path is taken from what the relay said. See the module
        docstring: `node.py` mints every upload URL from `request.base_url`, so
        a relay that could name the host would be choosing where every worker
        in the group sends its renders.
        """
        from urllib.parse import urlsplit

        path = urlsplit(str(base or "")).path.rstrip("/")
        if not path.startswith("/"):
            path = "/" + path if path else ""
        return self.relay_url + path

    def _prefix(self) -> str:
        """The path the relay serves this node under, e.g. `/x/<slot>`."""
        from urllib.parse import urlsplit

        return urlsplit(self.public_url).path.rstrip("/") if self.public_url else ""

    def _bind_request(self) -> dict[str, Any]:
        """The slot, and a token if this relay is private. Nothing else.

        Specifically NOT `sha256(gid)`, which an earlier version sent for an
        operator allowlist. That value is byte-identical to the rendezvous
        topic, so it handed anyone running both services the mapping from slot
        to group -- and, since the gid is a public key pasted into every
        invite, let any ex-member confirm that a given relay carries their old
        group and count its slots. See the module docstring.
        """
        request: dict[str, Any] = {"slot": self.slot}
        if self.token:
            request["token"] = self.token
        return request

    async def _keepalive(self, ws) -> None:
        while True:
            await asyncio.sleep(KEEPALIVE)
            await ws.send(pack(PING, 0))

    async def _body(self, body: asyncio.Queue, buffered: _Buffered) -> Any:
        """Hand the request to httpx as it arrives.

        Draining this into a list first is what the previous version did, and
        it defeated both of `node.py`'s size caps: they abort mid-stream
        precisely so a hostile body is never all resident at once, and by the
        time they saw a byte the whole thing had been assembled here twice
        (once in the list, once in the join). A relay could then OOM any node
        that dialled it by sending DATA frames and never an END.

        The size check that used to live here did nothing -- see
        `MAX_BODY_FRAMES`, which is where the bound is now and where the bytes
        were all along. This function holds one frame.
        """
        while True:
            piece = await asyncio.wait_for(body.get(), timeout=1800)
            if piece is None:
                return
            # Refunded on the way OUT, not on the way in: the budget measures
            # what is resident, and a frame stops being resident when the app
            # has it. Doing this before the `yield` rather than after is
            # deliberate -- httpx may never resume us, and a refund that only
            # happens on resumption would leak the last frame of every
            # abandoned upload.
            buffered.give(len(piece))
            yield piece

    async def _serve(
        self,
        ws,
        sid: int,
        head: dict[str, Any],
        body: asyncio.Queue,
        credit: _Credit,
        buffered: _Buffered,
    ) -> None:
        """Run one relayed request through the node's own ASGI app."""
        try:
            path = str(head.get("p") or "").lstrip("/")
            method = str(head.get("m") or "GET")
            if not _allowed(method, path):
                # The same gate runs on the relay. That is exactly why it
                # cannot be the only copy -- it runs on the untrusted party's
                # machine, and `GroupNode.app` has routes (`/openapi.json`)
                # that were never meant to be reachable from one.
                await ws.send(pack(HEAD, sid, b'{"s":403,"h":{}}'))
                await ws.send(pack(END, sid))
                return
            path = "/" + path
            query = str(head.get("q") or "")
            # `root_path` is what makes the slot prefix work in both
            # directions at once. Starlette strips it before routing, so the
            # node's own `/g/hello` matches; and it keeps it in
            # `request.base_url`, which is what `node.py` mints blob URLs
            # from. Without it, either the routes 404 or every worker is
            # handed an upload URL missing the prefix that reaches this
            # machine at all.
            transport = httpx.ASGITransport(
                app=self.node.app,
                root_path=self._prefix(),
                # The relay's per-peer label. Truncated because it is a
                # remote string that is retained per session and rendered in
                # the panel, and the frame it arrives in may be ~128 KB; a
                # label is at most `relay-` plus twelve hex.
                client=(str(head.get("c") or "relay")[:64], 0),
            )
            async with httpx.AsyncClient(
                transport=transport,
                # The relay's public prefix, because the node mints blob URLs
                # from `request.base_url`.
                base_url=self.public_url or self.relay_url,
                follow_redirects=False,
                timeout=1800,
            ) as client:
                # Streamed, not buffered. The reply to `GET /g/blob/...` is a
                # finished render, and holding one in memory here would undo
                # the streaming the rest of the path is careful about.
                headers = {k: str(v) for k, v in (head.get("h") or {}).items()}
                # httpx will not stream a body for a method that has none, and
                # a GET arrives with an immediate END either way.
                content = (
                    self._body(body, buffered)
                    if method.upper() in ("POST", "PUT", "PATCH")
                    else None
                )
                async with client.stream(
                    method,
                    path + (f"?{query}" if query else ""),
                    content=content,
                    headers=headers,
                ) as resp:
                    await ws.send(
                        pack(
                            HEAD,
                            sid,
                            json.dumps(
                                {"s": resp.status_code, "h": dict(resp.headers)}
                            ).encode(),
                        )
                    )
                    async for chunk in resp.aiter_bytes(MAX_FRAME):
                        # Blocks once WINDOW_INITIAL bytes are unacknowledged,
                        # so a 4 GB artifact never sits in the relay's memory
                        # and never head-of-line-blocks the other requests
                        # sharing this tunnel.
                        await credit.spend(len(chunk))
                        await ws.send(pack(DATA, sid, chunk))
                await ws.send(pack(END, sid))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad request, not the tunnel
            logger.warning("Relayed request failed: %s", e)
            with_reason = json.dumps({"why": str(e)[:200]}).encode()
            with contextlib.suppress(Exception):
                await ws.send(pack(RESET, sid, with_reason))

