"""The group transport, end to end and at its edges.

The client/node tests drive the real `GroupNode` ASGI app through httpx rather
than faking either side, so the actual handshake, the actual AES-GCM frames and
the actual FastAPI routing all run. What is skipped is only the socket.

Most of these are failing-closed tests. The interesting question about a
credential-carrying transport is never "does the happy path work" — it is
whether a wrong key, a replayed frame or a ticket for another group gets in.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time

import httpx
import pytest

from worker_agent.group import CAP_EXECUTE, CAP_SUBMIT, Discovery, Group, verify
from worker_agent.p2p import beacon as beacon_mod
from worker_agent.p2p import client as client_mod
from worker_agent.p2p import node as node_mod
from worker_agent.p2p.beacon import Peer, StaticOnly
from worker_agent.p2p.blobcrypt import (
    BlobCryptError,
    blob_key,
    key_from_b64,
    open_bytes,
    seal_bytes,
)
from worker_agent.p2p.client import GroupTransport, GroupTransportError
from worker_agent.p2p.node import (
    MAX_REVOCATION_CALLS,
    MAX_SESSIONS,
    SESSION_IDLE,
    GroupNode,
    Live,
)
from worker_agent.p2p.wire import (
    WireError,
    client_finish,
    client_hello,
    server_accept,
)
from worker_agent.revocation import RevocationList
from worker_agent.transport import Transport, TransportPollError
from worker_agent.transport_multi import (
    BACKOFF_BASE,
    BACKOFF_MAX,
    BACKOFF_MAX_MISSES,
    MultiTransport,
    Source,
)

ENDPOINT = "http://test"


def _group(name: str = "Studio") -> Group:
    return Group.create(name, Discovery(profile="lan"))


def _node_and_client(
    group: Group, ticket: str | None = None, **kwargs
) -> tuple[GroupNode, GroupTransport]:
    node = GroupNode(ticket or group.issue())
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    transport = GroupTransport(
        kwargs.pop("member_ticket", None) or group.issue(),
        client=http,
        discovery=StaticOnly([ENDPOINT]),
        **kwargs,
    )
    return node, transport


# -- wire ------------------------------------------------------------------


def test_handshake_gives_both_sides_the_same_channel():
    g = _group()
    ticket = g.issue()
    hello, pending = client_hello(ticket, g.psk)
    reply, server_session, seen = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client_session = client_finish(reply, pending)

    assert seen.caps == {CAP_SUBMIT, CAP_EXECUTE}
    seq = client_session.next_seq()
    blob = client_session.seal({"op": "poll"}, seq)
    assert server_session.open(blob, server_session.accept_seq(seq)) == {"op": "poll"}
    back = server_session.seal({"ok": True}, seq)
    assert client_session.open(back, seq) == {"ok": True}


def test_a_server_without_the_group_key_gets_nothing_out_of_the_hello():
    """Now the first thing an impostor hits, before any key exchange.

    It used to get as far as producing a reply the client then rejected. With
    the ticket sealed, it cannot even read what was sent to it — which is the
    point: the credential is no longer sitting in the plaintext body waiting
    for whoever happens to receive it.
    """
    g = _group()
    hello, _pending = client_hello(g.issue(), g.psk)
    impostor = b"\x01" * 32
    with pytest.raises(WireError, match="not sealed under this group"):
        server_accept(hello, expected_gid=g.gid, psk=impostor)


def test_the_ticket_is_not_in_the_hello_anywhere_a_listener_can_read_it():
    """The regression that matters most in this file.

    A ticket carries the group's pre-shared key, so a hello that names it in
    the clear hands a passive listener permanent membership. This asserts on
    the serialised body, not on the dict, because a nested field would have
    been just as fatal and just as easy to miss.
    """
    g = _group()
    ticket = g.issue()
    hello, _pending = client_hello(ticket, g.psk)
    on_the_wire = json.dumps(hello)
    assert ticket not in on_the_wire
    assert g.gid not in on_the_wire
    # and the psk itself, in the encoding a ticket carries it in
    assert base64.urlsafe_b64encode(g.psk).decode().rstrip("=") not in on_the_wire


def test_a_hello_cannot_be_lifted_onto_a_different_ephemeral_key():
    """Otherwise a listener could take a recorded credential, pair it with a
    key it owns, and open a session as a member."""
    g = _group()
    stolen, _p = client_hello(g.issue(), g.psk)
    fresh, _q = client_hello(g.issue(), g.psk)
    spliced = dict(fresh)
    spliced["sealed"] = stolen["sealed"]
    with pytest.raises(WireError, match="not sealed under this group"):
        server_accept(spliced, expected_gid=g.gid, psk=g.psk)


def test_the_server_names_itself_so_a_client_can_check_it():
    g = _group()
    node_ticket = g.issue()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, _s, _t = server_accept(
        hello, expected_gid=g.gid, psk=g.psk, own_ticket=node_ticket
    )
    assert client_finish(reply, pending).peer_ticket == node_ticket


def test_a_version_1_handshake_is_refused_rather_than_tolerated():
    """Accepting it would let anyone who can tamper with one message downgrade
    a session back to the one that leaked the group key."""
    g = _group()
    hello, _pending = client_hello(g.issue(), g.psk)
    hello["v"] = 1
    with pytest.raises(WireError, match="unsupported handshake version"):
        server_accept(hello, expected_gid=g.gid, psk=g.psk)


def test_a_ticket_from_another_group_is_refused():
    a, b = _group("A"), _group("B")
    hello, _pending = client_hello(b.issue(), b.psk)
    with pytest.raises(WireError):
        server_accept(hello, expected_gid=a.gid, psk=a.psk)


def test_an_expired_ticket_is_refused_by_the_handshake():
    g = _group()
    old = g.issue(ttl=60, now=int(time.time()) - 100_000)
    hello, _pending = client_hello(old, g.psk)
    with pytest.raises(WireError):
        server_accept(hello, expected_gid=g.gid, psk=g.psk)


def test_a_replayed_frame_is_refused():
    """Without this a listener could re-send a captured `complete`."""
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client = client_finish(reply, pending)

    seq = client.next_seq()
    blob = client.seal({"op": "complete"}, seq)
    server.open(blob, server.accept_seq(seq))
    with pytest.raises(WireError):
        server.accept_seq(seq)


def test_a_counter_that_goes_backwards_is_refused():
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client_finish(reply, pending)
    server.accept_seq(5)
    with pytest.raises(WireError):
        server.accept_seq(4)


def test_true_is_not_accepted_as_counter_one():
    """`bool` is an `int` subclass; `True == 1` would otherwise sail through."""
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client_finish(reply, pending)
    with pytest.raises(WireError):
        server.accept_seq(True)


def test_a_tampered_frame_does_not_decrypt():
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client = client_finish(reply, pending)
    seq = client.next_seq()
    blob = client.seal({"op": "poll"}, seq)
    flipped = ("A" if blob[3] != "A" else "B").join([blob[:3], blob[4:]])
    with pytest.raises(WireError):
        server.open(flipped, server.accept_seq(seq))


def test_a_frame_cannot_be_replayed_into_the_other_direction():
    """Directions use different keys, so a c2s frame is meaningless as s2c."""
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client = client_finish(reply, pending)
    seq = client.next_seq()
    blob = client.seal({"op": "poll"}, seq)
    with pytest.raises(WireError):
        client.open(blob, seq)  # our own outbound frame, read as inbound


def test_a_reply_is_bound_to_its_request_position():
    g = _group()
    hello, pending = client_hello(g.issue(), g.psk)
    reply, server, _t = server_accept(hello, expected_gid=g.gid, psk=g.psk)
    client = client_finish(reply, pending)
    answer_to_1 = server.seal({"n": 1}, 1)
    with pytest.raises(WireError):
        client.open(answer_to_1, 2)


def test_a_ticket_with_no_transport_key_cannot_open_a_channel():
    g = _group()
    g.psk = b""  # a group minted before groups could talk
    with pytest.raises(ValueError, match="no transport key"):
        GroupTransport(g.issue())


# -- beacon ----------------------------------------------------------------


def test_a_beacon_verifies_under_the_group_key_and_nothing_else():
    psk = b"\x02" * 32
    packet = beacon_mod.encode({"gid": "x", "nid": "n", "ep": "http://h:1", "t": time.time()}, psk)
    assert beacon_mod.decode(packet, psk) is not None
    assert beacon_mod.decode(packet, b"\x03" * 32) is None


def test_a_stale_beacon_is_ignored():
    """Otherwise a captured announcement steers members at an old address."""
    psk = b"\x02" * 32
    packet = beacon_mod.encode(
        {"gid": "x", "nid": "n", "ep": "http://h:1", "t": time.time() - 10_000}, psk
    )
    assert beacon_mod.decode(packet, psk) is None


@pytest.mark.parametrize("junk", [b"", b"hello", b"NALB1.zzz", b"NALB1.a.b.c", b"\xff\xfe"])
def test_beacon_decoding_never_raises_on_junk(junk):
    assert beacon_mod.decode(junk, b"\x02" * 32) is None


def test_static_peers_never_expire():
    b = beacon_mod.Beacon("gid", b"\x02" * 32, node_id="me", static_peers=["1.2.3.4:47900"])
    assert [p.endpoint for p in b.peers()] == ["http://1.2.3.4:47900"]


def test_a_discovered_peer_outranks_a_configured_one():
    b = beacon_mod.Beacon("gid", b"\x02" * 32, node_id="me", static_peers=["1.2.3.4:47900"])
    b._absorb(
        beacon_mod.encode(
            {"gid": "gid", "nid": "other", "ep": "http://x:47900", "t": time.time()},
            b"\x02" * 32,
        ),
        ("10.0.0.9", 47901),
    )
    assert b.peers()[0].endpoint == "http://10.0.0.9:47900"


def test_the_source_address_wins_over_the_advertised_one():
    """A peer that advertises an unreachable interface is still reachable."""
    b = beacon_mod.Beacon("gid", b"\x02" * 32, node_id="me")
    b._absorb(
        beacon_mod.encode(
            {"gid": "gid", "nid": "o", "ep": "http://192.168.99.99:47900", "t": time.time()},
            b"\x02" * 32,
        ),
        ("10.0.0.9", 47901),
    )
    assert b.peers()[0].endpoint == "http://10.0.0.9:47900"


# -- node + client, end to end ---------------------------------------------


async def test_a_job_goes_in_one_end_and_out_the_other():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {"prompt": "a cat"})
        job = await transport.poll("worker-1", "wan2gp", 1)
        assert job is not None
        assert job["job_id"] == job_id
        assert job["params"] == {"prompt": "a cat"}

        await transport.progress(job_id, "worker-1", {"progress": 0.5})
        assert node.job(job_id).progress == 0.5

        result = await transport.complete(job_id, "worker-1", {"result_text": "done"})
        assert result["earned"] == 0.0  # a group bills nothing, ever
        assert node.job(job_id).state == "done"
    finally:
        await transport.aclose()


async def test_an_idle_group_is_idle_and_not_an_error():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        assert await transport.poll("worker-1", "wan2gp", 1) is None
    finally:
        await transport.aclose()


async def test_a_worker_that_cannot_serve_a_model_is_not_given_it():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        node.submit_local("t2v", "wan2gp", {})
        assert await transport.poll("worker-1", "ollama", 1) is None
        # ...and the job is still there for someone who can.
        job = await transport.poll("worker-2", "wan2gp", 1)
        assert job is not None
    finally:
        await transport.aclose()


async def test_a_released_job_goes_back_in_the_queue():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        await transport.release(job_id, "worker-1", {"reason": "no VRAM"})
        assert node.job(job_id).state == "queued"
        assert (await transport.poll("worker-2", "wan2gp", 1))["job_id"] == job_id
    finally:
        await transport.aclose()


async def test_a_failed_job_is_terminal():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        await transport.fail(job_id, "worker-1", {"error": "OOM"})
        assert node.job(job_id).state == "failed"
        assert await transport.poll("worker-2", "wan2gp", 1) is None
    finally:
        await transport.aclose()


async def test_a_submit_only_ticket_is_refused_as_a_worker():
    g = _group()
    with pytest.raises(ValueError, match="execute"):
        GroupTransport(g.issue(caps=[CAP_SUBMIT]), discovery=StaticOnly([ENDPOINT]))


async def test_an_execute_only_ticket_cannot_queue_work():
    g = _group()
    node, transport = _node_and_client(g, member_ticket=g.issue(caps=[CAP_EXECUTE]))
    try:
        with pytest.raises(GroupTransportError, match="may not queue"):
            await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()


async def test_a_ticket_from_a_different_group_is_refused_at_the_door():
    mine, theirs = _group("Mine"), _group("Theirs")
    node = GroupNode(mine.issue())
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    transport = GroupTransport(
        theirs.issue(), client=http, discovery=StaticOnly([ENDPOINT])
    )
    try:
        with pytest.raises(GroupTransportError):
            await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()


async def test_a_result_file_makes_the_full_round_trip():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        info = await transport.upload_url(job_id, "worker-1", "out.mp4", "video/mp4")
        assert "/g/blob/" in info["upload_url"]

        # The same two-step upload HubTransport drives, against a peer -- but
        # sealed on the way out, which is what `encrypt_key` in the reply is
        # for. The node stores ciphertext it cannot read.
        key = key_from_b64(info["encrypt_key"])
        sealed = b"".join(seal_bytes(b"video-bytes", key))
        put = await transport._client.put(info["upload_url"], content=sealed)
        assert put.status_code == 200
        got = await transport._client.get(info["result_url"])
        assert got.content != b"video-bytes"
        assert open_bytes(got.content, key) == b"video-bytes"
    finally:
        await transport.aclose()


async def test_the_blob_key_is_the_group_s_and_nobody_else_s():
    """A stranger holding the token and the ciphertext still holds nothing."""
    g = _group()
    node, transport = _node_and_client(g)
    other = _group("Someone Else")
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        info = await transport.upload_url(job_id, "worker-1", "out.mp4", "video/mp4")

        token = info["upload_url"].rsplit("/", 1)[-1]
        assert key_from_b64(info["encrypt_key"]) == blob_key(verify(g.issue()).psk, token)
        assert key_from_b64(info["encrypt_key"]) != blob_key(verify(other.issue()).psk, token)
    finally:
        await transport.aclose()


async def test_a_truncated_upload_is_refused_rather_than_saved_short():
    """The failure mode worth engineering against: a stream that simply stops
    decrypts into a shorter, valid-looking video, and nobody attributes that to
    an attack."""
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        info = await transport.upload_url(job_id, "worker-1", "out.mp4", "video/mp4")
        key = key_from_b64(info["encrypt_key"])
        sealed = b"".join(seal_bytes(b"a" * 5000, key))

        await transport._client.put(info["upload_url"], content=sealed[:-40])
        got = await transport._client.get(info["result_url"])
        with pytest.raises(BlobCryptError, match="truncated"):
            open_bytes(got.content, key)
    finally:
        await transport.aclose()


async def test_another_member_cannot_take_over_a_job_it_is_not_running():
    """Authority over a claimed job is the ticket that claimed it.

    It used to be `worker_id`, a string the caller picks for itself and which
    `register` announces to the whole group — so any member could name the
    holder of a job and be believed. That bought `complete` with an arbitrary
    result URL, and an `upload_url` for somebody else's render complete with
    the key to seal a replacement under.
    """
    g = _group()
    node = GroupNode(g.issue())

    def member(ticket: str) -> GroupTransport:
        http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT
        )
        return GroupTransport(ticket, client=http, discovery=StaticOnly([ENDPOINT]))

    holder, interloper = member(g.issue()), member(g.issue())
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await holder.poll("worker-1", "wan2gp", 1)

        # Claiming to *be* worker-1 buys nothing any more.
        with pytest.raises(GroupTransportError):
            await interloper.upload_url(job_id, "worker-1", "out.mp4", "video/mp4")
        await interloper.complete(job_id, "worker-1", {"result_url": "http://evil/x"})
        assert node.job(job_id).state == "running"
        assert node.job(job_id).result == {}

        # while the machine actually running it is unaffected
        assert "upload_url" in await holder.upload_url(job_id, "worker-1", "o.mp4", "video/mp4")
    finally:
        await holder.aclose()
        await interloper.aclose()


async def test_a_job_nobody_has_claimed_cannot_be_completed():
    """The old check only looked at a non-empty `claimed_by`, so a queued job
    — where it is empty — fell straight through to the completion branch."""
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.complete(job_id, "not-really", {"result_url": "http://evil/x"})
        assert node.job(job_id).state == "queued"
        assert node.job(job_id).result == {}
    finally:
        await transport.aclose()


async def test_the_health_endpoint_does_not_confirm_which_group_this_is():
    """It is reachable without a ticket, so it must not be an oracle."""
    g = _group("Very Secret Studio")
    node = GroupNode(g.issue())
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    body = (await http.get("/g/health")).json()
    await http.aclose()
    assert "Secret" not in str(body)
    assert g.gid not in str(body)


async def test_the_client_re_handshakes_when_a_node_forgets_it():
    g = _group()
    node, transport = _node_and_client(g)
    try:
        node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        node._sessions.clear()  # as if the node had restarted
        node.submit_local("t2v", "wan2gp", {})
        assert await transport.poll("worker-1", "wan2gp", 1) is not None
    finally:
        await transport.aclose()


async def test_a_long_poll_returns_as_soon_as_work_arrives():
    g = _group()
    node, transport = _node_and_client(g)

    async def submit_shortly() -> None:
        await asyncio.sleep(0.05)
        node.submit_local("t2v", "wan2gp", {})

    try:
        started = time.monotonic()
        _task = asyncio.create_task(submit_shortly())
        job = await transport.poll("worker-1", "wan2gp", 5)
        assert job is not None
        assert time.monotonic() - started < 3  # not the full 5s timeout
        await _task
    finally:
        await transport.aclose()


async def test_group_transport_satisfies_the_transport_protocol():
    g = _group()
    _node, transport = _node_and_client(g)
    try:
        assert isinstance(transport, Transport)
    finally:
        await transport.aclose()


# -- both at once ----------------------------------------------------------


class _Fake:
    """A transport that hands out a fixed list of jobs, then nothing."""

    def __init__(
        self,
        name: str,
        jobs: list[dict] | None = None,
        explode: bool = False,
        explode_status: int = 503,
        explode_detail: str = "",
        complete_raises: Exception | None = None,
        reachable: bool | None = None,
    ):
        self.name = name
        self.jobs = list(jobs or [])
        # The request that follows a multi-gigabyte upload is the one that
        # times out, so a failing `complete` is the ordinary case, not exotic.
        self.complete_raises = complete_raises
        # `None` = no opinion, i.e. a transport with no `reached_a_peer` at all,
        # which is what `HubTransport` is.
        self.reachable = reachable
        self.explode = explode
        # 503 unless asked otherwise: 404 means something quite different (the
        # source has no row for this worker) and gets its own repair.
        self.explode_status = explode_status
        # The body matters for 403: "no such capability" is repairable and
        # "not your worker" is not, and only the text separates them.
        self.explode_detail = explode_detail
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    async def register(self, payload):
        self.calls.append(("register", ""))
        return {"who": self.name}

    async def poll(self, worker_id, capabilities, timeout):
        self.calls.append(("poll", str(timeout)))
        if self.explode:
            raise TransportPollError(self.explode_status, self.explode_detail)
        return self.jobs.pop(0) if self.jobs else None

    async def progress(self, job_id, worker_id, payload):
        self.calls.append(("progress", job_id))

    async def upload_url(self, job_id, worker_id, filename, content_type):
        self.calls.append(("upload_url", job_id))
        return {"upload_url": f"{self.name}/u", "result_url": f"{self.name}/r"}

    async def complete(self, job_id, worker_id, body):
        self.calls.append(("complete", job_id))
        if self.complete_raises is not None:
            raise self.complete_raises
        return {"earned": 1.0}

    async def fail(self, job_id, worker_id, payload):
        self.calls.append(("fail", job_id))

    async def release(self, job_id, worker_id, payload):
        self.calls.append(("release", job_id))

    async def aclose(self):
        self.closed = True

    def __getattr__(self, name):
        # `reached_a_peer` exists only when this fake was built with an opinion,
        # so the "transport does not model the question" path is exercised by
        # every other test in this file rather than by a special case.
        if name == "reached_a_peer" and self.__dict__.get("reachable") is not None:
            return lambda: self.__dict__["reachable"]
        raise AttributeError(name)


async def test_the_group_is_asked_before_the_network():
    group = _Fake("group", [{"job_id": "g1"}])
    hub = _Fake("hub", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    assert (await multi.poll("w", "m", 10))["job_id"] == "g1"
    # ...and the hub was never polled, so its job is NOT claimed and stranded.
    assert hub.calls == []


async def test_the_network_fills_the_idle_time():
    group = _Fake("group", [])
    hub = _Fake("hub", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    assert (await multi.poll("w", "m", 10))["job_id"] == "h1"


async def test_the_probed_source_does_not_eat_the_hubs_long_poll():
    group = _Fake("group", [])
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.poll("w", "m", 10)
    assert group.calls == [("poll", "2")]
    # 8, not 10: the whole round now fits inside the timeout the caller asked
    # for, rather than the probe being added on top of it.
    assert hub.calls == [("poll", "8")]


async def test_the_group_probes_are_capped_in_total_not_per_group():
    """The cost that would otherwise grow with every group a user joins.

    At a flat probe each, five groups burn ten seconds before the hub's long
    poll starts — and a shorter hub poll means more polls, a cost paid by every
    worker on the network because one user joined some groups.
    """
    groups = [_Fake(f"g{i}", []) for i in range(5)]
    hub = _Fake("hub", [])
    multi = MultiTransport(
        [Source(f"g{i}", g) for i, g in enumerate(groups)]
        + [Source("nal-net", hub, tier=1)]
    )
    await multi.poll("w", "m", 10)
    spent = sum(int(g.calls[0][1]) for g in groups)
    assert spent == 5  # half the poll, split five ways
    assert hub.calls == [("poll", "5")]


async def test_groups_in_one_tier_take_turns():
    """Strict order between two peer groups starves the second forever, with
    nothing anywhere saying so — and unlike the hub, which is explicitly
    opportunistic filler, both are people waiting at their desks."""
    a = _Fake("a", [{"job_id": "a1"}, {"job_id": "a2"}])
    b = _Fake("b", [{"job_id": "b1"}, {"job_id": "b2"}])
    multi = MultiTransport([Source("a", a, key="a"), Source("b", b, key="b")])
    got = [(await multi.poll("w", "m", 10))["job_id"] for _ in range(4)]
    assert got == ["a1", "b1", "a2", "b2"]


async def test_a_lower_tier_still_wins_outright():
    """Taking turns is within a tier. A group the user marked as coming first
    comes first."""
    urgent = _Fake("urgent", [{"job_id": "u1"}])
    other = _Fake("other", [{"job_id": "o1"}])
    multi = MultiTransport(
        [Source("urgent", urgent, tier=0), Source("other", other, tier=1)]
    )
    assert (await multi.poll("w", "m", 10))["job_id"] == "u1"
    assert other.calls == []


async def test_a_dead_source_is_backed_off_rather_than_probed_forever():
    """`failing` only ever suppressed the log line. The probe itself still ran
    every cycle, for as long as the worker lived."""
    dead = _Fake("dead", [])
    dead.explode = True
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("dead", dead), Source("nal-net", hub, tier=1)])
    for _ in range(5):
        await multi.poll("w", "m", 10)
    assert len(dead.calls) == 1
    assert len(hub.calls) == 5


async def test_a_source_that_comes_back_is_asked_again():
    dead = _Fake("dead", [])
    dead.explode = True
    hub = _Fake("hub", [])
    source = Source("dead", dead)
    multi = MultiTransport([source, Source("nal-net", hub, tier=1)])
    await multi.poll("w", "m", 10)
    dead.explode = False
    source.next_try = 0.0  # the backoff elapsing
    await multi.poll("w", "m", 10)
    assert len(dead.calls) == 2


async def test_who_owns_a_job_survives_the_worker_restarting(tmp_path):
    """The only case the fallback used to cover — and with two sources it
    misrouted a hub job's `complete` into a group half the time."""
    state = tmp_path / "job-owners.json"
    group = _Fake("group", [{"job_id": "g1"}])
    hub = _Fake("hub", [])
    first = MultiTransport(
        [Source("group", group, key="group:abc"), Source("nal-net", hub, tier=1)],
        state_file=state,
    )
    await first.poll("w", "m", 10)

    group2, hub2 = _Fake("group", []), _Fake("hub", [])
    reborn = MultiTransport(
        [Source("group", group2, key="group:abc"), Source("nal-net", hub2, tier=1)],
        state_file=state,
    )
    await reborn.complete("g1", "w", {})
    assert [c[0] for c in group2.calls] == ["complete"]
    assert hub2.calls == []


async def test_a_job_from_a_group_this_machine_has_left_is_not_misrouted(tmp_path):
    state = tmp_path / "job-owners.json"
    state.write_text('{"v": 1, "owners": {"g1": "group:gone"}}', encoding="utf-8")
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("nal-net", hub, key="nal-net")], state_file=state)
    assert multi._owner == {}


async def test_a_jobs_own_source_gets_every_later_call():
    """Misrouting `complete` would bill a customer for work nobody ordered."""
    group = _Fake("group", [{"job_id": "g1"}])
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.poll("w", "m", 10)
    await multi.progress("g1", "w", {})
    await multi.upload_url("g1", "w", "f.mp4", "video/mp4")
    await multi.complete("g1", "w", {})
    assert [c[0] for c in group.calls] == ["poll", "progress", "upload_url", "complete"]
    # The hub was never even asked -- the group answered first -- so there is
    # no second claim sitting somewhere waiting for a watchdog.
    assert hub.calls == []


async def test_a_dead_hub_does_not_stop_a_working_group():
    group = _Fake("group", [{"job_id": "g1"}])
    hub = _Fake("hub", explode=True)
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    assert (await multi.poll("w", "m", 10))["job_id"] == "g1"


async def test_a_dead_group_does_not_stop_the_network():
    group = _Fake("group", explode=True)
    hub = _Fake("hub", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    assert (await multi.poll("w", "m", 10))["job_id"] == "h1"


async def test_only_when_everything_is_down_does_the_loop_back_off():
    multi = MultiTransport(
        [Source("group", _Fake("group", explode=True)), Source("hub", _Fake("hub", explode=True))]
    )
    with pytest.raises(TransportPollError):
        await multi.poll("w", "m", 10)


async def test_registration_reaches_every_source():
    group, hub = _Fake("group"), _Fake("hub")
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w"})
    assert ("register", "") in group.calls
    assert ("register", "") in hub.calls


async def test_closing_closes_them_all_even_if_one_throws():
    class Broken(_Fake):
        async def aclose(self):
            raise RuntimeError("nope")

    good = _Fake("good")
    multi = MultiTransport([Source("bad", Broken("bad")), Source("good", good)])
    await multi.aclose()
    assert good.closed


async def test_multi_transport_satisfies_the_transport_protocol():
    assert isinstance(MultiTransport([Source("a", _Fake("a"))]), Transport)


def test_a_multi_transport_with_no_sources_is_refused():
    with pytest.raises(ValueError):
        MultiTransport([])


def test_tracked_jobs_are_bounded():
    """A worker runs for weeks; an unbounded dict is a leak whatever the intent."""
    from worker_agent.transport_multi import MAX_TRACKED

    src = Source("a", _Fake("a"))
    multi = MultiTransport([src])
    for i in range(MAX_TRACKED + 50):
        multi._remember(f"job-{i}", src)
    assert len(multi._owner) <= MAX_TRACKED
    assert len(multi._order) <= MAX_TRACKED


# -- invariants ------------------------------------------------------------


def test_the_group_path_never_touches_an_account():
    """The promise is "no NAL account". Enforced, not trusted."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "worker_agent"
    for name in ("p2p/wire.py", "p2p/beacon.py", "p2p/node.py", "p2p/client.py", "group.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "worker_agent.auth" not in text, name
        assert "api_key" not in text, name
        assert "Bearer" not in text, name


def test_the_group_path_never_bills():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "worker_agent"
    node = (root / "p2p" / "node.py").read_text(encoding="utf-8")
    # The field appears in exactly one place in the code, hard-coded to zero.
    # (Counting the quoted form on purpose: the prose above it explains why,
    # and a comment saying "earned" is not a payment.)
    assert node.count('"earned"') == 1
    assert '"earned": 0.0' in node


def test_peer_is_reachable_as_a_dataclass():
    p = Peer(node_id="n", endpoint="http://x", last_seen=0.0)
    assert p.endpoint == "http://x"


# -- who is attached -------------------------------------------------------


async def test_a_node_lists_the_machines_attached_to_its_queue():
    """The panel's "is my other PC working?" question.

    It cannot be answered from the beacon: the beacon finds machines that
    *serve* a queue and skips the one it runs on, so the host sees an empty
    list while every member works away invisibly.
    """
    g = _group()
    node, transport = _node_and_client(g)
    assert node.members() == []
    await transport.status("nothing")
    members = node.members()
    await transport.aclose()
    assert len(members) == 1
    assert members[0]["idle"] >= 0
    assert CAP_EXECUTE in members[0]["caps"]


async def test_one_machine_reconnecting_is_still_one_machine():
    """A dropped session leaves its predecessor behind for SESSION_IDLE, and
    counting those would show a growing crowd of one laptop.

    Same ticket for both connections, because that is what one machine
    reconnecting IS -- it does not get reissued on the way. The test used to
    mint a second ticket here, which made it two members sharing a host, and
    `members()` now tells those apart: it collapses on the address AND the
    ticket, so a NAT full of members is a NAT full of members and a laptop that
    reconnected is still a laptop.
    """
    g = _group()
    laptop = g.issue()
    node, first = _node_and_client(g, member_ticket=laptop)
    _, second = _node_and_client(g, member_ticket=laptop)
    second._client = first._client  # same ASGI app, so the same source address
    await first.status("a")
    await second.status("b")
    members = node.members()
    await first.aclose()
    await second.aclose()
    assert len(node._sessions) == 2
    assert len(members) == 1


def test_an_idle_session_is_reported_as_idle_not_as_working():
    g = _group()
    node = GroupNode(g.issue())
    node._sessions["s"] = Live(
        session=object(), ticket=verify(g.issue()), last_used=time.monotonic() - 120, addr="10.0.0.9"
    )
    (member,) = node.members()
    assert member["addr"] == "10.0.0.9"
    assert member["idle"] >= 120


def test_a_session_idle_past_the_sweep_stops_being_listed():
    g = _group()
    node = GroupNode(g.issue())
    node._sessions["s"] = Live(
        session=object(),
        ticket=verify(g.issue()),
        last_used=time.monotonic() - SESSION_IDLE - 1,
        addr="10.0.0.9",
    )
    assert node.members() == []


# -- what a member may spend the node's CPU on ------------------------------


async def test_a_member_cannot_make_the_node_verify_signatures_forever():
    """`revocations` sits behind no capability -- deliberately, since a
    submit-only member must still learn what the founder took back. That makes
    it the one op any ticket can call, and each call verifies up to MAX_MERGE
    Ed25519 signatures. Measured: 1024 well-formed forgeries naming the real
    gid (which every member knows) block the loop for 119 ms per call, and the
    node serves /g/hello, blob uploads and the claim reaper from that loop.

    One exchange leaves both sides holding the union, so a budget costs a
    healthy peer nothing."""
    g = _group()
    node = GroupNode(g.issue())
    live = Live(session=object(), ticket=verify(g.issue()), last_used=time.monotonic())

    for _ in range(MAX_REVOCATION_CALLS):
        answer = await node._dispatch("revocations", {"known": []}, live)
        assert "revocations" in answer

    with pytest.raises(PermissionError, match="already exchanged"):
        await node._dispatch("revocations", {"known": []}, live)


async def test_a_second_session_gets_its_own_budget():
    """The budget is per session, not per node: it exists to stop one member
    spending the CPU, not to stop the group syncing."""
    g = _group()
    node = GroupNode(g.issue())
    first = Live(session=object(), ticket=verify(g.issue()), last_used=time.monotonic())
    second = Live(session=object(), ticket=verify(g.issue()), last_used=time.monotonic())

    for _ in range(MAX_REVOCATION_CALLS):
        await node._dispatch("revocations", {"known": []}, first)
    assert "revocations" in await node._dispatch("revocations", {"known": []}, second)



# -- a source that has forgotten this worker --------------------------------
#
# The single-source loop repairs this in `run_worker`. Here it cannot: `poll`
# collapses every per-source failure into one `TransportPollError(0)`, and only
# when EVERY source it asked failed. So the status never reaches the loop, and
# the source that forgot us simply backs off — doubling to a minute, forever —
# while the others keep answering and hide the fact.
#
# The tests below put the forgetful source in the LAST tier wherever the point
# is the hub, because that is where `__main__.py` always puts it. That ordering
# is not decoration: it is what makes the failure invisible. A group answering
# idle plus a hub answering 404 is `asked=2, failures=1`, which is not an error
# — it is an ordinary idle tick, indistinguishable from a quiet network.


async def test_the_hub_forgetting_this_worker_is_repaired_though_the_poll_looks_idle():
    """The real deployment shape, and the one nothing else would catch."""
    group = _Fake("group")  # idle, as a quiet group is
    hub = _Fake("nal-net", explode=True, explode_status=404)
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    hub.calls.clear()

    assert await multi.poll("w", "m", 10) is None  # an idle tick, not an error
    assert ("register", "") in hub.calls


async def test_the_capability_403_is_repaired_here_too():
    """Same invisibility, more durable cause: the row survives, so nothing ever
    revisits it. The worker self-updates, discovers another runtime, and the
    `register` that would have widened the row failed on a blip — from then on
    every poll is refused for a capability the hub does not have on file."""
    group = _Fake("group")
    hub = _Fake(
        "nal-net",
        explode=True,
        explode_status=403,
        explode_detail=(
            '{"detail":"Capabilities not declared by this worker: [\'video_gen\']. '
            'Re-register with available_models to extend."}'
        ),
    )
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    hub.calls.clear()

    await multi.poll("w", "m", 10)

    assert ("register", "") in hub.calls


async def test_the_ownership_403_is_not_repaired():
    """"Worker not owned by you" cannot be fixed from here, and registering
    under a name someone else owns is refused anyway — so it would be one
    pointless request per poll, forever."""
    group = _Fake("group")
    hub = _Fake(
        "nal-net",
        explode=True,
        explode_status=403,
        explode_detail='{"detail":"Worker not owned by you"}',
    )
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    hub.calls.clear()

    await multi.poll("w", "m", 10)

    assert ("register", "") not in hub.calls


async def test_a_group_that_404s_is_told_about_this_worker_too():
    """Not only the hub: a group node that restarted onto an empty worker table
    forgets every member at once, and the machine goes on polling it for days."""
    forgetful = _Fake("group", explode=True, explode_status=404)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", forgetful), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    forgetful.calls.clear()

    await multi.poll("w", "m", 10)

    assert ("register", "") in forgetful.calls


async def test_a_source_that_is_merely_down_is_not_re_registered():
    """503 is a source that is down, not one that has forgotten us. Registering
    into it would add a request per poll to a service already failing, and the
    backoff is the correct answer."""
    down = _Fake("group", explode=True)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", down), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    down.calls.clear()

    await multi.poll("w", "m", 10)

    assert ("register", "") not in down.calls


async def test_the_retry_sends_what_register_was_given():
    """Not a payload invented at the point of failure: the source keys its row
    by `worker_name` and stores the capability list off it, so a narrower retry
    would quietly shrink what this machine advertises to that group."""
    seen: list[dict] = []

    class _Recording(_Fake):
        async def register(self, payload):
            seen.append(payload)
            return await super().register(payload)

    group = _Fake("group")
    forgetful = _Recording("nal-net", explode=True, explode_status=404)
    multi = MultiTransport([Source("group", group), Source("nal-net", forgetful, tier=1)])
    payload = {"worker_name": "w", "available_models": ["m"], "vram_mb": 24576}
    await multi.register(payload)

    await multi.poll("w", "m", 10)

    assert len(seen) == 2
    assert seen[1] == payload


async def test_a_404_before_any_registration_invents_nothing():
    """A source can 404 on the very first poll, before `register` was ever
    called — `run_worker` registers first, but nothing structurally guarantees
    that for a transport used on its own. Sending a made-up payload would
    create a row describing a machine that does not exist."""
    group = _Fake("group")
    forgetful = _Fake("nal-net", explode=True, explode_status=404)
    multi = MultiTransport([Source("group", group), Source("nal-net", forgetful, tier=1)])

    await multi.poll("w", "m", 10)

    assert ("register", "") not in forgetful.calls


async def test_a_re_registration_that_fails_does_not_break_the_poll():
    """Best-effort by construction: the caller is already inside the handler for
    a failed poll, and the backoff it is about to apply is the retry. Raising
    here would turn one source's bad day into a poll that returns nothing from
    any of them.

    The payload is put in place by `register`, exactly as the running worker
    does it, rather than by assigning the private attribute — otherwise this
    would keep passing if `register` stopped remembering it, and remembering it
    is the whole mechanism.
    """

    class _Hostile(_Fake):
        async def register(self, payload):
            raise RuntimeError("node refused the connection")

    forgetful = _Hostile("group", explode=True, explode_status=404)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    multi = MultiTransport([Source("group", forgetful), Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})

    assert (await multi.poll("w", "m", 10))["job_id"] == "h1"


async def test_a_source_that_never_answers_the_re_registration_does_not_stall_the_poll(
    monkeypatch,
):
    """The repair runs inside the caller's poll budget, and neither real
    transport passes a per-call timeout to `register` — both inherit a 15s
    client default. A peer that accepts the connection and then says nothing
    (the ordinary overloaded shape) would make a `poll(timeout=10)` take
    twenty-five seconds, and `run_worker` only checks its shutdown flag between
    polls, so a Ctrl+C would wait that out too."""
    monkeypatch.setattr("worker_agent.transport_multi.REREGISTER_TIMEOUT", 0.05)

    class _Mute(_Fake):
        async def register(self, payload):
            await asyncio.sleep(30)

    group = _Fake("group")
    mute = _Mute("nal-net", explode=True, explode_status=404)
    multi = MultiTransport([Source("group", group), Source("nal-net", mute, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})

    started = time.monotonic()
    await asyncio.wait_for(multi.poll("w", "m", 10), timeout=5)
    assert time.monotonic() - started < 2.0


async def test_a_rejected_re_registration_is_not_announced_as_a_repair(caplog):
    """`HubTransport.register` returns None after logging any non-200 and
    `GroupTransport.register` swallows its own error and returns None. Neither
    raises — so "no exception" would print a repair that never happened while
    the source kept refusing every poll."""

    class _Refusing(_Fake):
        async def register(self, payload):
            self.calls.append(("register", ""))
            return None

    group = _Fake("group")
    refusing = _Refusing("nal-net", explode=True, explode_status=404)
    multi = MultiTransport([Source("group", group), Source("nal-net", refusing, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})

    with caplog.at_level(logging.WARNING, logger="worker-agent.multi"):
        await multi.poll("w", "m", 10)

    assert "registered again" not in caplog.text
    assert "did not accept" in caplog.text


async def test_the_backoff_starts_when_the_poll_ends_not_when_it_began(monkeypatch):
    """`now` is captured once, before the tier walk. Measuring the backoff from
    it made every gap short by however long the cycle had already taken — and
    with several groups probed at a second each plus a hub long-poll, the cycle
    is routinely longer than the 5s first backoff, so a dead source was asked
    again immediately, every cycle, until `misses` had climbed enough to outrun
    the elapsed time. The awaited re-registration makes the gap larger still,
    which is precisely when the backoff is supposed to be protecting the peer.
    """

    # Jitter pinned to its midpoint, so the assertion below can be an exact
    # bound rather than a range wide enough to pass on the bug.
    monkeypatch.setattr("worker_agent.transport_multi._jitter", lambda: 0.5)

    class _Slow(_Fake):
        async def register(self, payload):
            self.calls.append(("register", ""))
            await asyncio.sleep(0.2)
            return {"who": self.name}

    group = _Fake("group")
    slow = _Slow("nal-net", explode=True, explode_status=404)
    source = Source("nal-net", slow, tier=1)
    multi = MultiTransport([Source("group", group), source])
    await multi.register({"worker_name": "w", "available_models": ["m"]})

    await multi.poll("w", "m", 10)
    ended = asyncio.get_running_loop().time()

    assert source.next_try >= ended + BACKOFF_BASE - 0.01


async def test_a_source_that_has_been_down_for_a_day_does_not_take_the_worker_with_it(
    monkeypatch,
):
    """The 17-hour cliff.

    `BACKOFF_BASE * 2 ** misses` is a float times an unbounded int, and CPython
    raises `OverflowError: int too large to convert to float` at 2**1024 rather
    than returning inf. `misses` grows by one per poll cycle and, once the 60s
    cap saturates, a cycle IS about 60s — so a single switched-off desktop
    reaches it in about seventeen hours. The raise happens INSIDE the per-source
    `except`, so it escapes `poll` entirely: from then on every cycle dies before
    reaching the hub or any other group, and the worker takes no work from
    anyone while logging "int too large to convert to float" every five seconds.

    One dead machine in one group, and the whole worker is offline. The module
    docstring's own justification for the backoff — "a group whose machine is
    switched off does not cost a full probe every cycle for days" — describes
    precisely the case that overflows.
    """
    monkeypatch.setattr("worker_agent.transport_multi._jitter", lambda: 0.5)

    down = _Fake("group", explode=True)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    source = Source("group", down)
    multi = MultiTransport([source, Source("nal-net", hub, tier=1)])

    # Well past 1024. Reached in under a day of a peer being switched off.
    # The healthy hub is refilled each round so the assertion stays "the poll
    # still works", not merely "the poll still returns".
    for _ in range(1200):
        source.next_try = 0.0
        hub.jobs.append({"job_id": "h1"})
        assert (await multi.poll("w", "m", 10))["job_id"] == "h1"

    assert source.next_try > 0.0


async def test_the_backoff_never_exceeds_its_own_cap_however_long_a_source_is_down(
    monkeypatch,
):
    """Clamping the exponent must not have changed what the curve converges to."""
    monkeypatch.setattr("worker_agent.transport_multi._jitter", lambda: 1.0)  # worst case

    down = _Fake("group", explode=True)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    source = Source("group", down)
    multi = MultiTransport([source, Source("nal-net", hub, tier=1)])

    for _ in range(BACKOFF_MAX_MISSES + 40):
        source.next_try = 0.0
        await multi.poll("w", "m", 10)
        gap = source.next_try - asyncio.get_running_loop().time()
        assert gap <= BACKOFF_MAX * 1.5 + 0.5, gap


async def test_a_fleet_that_failed_together_does_not_come_back_together(monkeypatch):
    """The correlated case, which is the one that bites.

    A hub restart or a group node rebooting knocks every worker over in the same
    second. Without jitter they all retry in the same second too — and the agent
    side already jitters for exactly this reason, so a deterministic curve here
    was the two repair paths disagreeing about a hazard they both face.
    """
    gaps = set()
    for value in (0.0, 0.25, 0.5, 0.75, 0.999):
        monkeypatch.setattr("worker_agent.transport_multi._jitter", lambda v=value: v)
        down = _Fake("group", explode=True)
        hub = _Fake("nal-net", [{"job_id": "h1"}])
        source = Source("group", down)
        multi = MultiTransport([source, Source("nal-net", hub, tier=1)])
        await multi.poll("w", "m", 10)
        gaps.add(round(source.next_try - asyncio.get_running_loop().time(), 3))

    assert len(gaps) == 5, gaps
    assert min(gaps) < BACKOFF_BASE < max(gaps)


async def test_a_group_worker_gets_the_same_stampede_protection_as_a_hub_only_one():
    """The asymmetry that made the protection topology-dependent.

    `MultiTransport.poll` collapses every per-source failure into one
    `TransportPollError(0)`, which `wants_reregistration` rejects — so a
    multi-source worker's hub 404 never reaches `run_worker`'s escalating,
    jittered repair. It was repaired here instead, on whatever the POLL backoff
    happened to be: capped at 60s, deterministic. One re-registration per
    minute per worker, forever, in lockstep across every machine that failed in
    the same second — five times the rate the single-transport path allows, on
    the topology the product is moving toward.

    The poll backoff has to stay short (a source not polled is a source whose
    jobs wait), so the two cannot simply be merged. Each source carries its own
    re-registration state on the shared curve instead.
    """
    group = _Fake("group")
    hub = _Fake("nal-net", explode=True, explode_status=404)
    source = Source("nal-net", hub, tier=1)
    multi = MultiTransport([Source("group", group), source])
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    hub.calls.clear()

    # Twenty rounds with the POLL backoff cleared each time — i.e. the source is
    # asked as often as it possibly could be. Without a separate re-registration
    # backoff this is twenty registrations.
    for _ in range(20):
        source.next_try = 0.0
        await multi.poll("w", "m", 10)

    registers = [c for c in hub.calls if c[0] == "register"]
    assert len(registers) <= 3, f"{len(registers)} re-registrations in 20 polls"
    assert registers, "sanity: it must still repair at all"


async def test_a_source_that_starts_answering_again_gets_its_backoff_back():
    """The counterpart. The backoff must not be a ratchet: a group that came
    back and is handing out work has plainly not forgotten this worker, so the
    next unrelated incident starts at five seconds, not five minutes."""
    flaky = _Fake("group", explode=True, explode_status=404)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    source = Source("group", flaky)
    multi = MultiTransport([source, Source("nal-net", hub, tier=1)])
    await multi.register({"worker_name": "w", "available_models": ["m"]})

    for _ in range(5):
        source.next_try = 0.0
        hub.jobs.append({"job_id": "h1"})
        await multi.poll("w", "m", 10)
    assert source.reregister_state.get("misses"), "sanity: the backoff has grown"

    flaky.explode = False
    flaky.jobs.append({"job_id": "g1"})
    source.next_try = 0.0
    assert (await multi.poll("w", "m", 10))["job_id"] == "g1"

    assert not source.reregister_state.get("misses")


async def test_that_backoff_is_per_source_not_per_worker():
    """Two groups both forgetting this worker must each be repaired. Sharing one
    state dict would mean the first group's backoff silenced the second's
    repair, and the second group would never learn about this machine at all."""
    a = _Fake("group-a", explode=True, explode_status=404)
    b = _Fake("group-b", explode=True, explode_status=404)
    hub = _Fake("nal-net", [{"job_id": "h1"}])
    multi = MultiTransport(
        [Source("group-a", a), Source("group-b", b), Source("nal-net", hub, tier=1)]
    )
    await multi.register({"worker_name": "w", "available_models": ["m"]})
    a.calls.clear()
    b.calls.clear()

    await multi.poll("w", "m", 10)

    assert ("register", "") in a.calls
    assert ("register", "") in b.calls


# ── the ownership record has to outlive a failed complete ────────────────────


async def test_a_complete_that_fails_leaves_the_owner_known_for_the_fail():
    """The one that throws away a paid render.

    `run_worker` catches an exception from `complete` and calls `/fail`, and
    that call has to reach the same source. Forgetting the owner in a `finally`
    ran BEFORE the exception propagated, so the `/fail` found no owner and took
    the `sources[0]` fallback -- always a GROUP, because `__main__` appends the
    hub last. A LAN peer was told about a hub job it had never heard of,
    refused, and `_hand_back` swallowed the refusal.

    The hub then learned nothing until the watchdog expired the claim, about
    half an hour, while the render sat finished in R2 and `jobs_failed` stayed
    at zero -- the exact "a worker that drops every job keeps a spotless record"
    hole that `/fail` exists to close, reopened one layer up.

    The trigger is ordinary: a Kong 502 or a read timeout on the request that
    immediately follows a multi-gigabyte upload.
    """
    group = _Fake("group")
    hub = _Fake("hub", [{"job_id": "h1"}], complete_raises=RuntimeError("502 from the gateway"))
    multi = MultiTransport([Source("group", group), Source("nal-net", hub, tier=1)])

    assert (await multi.poll("w", "m", 10))["job_id"] == "h1"
    with pytest.raises(RuntimeError):
        await multi.complete("h1", "w", {})

    await multi.fail("h1", "w", {"error": "boom"})

    assert ("fail", "h1") in hub.calls, hub.calls
    assert ("fail", "h1") not in group.calls, (
        "the failure was reported to a group that never issued this job"
    )


async def test_a_complete_that_succeeds_still_forgets_the_owner():
    """The map is bounded, and nothing follows a successful complete."""
    hub = _Fake("hub", [{"job_id": "h1"}])
    multi = MultiTransport([Source("nal-net", hub)])

    await multi.poll("w", "m", 10)
    await multi.complete("h1", "w", {})

    assert "h1" not in multi._owner


async def test_fail_and_release_still_forget_immediately():
    """Only `complete` changed. Nothing follows these two, so a record kept
    past them would be a leak with no reader."""
    hub = _Fake("hub", [{"job_id": "h1"}, {"job_id": "h2"}])
    multi = MultiTransport([Source("nal-net", hub)])

    await multi.poll("w", "m", 10)
    await multi.fail("h1", "w", {})
    assert "h1" not in multi._owner

    await multi.poll("w", "m", 10)
    await multi.release("h2", "w", {})
    assert "h2" not in multi._owner


# ── a source with nobody home is not a healthy source ────────────────────────


async def test_a_group_with_no_node_reachable_backs_off():
    """`GroupTransport` answers `None` both when its node says "no work" and
    when there is no node at all, and only the first says the source is healthy.

    Treating the second as a good poll reset the backoff every cycle, so a group
    whose only machine is switched off was probed in full FOREVER -- each cycle
    burning `max(1.0, budget * 0.9)` inside `wait_for_peer` and taking that
    second out of the hub's long poll. Three switched-off desktops turn a 10s
    cycle into 3s of waiting and a 7s hub poll, permanently, which is exactly
    the cost the module docstring claims the backoff prevents.
    """
    dead = _Fake("dead-group", [], reachable=False)
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("dead-group", dead), Source("nal-net", hub, tier=1)])

    await multi.poll("w", "m", 10)
    assert len(dead.calls) == 1

    await multi.poll("w", "m", 10)
    assert len(dead.calls) == 1, "the unreachable group was probed again inside its backoff"
    # And the hub is still polled -- one dead group must not stop the others.
    assert len(hub.calls) == 2


async def test_a_group_that_answers_idle_is_not_backed_off():
    """The distinction has to cut the right way. A group whose node is up and
    simply has no work is the ordinary case and must keep being asked, or a job
    posted to it a second later waits out somebody else's backoff."""
    quiet = _Fake("quiet-group", [], reachable=True)
    hub = _Fake("hub", [])
    multi = MultiTransport([Source("quiet-group", quiet), Source("nal-net", hub, tier=1)])

    await multi.poll("w", "m", 10)
    await multi.poll("w", "m", 10)

    assert len(quiet.calls) == 2


async def test_a_group_that_comes_back_is_polled_again():
    """The machine is switched on again. The backoff has to be cleared by a poll
    that reached somebody, not left to expire."""
    import worker_agent.transport_multi as tm

    source_transport = _Fake("group", [], reachable=False)
    hub = _Fake("hub", [])
    source = Source("group", source_transport)
    multi = MultiTransport([source, Source("nal-net", hub, tier=1)])

    await multi.poll("w", "m", 10)
    assert source.misses == 1

    source_transport.reachable = True
    source.next_try = 0.0  # the window elapsed
    await multi.poll("w", "m", 10)

    assert source.misses == 0
    assert source.next_try == 0.0
    assert tm  # the module is what owns the curve; imported to say so


async def test_an_unreachable_source_does_not_clear_its_reregistration_backoff():
    """The other half of the same mistake.

    Clearing `reregister_state` on a poll that contacted nobody is clearing it
    on the strength of an exchange that never happened. Harmless while a group
    can only report `TransportPollError(0)` -- which is never repairable -- and
    a permanently disarmed stampede guard on any transport that can surface a
    real 404 from a peer.
    """
    dead = _Fake("dead-group", [], reachable=False)
    source = Source("dead-group", dead)
    source.reregister_state.update({"misses": 4, "next_at": 999.0})
    multi = MultiTransport([source, Source("nal-net", _Fake("hub", []), tier=1)])

    await multi.poll("w", "m", 10)

    assert source.reregister_state["misses"] == 4, source.reregister_state


async def test_a_host_that_is_merely_absent_is_re_checked_sooner_than_one_that_is_failing():
    """Two different questions deserve two different ceilings.

    "Nobody announced themselves" costs one multicast wait to re-check, and the
    case behind it is the demo path: the owner switches their second PC on and
    expects the first to pick up work. At the failing-source cap of 60s plus
    jitter that is up to ninety seconds with nothing in the log to explain it,
    which unattended reads as "the group feature does not work". A dead host
    re-checked every 15s is still far cheaper than the every-cycle probing this
    replaced.
    """
    import worker_agent.transport_multi as tm

    absent = Source("absent", _Fake("absent", [], reachable=False))
    failing = Source("failing", _Fake("failing", [], explode=True))
    for source in (absent, failing):
        source.misses = tm.BACKOFF_MAX_MISSES  # saturated

    multi = MultiTransport([absent, failing, Source("nal-net", _Fake("hub", []), tier=1)])
    await multi.poll("w", "m", 10)

    now = asyncio.get_running_loop().time()
    assert (absent.next_try - now) <= tm.NO_PEER_BACKOFF_MAX * 1.5 + 0.5
    assert (failing.next_try - now) > tm.NO_PEER_BACKOFF_MAX * 1.5


async def test_a_backed_off_group_stops_taking_a_share_of_the_hubs_poll():
    """The residual cost the backoff did not remove on its own.

    `_budgets` split the timeout across every earlier source, including ones the
    walk was about to skip — so three switched-off group hosts still cut the
    hub's long poll from 10s to 7s, permanently. The hub then gets polled about
    40% more often because of three PCs that are off: precisely the fleet-wide
    cost the probe cap exists to bound, arriving through the mechanism meant to
    remove it.
    """
    dead = [Source(f"g{i}", _Fake(f"g{i}", [], reachable=False)) for i in range(3)]
    hub = _Fake("hub", [])
    multi = MultiTransport([*dead, Source("nal-net", hub, tier=1)])

    await multi.poll("w", "m", 10)
    assert hub.calls == [("poll", "7")], hub.calls

    hub.calls.clear()
    await multi.poll("w", "m", 10)
    # Second cycle: all three are inside their backoff, so the hub is the only
    # source being asked and gets the whole window.
    assert hub.calls == [("poll", "10")], hub.calls


async def test_a_source_inside_its_backoff_cannot_be_counted_then_skipped(monkeypatch):
    """One clock for the split and the walk.

    Read twice, a source can fall on opposite sides of its own `next_try` inside
    a single cycle: excluded from the budget and then asked anyway, at which
    point `budgets.get(key, timeout)` hands it the FULL timeout — the one value
    the split exists to stop it taking.

    Two earlier versions of this test did not catch that. The first asserted
    the SOURCE TEXT of `poll` (`"self._budgets(timeout, now=now)" in
    inspect.getsource(...)`), which passes unchanged if `_budgets` starts
    ignoring the argument. The second drove an advancing clock but asserted that
    the backed-off source was not POLLED — and it never is either way, because
    the walk reads the `now` it was given. Verified by reintroducing the defect
    and watching that assertion hold.

    The observable is the HUB's budget. A source the walk will skip, counted in
    the split, is the round-6 bug arriving through the clock instead of through
    the filter: three switched-off desktops taking 3s out of every 10 from a hub
    they are not competing with.
    """
    ticks = iter([100.0, 110.0])
    last = [110.0]

    def _clock():
        try:
            last[0] = next(ticks)
        except StopIteration:
            pass
        return last[0]

    monkeypatch.setattr(asyncio.get_running_loop(), "time", _clock)

    quiet = Source("quiet", _Fake("quiet", []))
    quiet.next_try = 105.0  # future at the first read, past at the second
    hub = _Fake("hub", [])
    multi = MultiTransport([quiet, Source("nal-net", hub, tier=1)])

    await multi.poll("w", "m", 10)

    assert quiet.transport.calls == [], "the walk asked a source inside its backoff"
    assert hub.calls == [("poll", "10")], (
        f"the hub was charged for a source the walk then skipped: {hub.calls}"
    )


# ── __main__: one unusable ticket must not re-label the others ──────────────


def test_a_skipped_group_does_not_shift_the_others_onto_wrong_records(monkeypatch):
    """`zip(group_recs, groups, strict=False)` mis-aligned as soon as ONE ticket
    was unusable. With records [A, B, C] and B's ticket bad, `groups` is
    [tA, tC] and the zip yields (A, tA) and (B, tC): transport C built with B's
    name and B's `priority`, so it lands in the wrong tier and every log line
    about it names the wrong group.

    `strict=False` guarantees no exception, so the operator sees the "cannot be
    used" line for B and none of the consequences. Billing is unaffected — the
    source key reads the transport's own gid — but the user's explicit priority
    ordering is silently disregarded, which is the whole reason the setting
    exists.
    """
    from worker_agent import __main__ as m

    recs = [
        {"gid": "aaaa1111", "name": "alpha", "ticket": "t-a", "priority": 0},
        {"gid": "bbbb2222", "name": "beta", "ticket": "BAD", "priority": 1},
        {"gid": "cccc3333", "name": "gamma", "ticket": "t-c", "priority": 2},
    ]

    class _Stub:
        def __init__(self, ticket, **kw):
            if ticket == "BAD":
                raise ValueError("this ticket carries no transport key")
            self.ticket = ticket
            self.gid = {"t-a": "aaaa1111", "t-c": "cccc3333"}[ticket]
            self.group_name = {"t-a": "alpha", "t-c": "gamma"}[ticket]

    # Imported inside the function, so patch it at its source module.
    monkeypatch.setattr("worker_agent.p2p.client.GroupTransport", _Stub)
    monkeypatch.setattr(
        "worker_agent.group_cli._revocation_wiring", lambda rec: {}, raising=False
    )

    multi = m._build_transport(object(), group_recs=recs, use_hub=False)

    by_gid = {s.transport.gid: s for s in multi.sources}
    assert set(by_gid) == {"aaaa1111", "cccc3333"}
    assert by_gid["cccc3333"].name.endswith("gamma"), by_gid["cccc3333"].name
    assert by_gid["cccc3333"].tier == 2, "gamma inherited beta's priority"
    assert by_gid["aaaa1111"].tier == 0


# ── the connect walk spends the budget it was given, not `_T_DEFAULT` ───────


class _Unreachable:
    """A discovery whose peers exist and never answer — a switched-off host.

    `endpoints` is per-peer, because the walk is peers x addresses and a bound
    on one address would not be a bound.
    """

    def __init__(self, *peers: tuple[str, ...]):
        self._peers = peers

    def peers(self):
        return [
            Peer(node_id=p[0], endpoint=p[0], last_seen=0.0, static=True, endpoints=tuple(p))
            for p in self._peers
        ]

    async def wait_for_peer(self, timeout: float) -> bool:
        return True

    async def start(self) -> bool:
        return True

    async def stop(self) -> None:
        return None


def _refusing_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=ENDPOINT)


async def test_a_dead_group_host_costs_its_budget_and_not_fifteen_seconds():
    """The bound that stops a switched-off PC taking the hub off the air.

    `_connect` walked every address of every peer at a hardcoded `_T_DEFAULT`
    (15s) whatever the caller had been allotted — and the caller on the hot path
    is `poll`, which `MultiTransport` gives one or two seconds. A group host
    that is off, or simply behind the firewall this package ships a helper to
    open, drops the TCP SYN: 15s inside a 2s budget, every cycle, taken straight
    out of the hub's long poll. Three of them is 45s, i.e. the worker is not
    listening to the hub for a third of its paid time because of PCs that are
    not on.
    """
    seen: list[float] = []

    def _handler(request):
        seen.append(request.extensions["timeout"]["connect"])
        raise httpx.ConnectError("no route to host", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(_handler), discovery=_Unreachable(("http://10.0.0.9:9911",))
    )
    try:
        assert await transport.poll("w", "flux", 2) is None
    finally:
        await transport.aclose()

    # The budget, minus the slack that lets httpx's own clock run out first.
    # Both halves matter: the number tracks the caller's allowance rather than
    # `_T_DEFAULT`, AND it is strictly under the `wait_for` around it, which is
    # what makes a dropped SYN arrive as `ConnectTimeout` and therefore as
    # `NoReachablePeer` rather than as "present and broken".
    #
    # Approximate on purpose. The share is `(deadline - now) / addresses` read
    # off a real clock, so it is 2.0 only if no time passes between arming the
    # deadline and computing the share. It does on this machine and it does not
    # on the runner — the exact-equality version of this assertion passed here
    # and failed CI on 1.9999621212482452, which is the test being wrong about
    # arithmetic rather than the code being wrong about budgets.
    assert len(seen) == 1
    assert seen[0] == pytest.approx(client_mod._inner_timeout(2.0), abs=0.05), (
        f"the handshake ignored the poll budget: {seen}"
    )
    assert seen[0] < 2.0


async def test_the_walk_over_many_addresses_cannot_multiply_the_budget(monkeypatch):
    """Per-address would not be a bound: two peers with three addresses each is
    six handshakes, and six times the budget is the same failure with an extra
    step. The deadline covers the whole walk.

    But it has to cover the walk by SHARING it, not by spending it all on the
    first address. This assertion used to read `len(tried) == 1` — it pinned the
    walk stopping after one attempt, which is what a single per-address value
    equal to the whole budget produces. That is not a bound working; it is the
    fallback address being unreachable. A peer behind NAT advertises a direct
    address that works on its own LAN and a relay address that works from
    anywhere, and the one that does not apply is precisely the one that hangs.
    So the address that would have worked was never tried on the poll path,
    while `register` — which has a budget of its own — still reached it. That is
    the shape of "it works when I restart it".
    """
    clock = [0.0]
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: clock[0])

    # The giveback at the end of a poll now sleeps whatever the walk did not
    # spend, and a frozen loop clock has no way to finish a real `asyncio.sleep`
    # — the timer it arms is read off the very clock this test is holding still.
    # So the sleep advances it, which is also the truer simulation: the walk
    # stops a slack short of the budget precisely so httpx's own
    # clock expires first, and the remainder is then given back rather than
    # returned early into a spin.
    async def _sleep(seconds, *a, **kw):
        clock[0] += seconds

    monkeypatch.setattr(client_mod.asyncio, "sleep", _sleep)

    tried: list[str] = []

    def _handler(request):
        tried.append(str(request.url))
        clock[0] += request.extensions["timeout"]["connect"]  # as a dropped SYN would
        raise httpx.ConnectError("no route to host", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(("http://10.0.0.1:1", "http://10.0.0.2:2", "http://10.0.0.3:3")),
    )
    try:
        assert await transport.poll("w", "flux", 2) is None
    finally:
        await transport.aclose()

    assert tried == [
        "http://10.0.0.1:1/g/hello",
        "http://10.0.0.2:2/g/hello",
        "http://10.0.0.3:3/g/hello",
    ], f"the first address consumed the whole budget: {tried}"
    assert clock[0] <= 2.0 + client_mod._MIN_ADDRESS_TRY, (
        f"the walk ran past the budget it was given: {clock[0]:.2f}s"
    )


async def test_nobody_home_is_reported_as_such_even_with_a_static_peer():
    """Why the low re-check ceiling could not fire where it was needed.

    A STATIC peer never expires from `Beacon.peers()` — deliberately; it is what
    a fixed studio machine should use when multicast is blocked. So for any
    group joined with `--peer HOST:PORT` the discovery list is never empty, the
    `if not peers()` branch is never taken, and every failure arrived as an
    exception on the 60s failing-source ceiling. Up to ninety seconds with
    jitter and nothing in the log — which unattended reads as "the group feature
    does not work", and the demo path (switch the second PC on and expect the
    first to pick up work) is exactly that.
    """

    def _handler(request):
        raise httpx.ConnectError("no route to host", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(_handler), discovery=_Unreachable(("http://10.0.0.9:9911",))
    )
    try:
        assert await transport.poll("w", "flux", 2) is None
        assert transport.reached_a_peer() is False
    finally:
        await transport.aclose()


async def test_a_peer_that_refuses_our_ticket_is_a_failure_not_an_absence():
    """The other half, and the half that must NOT get the short ceiling.

    A peer answering 403 is up, reachable and declining us. Re-checking that
    every fifteen seconds forever is the fleet-wide cost the long backoff exists
    to bound, and it will not fix itself.
    """

    def _handler(request):
        return httpx.Response(403, json={})

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(_handler), discovery=_Unreachable(("http://10.0.0.9:9911",))
    )
    try:
        with pytest.raises(TransportPollError):
            await transport.poll("w", "flux", 2)
        assert transport.reached_a_peer() is True
    finally:
        await transport.aclose()


# ── round 8: an empty round must still cost something ────────────────────────


class _CountingSleep:
    """Stands in for the `asyncio` module inside `worker_agent.p2p.client`.

    Only `sleep` is intercepted; everything else delegates, so `wait_for` and
    the loop clock keep working.
    """

    def __init__(self, real):
        self._real = real
        self.slept: list[float] = []

    async def sleep(self, seconds):
        self.slept.append(seconds)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _count_sleeps(monkeypatch) -> _CountingSleep:
    counter = _CountingSleep(asyncio)
    monkeypatch.setattr(client_mod, "asyncio", counter)
    return counter


async def test_nobody_home_costs_the_budget_instead_of_spinning(monkeypatch):
    """The one branch of `poll` that returned in no time at all.

    A poll that finds work takes the worker off the loop for a render; a poll
    that reaches a node blocks there for the whole timeout. `run_worker`'s idle
    path is `if job is None: continue` with nothing of its own, so those two are
    the only things pacing it. On a LAN "nobody home" is a TCP RST in well under
    a millisecond, and `__main__` builds a BARE `GroupTransport` for
    `--group-only` — no `MultiTransport`, so no backoff anywhere near it. That
    was several hundred iterations a second: a pegged core, the bootguard file
    read every time round, nothing above DEBUG.

    Before round 7 this case arrived as an exception and got `run_worker`'s
    five-second sleep. Naming the failure properly removed what made it
    survivable.
    """
    counter = _count_sleeps(monkeypatch)

    def _handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(("http://10.0.0.9:9911",)),
    )
    try:
        assert await transport.poll("w", "flux", 4) is None
        assert transport.reached_a_peer() is False
    finally:
        await transport.aclose()

    assert counter.slept, "the nobody-home branch returned without spending its budget"
    assert 0 < sum(counter.slept) <= 4.0


async def test_a_group_with_no_peers_at_all_also_costs_its_budget(monkeypatch):
    """The other early return, which spends `0.9 x timeout` waiting for a peer
    and then hands the remaining tenth back. Small, and on the same loop."""
    counter = _count_sleeps(monkeypatch)

    class _Empty:
        def peers(self):
            return []

        async def wait_for_peer(self, timeout):
            return None

        async def start(self):
            return None

        async def stop(self):
            return None

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=_Empty()
    )
    try:
        assert await transport.poll("w", "flux", 4) is None
    finally:
        await transport.aclose()

    assert counter.slept, "an empty group answered instantly"


async def test_the_idle_wait_is_the_remainder_and_not_the_whole_budget(monkeypatch):
    """It has to give back what is LEFT, not start the clock again.

    `poll` can spend most of its budget before finding out nobody is home —
    `wait_for_peer` alone takes nine tenths of it. Sleeping the full timeout on
    top would nearly double an empty round and, worse, break the arithmetic in
    `MultiTransport.poll_ceiling`, which is allowed to assume this can only
    bring a SHORT poll up to its budget and never past it. A ceiling derived
    from numbers one of the callees quietly exceeds is the exact failure the
    ceiling was added to catch.
    """
    counter = _count_sleeps(monkeypatch)
    spent = 0.4

    class _SlowToGiveUp:
        def peers(self):
            return []

        async def wait_for_peer(self, timeout):
            await asyncio.sleep(spent)  # the real one; the counter only wraps the client's

        async def start(self):
            return None

        async def stop(self):
            return None

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=_SlowToGiveUp()
    )
    try:
        assert await transport.poll("w", "flux", 1) is None
    finally:
        await transport.aclose()

    assert counter.slept, "the empty-group branch spent nothing"
    assert sum(counter.slept) < 1.0 - spent / 2, (
        f"the wait restarted the budget instead of finishing it: {counter.slept}"
    )


async def test_a_poll_that_found_work_is_not_delayed(monkeypatch):
    """The fix must cost nothing on the path that matters."""
    counter = _count_sleeps(monkeypatch)
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        job = await transport.poll("w", "wan2gp", 4)
        assert job is not None and job["job_id"] == job_id
    finally:
        await transport.aclose()

    assert counter.slept == [], "a poll that returned a job still paid the idle floor"


async def test_a_peer_that_accepts_and_goes_quiet_is_present_not_absent():
    """A read timeout can only happen on a connection that exists.

    httpx files it under `RequestError` next to a dropped SYN, and the two get
    opposite treatment: absent means re-probe soon, in case the machine comes
    back; failing means leave it alone, because it will not fix itself. Calling
    a hung host absent puts it back on the SHORT ceiling and hammers it.
    """

    def _handler(request):
        raise httpx.ReadTimeout("no answer", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(("http://10.0.0.9:9911",)),
    )
    try:
        with pytest.raises(TransportPollError):
            await transport.poll("w", "flux", 2)
        assert transport.reached_a_peer() is True
    finally:
        await transport.aclose()


async def test_a_malformed_reply_is_present_not_absent():
    """Same reasoning: a protocol error means bytes came back."""

    def _handler(request):
        raise httpx.RemoteProtocolError("garbage", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(("http://10.0.0.9:9911",)),
    )
    try:
        with pytest.raises(TransportPollError):
            await transport.poll("w", "flux", 2)
        assert transport.reached_a_peer() is True
    finally:
        await transport.aclose()


async def test_an_rpc_to_a_peer_that_never_answers_is_bounded():
    """`timeout=` is per-PHASE to httpx.

    Connect, read, write and pool each get the whole value, so a call written
    `timeout=b + 5` can take several times that — and `MultiTransport.poll_ceiling`
    does arithmetic on exactly these numbers to decide when a source has stopped
    honouring its budget. A number that bounds nothing makes that ceiling a
    guess dressed as a derivation.
    """

    class _Hangs:
        async def post(self, *a, **k):
            await asyncio.sleep(3600)

        async def aclose(self):
            return None

    class _Session:
        sid = "s1"

        def next_seq(self):
            return 1

        def seal(self, payload, seq):
            return "sealed"

    g = _group()
    transport = GroupTransport(
        g.issue(), client=_Hangs(), discovery=_Unreachable(("http://10.0.0.9:9911",))
    )
    peer = Peer(
        node_id="p", endpoint="http://10.0.0.9:9911", last_seen=0.0, static=True,
        endpoints=("http://10.0.0.9:9911",),
    )
    with pytest.raises(GroupTransportError):
        await asyncio.wait_for(
            transport._once(peer, _Session(), "poll", {}, 0.05), timeout=5
        )


# ══ round 9: the walk's own clock, and the waits that sat outside the budget ══


async def test_a_dropped_syn_is_absent_and_not_merely_broken():
    """The distinction round 7 added, which round 8's timeouts made undecidable.

    `asyncio.wait_for` arms its deadline BEFORE the coroutine body runs — before
    `client_hello` generates an X25519 key, before httpx takes a pool slot and
    starts its own connect timer. With both given the same number the outer one
    always fires first, so `httpx.ConnectTimeout` was unreachable here and the
    `TimeoutError` branch — whose justification is "httpx raises ConnectTimeout
    on its own before this fires" — was catching the plain switched-off case and
    marking it `answered = True`.

    That decides which backoff `MultiTransport` applies: a group whose only
    machine is off got the 60s failing-source ceiling instead of the low
    absent-source one it exists for. `_inner_timeout` is what makes the inner
    clock run out first.

    Asserted here as the branch mapping, because `httpx.MockTransport` does not
    enforce timeouts at all — a handler that hangs is bounded only by the
    `wait_for`, which is exactly the shape being fixed and so cannot stand in
    for a dropped SYN. That the branch is REACHABLE is
    `test_the_inner_clock_is_always_strictly_shorter_than_the_outer_one`, and
    the two together are the claim.
    """

    def _hang(request):
        raise httpx.ConnectTimeout("the SYN went nowhere", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_hang),
        discovery=_Unreachable(("http://10.0.0.9:9911",)),
    )
    try:
        with pytest.raises(client_mod.NoReachablePeer):
            await transport._connect(budget=1.0)
    finally:
        await transport.aclose()


async def test_a_host_that_accepts_and_goes_quiet_is_still_present_and_broken():
    """The other side of the same coin, and the reason the slack is small.

    A connection that was MADE and then went quiet must keep reading as a
    failing source. Here httpx's read phase raises inside the window, so the
    walk sees a connection-made error rather than a connect timeout.
    """

    def _accept_then_break(request):
        raise httpx.ReadTimeout("accepted, then nothing", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_accept_then_break),
        discovery=_Unreachable(("http://10.0.0.9:9911",)),
    )
    try:
        with pytest.raises(GroupTransportError) as caught:
            await transport._connect(budget=1.0)
        assert not isinstance(caught.value, client_mod.NoReachablePeer)
    finally:
        await transport.aclose()


async def test_the_inner_clock_is_always_strictly_shorter_than_the_outer_one(monkeypatch):
    """Stated as a comparison between the two, because either one alone is
    consistent with the defect.

    The share is recomputed per address, so the numbers change down the walk;
    what has to hold at every step is that httpx's own clock expires FIRST.
    That is the whole mechanism by which a dropped SYN arrives as
    `httpx.ConnectTimeout` and therefore as `NoReachablePeer`, and it is only
    two lines apart in the source, which is exactly the distance at which a
    later edit collapses them back to one value.
    """
    inner: list[float] = []
    outer: list[float] = []

    def _handler(request):
        inner.append(request.extensions["timeout"]["connect"])
        raise httpx.ConnectError("no route to host", request=request)

    real_wait_for = asyncio.wait_for

    async def _watch(awaitable, timeout):
        outer.append(timeout)
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(client_mod.asyncio, "wait_for", _watch)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(
            ("http://10.0.0.1:1", "http://10.0.0.2:2"), ("http://10.0.0.3:3",)
        ),
    )
    try:
        with pytest.raises(GroupTransportError):
            await transport._connect(budget=6.0)
    finally:
        await transport.aclose()

    assert inner, "no address was tried at all"
    assert len(inner) == len(outer)
    for got, bound in zip(inner, outer, strict=True):
        assert got < bound, (
            f"httpx was given {got} inside a wait_for of {bound}: the outer clock "
            f"fires first, so ConnectTimeout is unreachable"
        )
        assert got > 0


class _SlowToAppear:
    """A discovery that knows nobody and never learns."""

    def __init__(self):
        self.waited: list[float] = []

    def peers(self):
        return []

    async def wait_for_peer(self, timeout):
        self.waited.append(timeout)
        return False

    async def start(self):
        return True

    async def stop(self):
        return None


async def test_the_discovery_grace_is_inside_the_budget_not_before_it():
    """`wait_for_peer` ran before the deadline was armed, so a 7s grace sat on
    top of a 1s poll and every per-address share was computed from a clock that
    had already overspent. Nothing downstream could see it."""
    discovery = _SlowToAppear()
    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=discovery
    )
    try:
        with pytest.raises(GroupTransportError):
            await transport._connect(budget=1.0)
    finally:
        await transport.aclose()

    assert discovery.waited, "the grace was skipped entirely"
    assert discovery.waited[0] <= 1.0, (
        f"the grace ignored the caller's budget: {discovery.waited}"
    )


async def test_a_generous_budget_still_gets_the_whole_grace():
    """The cap must not shorten the case it was never about. `register` has a
    budget of its own and a one-shot command has none at all; both should still
    wait out a full announce interval for a peer that is about to appear."""
    discovery = _SlowToAppear()
    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=discovery
    )
    try:
        with pytest.raises(GroupTransportError):
            await transport._connect(budget=60.0)
        with pytest.raises(GroupTransportError):
            await transport._connect()
    finally:
        await transport.aclose()

    assert discovery.waited == [client_mod.DISCOVERY_GRACE, client_mod.DISCOVERY_GRACE]


async def test_the_revocation_trade_cannot_outlast_the_poll_that_paid_for_it():
    """A full RPC on the connection we just made, on the first poll of every
    process, at `_T_DEFAULT` — fifteen seconds a two-second poll had no way to
    see coming.

    The budget here is deliberately generous (`_T_DEFAULT` minus a wide margin,
    not a poll-sized 2.0) rather than tight. This is an integration test on
    purpose — the module docstring says so: "the actual handshake, the actual
    AES-GCM frames and the actual FastAPI routing all run" — and that real
    handshake competes with wall clock on a shared runner the way the sibling
    budget test upstream once did (pipeline 2645, `1.9999621212482452` against
    an exact 2.0). A single in-process handshake costs low milliseconds; a
    budget of `_T_DEFAULT / 2` leaves three orders of magnitude of runner
    contention as headroom while still failing hard on the actual regression
    this guards — `_sync_revocations` reverting to the unconditional
    `_T_DEFAULT` — because that is larger than the budget by construction.
    """
    g = _group()
    node, transport = _node_and_client(g)
    seen: list[float] = []
    budget = client_mod._T_DEFAULT / 2  # generous poll; see docstring above

    real_once = transport._once

    async def _watch(peer, session, op, args, timeout):
        if op == "revocations":
            seen.append(timeout)
        return await real_once(peer, session, op, args, timeout)

    transport._once = _watch
    try:
        await transport._connect(budget=budget)
    finally:
        await transport.aclose()

    assert seen, "the sync did not happen at all"
    assert seen[0] <= budget, f"the sync was given more than the whole poll: {seen}"
    assert seen[0] < client_mod._T_DEFAULT, (
        f"the sync fell back to the unconditional default: {seen}"
    )


async def test_a_peer_that_will_not_trade_revocations_keeps_its_session():
    """`_once` drops the session on anything but a 409, and it does not know
    `_connect` set `self._peer`/`self._session` moments ago. So a peer that is
    fine for work but will not answer `revocations` — an older node, a blip —
    left the caller holding a live session the object itself had forgotten, and
    every later call re-handshaked from scratch. The INFO line fires once, so
    the log gave no hint anything was repeating."""
    g = _group()
    node, transport = _node_and_client(g)

    async def _refuse(peer, session, op, args, timeout):
        transport._drop_session()
        raise GroupTransportError("this node is too old for revocations")

    transport._once = _refuse
    try:
        peer, session = await transport._connect(budget=5.0)
        assert transport._peer is peer
        assert transport._session is session
    finally:
        await transport.aclose()


async def test_a_walk_that_finds_nobody_starts_further_along_next_time():
    """A poll's budget affords two or three addresses; peers x endpoints is
    easily six. The ones at the front are the ones that FAILED — they are why
    the walk got that far — so a fixed start meant the reachable peer at
    position four was never asked, on every cycle, indefinitely."""
    tried: list[list[str]] = []

    def _handler(request):
        tried[-1].append(str(request.url))
        raise httpx.ConnectError("no route to host", request=request)

    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(_handler),
        discovery=_Unreachable(
            ("http://10.0.0.1:1",), ("http://10.0.0.2:2",), ("http://10.0.0.3:3",)
        ),
    )
    try:
        for _ in range(3):
            tried.append([])
            with pytest.raises(GroupTransportError):
                # Enough for one address and not three, which is the case the
                # rotation exists for.
                await transport._connect(budget=0.6)
    finally:
        await transport.aclose()

    firsts = [attempt[0] for attempt in tried if attempt]
    assert len(set(firsts)) == 3, f"every walk began at the same address: {firsts}"


async def test_a_walk_that_succeeds_forgets_where_it_had_got_to():
    """Rotation is for exhausted walks. One that reached somebody has no
    unexplored tail, and starting the next one in the middle would skip the
    peer that just worked."""
    g = _group()
    node, transport = _node_and_client(g)
    try:
        transport._walk_from = 7
        await transport._connect(budget=5.0)
        assert transport._walk_from == 0
    finally:
        await transport.aclose()


async def test_a_poll_that_dies_in_flight_is_not_sent_twice():
    """`_call` retried EVERY op on `httpx.RequestError`, which covers a failure
    AFTER the request reached the node and was acted on — the reply is what went
    missing. For `poll` that means the node handed this worker a job and
    recorded the hand-out; the retry takes a SECOND job, and the first is now
    assigned to a worker that has never heard of it. It sits there until the
    node's claim sweep expires it."""
    g = _group()
    node, transport = _node_and_client(g)
    calls: list[str] = []

    async def _die(peer, session, op, args, timeout):
        # Not counted: `_connect` trades revocation lists on the way in, on the
        # same `_once`. This test is about how ONE operation is retried.
        if op != "revocations":
            calls.append(op)
        raise httpx.ReadError("the reply never arrived")

    transport._once = _die
    try:
        with pytest.raises(httpx.RequestError):
            await transport.poll("w", "flux", 1)
    finally:
        await transport.aclose()

    assert calls == ["poll"], f"a job-taking call was replayed: {calls}"


async def test_a_report_that_dies_in_flight_is_still_retried():
    """The other half, and the reason this is a list rather than a blanket ban.
    `progress` is a report about work already in hand: sending it twice costs
    nothing and losing it costs a claim."""
    g = _group()
    node, transport = _node_and_client(g)
    calls: list[str] = []

    async def _die(peer, session, op, args, timeout):
        # Not counted: `_connect` trades revocation lists on the way in, on the
        # same `_once`. This test is about how ONE operation is retried.
        if op != "revocations":
            calls.append(op)
        raise httpx.ReadError("the reply never arrived")

    transport._once = _die
    try:
        with pytest.raises(httpx.RequestError):
            await transport.progress("j", "w", {"progress": 0.5})
    finally:
        await transport.aclose()

    assert calls == ["progress", "progress"]


async def test_the_wait_for_a_peer_lets_go_when_the_worker_is_stopping(monkeypatch):
    """The longest wait on the idle path, and the one an empty group takes every
    single cycle — so it is where a Ctrl+C actually lands.

    Round 9 capped and sliced `_idle_out` for exactly this reason and it changed
    nothing here: on the discovery-empty path the poll never reaches
    `_idle_out` with any budget left to give back, because this call has already
    spent it. `run_worker`'s shutdown is a FLAG its signal handler sets, not a
    cancellation, so nothing outside this coroutine will interrupt it.
    """
    monkeypatch.setattr(client_mod, "_IDLE_SLICE", 0.01)
    discovery = _SlowToAppear()
    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=discovery
    )
    checks = {"n": 0}

    def _stopping() -> bool:
        checks["n"] += 1
        return checks["n"] > 3

    transport.should_stop = _stopping
    try:
        started = asyncio.get_running_loop().time()
        assert await transport._wait_for_peer(30.0) is False
        spent = asyncio.get_running_loop().time() - started
    finally:
        await transport.aclose()

    assert spent < 1.0, f"a stopping worker waited out the budget: {spent}"
    assert len(discovery.waited) == 3
    assert all(w <= 0.01 for w in discovery.waited), discovery.waited


async def test_a_discovery_that_answers_instantly_is_not_a_busy_loop(monkeypatch):
    """`StaticOnly.wait_for_peer` is `return bool(self.endpoints)` — it does not
    wait at all, so the slice bounds nothing by itself and the first version of
    this loop spun a core through the whole budget. Only `Beacon` really
    sleeps."""
    monkeypatch.setattr(client_mod, "_IDLE_SLICE", 0.02)
    discovery = _SlowToAppear()
    g = _group()
    transport = GroupTransport(
        g.issue(), client=_refusing_client(lambda r: None), discovery=discovery
    )
    transport.should_stop = lambda: False
    try:
        assert await transport._wait_for_peer(0.1) is False
    finally:
        await transport.aclose()

    # 0.1 / 0.02 = five slices, not five million.
    assert len(discovery.waited) <= 8, f"the slices did not cost anything: {len(discovery.waited)}"


async def test_one_host_reached_two_ways_is_tried_once():
    """`--peer HOST:PORT` enters the list as a static entry that never expires,
    and the same machine's own announcements enter it again under its real node
    id. Both carry the same endpoint. A poll affording two attempts then spent
    both on one address and concluded the group was unreachable while a second
    peer sat untried — and the rotation cannot help, since the duplicate moves
    with its twin."""
    g = _group()
    tried: list[str] = []

    def _refuse(request):
        tried.append(str(request.url))
        raise httpx.ConnectError("nobody home")

    class _Doubled:
        def peers(self):
            return [
                Peer(node_id="http://a:1", endpoint="http://a:1", last_seen=0.0, static=True),
                Peer(node_id="node-a", endpoint="http://a:1", last_seen=0.0),
                Peer(node_id="node-b", endpoint="http://b:1", last_seen=0.0),
            ]

        async def wait_for_peer(self, timeout):
            return True

        async def start(self):
            return True

        async def stop(self):
            return None

    transport = GroupTransport(
        g.issue(), client=_refusing_client(_refuse), discovery=_Doubled()
    )
    try:
        with pytest.raises(GroupTransportError):
            await transport._connect()
    finally:
        await transport.aclose()

    assert len(tried) == 2, f"an address was walked twice: {tried}"
    assert any("//b:1" in url for url in tried), (
        f"the second peer was never reached: {tried}"
    )


async def test_the_connect_window_survives_the_floor():
    """A flat quarter-second of slack was most of `_MIN_ADDRESS_TRY`.

    A one-second group budget across two addresses gives each the floor, and
    taking 0.25 off 0.5 left httpx 250 ms to complete a TCP handshake — under a
    round trip to anything off the LAN. So a relay or WAN peer became
    unreachable on the poll path while `register`, which walks unbudgeted at
    `_T_DEFAULT`, still reached it: a source that works for registration and
    never for work.
    """
    at_floor = client_mod._inner_timeout(client_mod._MIN_ADDRESS_TRY)
    assert at_floor < client_mod._MIN_ADDRESS_TRY, "the ordering the slack exists for"
    assert at_floor >= 0.4, f"httpx cannot reach anything off the LAN in {at_floor}s"
    # And the cap still binds where the numbers are large, so a full phase does
    # not lose seconds to a fraction it does not need.
    assert client_mod._inner_timeout(client_mod._T_DEFAULT) == pytest.approx(
        client_mod._T_DEFAULT - client_mod._CONNECT_SLACK_MAX
    )
    for phase in (0.5, 1.0, 2.0, 7.5, 15.0):
        assert client_mod._inner_timeout(phase) < phase


async def test_a_completion_that_dies_in_flight_reaches_the_node():
    """The finding that made round 9's list wrong, and the reason it is now
    stated as the ops that must NOT be replayed.

    Round 9 enumerated the SAFE ops. Same rule read backwards, but it fails the
    other way: anything nobody thought of defaults to "do not retry", and the op
    nobody thought of was `complete` — the call that follows a multi-gigabyte
    upload. At the node it is three assignments to values it already holds and
    it answers `{"ok": True}` a second time, so it was always replayable. Left
    off the list, a transient RST there raised out of `_call`, out of the render
    in `run_worker`, and into `_hand_back(endpoint="fail")`: a finished,
    uploaded, delivered render reported to the group as failed.
    """
    g = _group()
    node, transport = _node_and_client(g)
    calls: list[str] = []
    real_once = transport._once

    async def _drop_the_first_reply(peer, session, op, args, timeout):
        if op == "revocations":
            return await real_once(peer, session, op, args, timeout)
        calls.append(op)
        if len(calls) == 1:
            # The node acted on it. What went missing is the answer.
            await real_once(peer, session, op, args, timeout)
            raise httpx.ReadError("the reply never arrived")
        return await real_once(peer, session, op, args, timeout)

    job_id = node.submit_local("t2v", "wan2gp", {})
    try:
        await transport.poll("worker-1", "wan2gp", 1)
        transport._once = _drop_the_first_reply
        result = await transport.complete(job_id, "worker-1", {"output": "out.mp4"})
    finally:
        await transport.aclose()

    assert calls == ["complete", "complete"], f"the completion was abandoned: {calls}"
    assert result.get("ok") is True, "the caller was not told the render landed"
    assert node._jobs[job_id].state == "done"
    assert node._jobs[job_id].result == {"output": "out.mp4"}


async def test_a_submit_that_dies_in_flight_is_not_sent_twice():
    """The other member of the list. `submit` mints a fresh `job_id` per call
    (`node.py`, `uuid4`), so a replay queues the same work a second time under a
    name the caller will never ask about — the render runs, and nobody collects
    it."""
    g = _group()
    node, transport = _node_and_client(g)
    calls: list[str] = []
    real_once = transport._once

    async def _drop_the_first_reply(peer, session, op, args, timeout):
        if op == "revocations":
            return await real_once(peer, session, op, args, timeout)
        calls.append(op)
        await real_once(peer, session, op, args, timeout)
        raise httpx.ReadError("the reply never arrived")

    transport._once = _drop_the_first_reply
    try:
        with pytest.raises(httpx.RequestError):
            await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()

    assert calls == ["submit"], f"a job-minting call was replayed: {calls}"
    assert len(node._jobs) == 1, "the group queued the same work twice"


async def test_a_node_that_declines_a_completion_says_so_out_loud(caplog):
    """A refusal is not an error at either end of the wire, and that was the
    problem. The node returns `{"ok": False, "reason": ...}` as the RESULT of a
    successful RPC — `/g/rpc` wraps it in `{"ok": True, "result": ...}` and
    `_once` hands the inner dict straight back — so `complete` on a job the node
    has forgotten returned normally and the render was logged as delivered, with
    nothing anywhere saying otherwise.

    Reported, not raised: raising would send a finished render down
    `run_worker`'s failure path and into `_hand_back("fail")`, which is the
    defect above arrived at from the other side.
    """
    g = _group()
    node, transport = _node_and_client(g)
    try:
        with caplog.at_level(logging.WARNING, logger="worker-agent.p2p.client"):
            result = await transport.complete("no-such-job", "worker-1", {})
    finally:
        await transport.aclose()

    assert result.get("ok") is False
    lines = [r.getMessage() for r in caplog.records]
    assert any("declined complete" in line and "unknown job" in line for line in lines), (
        f"a refused completion was silent: {lines}"
    )


async def test_a_forgotten_session_is_retried_for_every_operation():
    """409 is the node saying it rejected the envelope BEFORE doing anything
    with it, so the operation provably did not happen. That makes the
    re-handshake safe even for `poll`, and it is the case the retry was
    originally written for."""
    g = _group()
    node, transport = _node_and_client(g)
    calls: list[str] = []
    real_once = transport._once

    async def _forget_once(peer, session, op, args, timeout):
        # See above: the revocation trade shares this hook and is not the
        # subject here.
        if op == "revocations":
            return await real_once(peer, session, op, args, timeout)
        calls.append(op)
        if len(calls) == 1:
            raise client_mod._SessionGone(op)
        return await real_once(peer, session, op, args, timeout)

    transport._once = _forget_once
    try:
        assert await transport.poll("w", "flux", 1) is None
    finally:
        await transport.aclose()

    assert calls == ["poll", "poll"]


async def test_the_idle_giveback_is_bounded_and_wakes_for_a_shutdown():
    """`run_worker`'s shutdown is a FLAG its signal handler sets, not a
    cancellation — everything else that waits there goes through
    `_interruptible_sleep` for exactly this reason — so a single
    `asyncio.sleep(10)` here held the owner's Ctrl+C for a whole poll timeout.
    A bounded version of the very defect round 7's own message called out, on
    the path round 7 added."""
    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(lambda r: None),
        discovery=_Unreachable(),
    )
    loop = asyncio.get_running_loop()
    try:
        started = loop.time()
        await transport._idle_out(started, 30)
        capped = loop.time() - started
        assert capped <= client_mod._IDLE_GIVEBACK_MAX + 0.5, (
            f"the giveback held the loop for {capped:.1f}s"
        )

        transport.should_stop = lambda: True
        started = loop.time()
        await transport._idle_out(started, 30)
        assert loop.time() - started < client_mod._IDLE_SLICE * 2
    finally:
        await transport.aclose()


async def test_the_giveback_never_waits_longer_than_the_budget(monkeypatch):
    """It exists to stop a spin, not to add latency. A poll that already spent
    its allowance gets nothing back — proven by never sleeping at all, not by
    how fast the wall clock says the call returned.

    A raw `elapsed < 0.2` here measures the runner's load, not this invariant:
    the sibling budget test upstream (`test_a_dead_group_host_costs_its_budget
    _and_not_fifteen_seconds`) once asserted exact float equality on a real
    clock and failed CI alone, on a loaded runner, on `1.9999621212482452`
    (pipeline 2645) with the local suite green. The fix there was to assert the
    claim being made, not the arithmetic; here the claim is "no sleep happens",
    which a patched `asyncio.sleep` proves directly with no clock involved.
    """
    g = _group()
    transport = GroupTransport(
        g.issue(),
        client=_refusing_client(lambda r: None),
        discovery=_Unreachable(),
    )

    async def _no_sleep(*_args, **_kwargs):
        raise AssertionError("_idle_out slept despite having no budget left")

    monkeypatch.setattr(client_mod.asyncio, "sleep", _no_sleep)
    loop = asyncio.get_running_loop()
    try:
        started = loop.time() - 5.0  # a poll that already took five seconds
        await transport._idle_out(started, 1)
    finally:
        await transport.aclose()


# ══ round 9: the node's session table, and a peer that comes back ════════════


def test_a_poll_cannot_ask_this_node_to_wait_forever():
    """The value came straight off the request, unbounded and unsanitised.

    `json.loads` accepts `Infinity` and `NaN` by default — they are not in the
    JSON spec but they are in Python's parser, and this arrives through it
    inside a decrypted envelope. `Infinity` parks a request forever, holding a
    connection and a task apiece for as long as a member cares to open them;
    `NaN` is worse than an outage, because every comparison against it is False,
    so `remaining <= 0` never fires and the loop reaches `wait_for(..., nan)`
    instead of returning.

    An authenticated CAP_EXECUTE member is not a stranger, but "not a stranger"
    is the whole population of a group whose founder handed out one bearer
    ticket.
    """
    assert node_mod._poll_wait(float("inf")) == 10.0
    assert node_mod._poll_wait(float("nan")) == 10.0
    assert node_mod._poll_wait(10**9) == node_mod.MAX_POLL_WAIT
    assert node_mod._poll_wait(-5) == 0.0
    # And the ordinary cases still mean what they say.
    assert node_mod._poll_wait(10) == 10.0
    assert node_mod._poll_wait(None) == 10.0
    assert node_mod._poll_wait("nonsense") == 10.0


async def test_the_poll_handler_actually_goes_through_the_clamp(monkeypatch):
    """`_poll_wait` having the right answer is worth nothing if the handler does
    not ask it. Testing the helper alone left the call site free to keep taking
    the number raw — which is exactly what it did — so this drives a real RPC
    with an absurd timeout and requires the node to come back on the cap."""
    monkeypatch.setattr(node_mod, "MAX_POLL_WAIT", 0.2)
    g = _group()
    node, transport = _node_and_client(g)
    try:
        started = asyncio.get_running_loop().time()
        result = await transport._call(
            "poll",
            {"worker_id": "w", "capabilities": "wan2gp", "timeout": 10**9},
            timeout=10.0,
        )
        spent = asyncio.get_running_loop().time() - started
    finally:
        await transport.aclose()

    assert result is None
    assert spent < 3.0, f"the node parked on a caller-chosen timeout: {spent}s"


async def test_a_released_job_stops_naming_its_last_holder():
    """The stale-claim reaper already clears `claimed_key` when it re-queues a
    job; `release` did not. A queued job carrying the ticket nonce of whoever
    last held it is a released job that still names an owner, and the only
    reason it was harmless is that the guard happens to test the state first."""
    g = _group()
    node, transport = _node_and_client(g)
    try:
        job_id = node.submit_local("t2v", "wan2gp", {})
        await transport.poll("worker-1", "wan2gp", 1)
        assert node._jobs[job_id].claimed_key != ""
        await transport.release(job_id, "worker-1", {"reason": "no such model"})
    finally:
        await transport.aclose()

    job = node._jobs[job_id]
    assert job.state == "queued"
    assert job.claimed_by == ""
    assert job.claimed_key == ""


async def test_the_session_table_has_a_ceiling():
    """Both existing rules are about TIME, and neither bounds COUNT.

    A member with a perfectly valid ticket can handshake in a loop, and every
    `/g/hello` minted a `Live` holding a session key, a parsed ticket and an
    address, kept for `SESSION_IDLE` whether or not it was ever used again.
    `_sweep_sessions` runs on each hello and removes none of them, because none
    is old enough yet. That is a memory graph that only goes up, from inside the
    group, with a credential the founder issued on purpose.
    """
    g = _group()
    node = GroupNode(g.issue())
    ticket = verify(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS + 40):
        node._sessions[f"sid-{i}"] = Live(object(), ticket, now + i)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS


async def test_the_busiest_session_is_the_one_that_survives_the_cap():
    """The flood is NEWER than the worker, which is the only case that happens.

    An earlier version of this test built the flood at `now - 60` and a worker
    at `now`, and so proved nothing: it asserted that the fresher session
    survives, which any sort on `last_used` does. Reality is the other way
    round. `/g/hello` mints a `Live` with `last_used = time.monotonic()`, so
    every session in a handshake flood is as fresh as a clock can make it, while
    `last_used` on a working session is stamped at the START of its RPC —
    `node.py` sets it before dispatch — so a worker sitting in a ten-second poll
    carries a number up to ten seconds old.
    """
    g = _group()
    node = GroupNode(g.issue())
    worker_ticket = verify(g.issue())
    flood_ticket = verify(g.issue())
    now = time.monotonic()
    # The worker: mid-poll, so its bump is ten seconds stale — the oldest
    # `last_used` on the node.
    node._sessions["the-worker"] = Live(
        object(), worker_ticket, now - 10, started_at=now - 100000, used=True
    )
    # The flood: minted this instant, exactly as `/g/hello` does it.
    for i in range(MAX_SESSIONS + 10):
        node._sessions[f"flood-{i}"] = Live(object(), flood_ticket, now)

    node._evict_sessions()

    assert "the-worker" in node._sessions, (
        "the cap evicted the session it exists to protect"
    )
    assert len(node._sessions) == MAX_SESSIONS


async def test_one_rpc_per_session_does_not_buy_the_flood_the_table():
    """`used` is set for ANY well-formed envelope, before the op even runs, so
    it costs one cheap RPC per session to look like a worker.

    That is why the ordering cannot be a global sort on properties of a session:
    every one of them is something the flood can forge. Eviction takes from the
    CREDENTIAL holding the most sessions, which is a property of the attack
    rather than of the clock.
    """
    g = _group()
    node = GroupNode(g.issue())
    worker_ticket = verify(g.issue())
    flood_ticket = verify(g.issue())
    now = time.monotonic()
    node._sessions["the-worker"] = Live(object(), worker_ticket, now - 10, used=True)
    for i in range(MAX_SESSIONS + 10):
        # Used AND fresher than the worker: everything a global sort reads.
        node._sessions[f"flood-{i}"] = Live(object(), flood_ticket, now, used=True)

    node._evict_sessions()

    assert "the-worker" in node._sessions
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_worker_can_still_get_back_in_when_the_table_is_full():
    """The failure the never-used-first ordering introduced, and the reason this
    is not a sort at all any more.

    `/g/hello` evicts and THEN inserts, on the same request. With the table full
    of sessions that have all carried an RPC, the worker's re-handshake is the
    only `used=False` entry — so never-used-first evicted it at the hello that
    created it. 409, re-handshake, evicted, forever: the worker could not get a
    foothold at all, which is worse than the plain LRU it replaced.
    """
    g = _group()
    node = GroupNode(g.issue())
    worker_ticket = verify(g.issue())
    flood_ticket = verify(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(object(), flood_ticket, now, used=True)
    # The worker comes back: brand new, nothing sent on it yet.
    node._sessions["the-worker"] = Live(object(), worker_ticket, now, used=False)

    node._evict_sessions()

    assert "the-worker" in node._sessions, (
        "the worker was evicted by the handshake that created its session"
    )
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_holder_gives_up_its_oldest_session_first():
    """Within one bucket the OLDEST session goes, by arrival order.

    It used to be `(used, last_used)`, and both of those are set by the peer:
    `used` on any well-formed envelope, `last_used` at the start of every RPC.
    That was defensible only while a bucket was assumed to hold one party, and
    nothing establishes that -- see the test below, which is the attack.

    Deliberately built so the two orderings disagree. `never-used` is created
    LAST, so it is the newest by arrival and the freshest by clock, and it is
    the one the old sort would have taken first. Under arrival order it is the
    one thing that survives.
    """
    g = _group()
    node = GroupNode(g.issue())
    ticket = verify(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS + 2):
        node._sessions[f"used-{i}"] = Live(object(), ticket, now + i, used=True)
    node._sessions["never-used"] = Live(object(), ticket, now + 10_000, used=False)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS
    assert "never-used" in node._sessions, (
        "the newest session in the bucket was taken first -- the sort is reading "
        "something the peer can set, not arrival order"
    )
    assert "used-0" not in node._sessions
    assert "used-1" not in node._sessions
    assert "used-2" not in node._sessions
    assert "used-3" in node._sessions


async def test_a_warm_attacker_in_the_bucket_cannot_pick_the_session_that_dies():
    """The attack the intra-bucket sort was open to, and the reason it changed.

    A bucket is (ticket nonce, address). Two parties share both whenever they
    share a pasted ticket -- the module's own threat model, `_holder_rank` says
    a client hands its full ticket to every peer it handshakes with -- and an
    address, which is free on one office NAT, inside one CGNAT range, or behind
    one TLS terminator in front of a relay.

    In that bucket `(used, last_used)` was a remote control. The attacker keeps
    its sessions warm with one trivial RPC each; the victim is a worker parked
    inside a long poll, so its `last_used` is stale by construction and it was
    `held[0]` -- the thing `pop(0)` takes -- on every eviction, forever. One RPC
    per handshake, indefinitely, for the price of the attacker's own traffic.

    Here the victim is both the coldest AND never-used, which is the worst case
    for it under the old sort and the case a reconnecting worker is genuinely
    in. Arrival order is the only measure left that the attacker cannot bump.
    """
    g = _group()
    node = GroupNode(g.issue())
    ticket = verify(g.issue())
    now = time.monotonic()
    shared = "198.51.100.9"
    # The attacker arrives first and holds the bucket. Warm and refreshed.
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(
            object(), ticket, now + 5_000 + i, shared, used=True
        )
    # The victim: same credential, same address, just re-handshaked, and about
    # to sit in a poll. Coldest thing in the bucket and never used.
    node._sessions["victim"] = Live(object(), ticket, now, shared, used=False)

    node._evict_sessions(headroom=1)

    assert "victim" in node._sessions, (
        "the attacker chose the casualty by keeping its own sessions warm -- "
        "the intra-bucket sort is reading peer-controlled state again"
    )
    assert "flood-0" not in node._sessions


async def test_a_group_of_many_real_machines_loses_only_the_biggest_holder():
    """The eviction must stay sane for an oversized but honest group: nobody
    holding one session is touched while somebody holds several.

    Note every `Live` here leaves `addr` at its default `""`, as most tests in
    this file do. That is deliberate coverage of the degenerate case — where the
    address carries no information the ranking must fall back to grouping by
    ticket — but it does mean this test says nothing about the address
    dimension. The tests that do are named for it.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS):
        node._sessions[f"member-{i}"] = Live(object(), verify(g.issue()), now, used=True)
    busy = verify(g.issue())
    for i in range(3):
        node._sessions[f"busy-{i}"] = Live(object(), busy, now, used=True)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS
    # Three over. The busy holder is the biggest until it reaches parity with
    # everyone else, so it gives up two and is then just another member; the
    # third eviction comes from whichever holder ranks highest among equals.
    #
    # NOT "a fair coin", as this comment used to say. `max` returns the FIRST
    # maximal element, so nothing here is random: at parity the tie-break is
    # `_holder_rank`'s never-used-then-coldest ordering, and where even that ties
    # it falls to iteration order. The property being asserted is the one that
    # survives either way — nobody is reduced below a holder still ahead of them
    # — so the assertion is a bound, not an exact set.
    kept_busy = sum(1 for i in range(3) if f"busy-{i}" in node._sessions)
    kept_members = sum(1 for i in range(MAX_SESSIONS) if f"member-{i}" in node._sessions)
    assert kept_busy <= 1, f"the biggest holder kept {kept_busy} of its three"
    assert kept_members >= MAX_SESSIONS - 1, (
        f"single-session members lost {MAX_SESSIONS - kept_members} between them"
    )


async def test_a_borrowed_ticket_does_not_evict_the_worker_it_was_borrowed_from():
    """The holder is the ticket AND the address, because a ticket is not a
    secret between two members.

    Any member may run a node, a client hands its FULL ticket to every peer it
    handshakes with, and `_hello_key` comes from the group PSK that everybody
    has — so one member logging one line holds everybody's credentials. Grouped
    on the ticket alone, that member opens MAX_SESSIONS sessions presenting the
    VICTIM's ticket: the victim's own bucket becomes the biggest, every eviction
    is taken from it, and the single session in it that is actually carrying a
    render is the one that goes. The attacker is never charged, because the
    bucket he inflated is not his.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    victim = verify(g.issue())

    # The victim: one session, from its own host, freshly handshaken — the
    # cheapest-looking entry in the table, and the one nonce-only grouping picks.
    node._sessions["victim"] = Live(object(), victim, now, "10.0.0.1", used=False)
    # The attacker: the victim's ticket replayed from somewhere else, enough
    # times to hold the table at the cap.
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(object(), victim, now, "10.0.0.2", used=True)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS
    assert "victim" in node._sessions, "the borrowed ticket evicted its real holder"


async def test_a_flood_from_one_host_is_still_one_holder():
    """One host, one ticket, many sessions is one holder."""
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    flooder = verify(g.issue())
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(object(), flooder, now + i, "10.0.0.2", used=True)
    worker = verify(g.issue())
    node._sessions["worker"] = Live(object(), worker, now, "10.0.0.3", used=True)

    node._evict_sessions()

    assert "worker" in node._sessions
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_flood_that_varies_its_address_is_still_one_holder():
    """The counterpart, and the one that matters most.

    A previous round grouped strictly by `(ticket, address)`. Give every session
    a different address and every group holds exactly one, all groups tie on
    size, and the ranking degenerates to the global never-used-then-coldest sort
    — under which a re-handshaking worker is evicted at the hello that created
    it, forever. Which is the exact livelock the per-holder cap exists to stop.

    The address list is not contrived even though the relay no longer produces
    one: an attacker sourcing from many real addresses reaches this state
    directly, and it is the residual `_holder_rank` documents. It used to be
    reachable for free, because the relay minted `addr` per REQUEST -- that is
    fixed in `relay.py`, and this test is what stops the degenerate ranking
    coming back by another route.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    flooder = verify(g.issue())
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(object(), flooder, now, f"relay-{i}", used=True)
    worker = verify(g.issue())
    # Freshly re-handshaken: never used, so the global sort would take it first.
    node._sessions["worker"] = Live(object(), worker, now, "relay-999", used=False)

    node._evict_sessions()

    assert "worker" in node._sessions, "a worker was evicted at the hello that created it"
    assert len(node._sessions) == MAX_SESSIONS


async def test_equal_holders_are_split_by_who_can_most_afford_it():
    """The tie-break, which is not decoration.

    `max` returns the FIRST maximal element, and the bucket dict is built by
    iterating `_sessions`, so with size alone deciding, ties went to the
    earliest-inserted holder — the machine that has been attached longest, which
    is exactly the one to keep. Among equals, take from whoever's cheapest
    session is cheapest.

    What is pinned here is the HOLDER, which is what the tie-break decides. Who
    dies inside the chosen bucket is the intra-bucket sort, and that is arrival
    order -- `used` was removed from it because a peer sets it with one RPC.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS - 3):
        node._sessions[f"filler-{i}"] = Live(object(), verify(g.issue()), now, f"10.1.0.{i}", used=True)

    # Inserted FIRST, so plain size-ordering would take from this one.
    established = verify(g.issue())
    for i in range(2):
        node._sessions[f"established-{i}"] = Live(object(), established, now, "10.0.0.1", used=True)
    # Same size, but one of its sessions has never carried an RPC.
    idle = verify(g.issue())
    node._sessions["idle-used"] = Live(object(), idle, now, "10.0.0.2", used=True)
    # The newest thing in the table, and never used. Under the old intra-bucket
    # sort that made it the casualty; it is kept now, and that is the point --
    # `used` is peer-controlled and no longer chooses anything.
    node._sessions["idle-fresh"] = Live(object(), idle, now, "10.0.0.2", used=False)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS
    assert "established-0" in node._sessions and "established-1" in node._sessions, (
        "the longest-established holder paid for a tie it should have won"
    )
    # The right holder paid, and it gave up its OLDEST session rather than the
    # one that had not spoken yet.
    assert "idle-used" not in node._sessions
    assert "idle-fresh" in node._sessions


async def test_the_warning_stops_collecting_holders_long_before_memory_matters():
    """The accumulator the rate limit does not bound.

    Counts and holders accumulate across the suppressed interval so that the
    line reports the flood rather than the call that happened to cross the cap.
    The holder set is keyed partly on the ADDRESS, so a flood sourced from many
    of them contributes a tuple nothing ever removes, at whatever rate the
    flooder chooses, for as long as the interval suppresses the reset. That is the same unbounded remote
    write to this machine that the rate limit exists to stop, moved from the log
    into memory.

    It is a sample for the operator, not an inventory. The count stays exact.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    flooder = verify(g.issue())
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(object(), flooder, now + i, f"relay-{i}", used=True)

    logged: list[tuple] = []
    original = node_mod.logger.warning
    node_mod.logger.warning = lambda *a, **k: logged.append(a)  # type: ignore[method-assign]
    try:
        # Start the interval now, so the whole loop below runs inside one
        # suppressed window -- which is the window the set has to survive.
        node._last_evict_warning = time.monotonic()
        # Every hello brings a fresh address, so every eviction is a new tuple.
        for i in range(node_mod.EVICT_HOLDER_SAMPLE * 4):
            node._sessions[f"extra-{i}"] = Live(
                object(), flooder, now + 1000 + i, f"relay-x{i}", used=True
            )
            node._evict_sessions()
        assert len(node._evict_holders_since_warning) <= node_mod.EVICT_HOLDER_SAMPLE, (
            f"the holder sample grew to {len(node._evict_holders_since_warning)} — "
            "an attacker paces this set"
        )
        # ...and the count it is a sample OF is still exact.
        assert node._evicted_since_warning == node_mod.EVICT_HOLDER_SAMPLE * 4

        node._last_evict_warning -= node_mod.EVICT_WARNING_INTERVAL + 1
        node._sessions["one-more"] = Live(object(), flooder, now, "relay-last", used=True)
        node._evict_sessions()
        assert logged, "the warning never came out"
        assert "+" in str(logged[-1][3]), (
            f"a saturated sample must say so, not report {logged[-1][3]!r} as a total"
        )
        assert node._evict_holders_since_warning == set(), "the sample did not reset"
    finally:
        node_mod.logger.warning = original  # type: ignore[method-assign]


async def test_a_worker_is_never_evicted_by_the_hello_that_created_it():
    """The property four orderings in a row failed to hold.

    A session dropped at its own handshake is not a slow client, it is a client
    that can never attach: the 409 sends it back to `_connect`, which
    handshakes again, which evicts it again. Every ranking this file has tried
    has had some tied state where the newcomer is the one selected — under
    never-used-first it was not even tied, the newcomer was the strict maximum,
    because `used=False` is exactly what a fresh handshake looks like.

    So it is not a tie-break any more. `/g/hello` makes room BEFORE it inserts,
    which takes the new session out of the candidate set entirely. Driven
    through the real endpoint rather than by calling `_evict_sessions`, because
    the ordering is not what is being asserted — the call order is.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    # A full table of strangers, each `used=True` so the newcomer is the only
    # never-used session on the node.
    for i in range(MAX_SESSIONS):
        node._sessions[f"incumbent-{i}"] = Live(
            object(), verify(g.issue()), now + i, f"10.7.{i // 250}.{i % 250}", used=True
        )
    incumbents = set(node._sessions)

    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    transport = GroupTransport(
        g.issue(), client=http, discovery=StaticOnly([ENDPOINT])
    )
    try:
        # Any call handshakes first; an empty queue answering None is proof the
        # session survived long enough to carry an RPC.
        assert await transport.poll("worker-1", "wan2gp", 1) is None
    finally:
        await transport.aclose()

    assert len(node._sessions) == MAX_SESSIONS
    arrived = set(node._sessions) - incumbents
    assert len(arrived) == 1, (
        "the worker was evicted at the hello that created it — the 409 loop"
    )
    assert node._sessions[arrived.pop()].used, "the surviving session never carried an RPC"


async def test_a_borrowed_ticket_relayed_through_one_peer_is_charged_as_one():
    """What actually bounds the borrowed ticket, and where it lives.

    The attacker holds the victim's own credential, so the ticket total counts
    them together and cannot separate them. The only measure left is how many
    sessions each HOLDER has — and that is defeated the moment each of the
    attacker's sessions carries a different address, which is exactly what the
    relay used to hand out: `relay-{sid}` came from a per-REQUEST stream
    counter, so a flood of handshakes arrived as a crowd of strangers holding
    one session each.

    With one label per peer the flood is one bucket of hundreds against the
    worker's one, and `len(held)` charges it. This is the node half; the relay
    half is `test_relay.py`.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    victim = verify(g.issue())
    # The flood first, so the victim is the NEWEST session on the node. That is
    # the state a worker is in after any reconnect, and it means arrival order
    # points at the victim: bucket size is the only thing that can save it, and
    # bucket size is what the stable relay label restores.
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(
            object(), victim, now + 1 + i, "relay-3f2a91c40b7e", used=True
        )
    node._sessions["victim"] = Live(object(), victim, now + 9000, "10.0.0.1", used=True)

    node._evict_sessions()

    assert "victim" in node._sessions, (
        "the victim's own ticket was turned against it: the flood shares its "
        "credential, so only the holder's size can tell them apart"
    )
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_stolen_ticket_from_hundreds_of_real_addresses_is_the_residual():
    """Pinning what is NOT closed, so nobody reads the two bounds as three.

    An attacker who holds the victim's credential AND sources from hundreds of
    genuinely distinct addresses presents, to this node, exactly what hundreds
    of honest members would: same ticket, one session each, all tied. There is
    no signal left. `headroom` still keeps the victim's own hello safe, so what
    the attacker gets is the ability to evict it on his NEXT hello — paced by
    him, not free.

    The answer is revocation, which is a mechanism this node has: the asserts
    below run the attack and then run the remedy.

    This test asserts the WRONG outcome first on purpose. If that assert starts
    failing, something has closed the residual and this should be rewritten
    rather than deleted.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    victim = verify(g.issue())
    for i in range(MAX_SESSIONS - 1):
        node._sessions[f"flood-{i}"] = Live(
            object(), victim, now + i, f"198.51.{i // 250}.{i % 250}", used=True
        )
    # The worker got in, and being the most recent arrival is exactly what
    # surviving an eviction leaves behind.
    node._sessions["worker"] = Live(object(), victim, now + 9000, "10.0.0.1", used=True)

    # The attacker's NEXT hello. `headroom=1` is what `/g/hello` passes, and it
    # is what keeps the arriving session out of its own eviction -- so the
    # candidates are the 512 already here, and the worker is the newest of them.
    node._evict_sessions(headroom=1)

    assert "worker" not in node._sessions, (
        "the stolen-ticket-plus-real-addresses residual appears to be closed — "
        "work out what closed it and rewrite this test around the new bound"
    )

    # The remedy, and the reason this residual is survivable: the credential
    # can be taken back, and taking it back cuts sessions that are already
    # open rather than only refusing the next handshake.
    held = len(node._sessions)
    node.revocations = RevocationList(g.gid, [g.revoke(jti=victim.nonce, why="leaked")])
    assert node._drop_revoked_sessions() == held
    assert node._sessions == {}


async def test_a_worker_that_has_not_yet_spoken_is_not_the_cheapest_thing_to_drop():
    """`used` decides which of a holder's sessions goes, never which holder.

    A session is `used=False` for the whole window between a handshake and its
    first RPC, which is a real window a real worker sits in. With `used` in the
    HOLDER rank, that worker becomes the strict maximum over every incumbent --
    it is the only never-used session on a busy node -- and it is charged for
    somebody else's flood. `/g/hello`'s headroom keeps it safe at its own
    arrival; this is the moment after, and nothing else covers it.

    Built so the ticket total and the bucket size both tie, because those are
    the two measures that would otherwise decide it before the tie-break under
    test is reached: the attacker holds the victim's ticket and one session,
    against the victim's one.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS - 1):
        node._sessions[f"honest-{i}"] = Live(
            object(), verify(g.issue()), now + i, f"10.4.{i // 250}.{i % 250}", used=True
        )
    victim = verify(g.issue())
    # The victim: attached, has not sent its first RPC yet.
    node._sessions["victim"] = Live(object(), victim, now + 500, "10.0.0.1", used=False)
    # The attacker, on the victim's credential, from its own host. Later, so
    # arrival order charges it -- which is the answer `used` would override.
    node._sessions["attacker"] = Live(object(), victim, now + 900, "10.0.0.2", used=True)

    node._evict_sessions()

    assert "victim" in node._sessions, (
        "a worker between its handshake and its first RPC was charged for a "
        "flood on a credential it did not lend out on purpose"
    )
    assert "attacker" not in node._sessions


async def test_the_eviction_warning_is_rate_limited():
    """Once a flood holds the table at the cap this fires on EVERY hello, at
    whatever rate the flooder chooses — a remote party writing to this machine's
    disk without limit, which is the same denial it is warning about."""
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    flooder = verify(g.issue())
    for i in range(MAX_SESSIONS + 4):
        node._sessions[f"flood-{i}"] = Live(object(), flooder, now + i, "10.0.0.2", used=True)

    logged: list[tuple] = []
    original = node_mod.logger.warning
    node_mod.logger.warning = lambda *a, **k: logged.append(a)  # type: ignore[method-assign]
    try:
        node._evict_sessions()
        assert len(logged) == 1, "the first crossing must be visible"
        for i in range(20):
            node._sessions[f"more-{i}"] = Live(object(), flooder, now, "10.0.0.2", used=True)
            node._evict_sessions()
        assert len(logged) == 1, f"{len(logged)} lines from a flood the attacker paces"

        # And the limit has to LIFT. Suppressing forever after the first line
        # would pass every assertion above and leave an operator with one stale
        # line for an outage that never stopped. Wind the clock back past the
        # interval rather than sleeping through it.
        node._last_evict_warning -= node_mod.EVICT_WARNING_INTERVAL + 1
        node._sessions["one-more"] = Live(object(), flooder, now, "10.0.0.2", used=True)
        node._evict_sessions()
        assert len(logged) == 2, "the warning never came back after the interval"

        # And the second line must report the sessions dropped WHILE the limit
        # was suppressing, not just the one this call dropped. In production
        # `over` is always exactly 1 — the hello path inserts one at a time — so
        # a per-call line would say "dropped 1 session from 1 holder" once a
        # minute for a sustained flood, indistinguishable from a group that is
        # merely oversized.
        dropped_reported = logged[1][1]
        assert dropped_reported > 1, (
            f"the line reports {dropped_reported} — the suppressed evictions were not counted"
        )
    finally:
        node_mod.logger.warning = original  # type: ignore[method-assign]


async def test_honest_workers_behind_one_nat_do_not_pay_for_a_smaller_flood():
    """The falsifying case for scoring on the address.

    An office, a lab, a Kubernetes node: several hundred machines can share one
    egress address entirely by accident, each with its own ticket and its own
    session. Score a holder on `max(ticket total, address total)` — which is
    what this ranking did until this commit, on the reasoning that neither
    dimension can then be diluted — and those workers carry an address total of
    three hundred between them, which outranks a two-hundred-session flood
    holding one ticket from somewhere else. The cap then evicts the workers and
    leaves the flood, which is exactly inverted.

    An address is not a holder. Sharing one is ordinary; sharing a ticket is
    not, which is why only the ticket total is scored.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    # 300 honest machines, one ticket each, ONE shared egress address.
    for i in range(300):
        node._sessions[f"nat-{i}"] = Live(
            object(), verify(g.issue()), now + i, "203.0.113.7", used=True
        )
    # A smaller flood: one ticket, its own addresses, and 213 sessions -- fewer
    # than the NAT's 300, which is the whole point.
    flooder = verify(g.issue())
    for i in range(213):
        node._sessions[f"flood-{i}"] = Live(
            object(), flooder, now + 400 + i, f"198.51.100.{i % 250}", used=True
        )

    assert len(node._sessions) == MAX_SESSIONS + 1
    node._evict_sessions()

    assert all(f"nat-{i}" in node._sessions for i in range(300)), (
        "an honest office paid for somebody else's flood because it shares an "
        "outbound address"
    )
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_distinct_ticket_per_session_is_the_accepted_residual():
    """Pinning what this ranking does NOT survive, so a reader does not assume.

    A member receives the FULL ticket of every peer it handshakes with, so one
    that has talked to twenty members holds twenty credentials. Spread a flood
    across a distinct VALID ticket per session and every ticket total is one,
    the ranking degenerates to never-used-then-newest, and a worker
    re-handshaking loses its own hello.

    That is left standing rather than fixed: buying it back means scoring the
    address, and the test above is what scoring the address costs. The attack
    needs a genuine credential per session — five hundred of them against a cap
    the module calls far above any real group — by which point the group is
    compromised past anything an eviction order can repair. The remedy is to
    rotate the group, not to out-vote it here.

    This test asserts the WRONG outcome on purpose. If it starts failing, the
    residual has been closed and this should become a real test.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS):
        node._sessions[f"flood-{i}"] = Live(
            object(), verify(g.issue()), now + i, "10.0.0.2", used=True
        )
    worker = verify(g.issue())
    node._sessions["worker"] = Live(object(), worker, now + 999, "10.0.0.3", used=False)

    node._evict_sessions()

    assert "worker" not in node._sessions, (
        "the many-distinct-tickets residual appears to be closed — check what "
        "closed it against test_honest_workers_behind_one_nat_do_not_pay_for_a"
        "_smaller_flood, then promote this test"
    )
    assert len(node._sessions) == MAX_SESSIONS


async def test_a_charged_holder_is_re_ranked_rather_than_drained():
    """The ticket and address totals are decremented as sessions are dropped.

    On stale totals the holder that was the argmax stays the argmax for every
    remaining eviction, because its score never falls to meet the others — so it
    gives up all of them while a holder that has become comparable gives up
    nothing.

    `over` is 1 on the one path that calls this in production, and an earlier
    version of this docstring said the multi-eviction case "shows the moment a
    node restarts into an oversized table". It does not: `_restore` brings back
    jobs, queue and blobs, never sessions. This is exercised directly because
    nothing else exercises it.

    A(3) and B(2), two evictions. Charged once, A's totals fall to 2 and it ties
    B on both size measures; the tie then goes on arrival order, and B -- whose
    sessions were created after A's -- pays the second. On stale totals A stays
    at 3 and pays both, which is what this is here to catch.
    """
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    for i in range(MAX_SESSIONS - 3):
        node._sessions[f"filler-{i}"] = Live(
            object(), verify(g.issue()), now, f"10.9.{i // 250}.{i % 250}", used=True
        )
    a, b = verify(g.issue()), verify(g.issue())
    for i in range(3):
        node._sessions[f"a-{i}"] = Live(object(), a, now, "10.0.0.1", used=True)
    node._sessions["b-used"] = Live(object(), b, now, "10.0.0.2", used=True)
    node._sessions["b-fresh"] = Live(object(), b, now, "10.0.0.2", used=False)

    node._evict_sessions()

    kept_a = sum(1 for i in range(3) if f"a-{i}" in node._sessions)
    assert len(node._sessions) == MAX_SESSIONS
    assert kept_a == 2, (
        f"A gave up {3 - kept_a} of its three — it was re-charged on a stale total"
    )
    # B gives up its OLDEST, not its never-used one. `used` is set by any
    # well-formed envelope, so letting it pick the casualty is a lever, not a
    # kindness — see `_evict_sessions`.
    assert "b-used" not in node._sessions
    assert "b-fresh" in node._sessions


async def test_the_eviction_counters_reset_after_each_line():
    """Otherwise the total grows forever and the second hour of a quiet node
    still reports the first hour's flood."""
    g = _group()
    node = GroupNode(g.issue())
    now = time.monotonic()
    flooder = verify(g.issue())
    for i in range(MAX_SESSIONS + 2):
        node._sessions[f"flood-{i}"] = Live(object(), flooder, now + i, "10.0.0.2", used=True)

    logged: list[tuple] = []
    original = node_mod.logger.warning
    node_mod.logger.warning = lambda *a, **k: logged.append(a)  # type: ignore[method-assign]
    try:
        node._evict_sessions()
        node._last_evict_warning -= node_mod.EVICT_WARNING_INTERVAL + 1
        node._sessions["one-more"] = Live(object(), flooder, now, "10.0.0.2", used=True)
        node._evict_sessions()
    finally:
        node_mod.logger.warning = original  # type: ignore[method-assign]

    assert len(logged) == 2
    assert logged[1][1] == 1, f"the counter carried {logged[1][1]} over from the previous line"


def test_the_forwarded_for_header_cannot_rewrite_the_peer_address():
    """`request.client.host` is half of what `_evict_sessions` charges a flood
    against, so it is a security identity, not a log field.

    uvicorn defaults `proxy_headers=True` with `forwarded_allow_ips` trusting
    loopback, which would let any other process on this machine mint unlimited
    eviction buckets with a header — and an operator setting
    `FORWARDED_ALLOW_IPS=*` would hand that to every remote peer. Structural,
    because the alternative is standing up a real server in a unit test.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(node_mod))
    configs = [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "Config"
    ]
    assert configs, "uvicorn.Config has moved — this guard is unpinned"
    for call in configs:
        off = [
            kw
            for kw in call.keywords
            if kw.arg == "proxy_headers"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is False
        ]
        assert off, "uvicorn would trust X-Forwarded-For for request.client.host"


def test_the_session_table_is_never_iterated_live():
    """`_drop_revoked_sessions` pops from `_sessions` on a worker thread
    (`asyncio.to_thread`) while the sweep and the eviction read it on the loop,
    and nothing in `GroupNode` holds a lock. A pop landing inside a live
    iteration is `RuntimeError: dictionary changed size during iteration`,
    surfacing as a 500 on whichever request was reading.

    All three view methods, not just `.items()`: an earlier version of this
    test matched `.items()` alone and so could not see `members()`, which
    iterates `.values()` and is reached from a request handler like the other
    two. Matching the method name rather than the shape of the read is the
    whole point of writing this structurally."""
    import ast
    import inspect

    src = inspect.getsource(node_mod)
    tree = ast.parse(src)
    # Every node that is the direct argument of a `list(...)` call. Identity,
    # not source text: an earlier version of this test asked whether the string
    # "list(" appeared, with a fallback that searched the WHOLE module — so the
    # other snapshotted call site satisfied it and removing either one still
    # passed. A vacuous guard for the exact defect it was written for.
    snapshotted = {
        id(call.args[0])
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "list"
        and call.args
    }
    found = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in ("items", "values", "keys")
        ):
            continue
        target = node.func.value
        if not (
            isinstance(target, ast.Attribute)
            and target.attr == "_sessions"
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            continue
        found += 1
        assert id(node) in snapshotted, (
            f"self._sessions.{node.func.attr}() iterated live at line {node.lineno}"
        )
    assert found >= 4, f"expected at least four readers of the table, found {found}"


async def test_among_working_sessions_the_first_to_arrive_goes_first():
    """Something must order within a bucket, or an oversized honest group drops
    whichever session the dict happened to hand over first.

    The clock runs BACKWARDS against arrival order here on purpose. Session 0 is
    created first and carries the newest `last_used`; session N is created last
    and looks the coldest. Written the other way round -- which is how it was --
    the two orderings agree and the test passes under either, which is no test
    at all.
    """
    g = _group()
    node = GroupNode(g.issue())
    ticket = verify(g.issue())
    now = time.monotonic()
    n = MAX_SESSIONS + 5
    for i in range(n):
        node._sessions[f"used-{i}"] = Live(object(), ticket, now + (n - i), used=True)

    node._evict_sessions()

    assert len(node._sessions) == MAX_SESSIONS
    # The five that arrived first, and only those.
    assert all(f"used-{i}" not in node._sessions for i in range(5))
    assert all(f"used-{i}" in node._sessions for i in range(5, n))


async def test_a_bare_handshake_does_not_count_as_use():
    """The flag has to be set by the thing that distinguishes a worker from a
    flood — an actual call — or `_evict_sessions` is sorting on a constant.

    A flood is `/g/hello` in a loop and nothing else, which is exactly what this
    does.
    """
    g = _group()
    node = GroupNode(g.issue())
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    try:
        hello, pending = client_hello(g.issue(), g.psk)
        resp = await http.post("/g/hello", json=hello)
        assert resp.status_code == 200
        session = client_finish(resp.json(), pending)
        assert node._sessions[session.sid].used is False
    finally:
        await http.aclose()


async def test_an_rpc_marks_its_session_used():
    """And the first thing a real client sends marks it — `_connect` trades
    revocation lists on the way in, so a session that belongs to a worker is
    `used` before it has even polled."""
    g = _group()
    node, transport = _node_and_client(g)
    try:
        await transport.status("nope")
        assert len(node._sessions) == 1
        assert next(iter(node._sessions.values())).used is True
    finally:
        await transport.aclose()


async def test_a_group_smaller_than_the_cap_is_left_alone():
    """The eviction runs on every handshake. It must be a no-op for every real
    group, or it is a cure worse than the disease."""
    g = _group()
    node = GroupNode(g.issue())
    ticket = verify(g.issue())
    now = time.monotonic()
    for i in range(5):
        node._sessions[f"sid-{i}"] = Live(object(), ticket, now + i)

    node._evict_sessions()

    assert len(node._sessions) == 5


def test_a_peer_that_comes_back_after_its_ttl_wakes_the_waiter():
    """Entries are never removed from `_peers`; `peers()` filters them by
    `PEER_TTL`. So a peer that went quiet for seventeen seconds is invisible to
    every caller while still being `known`, and waking only on `known is None`
    meant its return woke nobody.

    Ordinary, not exotic: a machine that sleeps, a Wi-Fi roam, one dropped
    multicast packet. The waiter sat out its whole timeout next to a peer that
    was already announcing again — and on the poll path that time comes straight
    out of the hub's long poll.
    """
    g = _group()
    beacon = beacon_mod.Beacon(g.gid, g.psk, node_id="me", endpoint="http://127.0.0.1:1")
    packet = beacon_mod.encode(
        {"gid": g.gid, "nid": "them", "ep": "http://x:4790", "t": time.time()}, g.psk
    )

    beacon._absorb(packet, ("10.0.0.5", 4790))
    assert beacon.peers()
    beacon._new_peer.clear()

    # Time passes; the peer stops announcing and falls out of `peers()`.
    aged = beacon._peers["them"]
    beacon._peers["them"] = beacon_mod.Peer(
        node_id=aged.node_id,
        endpoint=aged.endpoint,
        last_seen=time.monotonic() - beacon_mod.PEER_TTL - 1.0,
    )
    assert not beacon.peers()

    beacon._absorb(packet, ("10.0.0.5", 4790))

    assert beacon.peers()
    assert beacon._new_peer.is_set(), "the peer came back and nobody was told"


def test_a_peer_that_never_went_away_does_not_re_announce_itself():
    """The event is a wake-up, not a heartbeat. Setting it on every packet from
    an already-live peer would make `wait_for_peer` return instantly forever and
    turn the grace into nothing."""
    g = _group()
    beacon = beacon_mod.Beacon(g.gid, g.psk, node_id="me", endpoint="http://127.0.0.1:1")
    packet = beacon_mod.encode(
        {"gid": g.gid, "nid": "them", "ep": "http://x:4790", "t": time.time()}, g.psk
    )

    beacon._absorb(packet, ("10.0.0.5", 4790))
    beacon._new_peer.clear()
    beacon._absorb(packet, ("10.0.0.5", 4790))

    assert not beacon._new_peer.is_set()
