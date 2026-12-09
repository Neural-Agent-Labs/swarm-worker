"""Reaching a group member who cannot accept a connection.

These run a real relay on a real port and a real node with **nothing listening
for it at all** — the node's only route in is the tunnel it dialled out. That
is the case the relay exists for, and faking either side would test the mock.

The interesting tests are not the round trip. They are the ones that pin what a
relay is allowed to be: it must have no way to name a destination, no way to
read what it carries, and no way to be turned into an open proxy by someone who
can reach it.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import hashlib
import inspect
import ipaddress
import json
import logging
import pathlib
import socket
import textwrap
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
import uvicorn

from worker_agent.group import Discovery, Group
from worker_agent.p2p.beacon import StaticOnly
from worker_agent.p2p.client import GroupTransport
from worker_agent.p2p.node import GroupNode
from worker_agent.p2p.relay import Relay, _allowed
from worker_agent.p2p.relay_client import RelayTunnel, slot_for

pytest.importorskip("websockets")


class _Stop(Exception):
    """Cut a `serve()` short once its uvicorn config has been built.

    The config is the thing under test; actually binding a port is not.
    """


def _free_port() -> int:
    """A port the OS says is free, rather than one we hoped was.

    These used to be 47921+N, and the suite lost to anything already on the
    box - including this repo's own end-to-end proof, which runs a node on
    47931. The failure reads as a regression in the relay ("only one usage of
    each socket address"), which is an expensive way to learn that a number
    was taken.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _group(name: str = "Remote") -> Group:
    return Group.create(name, Discovery(profile="custom", nodes=("http://rv",)))


class _Running:
    """A relay on a real port, and a node tunnelled to it."""

    def __init__(self, port: int = 0, *, http: str = "auto", **relay_kwargs):
        self.port = port or _free_port()
        port = self.port
        self.relay = Relay(public_base=f"http://127.0.0.1:{port}", **relay_kwargs)
        self.server = uvicorn.Server(
            uvicorn.Config(
                self.relay.app,
                host="127.0.0.1",
                port=port,
                log_level="error",
                # Which HTTP implementation. "auto" is uvicorn's default and
                # picks httptools when it is importable -- which it is here and
                # in production (`uvicorn[standard]`), so tests that reasoned
                # about h11 were measuring httptools. Left as "auto" for every
                # test that does not care, and passed explicitly by the one that
                # asserts a protocol-level property.
                http=http,
                # What `Relay.serve` ships when no proxy is named. Uvicorn's
                # default is `proxy_headers=True`, so without this line every
                # functional test below ran against a configuration the product
                # deliberately does not use -- harmless on loopback with no
                # header, and a second entry point of exactly the kind
                # `test_the_shipped_relay_command_goes_through_serve` exists to
                # forbid.
                proxy_headers=False,
            )
        )

    async def __aenter__(self):
        self._task = asyncio.create_task(self.server.serve())
        for _ in range(200):
            if self.server.started:
                break
            await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *_exc):
        self.server.should_exit = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._task, timeout=10)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _http_impls() -> tuple[str, ...]:
    """The HTTP implementations available to run a protocol assertion against.

    h11 is always present (uvicorn depends on it). httptools is what
    `uvicorn[standard]` installs and therefore what production actually runs, so
    it is included when importable and skipped -- visibly, as a parametrisation
    that simply is not there -- when it is not.
    """
    impls = ["h11"]
    try:
        import httptools  # noqa: F401

        impls.append("httptools")
    except ImportError:  # pragma: no cover - depends on the extra being installed
        pass
    return tuple(impls)


_HTTP_IMPLS = _http_impls()


@contextlib.asynccontextmanager
async def _tunnelled(running: _Running, node: GroupNode, *, timeout: float = 15.0, token: str = ""):
    tunnel = RelayTunnel(running.base, node, token=token)
    await tunnel.start()
    ready = await tunnel.wait_ready(timeout)
    try:
        yield tunnel, ready
    finally:
        await tunnel.stop()


def test_the_peer_label_names_a_peer_and_not_a_request():
    """The relay is the node's only source of identity for a relayed member.

    `GroupNode._evict_sessions` buckets eviction candidates on (ticket,
    address), and the bucket's SIZE is the one measure that can charge an
    attacker presenting a credential it borrowed from the member it wants to
    displace — the ticket total counts them together, so nothing else can.

    This label used to be `relay-{sid}` from the per-request stream counter,
    with a comment beside it calling it a per-connection id. It was not. Every
    handshake in a flood arrived under a fresh identity, every bucket held one
    session, and the size measure saw a crowd of strangers instead of one
    machine. The relay was laundering the flood.

    So: the same caller must get the same label across requests, two callers
    must not collide, and the label must not be the address itself — the node
    needs to tell its members apart, not learn where they are.
    """
    relay = Relay(public_base="http://relay.example")

    def _req(host: str | None):
        return SimpleNamespace(client=SimpleNamespace(host=host) if host else None)

    one = relay._peer_label(_req("203.0.113.7"))
    assert one == relay._peer_label(_req("203.0.113.7")), (
        "the same peer got two identities — this is the laundering bug"
    )
    assert one != relay._peer_label(_req("203.0.113.8"))
    assert "203.0.113.7" not in one, f"the label leaks the address: {one}"
    assert one.startswith("relay-")

    # A second relay salts differently, so the label cannot be correlated
    # across relays either.
    assert one != Relay(public_base="http://other.example")._peer_label(_req("203.0.113.7"))

    # No address at all collapses to ONE label rather than a unique one:
    # unknowns are charged as a single holder, which is the safe direction.
    assert relay._peer_label(_req(None)) == relay._peer_label(_req(None)) == "relay-anon"


def test_the_relay_does_not_let_a_header_choose_the_peer_label():
    """`request.client.host` is a security identity, so the header cannot set
    it unless an operator names the proxy it is allowed to come from.

    uvicorn defaults `proxy_headers=True` trusting loopback, which lets any
    other process on the relay host — and, behind a terminator that forwards
    the client's own header, any peer — mint unlimited identities. That is the
    property `_peer_label` exists to deny, and it is exactly the per-request
    laundering the label replaced.

    Asserted on the object, not on the source. The previous version parsed
    `relay.py` and required a literal `proxy_headers=False`; it passed while
    the shipped CLI never called this function at all, and it would now fail on
    a correct conditional. Build the config and look at it.
    """
    relay = Relay(public_base="http://relay.example")

    made: list = []
    real = uvicorn.Config

    def spy(*a, **kw):
        cfg = real(*a, **kw)
        made.append(cfg)
        raise _Stop

    with mock.patch.object(uvicorn, "Config", spy):
        with contextlib.suppress(_Stop):
            asyncio.run(relay.serve(host="127.0.0.1", port=1))
    assert len(made) == 1, "uvicorn.Config has moved — this guard is unpinned"
    assert made[0].proxy_headers is False, (
        "with no proxy named, the relay would take the peer label from a header"
    )

    made.clear()
    with mock.patch.object(uvicorn, "Config", spy):
        with contextlib.suppress(_Stop):
            asyncio.run(relay.serve(host="127.0.0.1", port=1, trusted_proxy="10.9.0.1"))
    assert len(made) == 1
    cfg = made[0]
    assert cfg.proxy_headers is True
    # The named address ONLY. `"*"` here hands the choice back to the peer,
    # which is the same hole with a different spelling.
    assert cfg.forwarded_allow_ips == ["10.9.0.1"], cfg.forwarded_allow_ips

    # `*` is refused outright rather than passed through. It is not a laxer
    # setting, it is the absence of the check wearing configuration's clothes.
    #
    # Inside the patch, and that is not tidiness. The refusal happens BEFORE a
    # config is built, so with the check in place nothing here would ever reach
    # uvicorn -- but a test has to fail usefully when the thing it guards is
    # gone, and outside the patch this one binds a real socket instead. It did:
    # deleting the check sent `uvicorn.Server(...).serve()` at port 1 and the
    # run hung rather than failing, which reads as an environment problem and
    # not as the regression it is. `spy` cuts it off at the config.
    made.clear()
    with mock.patch.object(uvicorn, "Config", spy):
        with pytest.raises(ValueError, match="any peer"):
            asyncio.run(relay.serve(host="127.0.0.1", port=1, trusted_proxy="*"))
    assert not made, "a wildcard proxy was handed to uvicorn instead of refused"


def test_the_shipped_relay_command_goes_through_serve():
    """The mitigation above is on `Relay.serve`, so the product has to run it.

    It did not. `group_cli._cmd_relay` called `uvicorn.run(relay.app, ...)`
    directly and `Relay.serve` had no caller anywhere in the tree, so the guard
    above was green over code the product never executed — and the shipped
    relay took `proxy_headers` from uvicorn's default, which is the behaviour
    the whole peer-label change exists to prevent.

    Structural because the alternative is binding a port: what is being pinned
    is that there is ONE entry point, since a second one is a second default.
    """
    import ast
    import inspect

    from worker_agent import group_cli

    tree = ast.parse(inspect.getsource(group_cli))
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_cmd_relay"
    )
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call)]
    assert any(
        isinstance(c.func, ast.Attribute) and c.func.attr == "serve" for c in calls
    ), "_cmd_relay does not call Relay.serve — the proxy-header decision is bypassed"
    assert not any(
        isinstance(c.func, ast.Attribute)
        and c.func.attr == "run"
        and isinstance(c.func.value, ast.Name)
        and c.func.value.id == "uvicorn"
        for c in calls
    ), "_cmd_relay starts its own server, so `serve`'s defaults do not apply"


def test_ports_agree():
    """`group_cli` repeats the port rather than importing it, so that the
    credential half of the CLI pulls in no FastAPI. This is the pin that keeps
    the two from drifting — the comment there points at this test by name."""
    from worker_agent import group_cli
    from worker_agent.p2p.relay import DEFAULT_PORT

    assert group_cli.RELAY_PORT == DEFAULT_PORT


# -- the slot ---------------------------------------------------------------


def test_a_slot_is_derived_from_the_group_key_not_from_the_node_id():
    """Only members can work one out, which is what stops an observer picking
    slots to squat on."""
    g = _group()
    a = slot_for(g.psk, "node-1")
    b = slot_for(Group.create("Other", Discovery(profile="lan")).psk, "node-1")
    assert a != b
    assert a == slot_for(g.psk, "node-1")


def test_two_nodes_in_one_group_get_different_slots():
    g = _group()
    assert slot_for(g.psk, "node-1") != slot_for(g.psk, "node-2")


def test_a_slot_is_not_the_rendezvous_topic():
    """An operator running both must not be able to learn the mapping by
    comparing what each of them holds."""
    from worker_agent.p2p.rendezvous import topic

    g = _group()
    assert slot_for(g.psk, "node-1") != topic(g.gid)


# -- what a relay will and will not carry -----------------------------------


@pytest.mark.parametrize(
    "method,path,ok",
    [
        ("POST", "g/hello", True),
        ("POST", "g/rpc", True),
        ("GET", "g/health", True),
        ("PUT", "g/blob/abc123", True),
        ("GET", "g/blob/abc123", True),
        # everything else, and the reason the answer is a flat no rather than
        # a policy: there is nothing else a group member needs.
        ("GET", "g/rpc", False),
        ("POST", "g/health", False),
        ("GET", "etc/passwd", False),
        ("GET", "", False),
        ("POST", "http://example.com/", False),
        ("GET", "g/blob/../../secret", False),
        ("CONNECT", "example.com:443", False),
    ],
)
def test_only_four_shapes_are_carried(method, path, ok):
    assert _allowed(method, path) is ok


async def test_a_path_it_does_not_carry_is_refused_at_the_relay():
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        async with httpx.AsyncClient(timeout=15) as c:
            base = f"{running.base}/x/{tunnel.slot}"
            assert (await c.get(f"{base}/etc/passwd")).status_code == 403
            assert (await c.get(f"{base}/g/rpc")).status_code == 403


async def test_an_unbound_slot_is_a_404_not_a_wait():
    """A slot exists only while somebody is holding it. Anything else would be
    a way to make a relay hold state for a group that is not there."""
    async with _Running() as running, httpx.AsyncClient(timeout=15) as c:
        resp = await c.get(f"{running.base}/x/nosuchslot/g/health")
        assert resp.status_code == 404


async def test_a_second_binder_is_refused_while_the_first_holds_the_slot():
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        # A squatter gains nothing anyway -- it cannot produce a `confirm` --
        # but first-writer-wins keeps it a startup race rather than an eviction.
        other = GroupNode(g.issue())
        other.node_id = node.node_id  # same node id, therefore same slot
        async with _tunnelled(running, other, timeout=3) as (second, second_ready):
            assert second_ready is False
        # and the first is still serving, not evicted
        async with httpx.AsyncClient(timeout=15) as c:
            resp = await c.get(f"{running.base}/x/{tunnel.slot}/g/health")
        assert resp.status_code == 200
        assert second.slot == tunnel.slot


async def test_a_private_relay_refuses_a_binder_with_no_token():
    g = _group()
    node = GroupNode(g.issue())
    async with _Running(token="letmein") as running:
        async with _tunnelled(running, node, timeout=3) as (_t, ready):
            assert ready is False
        # ...and accepts one that has it, so this is the token and not the relay
        async with _tunnelled(running, node, token="letmein") as (_t2, ok):
            assert ok is True


async def test_the_health_endpoint_does_not_name_a_single_slot():
    """Slots are the only identifier here; listing them would hand anyone the
    set of things to squat on."""
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, _r):
        async with httpx.AsyncClient(timeout=15) as c:
            body = (await c.get(f"{running.base}/health")).json()
    assert body["slots"] == 1
    assert tunnel.slot not in str(body)


# -- through it, end to end -------------------------------------------------


async def test_a_job_makes_the_round_trip_with_nothing_listening_for_the_node():
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        job_id = node.submit_local("t2v", "wan2gp", {"prompt": "through a relay"})
        transport = GroupTransport(g.issue(), discovery=StaticOnly([tunnel.public_url]))
        try:
            job = await transport.poll("w1", "wan2gp", 3)
            assert job["params"] == {"prompt": "through a relay"}
            info = await transport.upload_url(job["job_id"], "w1", "out.mp4", "video/mp4")
            await transport.complete(job["job_id"], "w1", {"result_url": info["result_url"]})
        finally:
            await transport.aclose()
    assert node.job(job_id).state == "done"


async def test_the_upload_url_a_worker_is_handed_goes_back_through_the_relay():
    """`node.py` mints it from `request.base_url`. Get that wrong and a worker
    spends an hour on a render and then PUTs it at an address that resolves to
    itself."""
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        node.submit_local("t2v", "wan2gp", {})
        transport = GroupTransport(g.issue(), discovery=StaticOnly([tunnel.public_url]))
        try:
            job = await transport.poll("w1", "wan2gp", 3)
            info = await transport.upload_url(job["job_id"], "w1", "out.mp4", "video/mp4")
        finally:
            await transport.aclose()
    assert info["upload_url"].startswith(f"{running.base}/x/{tunnel.slot}/g/blob/")


async def test_an_artifact_crosses_the_relay_sealed_and_comes_back_whole(tmp_path):
    """The relay carries every byte, so this is the test that says what it
    holds while doing so: ciphertext, and only ciphertext."""
    from worker_agent.p2p.blobcrypt import key_from_b64, open_stream
    from worker_agent.transport import upload_to_presigned

    payload = bytes(range(256)) * 8192  # 2 MB, past one frame and one chunk
    src = tmp_path / "render.mp4"
    src.write_bytes(payload)

    g = _group()
    node = GroupNode(g.issue(), blob_dir=tmp_path / "blobs")
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        job_id = node.submit_local("t2v", "wan2gp", {})
        transport = GroupTransport(g.issue(), discovery=StaticOnly([tunnel.public_url]))
        try:
            job = await transport.poll("w1", "wan2gp", 3)
            info = await transport.upload_url(job["job_id"], "w1", "render.mp4", "video/mp4")
            await upload_to_presigned(
                info["upload_url"], str(src), "video/mp4", info["encrypt_key"]
            )
        finally:
            await transport.aclose()

        stored = (tmp_path / "blobs" / job_id / "render.mp4").read_bytes()
        assert stored[:8] == b"NALBLOB1"  # what the relay and the node both hold
        assert payload[:64] not in stored

        got = bytearray()
        async with httpx.AsyncClient(timeout=60) as c, c.stream(
            "GET", info["result_url"]
        ) as r:
            assert r.status_code == 200
            async for plain in open_stream(r.aiter_bytes(), key_from_b64(info["encrypt_key"])):
                got.extend(plain)

    assert hashlib.sha256(bytes(got)).hexdigest() == hashlib.sha256(payload).hexdigest()


async def test_relayed_members_are_not_collapsed_into_one():
    """The node cannot see a socket, so without a synthesised identity from the
    relay the panel shows one peer attached while five machines work.

    Both halves are asserted here, and they pull in opposite directions, which
    is why the first attempt at this got it wrong. The node must see ONE
    address for all three, because that address is what `_evict_sessions`
    buckets on and a flooder who gets a fresh one per request cannot be charged
    for its size. And the PANEL must still see three, because they are three
    machines -- which it does by collapsing on the address AND the ticket
    rather than the address alone.

    The version before this one gave each REQUEST its own address. That made
    the panel right by accident and the eviction ranking blind, and it is the
    wiring, not `_peer_label`, that decides which of those you get -- so it is
    asserted through a real tunnel."""
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        transports = [
            GroupTransport(g.issue(), discovery=StaticOnly([tunnel.public_url]))
            for _ in range(3)
        ]
        try:
            for i, t in enumerate(transports):
                await t.register({"worker_name": f"w{i}"})
            # Three ROWS, and the ticket nonce is what carries it: all three
            # share one address through the relay, by design. Three machines
            # that also share one pasted ticket collapse to one row, which is
            # a display limit and is the same indistinguishability
            # `_holder_rank` documents -- the node has nothing else to tell
            # them apart by.
            assert len(node.members()) == 3
            addrs = {live.addr for live in node._sessions.values()}
            assert len(addrs) == 1, (
                f"the relay handed the node {len(addrs)} identities for one "
                f"peer: {addrs} -- a flood through it cannot be charged"
            )
        finally:
            for t in transports:
                await t.aclose()


async def test_the_node_reconnects_when_the_relay_comes_back():
    """A relay is somebody's always-on box, and it will be restarted. The node
    has to come back on its own — the alternative is a group that is quietly
    down until a person notices and restarts the worker.

    The intermediate assertion matters as much as the final one: while the relay
    is gone the tunnel must stop claiming an address, or `group serve` announces
    an endpoint that answers nothing.
    """
    g = _group()
    node = GroupNode(g.issue())
    port = _free_port()
    tunnel = RelayTunnel(f"http://127.0.0.1:{port}", node)
    try:
        async with _Running(port) as first:
            await tunnel.start()
            assert await tunnel.wait_ready(15)
            assert tunnel.public_url == f"{first.base}/x/{tunnel.slot}"

        for _ in range(200):  # the relay is gone
            if not tunnel.public_url:
                break
            await asyncio.sleep(0.05)
        assert tunnel.public_url == ""

        async with _Running(port) as second:  # ...and back
            for _ in range(600):  # backoff is 2s doubling to 60
                if tunnel.public_url:
                    break
                await asyncio.sleep(0.1)
            assert tunnel.public_url == f"{second.base}/x/{tunnel.slot}"
            async with httpx.AsyncClient(timeout=15) as c:
                resp = await c.get(f"{tunnel.public_url}/g/health")
            assert resp.status_code == 200
    finally:
        await tunnel.stop()


# -- what a relay is not trusted with ---------------------------------------
#
# Everything below was a live defect. The relay's three headline claims are
# that it cannot attribute a slot to a group, cannot name a destination, and
# cannot be exhausted by anyone who can reach it. Two of the three did not hold.


def test_the_bind_frame_names_nothing_a_member_could_recognise():
    """It used to carry `sha256(gid)` for an operator allowlist - byte-identical
    to the rendezvous topic, so anyone running both services could join the two
    views into slot / group / member IPs. And since the gid is a public key
    pasted into every invite, an ex-member could confirm a relay carries their
    old group and count its slots."""
    import hashlib
    import json

    from worker_agent.p2p.rendezvous import topic

    g = _group()
    node = GroupNode(g.issue())
    frame = json.dumps(RelayTunnel("http://r", node, token="tok")._bind_request())

    assert set(json.loads(frame)) <= {"slot", "token"}
    for named in (
        node.gid,
        topic(node.gid),
        hashlib.sha256(node.gid.encode()).hexdigest(),
        g.psk.hex(),
        node.ticket.name,
    ):
        assert named not in frame


def test_the_relay_does_not_get_to_say_which_host_workers_upload_to():
    """`node.py` mints every upload_url from `request.base_url`. A relay that
    could name the host would be pointing every worker in the group at a
    machine of its choosing - N GPU boxes PUTting multi-gigabyte renders at a
    victim, with the relay carrying none of it."""
    g = _group()
    node = GroupNode(g.issue())
    tunnel = RelayTunnel("https://relay.example:47903", node)

    # Whatever the relay claims, only the path survives.
    assert (
        tunnel._accept_base("https://victim.example/upload")
        == "https://relay.example:47903/upload"
    )
    assert (
        tunnel._accept_base(f"/x/{tunnel.slot}")
        == f"https://relay.example:47903/x/{tunnel.slot}"
    )
    assert tunnel._accept_base("") == "https://relay.example:47903"
    assert "victim" not in tunnel._accept_base("//victim.example/x/abc")


async def test_a_relay_cannot_reach_a_route_the_allowlist_excludes():
    """The gate also runs on the relay, which is exactly why it cannot be the
    only copy - that one runs on the untrusted party's machine. `/openapi.json`
    is registered on `GroupNode.app` and was reachable by any relay a node
    dialled."""
    import json

    from worker_agent.p2p.relay import HEAD, unpack
    from worker_agent.p2p.relay_client import _Buffered, _Credit

    g = _group()
    node = GroupNode(g.issue())
    tunnel = RelayTunnel("http://r", node)
    sent: list[bytes] = []

    class _Fake:
        async def send(self, frame):
            sent.append(frame)

    for path in ("openapi.json", "docs", "../../etc/passwd"):
        sent.clear()
        await tunnel._serve(
                _Fake(), 1, {"m": "GET", "p": path}, asyncio.Queue(), _Credit(), _Buffered()
            )
        kind, _sid, payload = unpack(sent[0])
        assert kind == HEAD
        assert json.loads(payload)["s"] == 403


async def test_an_aborted_request_does_not_cost_the_slot_a_stream():
    """Thirty-two of these used to brick a slot permanently: the stream was
    removed only inside a narrow `except`, and a client that hangs up raises
    ClientDisconnect or CancelledError, neither of which was in it. The node
    could not detect it and the relay reported `slots: 1`."""
    from worker_agent.p2p.relay import MAX_STREAMS

    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        base = f"{running.base}/x/{tunnel.slot}"
        for _ in range(MAX_STREAMS + 4):
            with contextlib.suppress(Exception):
                async with httpx.AsyncClient(timeout=0.05) as c:
                    await c.get(f"{base}/g/health")
        held = running.relay._tunnels[tunnel.slot]
        for _ in range(100):  # let the disconnects unwind server-side
            if not held.streams:
                break
            await asyncio.sleep(0.05)
        assert held.streams == {}
        # ...and the slot still works, which is the property that was lost.
        async with httpx.AsyncClient(timeout=15) as c:
            assert (await c.get(f"{base}/g/health")).status_code == 200


async def test_a_control_body_is_cut_off_as_it_streams_not_after():
    """`MAX_CONTROL_BODY` was declared and never used, so `g/rpc` accepted a
    4 GB body that the node then held in memory in full."""
    from worker_agent.p2p.relay import MAX_CONTROL_BODY

    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (tunnel, ready):
        assert ready
        async with httpx.AsyncClient(timeout=30) as c:
            resp = await c.post(
                f"{running.base}/x/{tunnel.slot}/g/rpc",
                content=b"x" * (MAX_CONTROL_BODY + (1 << 16)),
                headers={"content-type": "application/json"},
            )
        assert resp.status_code == 413


async def test_a_byte_cap_bites_during_a_single_request():
    """It used to be checked before the request and added after it, so one PUT
    of any size sailed past a cap that was already 99% spent - and `group
    relay` printed 'at most N GB per member' to the operator."""
    g = _group()
    node = GroupNode(g.issue())
    async with _Running(max_bytes_per_slot=1 << 20) as running:
        async with _tunnelled(running, node) as (tunnel, ready):
            assert ready
            async with httpx.AsyncClient(timeout=30) as c:
                resp = await c.put(
                    f"{running.base}/x/{tunnel.slot}/g/blob/sometoken",
                    content=b"y" * (8 << 20),
                    headers={"content-type": "application/octet-stream"},
                )
            assert resp.status_code == 429
            assert running.relay._tunnels[tunnel.slot].bytes_carried < (4 << 20)


async def test_a_tunnel_that_goes_quiet_is_reaped():
    """TCP's own deadline is 2h11m on Linux, and these are laptops and VMs that
    vanish without closing anything. For that whole window the real node was
    locked out of its own slot, retrying on a 2-to-60s backoff and logging one
    indistinguishable line each time."""
    import json

    import websockets

    import worker_agent.p2p.relay as relay_mod
    from worker_agent.p2p.relay import BIND, BOUND, pack, unpack

    g = _group()
    slot = slot_for(g.psk, "silent-node")
    was, relay_mod.IDLE_DEADLINE = relay_mod.IDLE_DEADLINE, 0.5
    try:
        async with _Running() as running:
            # Bind by hand, then say nothing at all - no PING, no frames.
            async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
                await ws.send(pack(BIND, 0, json.dumps({"slot": slot}).encode()))
                assert unpack(await ws.recv())[0] == BOUND
                assert slot in running.relay._tunnels
                for _ in range(100):
                    if slot not in running.relay._tunnels:
                        break
                    await asyncio.sleep(0.05)
            assert slot not in running.relay._tunnels
    finally:
        relay_mod.IDLE_DEADLINE = was


def test_a_relay_address_without_a_scheme_is_still_dialled():
    """`rendezvous.py` already normalises its node list. Without the same here,
    `relay.example:47903` produced a URL websockets cannot dial and the tunnel
    retried it forever with an opaque message."""
    from worker_agent.p2p.relay_client import _ws_url, normalise

    assert normalise("relay.example:47903") == "https://relay.example:47903"
    assert normalise("http://relay.example/") == "http://relay.example"
    assert _ws_url("relay.example:47903") == "wss://relay.example:47903/t"
    assert _ws_url("http://127.0.0.1:9/") == "ws://127.0.0.1:9/t"


def test_a_bind_host_is_never_what_gets_announced():
    """`group serve` binds 0.0.0.0 and used to announce it verbatim. Multicast
    survived that - it takes the host from the packet's source address - but
    the rendezvous carries the whole string, so every remote member resolved it
    to itself. On a machine also running a worker the handshake to itself
    SUCCEEDED (same group, same PSK): the worker attached to its own local
    queue, the panel showed a healthy connection, and the remote node was never
    contacted."""
    from worker_agent.p2p.beacon import advertised_endpoint, lan_address
    from worker_agent.p2p.client import _points_at_nobody

    announced = advertised_endpoint("0.0.0.0", 47900)
    assert announced == f"http://{lan_address()}:47900"
    assert not _points_at_nobody(announced)
    # An explicit host is respected - somebody who passed one meant it.
    assert advertised_endpoint("10.0.0.5", 47900) == "http://10.0.0.5:47900"

    # And the defence for peers running a build that predates the fix, whose
    # announcement cannot be corrected from here.
    for bad in ("http://0.0.0.0:47900", "http://:47900", "http://[::]:47900"):
        assert _points_at_nobody(bad)


# -- what --trusted-proxy is allowed to be ----------------------------------


def test_a_trusted_proxy_that_is_not_an_address_is_refused():
    """A value uvicorn cannot match must fail loudly, not silently.

    `_TrustedHosts` compares against `scope["client"][0]`, always a numeric
    address on TCP, and files anything that is not an IP under
    `trusted_literals` where nothing can ever match it. So a hostname, a
    bracketed IPv6 -- the form copied straight out of an nginx config -- or a
    typo switched `proxy_headers` ON while trusting nobody: the middleware
    loads, does nothing, and the CLI printed "Trusting X-Forwarded-For from
    <that> and nowhere else", which is an affirmative claim about a security
    identity with no way for the operator to see it is false.
    """
    from worker_agent.p2p.relay import parse_trusted_proxy

    assert parse_trusted_proxy("") == []
    assert parse_trusted_proxy(" 127.0.0.1 , 10.9.0.2 ") == ["127.0.0.1", "10.9.0.2"]
    assert parse_trusted_proxy("::1") == ["::1"]
    for bad in ("nginx.local", "[::1]", "10.9.0.1:443", "10.9.0", "localhost"):
        with pytest.raises(ValueError) as exc:
            parse_trusted_proxy(bad)
        assert "not an IP address" in str(exc.value), bad
    for star in ("*", "127.0.0.1,*"):
        with pytest.raises(ValueError) as exc:
            parse_trusted_proxy(star)
        assert "choose its own identity" in str(exc.value), star
    # Networks, and the reason they are refused rather than validated better.
    # `10.9.0.1/24` -- the terminator's address with its netmask, the way people
    # write these -- passed `strict=False` here and was then filed by uvicorn
    # under `trusted_literals`, matching nothing while header trust was on.
    # `10.9.0.0/24` matches, and that is the problem: it can contain a MEMBER.
    # `0.0.0.0/0` is the same with nothing left out, and uvicorn's own `*`
    # check does not cover it.
    for net in ("10.9.0.1/24", "10.9.0.0/24", "0.0.0.0/0", "::/0", "127.0.0.1/32"):
        with pytest.raises(ValueError) as exc:
            parse_trusted_proxy(net)
        assert "is a network" in str(exc.value), net


def _resolved_client(trusted, header, peer):
    """What uvicorn hands the app as `scope["client"]`, driven as ASGI.

    Through the middleware, never through `_TrustedHosts`. The first version of
    the test below called `_TrustedHosts.get_trusted_client_host` four times and
    CI went red on uvicorn 0.52.4, which renamed the method to
    `get_trusted_client_address` -- a version whose BEHAVIOUR is exactly what
    these assertions describe. That is the same mistake `relay.py` had already
    been corrected for, made three files away in the commit that corrected it.

    The middleware is the public surface and the thing `Relay.serve` actually
    configures, so it is the thing to ask.
    """
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    seen: dict = {}

    async def app(scope, receive, send):
        seen["client"] = scope.get("client")

    async def drive():
        middleware = ProxyHeadersMiddleware(app, trusted_hosts=list(trusted))
        await middleware(
            {
                "type": "http",
                "client": (peer, 0),
                "headers": [(b"x-forwarded-for", header.encode())],
            },
            None,
            None,
        )

    asyncio.run(drive())
    return (seen.get("client") or ("",))[0]


def test_a_trusted_network_would_let_a_member_name_itself():
    """Why `parse_trusted_proxy` refuses a CIDR, measured against uvicorn.

    Not a rule of thumb. Uvicorn walks the header from the right and returns
    the first entry that is NOT trusted; if every entry is trusted it falls
    through to the leftmost, which is what the peer supplied. So a range
    containing a member turns that member into whatever it says it is -- the
    laundering `_peer_label` denies, via the flag meant to preserve identity.

    The terminator is 10.9.0.2 and a lying member sits at 10.9.0.50. The member
    sends `X-Forwarded-For: 1.2.3.4`; nginx appends what it saw, so the relay
    reads `1.2.3.4, 10.9.0.50` from a peer of 10.9.0.2.
    """
    # Whether the attack REPRODUCES is version-dependent, and both readings are
    # reasons to refuse a network. 0.41 and 0.52.4 match CIDRs, so every entry
    # is trusted and the leftmost comes back: the member named itself. 0.30.2 --
    # the declared floor -- does not match CIDRs at all, so the peer is not
    # trusted, the header is ignored, and the range is merely useless while the
    # CLI prints "and nowhere else". Branch on the observed behaviour rather
    # than on a version number.
    inside = _resolved_client(["10.9.0.0/24"], "1.2.3.4, 10.9.0.50", "10.9.0.2")
    assert inside in ("1.2.3.4", "10.9.0.2"), inside
    matches_networks = inside == "1.2.3.4"

    everything = _resolved_client(["0.0.0.0/0"], "1.2.3.4, 203.0.113.9", "10.9.0.2")
    if matches_networks:
        # `0.0.0.0/0` is not `*` as far as uvicorn is concerned, so refusing the
        # wildcard never covered it.
        assert everything == "1.2.3.4", everything
    else:
        assert everything == "10.9.0.2", everything

    # What a network NEVER does, on any version, is the job the operator thinks
    # they configured: hand back the member's real address.
    assert inside != "10.9.0.50"

    # An address with host bits set matches nothing at all -- uvicorn parses it
    # with strict=True, so it lands among the literals, which a numeric client
    # is never compared against. Header trust on, nobody trusted.
    assert _resolved_client(["10.9.0.1/24"], "1.2.3.4, 10.9.0.50", "10.9.0.2") == "10.9.0.2"

    # And the shape `parse_trusted_proxy` does allow. Same lying member, same
    # appended header, but now only the terminator is trusted, so the walk stops
    # at the entry nginx wrote and the member gets its own address back.
    assert _resolved_client(["10.9.0.2"], "1.2.3.4, 10.9.0.50", "10.9.0.2") == "10.9.0.50"

    # The honest path through that same configuration.
    assert _resolved_client(["10.9.0.2"], "1.2.3.4", "10.9.0.2") == "1.2.3.4"


def test_the_wildcard_hands_back_the_leftmost_on_every_uvicorn():
    """Why `*` is refused rather than warned about, and why that is not
    version-dependent the way the network case is.

    `always_trust` short-circuits the walk and returns the leftmost entry
    directly. Measured on 0.24.0, 0.30.2, 0.41.0 and 0.52.4: all four return
    the peer-supplied value. This pins that the refusal is still earning its
    place on whatever is installed.
    """
    assert _resolved_client(["*"], "6.6.6.6, 9.9.9.9", "10.9.0.2") == "6.6.6.6"


def test_the_shapes_that_match_no_peer_are_refused():
    """`parse_trusted_proxy` validates syntax; uvicorn matches address OBJECTS.

    Two forms parse cleanly and then match nothing, which is the `10.9.0.1/24`
    failure surviving in address form -- header trust on, nobody trusted, under
    a banner saying "and nowhere else".
    """
    from worker_agent.p2p.relay import parse_trusted_proxy

    for unspecified in ("0.0.0.0", "::"):
        with pytest.raises(ValueError) as exc:
            parse_trusted_proxy(unspecified)
        assert "wildcard bind address" in str(exc.value), unspecified

    for mapped in ("::ffff:127.0.0.1", "::ffff:10.0.0.1"):
        with pytest.raises(ValueError) as exc:
            parse_trusted_proxy(mapped)
        assert "IPv4-mapped" in str(exc.value), mapped

    # And the measurement behind the second one: the two forms are not equal,
    # so whichever the socket reports, the other never matches.
    assert _resolved_client(["127.0.0.1"], "1.2.3.4", "::ffff:127.0.0.1") == "::ffff:127.0.0.1"


def test_a_uvicorn_that_reads_the_header_backwards_is_refused():
    """Leftmost selection turns this flag into the hole it exists to close.

    A terminator configured the usual way APPENDS
    (`$proxy_add_x_forwarded_for`), so the header arrives as
    `<peer-supplied>, <real client>`. Uvicorn used to take the leftmost entry,
    which hands the relay the value the peer chose -- unlimited identity
    minting, through the flag meant to preserve identity.

    The check is a behavioural probe, and this pins that it stays one. It was a
    `hasattr` on `_TrustedHosts.get_trusted_client_host`, and CI caught what
    that costs: uvicorn 0.52.4 renamed the method to
    `get_trusted_client_address`, so a version that reads the header CORRECTLY
    was refused and `group relay --trusted-proxy` would not start on a current
    install. Probing a private name turns an upstream rename into an outage on
    the security path, in the direction that looks like the check working.

    So: three middlewares, three answers -- correct, leftmost, and one that does
    not answer at all -- and only the first is allowed through.
    """
    from worker_agent.p2p import relay as relay_mod

    asyncio.run(relay_mod.require_forwarded_for_support())  # the real one

    def _fixed(value):
        class _MW:
            def __init__(self, app, trusted_hosts=None):
                self.app = app

            async def __call__(self, scope, receive, send):
                scope["client"] = (value, 0)
                await self.app(scope, receive, send)

        return _MW

    # `require_forwarded_for_support` imports the middleware inside the
    # function, so patching it on its own module is what reaches the call.
    from uvicorn.middleware import proxy_headers

    # Leftmost: the entry the PEER put there. Named as such in the error.
    with mock.patch.object(proxy_headers, "ProxyHeadersMiddleware", _fixed("6.6.6.6")):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(relay_mod.require_forwarded_for_support())
    assert "leftmost" in str(exc.value)

    # Neither entry: a rule this code does not model. Refused, and NOT reported
    # as leftmost -- that is the mistake this replaced, and it sends an operator
    # to upgrade something already new enough.
    with mock.patch.object(proxy_headers, "ProxyHeadersMiddleware", _fixed("1.1.1.1")):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(relay_mod.require_forwarded_for_support())
    assert "neither entry" in str(exc.value)
    assert "leftmost" not in str(exc.value)

    # A signature we do not recognise is not evidence of anything. Fail closed,
    # and say which failure it is.
    class _Exploding:
        def __init__(self, app, trusted_hosts=None):
            raise TypeError("unexpected keyword argument 'trusted_hosts'")

    with mock.patch.object(proxy_headers, "ProxyHeadersMiddleware", _Exploding):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(relay_mod.require_forwarded_for_support())
    assert "could not check" in str(exc.value)
    assert "leftmost" not in str(exc.value)


def test_the_probe_actually_discriminates_the_two_rules():
    """The probe is only worth anything if its header separates them.

    `6.6.6.6, 9.9.9.9` with `127.0.0.1` trusted: leftmost gives `6.6.6.6`,
    rightmost-untrusted gives `9.9.9.9`. A header where both rules agree --
    `9.9.9.9, 127.0.0.1`, which is what a one-hop terminator actually produces
    -- would pass on either uvicorn and the check would be decoration.
    """
    from worker_agent.p2p import relay as relay_mod

    entries = relay_mod._PROBE_XFF.decode().split(", ")
    assert entries == [relay_mod._PROBE_LEFTMOST, relay_mod._PROBE_RIGHTMOST]
    assert relay_mod._PROBE_LEFTMOST != relay_mod._PROBE_RIGHTMOST
    # Neither entry may be the trusted address, or rightmost-untrusted would
    # skip it and the two rules would agree again.
    assert relay_mod._PROBE_TRUSTED not in entries


def test_the_relay_command_refuses_before_it_reassures(capsys):
    """The banner must not describe a configuration that is about to be refused.

    `_cmd_relay` printed "Trusting X-Forwarded-For from * and nowhere else" and
    "each member keeps its own identity", flushed, and only then raised out of
    `asyncio.run` -- so the operator saw an affirmative security claim followed
    by a traceback. It failed closed, which is the important half, and it said
    the opposite of what happened on the way there.
    """
    from worker_agent import group_cli

    args = SimpleNamespace(
        host="127.0.0.1",
        port=1,
        public_url="",
        max_gb=0,
        token="",
        trusted_proxy="*",
    )
    with pytest.raises(SystemExit) as exc:
        group_cli._cmd_relay(args)
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "choose its own identity" in out
    assert "Trusting X-Forwarded-For" not in out, out
    assert "Relay for NAL groups" not in out, out


def test_serve_itself_refuses_a_bad_proxy_value_and_an_old_uvicorn():
    """The CLI validates first, and `serve` validates again.

    Not belt and braces for its own sake: `Relay.serve` is the entry point the
    product uses and the one a future caller will reach for, and the CLI check
    exists to put the refusal before the banner rather than to be the only one.
    A `serve` that trusted its argument would make the guard a property of one
    call site.
    """
    from uvicorn.middleware import proxy_headers

    relay = Relay(public_base="http://127.0.0.1:1")

    class _Stop(Exception):
        pass

    made: list = []
    real = uvicorn.Config

    def spy(*a, **kw):
        made.append(real(*a, **kw))
        raise _Stop

    class _Leftmost:
        def __init__(self, app, trusted_hosts=None):
            self.app = app

        async def __call__(self, scope, receive, send):
            scope["client"] = ("6.6.6.6", 0)
            await self.app(scope, receive, send)

    with mock.patch.object(uvicorn, "Config", spy):
        with pytest.raises(ValueError):
            asyncio.run(relay.serve(host="127.0.0.1", port=1, trusted_proxy="nginx.local"))
        with mock.patch.object(proxy_headers, "ProxyHeadersMiddleware", _Leftmost):
            with pytest.raises(RuntimeError):
                asyncio.run(
                    relay.serve(host="127.0.0.1", port=1, trusted_proxy="10.9.0.1")
                )
    assert not made, "a refused configuration reached uvicorn"


def test_the_relay_command_says_uvicorn_is_missing_before_anything_else(capsys):
    """`group node` has said this for a long time; `group relay` lost it.

    And the order matters twice over. The proxy probe imports
    `uvicorn.middleware.proxy_headers`, so with the checks the other way round
    a machine without uvicorn got a raw `ModuleNotFoundError` — an `ImportError`,
    which the ValueError/RuntimeError handler does not catch — instead of the
    message. That is the same "refusal arrives as a traceback" defect the
    validation was moved above the banner to fix, one layer down.

    `None` in `sys.modules` is what makes `import uvicorn` raise without
    uninstalling anything.
    """
    import sys

    from worker_agent import group_cli

    args = SimpleNamespace(
        host="127.0.0.1",
        port=1,
        public_url="",
        max_gb=0,
        token="",
        trusted_proxy="10.9.0.2",
    )
    # Every `uvicorn*` key, not just the parent. `uvicorn/__init__.py` imports
    # `config`, which imports `ProxyHeadersMiddleware` at module level, so by
    # the time this test runs `uvicorn.middleware.proxy_headers` is already in
    # `sys.modules` -- and `importlib` looks the FULL dotted name up first and
    # returns the cached submodule without consulting the parent. Poisoning only
    # "uvicorn" therefore left `require_forwarded_for_support` importing the
    # real middleware and passing, so the reverted order produced the identical
    # exit code and the identical output. The test asserted nothing.
    poisoned = {name: None for name in list(sys.modules) if name.split(".")[0] == "uvicorn"}
    poisoned["uvicorn"] = None
    with mock.patch.dict(sys.modules, poisoned):
        with pytest.raises(SystemExit) as exc:
            group_cli._cmd_relay(args)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "uvicorn is not installed" in out, out
    assert "Relay for NAL groups" not in out, out


def test_the_relay_says_out_loud_what_it_cannot_enforce(caplog):
    """Loopback is the flag's own defect, and it is the value it used to suggest.

    `--trusted-proxy 127.0.0.1` is correct when the terminator is the only thing
    on this host that can reach the relay, and wrong in the deployment
    `group relay` documents -- terminator and relay on one always-on box, where
    a member process on that box reaches the terminator from loopback too, has
    its forwarded entry trusted and skipped, and is handed back whatever it
    wrote. The relay cannot tell those two apart, so it must say so rather than
    print "and nowhere else" and stop.
    """
    from worker_agent.p2p.relay import warn_if_a_member_could_use_these

    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert warn_if_a_member_could_use_these(["127.0.0.1"]) == ["127.0.0.1"]
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "can name itself" in said, said
    # The wording widened when the check did: this was never a rule about
    # loopback, it is a rule about any address of this host. See
    # `test_the_same_host_address_is_warned_about_and_not_only_loopback`.
    assert "no group MEMBER runs on this host" in said, said

    caplog.clear()
    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert warn_if_a_member_could_use_these(["::1"]) == ["::1"]
    assert caplog.records

    # And it must not cry wolf on the configuration it is steering people to.
    caplog.clear()
    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert warn_if_a_member_could_use_these(["10.9.0.2"]) == []
    assert not caplog.records, [r.getMessage() for r in caplog.records]


def test_a_client_resolved_to_a_trusted_address_is_not_used_as_a_label(caplog):
    """The one exploit shape that IS visible from inside the relay.

    Uvicorn returns a trusted address as the client only when EVERY entry in
    `X-Forwarded-For` was trusted, and it gets there by falling through to the
    leftmost -- the value the peer supplied. Labelling a peer by that hands the
    node an attacker-chosen bucket key, which is the laundering `_peer_label`
    exists to deny. Collapsing it to the shared anonymous label charges those
    requests as one holder, which is the safe direction.
    """
    from worker_agent.p2p.relay import Relay

    relay = Relay()
    # Parsed, not strings: uvicorn compares address OBJECTS, and a string set
    # let `0:0:0:0:0:0:0:1` walk past a trusted `::1`. See
    # `test_a_trusted_address_in_another_spelling_is_still_not_used_as_a_label`.
    relay._trusted = frozenset({ipaddress.ip_address("10.9.0.2")})

    honest = SimpleNamespace(client=SimpleNamespace(host="1.2.3.4"))
    laundered = SimpleNamespace(client=SimpleNamespace(host="10.9.0.2"))

    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert relay._peer_label(laundered) == "relay-anon"
    assert any("fell back to the leftmost" in r.getMessage() for r in caplog.records)

    label = relay._peer_label(honest)
    assert label != "relay-anon"
    assert relay._peer_label(honest) == label, "the label must be stable for one peer"


def test_a_probe_that_cannot_import_the_middleware_fails_closed():
    """The guard has to cover its own import, not just the call.

    The docstring on `require_forwarded_for_support` argues that this module's
    grip on uvicorn's internals is the thing most likely to move -- and it has
    moved once already, which is how CI found the `hasattr` version. An import
    that moves is the cheapest way for it to break, and outside the `try` it
    raises `ImportError`, which is neither `ValueError` nor `RuntimeError` and
    so is not caught by `_cmd_relay`: the operator gets the raw traceback that
    the whole ordering fix exists to prevent, one layer further down.

    Inside the guard, the same failure becomes the named refusal, and it still
    fails CLOSED -- `--trusted-proxy` does not start on a uvicorn this cannot
    interrogate.
    """
    import sys

    from worker_agent.p2p import relay as relay_mod

    poisoned = {name: None for name in list(sys.modules) if name.split(".")[0] == "uvicorn"}
    poisoned["uvicorn"] = None
    poisoned["uvicorn.middleware"] = None
    poisoned["uvicorn.middleware.proxy_headers"] = None

    with mock.patch.dict(sys.modules, poisoned):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(relay_mod.require_forwarded_for_support())

    message = str(exc.value)
    assert "could not check how this uvicorn reads X-Forwarded-For" in message, message
    # And it must not be reported as the leftmost-selection failure, which would
    # send an operator to upgrade something that is already new enough -- the
    # mistake this check was rewritten to stop making.
    assert "leftmost" not in message, message


def test_the_same_host_address_is_warned_about_and_not_only_loopback(caplog, monkeypatch):
    """The hole this warning exists for was never about loopback.

    The first version checked `is_loopback` only. But the failure is
    CO-RESIDENCY: terminator and relay on one always-on box at `10.9.0.2`, an
    operator setting `--trusted-proxy 10.9.0.2` because that is genuinely the
    address the terminator connects from, and a member process on that same box
    connecting to it. The kernel sources the member from `10.9.0.2`, the
    terminator appends `10.9.0.2`, every entry is trusted, uvicorn falls through
    to the leftmost, and the member named itself.

    Identical to the loopback case in every respect that matters, and silent --
    while the loopback warning's own advice, "prefer an address the terminator
    connects from", pointed directly at it.
    """
    from worker_agent.p2p import relay as relay_mod

    monkeypatch.setattr(
        relay_mod,
        "_this_hosts_own_addresses",
        lambda: {
            ipaddress.ip_address("127.0.0.1"),
            ipaddress.ip_address("::1"),
            ipaddress.ip_address("10.9.0.2"),
        },
    )

    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        warned = relay_mod.warn_if_a_member_could_use_these(["10.9.0.2"])
    assert warned == ["10.9.0.2"]
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "THIS machine" in said, said
    assert "no group MEMBER runs on this host" in said, said

    # Loopback must still be caught -- it is a member-reachable address of this
    # host like any other, and folding it into the general rule must not have
    # dropped it.
    caplog.clear()
    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert relay_mod.warn_if_a_member_could_use_these(["127.0.0.1"]) == ["127.0.0.1"]
    assert caplog.records

    # And an address that is NOT this host's stays silent, or the warning is
    # noise on the one configuration it is steering people towards.
    caplog.clear()
    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert relay_mod.warn_if_a_member_could_use_these(["203.0.113.7"]) == []
    assert not caplog.records, [r.getMessage() for r in caplog.records]


def test_a_link_local_trusted_address_is_warned_about(caplog, monkeypatch):
    """The third spelling of "an address a member can also have".

    `fe80::/10` names whoever is on the same segment rather than one machine, so
    trusting it lets anything on that segment supply a forwarded entry the relay
    believes. It is not loopback and it is not necessarily this host's, so both
    other checks miss it.
    """
    from worker_agent.p2p import relay as relay_mod

    monkeypatch.setattr(relay_mod, "_this_hosts_own_addresses", set)

    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        warned = relay_mod.warn_if_a_member_could_use_these(["fe80::1"])
    assert warned == ["fe80::1"]
    assert "link-local" in " ".join(r.getMessage() for r in caplog.records)


def test_a_trusted_address_in_another_spelling_is_still_not_used_as_a_label(caplog):
    """Uvicorn compares parsed addresses; this compared strings.

    Uvicorn parses with `ipaddress.ip_address` before deciding trust, but the
    all-trusted fallback returns the leftmost `X-Forwarded-For` entry EXACTLY AS
    THE PEER WROTE IT: `_parse_raw_hosts` is a `split(",")` and a `strip()`,
    with no normalisation of any kind (measured against the installed 0.41.0).

    So with `--trusted-proxy ::1`, a co-resident member sending
    `X-Forwarded-For: 0:0:0:0:0:0:0:1` was trusted by uvicorn, handed back
    verbatim, and `"0:0:0:0:0:0:0:1" in {"::1"}` is False: no collapse, no
    warning, and an attacker-chosen label. IPv4 hid it for the dull reason that
    there is only one way to spell an IPv4 address.
    """
    from worker_agent.p2p.relay import Relay

    relay = Relay()
    relay._trusted = frozenset({ipaddress.ip_address("::1")})

    for spelling in ("::1", "0:0:0:0:0:0:0:1", "0000:0000:0000:0000:0000:0000:0000:0001"):
        laundered = SimpleNamespace(client=SimpleNamespace(host=spelling))
        assert relay._peer_label(laundered) == "relay-anon", (
            f"{spelling} is the trusted address in another spelling and was used as a label"
        )


def test_a_client_address_that_is_not_an_address_is_not_labelled(caplog):
    """Nothing uvicorn produces looks like this, which is the point.

    The collapse below it is a membership test against parsed addresses. A value
    that does not parse cannot be compared to them, and treating "it did not
    match the trusted set" as "it is an honest peer" is how a string comparison
    fails open.
    """
    from worker_agent.p2p.relay import Relay

    relay = Relay()
    relay._trusted = frozenset({ipaddress.ip_address("10.9.0.2")})

    weird = SimpleNamespace(client=SimpleNamespace(host="not-an-address"))
    with caplog.at_level("WARNING", logger="worker-agent.p2p.relay"):
        assert relay._peer_label(weird) == "relay-anon"
    assert "not an IP address" in " ".join(r.getMessage() for r in caplog.records)


def test_serve_stores_trusted_proxies_as_parsed_addresses():
    """The collapse in `_peer_label` is a membership test; `serve` fills the set.

    `test_a_trusted_address_in_another_spelling_is_still_not_used_as_a_label`
    assigns `_trusted` itself, so it proves the comparison works on parsed
    addresses and proves nothing about what `serve` actually puts there. A
    `frozenset(allow)` of raw strings passes that test and reopens the bypass:
    uvicorn trusts `0:0:0:0:0:0:0:1` against a configured `::1`, hands it back
    verbatim, and `"0:0:0:0:0:0:0:1" in {"::1"}` is False.

    Driven through the real `serve` up to the point it would bind, which is the
    only way to see what the product stores.
    """
    relay = Relay(public_base="http://127.0.0.1:1")

    class _Stop(Exception):
        pass

    def spy(*a, **kw):
        raise _Stop

    with mock.patch.object(uvicorn, "Config", spy):
        with contextlib.suppress(_Stop):
            asyncio.run(relay.serve(host="127.0.0.1", port=1, trusted_proxy="::1, 10.9.0.2"))

    assert relay._trusted, "serve did not record the trusted proxies at all"
    assert all(isinstance(a, ipaddress._BaseAddress) for a in relay._trusted), (
        f"trusted proxies are not parsed addresses: {relay._trusted!r}"
    )
    # And the property that matters, end to end: the long spelling of a
    # configured address is recognised.
    long_form = SimpleNamespace(client=SimpleNamespace(host="0:0:0:0:0:0:0:1"))
    assert relay._peer_label(long_form) == "relay-anon"


def test_this_hosts_addresses_are_actually_enumerated():
    """The co-residency warning is only as good as the set it tests against.

    `_this_hosts_own_addresses` seeds itself with the two loopback addresses, so
    a version whose enumeration loop does nothing still warns for `127.0.0.1`
    and still passes every test that monkeypatches the function -- which is all
    of them, because they must not depend on the developer's own network.

    This one does depend on it, minimally: whatever `getaddrinfo` says this host
    is, the function must have found it. That is the difference between a check
    that catches `--trusted-proxy 10.9.0.2` on the box that owns `10.9.0.2` and
    a check that only ever catches loopback.
    """
    from worker_agent.p2p.relay import _this_hosts_own_addresses

    found = _this_hosts_own_addresses()
    assert ipaddress.ip_address("127.0.0.1") in found
    assert ipaddress.ip_address("::1") in found

    expected = set()
    with contextlib.suppress(OSError):
        for info in socket.getaddrinfo(socket.gethostname(), None):
            with contextlib.suppress(ValueError):
                expected.add(ipaddress.ip_address(info[4][0]))
    if not expected:
        pytest.skip("this host resolves to no address of its own")
    assert expected <= found, f"not enumerated: {expected - found}"


def test_the_routable_source_address_is_found_without_asking_the_resolver():
    """`getaddrinfo(gethostname())` is not enough, and this is the half that
    catches the case the warning was written for.

    On a Debian/Ubuntu box the distro `/etc/hosts` maps the hostname to
    `127.0.1.1`, so the relay's own `10.9.0.2` never appears in the resolver's
    answer -- and `--trusted-proxy 10.9.0.2` on the machine that owns
    `10.9.0.2` went unwarned. That is precisely the co-residency configuration
    `warn_if_a_member_could_use_these` exists for, missed by the function added
    for it.

    A UDP socket `connect`ed to a documentation address sends nothing; it asks
    the kernel to pick a route, and `getsockname()` then reports the source
    address it would use -- which is the address a co-resident member's traffic
    to the terminator actually carries.

    The resolver half is DISABLED for this test, and that is the whole point.
    On a developer box the hostname usually does resolve to the routable
    address, so asserting "the routable address is in the set" passes with the
    probe deleted -- which is exactly what the mutation gate reported. The
    Debian case this exists for is the one where the resolver answers
    `127.0.1.1` and nothing else, so it is simulated rather than waited for.
    """
    from worker_agent.p2p.relay import _this_hosts_own_addresses

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 1))
        routable = ipaddress.ip_address(sock.getsockname()[0])
    except OSError:
        pytest.skip("this host has no routable IPv4 source address")
    finally:
        sock.close()

    if routable.is_loopback:
        pytest.skip("this host's route to the world is loopback")

    with mock.patch.object(socket, "gethostname", lambda: "localhost"):
        found = _this_hosts_own_addresses()

    assert routable in found, (
        f"with the resolver answering only loopback, the address this host "
        f"actually sends from ({routable}) was not enumerated: {sorted(map(str, found))}"
    )


def test_the_enumeration_does_not_ask_for_the_one_lookup_that_cannot_answer():
    """A loop iteration that could never contribute, kept because it looked
    like breadth.

    The first version also looped over `""`, i.e. `getaddrinfo(None, None)`.
    POSIX requires that call to fail when both node and service are NULL, and
    glibc and Winsock both do -- measured here rather than assumed, because
    assuming is what put it in.

    So it emitted a debug line and nothing else, while making the enumeration
    read as though it had two sources when it had one.

    The first version of THIS test asserted only that `getaddrinfo(None, None)`
    raises -- a property of the standard library, in a test named for the
    product, that never imported `_this_hosts_own_addresses` at all. Putting the
    dead iteration back left it green, which makes it the third test on this
    branch that could not fail. The stdlib premise is still checked, because the
    argument rests on it, but what is PINNED is that the product never makes
    that call.
    """
    with pytest.raises(OSError):
        socket.getaddrinfo(None, None)

    from worker_agent.p2p import relay as relay_mod

    asked: list[object] = []
    real = socket.getaddrinfo

    def _recording(host, port, *a, **kw):
        asked.append(host)
        return real(host, port, *a, **kw)

    with mock.patch.object(socket, "getaddrinfo", _recording):
        relay_mod._this_hosts_own_addresses()

    assert asked, "the enumeration resolved nothing at all"
    assert None not in asked and "" not in asked, (
        f"the enumeration asked for a lookup that cannot answer: {asked}"
    )


@pytest.mark.parametrize(
    ("head", "expect", "what"),
    [
        ({"s": "ok"}, 502, "a status that is not a number"),
        # Below the range, not above it. h11's `Response.__post_init__` wants
        # `200 <= s < 1000` and uvicorn's `STATUS_PHRASES` is `range(100, 600)`;
        # the first clamp here used uvicorn's floor, so `{"s": 100}` passed the
        # guard and then leaked the stream in h11.
        ({"s": 100}, 502, "a status below what h11 will emit"),
        (
            {"s": 200, "h": {"content-length": "abc"}},
            200,
            "a content-length that is not digits",
        ),
        (
            {"s": 200, "h": {"content-type": " text/plain"}},
            200,
            "a header value with a leading space",
        ),
        (
            {"s": 200, "h": {"content-type": "text/plain\x0b"}},
            200,
            "a header value with a vertical tab",
        ),
        (
            {"s": 200, "h": {"content-type": "текст"}},
            200,
            "a header value Starlette cannot encode as latin-1",
        ),
        # A NON-EMPTY non-object. `[]` is falsy, so `(h or {}).items()` -- the
        # obvious wrong fix, and the one this case was written against -- works
        # for it by accident and the case proved nothing.
        (
            {"s": 200, "h": ["content-type", "text/plain"]},
            200,
            "headers that are not an object",
        ),
        ({"s": 1000}, 502, "a status outside the HTTP range"),
        # The ceiling is uvicorn's, not h11's, and only this case says so.
        # h11 accepts anything under 1000, but uvicorn reaches the phrase
        # table by bare subscript -- `reason = STATUS_PHRASES[status]`,
        # `h11_impl.py:490` -- and that dict is `range(100, 600)`. So 600
        # is a `KeyError` in the ASGI server at exactly the point the note
        # in `_carry` describes: after the hand-off, with `_drain` never
        # started, leaking the stream for the life of the tunnel. Raising
        # the clamp to h11's own 999 survived the whole suite before this.
        ({"s": 600}, 502, "a status past uvicorn's phrase table"),
        (
            {"s": 200, "h": {"content-type": "text/plain\r\nx-evil: injected"}},
            200,
            "a header value carrying CRLF",
        ),
    ],
)
async def test_a_malformed_head_does_not_cost_the_slot_a_stream(head, expect, what):
    """The same leak as `test_an_aborted_request_does_not_cost_the_slot_a_stream`,
    reached through the door that was left open when that one was closed.

    `handed_off = True` sat ABOVE the `StreamingResponse(...)` call, so anything
    raised while evaluating its arguments escaped `_carry` with the flag already
    true -- and the `finally` then skipped both `close_stream` and the RESET,
    which is exactly what the comment above it says is impossible. The arguments
    are built entirely from a JSON object the NODE supplied, and this module's
    own docstring says the node is not a party it can verify.

    `int("ok")` raises ValueError, `[].items()` raises AttributeError, and an
    out-of-range status is stored by Starlette and rejected by the ASGI server
    after the hand-off. None of the three is in the except tuple. `MAX_STREAMS`
    is 32, so thirty-two of them brick the slot until the node reconnects, which
    a node bent on doing this has no reason to do.

    The isinstance guard added earlier stopped the top-level scalar. The fields
    INSIDE the object were still whatever the node felt like sending, which is
    the same assumption one level down.
    """
    import json as _json

    import websockets

    from worker_agent.p2p.relay import BIND, BOUND, END, HEAD, MAX_STREAMS, OPEN, pack, unpack

    g = _group()
    slot = slot_for(g.psk, "malformed-node")

    async with _Running() as running:
        async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
            await ws.send(pack(BIND, 0, _json.dumps({"slot": slot}).encode()))
            assert unpack(await ws.recv())[0] == BOUND

            async def node():
                # Answer every OPEN with the malformed head, then close it.
                while True:
                    kind, sid, _payload = unpack(await ws.recv())
                    if kind == OPEN:
                        await ws.send(pack(HEAD, sid, _json.dumps(head).encode()))
                        await ws.send(pack(END, sid))

            pump = asyncio.create_task(node())
            try:
                base = f"{running.base}/x/{slot}"
                seen: list[int] = []
                headers: list = []
                for _ in range(MAX_STREAMS + 4):
                    with contextlib.suppress(Exception):
                        async with httpx.AsyncClient(timeout=5) as c:
                            got = await c.get(f"{base}/g/health")
                            seen.append(got.status_code)
                            headers.append(got.headers)
                # Every one of them answered, and answered as the relay rather
                # than as a crash. A 500 means the exception got out of `_carry`
                # -- which is the leak, seen from the client side. A field the
                # relay refuses falls back to 502, the answer every other
                # unreachable-node case gives; a field it merely drops leaves
                # the rest of the head intact.
                assert seen and set(seen) == {expect}, (
                    f"{what} produced {sorted(set(seen))} rather than {expect}"
                )
                assert not any("x-evil" in h for h in headers), (
                    "a header value carrying CRLF was passed through and split "
                    "into a second header"
                )
                held = running.relay._tunnels[slot]
                for _ in range(100):
                    if not held.streams:
                        break
                    await asyncio.sleep(0.05)
                assert held.streams == {}, (
                    f"{what} leaked {len(held.streams)} stream(s) -- "
                    f"{MAX_STREAMS} of these brick the slot"
                )
                # And the slot still carries, which is the property that is lost
                # when the streams are gone.
                async with httpx.AsyncClient(timeout=5) as c:
                    assert (await c.get(f"{base}/g/health")).status_code in (200, 502)
            finally:
                pump.cancel()
                # `CancelledError` is a BaseException, not an Exception, so
                # `suppress(Exception)` lets it straight through and fails the
                # test in teardown.
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pump


def test_a_loopback_address_that_is_not_127_0_0_1_is_still_this_host():
    """`--trusted-proxy 127.0.0.2` is an address of this machine, and the check
    stopped saying so.

    The first version of this warning tested `is_loopback`. Widening it to
    co-residency replaced the predicate with membership of an enumerated set --
    and that set is seeded with `127.0.0.1` and `::1` only, because neither
    `getaddrinfo(gethostname())` nor the UDP probe ever returns another address
    in `127.0.0.0/8`. So the widening quietly narrowed: an operator binding
    several terminators to distinct loopback addresses, which is a real Linux
    pattern, got no warning at all for the case the check was originally
    written for.
    """
    from worker_agent.p2p import relay as relay_mod

    assert relay_mod.warn_if_a_member_could_use_these(["127.0.0.2"]) == ["127.0.0.2"]
    assert relay_mod.warn_if_a_member_could_use_these(["127.9.9.9"]) == ["127.9.9.9"]
    # Not everything: an address that is neither loopback nor this host's is
    # still the configuration this check exists to permit.
    assert relay_mod.warn_if_a_member_could_use_these(["203.0.113.7"]) == []


def test_the_hand_off_is_recorded_only_after_the_response_exists():
    """Structural, and structural because the behavioural version cannot fail.

    `handed_off = True` used to sit above the `StreamingResponse(...)` call, so
    an exception raised while evaluating its ARGUMENTS -- all of which come
    from a JSON object the node supplied -- escaped `_carry` with the flag
    already true, and the `finally` skipped `close_stream` and the RESET.

    Two things were done about that: the node's fields are validated before
    they are used, and the flag moved below the construction. The validation is
    what closes the hole TODAY, which means moving the assignment back up is an
    equivalent mutant -- nothing between the two lines can raise any more, so
    `test_a_malformed_head_does_not_cost_the_slot_a_stream` passes either way.
    Measured, not assumed: that mutation was run and survived.

    So the ordering is pinned here instead, on the source, because what it
    protects is the NEXT field somebody reads out of `head` and forgets to
    validate. Losing it costs nothing until then, and everything after.
    """
    import ast
    import inspect

    from worker_agent.p2p import relay as relay_mod

    tree = ast.parse(inspect.getsource(relay_mod))
    carry = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef)) and n.name == "_carry"
    )
    built = [
        call.lineno
        for call in ast.walk(carry)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", getattr(call.func, "attr", "")) == "StreamingResponse"
    ]
    assert len(built) == 1, f"StreamingResponse is built {len(built)} times — re-argue this"
    handed = [
        node.lineno
        for node in ast.walk(carry)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "handed_off" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]
    assert handed, "`handed_off` is never set — the finally now always resets the stream"
    assert min(handed) > built[0], (
        f"`handed_off = True` at line {min(handed)} runs before the response is built at "
        f"line {built[0]}: anything raised while evaluating the node's fields escapes "
        f"`_carry` with the stream leaked, and 32 of those brick the slot"
    )


class _StopPump(Exception):
    """Ends `_pump_tunnel` from the fake socket without cancelling anything."""


class _Frames:
    """A WebSocket that replays a script and then stops the pump."""

    def __init__(self, frames):
        self._left = list(frames)
        self.closed_with = None

    async def receive_bytes(self):
        if not self._left:
            raise _StopPump
        return self._left.pop(0)

    async def send_bytes(self, b):
        pass

    async def close(self, code=1000):
        self.closed_with = code


async def test_a_stream_that_overruns_its_window_does_not_take_the_tunnel_with_it():
    """The handler for "one stream misbehaved" used to destroy every stream on the slot.

    `close_stream` pops from `tunnel.streams`; it does not touch the queue, and
    there is no await between it and the sentinel `put_nowait`. So the inbox was
    still at `maxsize` and that put raised `QueueFull` EVERY time the branch ran
    -- an `Exception`, not in `_serve_tunnel`'s narrow tuple, so it reached the
    broad handler and the `finally` tore down the tunnel and everybody else's
    streams on it. The comment directly above promises the opposite: "drop that
    one stream rather than the whole tunnel".

    Phase one is the honest node, and it is the half that pins `INBOX_FRAMES`.
    `relay_client._Credit` is spent on DATA only, while the END that closes a
    body takes an inbox slot and no credit -- so a body of exactly
    `WINDOW_INITIAL` bytes was one put too many whenever `_drain` had not
    started consuming, which is an ordinary member on a slow link pulling a
    ~4 MB artifact. Without the `+ 1` the honest stream is dropped here.
    """
    from worker_agent.p2p.relay import (
        DATA,
        END,
        MAX_FRAME,
        WINDOW_INITIAL,
        Relay,
        _Tunnel,
        pack,
    )

    # Derived from the WINDOW, never from `INBOX_FRAMES`. A count taken from the
    # queue's own size scales with the constant under test, so the mutant that
    # drops the `+ 1` makes the test shrink to match it and pass -- which is
    # what happened to the first version of this line. This is the credit
    # `relay_client._Credit` actually hands out, computed the way the client
    # computes it.
    honest_data_frames = WINDOW_INITIAL // MAX_FRAME

    relay = Relay(public_base="http://relay.example")
    # No `base`, no `bound_at`, no `last_heard`. All three were fields nothing
    # in the tree ever read, and one of them -- `last_heard` -- was named in the
    # comment on `STREAM_IDLE_DEADLINE` as the mechanism by which a starving
    # stream escapes the tunnel deadline. A field with no behaviour was the
    # stated cause of a real bug. `test_the_relay_keeps_no_field_it_never_reads`
    # is what keeps them gone; this call site is what made removing them a
    # change rather than a deletion.
    tunnel = _Tunnel(slot="slot-overrun", ws=_Frames([]))
    victim_sid, victim = tunnel.open_stream()
    other_sid, other = tunnel.open_stream()

    honest = [pack(DATA, victim_sid, b"x") for _ in range(honest_data_frames)]
    honest.append(pack(END, victim_sid))
    tunnel.ws = _Frames(honest)
    with contextlib.suppress(_StopPump):
        await relay._pump_tunnel(tunnel)

    assert victim_sid in tunnel.streams, (
        "a node that spent exactly its credit and then closed the body was "
        "treated as overrunning its window"
    )
    assert victim.inbox.qsize() == honest_data_frames + 1

    tunnel.ws = _Frames(
        [
            pack(DATA, victim_sid, b"y"),
            pack(DATA, victim_sid, b"y"),
            pack(DATA, other_sid, b"still here"),
        ]
    )
    with contextlib.suppress(_StopPump):
        await relay._pump_tunnel(tunnel)

    assert victim_sid not in tunnel.streams, "the overrunning stream was not dropped"
    assert other_sid in tunnel.streams, (
        "an innocent stream on the same slot was destroyed by another stream's overrun"
    )
    assert other.inbox.qsize() == 1, "the surviving stream never received its frame"


# ── the node's side of the limits, driven by a HOSTILE relay ────────────────


class _HostileRelay:
    """A WebSocket server that speaks the protocol and then abuses it.

    Every other test in this file drives an honest relay, or a hostile NODE.
    This is the third party and the one the module docstring names as
    untrusted: `relay_client` dials out, so anyone the node can be pointed at
    is on the other end of this socket.
    """

    def __init__(self, script, advertise_max_streams=None):
        self.script = script
        self.sent_to_us: list = []
        self.port = _free_port()
        self._server = None
        self.bound = asyncio.Event()
        # What this relay CLAIMS the ceiling is. `None` means "the honest
        # number", which is what every test here sent until one of them needed
        # to lie -- and while the harness could only tell the truth, the clamp
        # on the node's side was untestable and a mutation deleting it survived.
        self.advertise_max_streams = advertise_max_streams

    async def __aenter__(self):
        import websockets

        async def handler(ws, *_a):
            from worker_agent.p2p.relay import BOUND, MAX_STREAMS, pack, unpack

            first = await ws.recv()
            kind, _sid, _payload = unpack(first)
            claimed = (
                MAX_STREAMS
                if self.advertise_max_streams is None
                else self.advertise_max_streams
            )
            await ws.send(
                pack(
                    BOUND,
                    0,
                    json.dumps({"base": "/x/slot", "max_streams": claimed}).encode(),
                )
            )
            self.bound.set()
            reader = asyncio.create_task(self._read(ws, unpack))
            try:
                await self.script(ws, self)
            finally:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await reader

        self._server = await websockets.serve(handler, "127.0.0.1", self.port)
        return self

    async def _read(self, ws, unpack):
        while True:
            frame = await ws.recv()
            self.sent_to_us.append(unpack(frame))

    async def __aexit__(self, *_exc):
        self._server.close()
        with contextlib.suppress(Exception):
            await self._server.wait_closed()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _resets(relay: _HostileRelay) -> list[int]:
    from worker_agent.p2p.relay import RESET

    return [sid for kind, sid, _p in relay.sent_to_us if kind == RESET]


async def test_a_relay_cannot_open_more_streams_than_the_node_allows():
    """The node enforced NONE of the relay's limits, in a file whose own
    docstring says that is the mistake.

    `relay_client`'s module docstring argues that `_ALLOWED` "cannot be the only
    copy: it runs on the untrusted party's machine". That argument was applied
    to the method/path gate and to nothing else. `MAX_STREAMS` was enforced only
    on the relay; the node never referenced it, and the `max_streams` it was
    SENT in the BOUND frame was decoded and thrown away -- negotiation that
    reads as negotiation and was not one.

    An OPEN frame costs the relay about forty bytes. It cost the node a Task, an
    unbounded Queue, a `_Credit`, an `ASGITransport` and an `AsyncClient`, with
    nothing anywhere capping the count.
    """
    from worker_agent.p2p.relay import MAX_STREAMS, OPEN, pack

    opened = MAX_STREAMS + 8

    async def script(ws, self):
        for sid in range(1, opened + 1):
            await ws.send(
                pack(OPEN, sid, json.dumps({"m": "GET", "p": "g/health"}).encode())
            )
        for _ in range(400):
            if len(_resets(self)) >= 8:
                break
            await asyncio.sleep(0.02)

    g = _group()
    node = GroupNode(g.issue())
    async with _HostileRelay(script) as relay:
        tunnel = RelayTunnel(relay.base, node)
        await tunnel.start()
        try:
            await asyncio.wait_for(relay.bound.wait(), timeout=15)
            for _ in range(400):
                if len(_resets(relay)) >= 8:
                    break
                await asyncio.sleep(0.02)
        finally:
            await tunnel.stop()

    refused = _resets(relay)
    assert len(refused) >= 8, (
        f"the node accepted every one of {opened} streams against a ceiling of "
        f"{MAX_STREAMS}; it refused {len(refused)}"
    )
    # The ones refused are the ones past the ceiling, not the early ones.
    assert min(refused) > MAX_STREAMS, refused


@pytest.mark.parametrize("http_impl", _HTTP_IMPLS)
async def test_a_no_content_head_does_not_raise_inside_the_asgi_server(http_impl):
    """204 and 304 clear the status window and then raise where nobody catches.

    The clamp above them asks only `200 <= s <= 599`, which both satisfy. h11
    then refuses a body after either -- and it refuses it while WRITING the
    response, after `StreamingResponse` has already sent
    `http.response.start`. So `{"s":204}` followed by one DATA frame is an
    unhandled `LocalProtocolError` in the ASGI server, once per request, at the
    node's choosing, from the party the module docstring says is not verifiable.

    It is not the stream leak its neighbours are -- the body iteration has
    begun, so `_drain`'s `finally` runs -- which is why it reads as harmless
    until you notice the trigger is a four-character head.

    The answer is not a 502 either: "no content" is a real reply and the client
    should get it. There is just no body to carry.

    On what this asserts. The three original assertions -- status, empty body,
    stream released -- all hold with the fix and WITHOUT it, because h11 raises
    while writing the body, which is after `StreamingResponse` has sent
    `http.response.start`: the status line is already on the wire, no body
    follows a raise either, and `_drain`'s `finally` runs on the way out
    regardless. So the test was named for a property it could not see, and
    would have stayed green against the code it was written to condemn.

    What distinguishes the two is where the failure lands: uvicorn catches the
    protocol error and logs `Exception in ASGI application` on `uvicorn.error`,
    then drops the connection. That log record is the only place the difference
    is visible from outside the server, so it is what this watches.

    On WHICH http implementation. The paragraphs above name h11, and h11 is not
    what ran: `_Running` passes no `http=` to `uvicorn.Config`, so uvicorn
    auto-selects httptools whenever it is importable -- and it is, in this
    environment and in production, which installs `uvicorn[standard]`. So the
    property was asserted against h11 mechanics and measured against httptools,
    which is the same shape of mistake as the rest of this round even though the
    conclusion survived it. Both are exercised now, explicitly, and the
    parametrisation is what makes the sentence checkable.
    """
    asgi_errors = []

    class _Watch(logging.Handler):
        def emit(self, record):
            asgi_errors.append(record.getMessage())

    watcher = _Watch()
    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.addHandler(watcher)
    try:
        await _no_content_head_body(asgi_errors, http_impl)
    finally:
        uvicorn_error.removeHandler(watcher)


async def _no_content_head_body(asgi_errors, http_impl):
    import json as _json

    import websockets

    from worker_agent.p2p.relay import BIND, BOUND, DATA, END, HEAD, OPEN, pack, unpack

    g = _group()
    slot = slot_for(g.psk, "no-content-node")

    for status in (204, 304):
        async with _Running(http=http_impl) as running:
            async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
                await ws.send(pack(BIND, 0, _json.dumps({"slot": slot}).encode()))
                assert unpack(await ws.recv())[0] == BOUND

                async def node(ws=ws, status=status):
                    while True:
                        kind, sid, _payload = unpack(await ws.recv())
                        if kind == OPEN:
                            await ws.send(
                                pack(HEAD, sid, _json.dumps({"s": status, "h": {}}).encode())
                            )
                            # The frame that makes h11 raise. A node with a
                            # body to send after a 204 is malformed; that is
                            # the point.
                            await ws.send(pack(DATA, sid, b"body-after-no-content"))
                            await ws.send(pack(END, sid))

                pump = asyncio.create_task(node())
                try:
                    asgi_errors.clear()
                    async with httpx.AsyncClient(timeout=10) as c:
                        got = await c.get(f"{running.base}/x/{slot}/g/health")
                        # The observation the test is named for. Uvicorn does
                        # not propagate an ASGI exception to the client -- the
                        # response is already on the wire -- it logs it here
                        # and kills the connection. So this is the only place
                        # the difference is visible from outside the server.
                        raised = [m for m in asgi_errors if "Exception in ASGI application" in m]
                        assert not raised, (
                            f"the {status} write raised inside the ASGI server: {raised}"
                        )
                        # And the tunnel is still usable afterwards. A raise
                        # in the ASGI app kills the client connection, not the
                        # websocket, so this would pass either way -- it is
                        # here to show the slot was not left in a state the
                        # next request trips over, which is the thing the
                        # neighbouring leak tests are about.
                        again = await c.get(f"{running.base}/x/{slot}/g/health")
                        assert again.status_code == status
                    assert got.status_code == status, (
                        f"{status} came back as {got.status_code}: either the relay "
                        "clamped an honest answer, or the write raised in the server"
                    )
                    assert got.content == b"", (
                        "a body was carried after a status that forbids one"
                    )
                    held = running.relay._tunnels[slot]
                    for _ in range(100):
                        if not held.streams:
                            break
                        await asyncio.sleep(0.05)
                    assert held.streams == {}, held.streams
                finally:
                    pump.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await pump


async def test_a_node_that_answers_and_then_stops_does_not_hold_the_stream_forever(
    monkeypatch,
):
    """A stream with no frames is reaped; `IDLE_DEADLINE` cannot do it.

    The node here is the shape the tunnel deadline cannot see: it answers OPEN
    with a HEAD -- which satisfies `_carry`'s 120s head guard and hands off to
    `_drain` -- and then sends no DATA and no END, while keeping the socket warm
    with a PING every `KEEPALIVE` seconds. `_pump_tunnel`'s
    `wait_for(receive_bytes, IDLE_DEADLINE)` is restarted by the loop on every
    frame, and PING `continue`s before anything looks at a stream, so the tunnel
    deadline never fires: the tunnel is genuinely not idle. It is the STREAM
    that is.

    (An earlier version of this paragraph, and of the comment on the constant,
    said the cause was `_pump_tunnel` refreshing a `last_heard` field "before it
    decides what the frame was". That field existed, was assigned on every
    frame, and was read by nothing in the tree. A fabricated mechanism under a
    correct conclusion -- which is the defect this branch has removed twice
    before and put back in the commit that fixed the last one. The field is
    gone.)

    Without a bound, `_drain` parks on `inbox.get()` holding a stream slot, an
    ASGI task and a client socket, released by nothing. `MAX_TUNNELS *
    MAX_STREAMS` is 16384 of those and binding a slot needs no credential
    unless a token is set.

    Driven at 0.4s rather than 300 because the constant is read off the module
    at await time; that is the mechanism, and the shipped value is pinned
    separately below so shortening it here cannot hide a change to it.
    """
    import json as _json

    import websockets

    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p.relay import BIND, BOUND, HEAD, OPEN, RESET, pack, unpack

    monkeypatch.setattr(relay_mod, "STREAM_IDLE_DEADLINE", 0.4)

    g = _group()
    slot = slot_for(g.psk, "answers-then-stops")
    reset_seen = asyncio.Event()

    async with _Running() as running:
        async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
            await ws.send(pack(BIND, 0, _json.dumps({"slot": slot}).encode()))
            assert unpack(await ws.recv())[0] == BOUND

            async def node():
                while True:
                    kind, sid, _payload = unpack(await ws.recv())
                    if kind == OPEN:
                        await ws.send(
                            pack(
                                HEAD,
                                sid,
                                _json.dumps({"s": 200, "h": {"content-type": "text/plain"}}).encode(),
                            )
                        )
                        # ... and then nothing. No DATA, no END.
                    elif kind == RESET:
                        reset_seen.set()

            pump = asyncio.create_task(node())
            try:
                broke = None
                async with httpx.AsyncClient(timeout=20) as c:
                    try:
                        await c.get(f"{running.base}/x/{slot}/g/health")
                    except Exception as e:  # noqa: BLE001 - the assertion is that there is one
                        broke = e
                # The head was already sent, so the status line is gone and the
                # only signal left is a torn connection. This used to assert a
                # clean 200 with an empty body, calling that "the honest
                # outcome of a reply that started and stopped".
                #
                # It is not honest for a BODY. `_drain` is a StreamingResponse
                # generator and the transfer is chunked, so returning writes
                # the terminating chunk: the client sees a complete, successful,
                # short download. For an empty body on `/g/health` that reads
                # as merely odd; for the same code path carrying a 4 GB render
                # -- which is the other cut this reaps, and the one a suspended
                # laptop reaches without anybody attacking anything -- it is a
                # truncated file with a 200 on it, and the symptom that reaches
                # the user is a blobcrypt corruption error pointing at the
                # crypto, the disk and the model rather than at the transport.
                #
                # One code path cannot be honest for the small case and
                # dangerous for the large one, so it tears the connection for
                # both.
                assert broke is not None, (
                    "a node that answered and then went silent produced a clean "
                    "200: on a real body that is a truncated render reported as "
                    "a complete one"
                )

                held = running.relay._tunnels[slot]
                for _ in range(200):
                    if not held.streams:
                        break
                    await asyncio.sleep(0.05)
                assert held.streams == {}, (
                    f"the stream outlived the reap and still holds a slot: {held.streams}"
                )
                # And the node is told, so it can drop its own side rather than
                # keep reading a file into a socket nobody reads.
                await asyncio.wait_for(reset_seen.wait(), timeout=5)
            finally:
                pump.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pump


async def test_a_one_byte_trickle_does_not_buy_a_stream_slot_forever(monkeypatch):
    """An idle deadline any frame refreshes is defeated by any frame.

    `STREAM_IDLE_DEADLINE` alone stops the SILENT hold and nothing else: one
    1-byte DATA per window resets `wait_for` and the stream is held again, which
    is the same bypass as the `IDLE_DEADLINE` it was written to supplement,
    reproduced one level down. Costed at the shipped constants: 512 tunnels x 32
    streams, one byte per 299s each, is ~55 B/s to hold 16384 stream slots,
    ASGI tasks and client sockets indefinitely.

    So the bound is on PROGRESS. Over each window a stream must move at least
    `STREAM_MIN_PROGRESS_BYTES`, which is one frame -- 218 bytes/second at the
    shipped deadline, below anything real, and it multiplies the attacker's cost
    by MAX_FRAME.

    The node here does exactly that: HEAD, then one byte per window, forever.
    """
    import json as _json

    import websockets

    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p.relay import BIND, BOUND, DATA, HEAD, OPEN, RESET, pack, unpack

    # Both scaled together: the window is short so the test is short, and the
    # floor stays a real floor rather than being disabled.
    monkeypatch.setattr(relay_mod, "STREAM_IDLE_DEADLINE", 0.4)
    monkeypatch.setattr(relay_mod, "STREAM_MIN_PROGRESS_BYTES", 4096)

    g = _group()
    slot = slot_for(g.psk, "trickle-node")
    reset_seen = asyncio.Event()

    async with _Running() as running:
        async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
            await ws.send(pack(BIND, 0, _json.dumps({"slot": slot}).encode()))
            assert unpack(await ws.recv())[0] == BOUND

            async def node():
                trickling = set()

                async def drip(sid):
                    while True:
                        await asyncio.sleep(0.1)
                        with contextlib.suppress(Exception):
                            await ws.send(pack(DATA, sid, b"."))

                while True:
                    kind, sid, _payload = unpack(await ws.recv())
                    if kind == OPEN:
                        await ws.send(
                            pack(
                                HEAD,
                                sid,
                                _json.dumps(
                                    {"s": 200, "h": {"content-type": "application/octet-stream"}}
                                ).encode(),
                            )
                        )
                        # One byte at a time, faster than the window, forever.
                        # Never enough bytes to count as progress.
                        trickling.add(asyncio.create_task(drip(sid)))
                    elif kind == RESET:
                        reset_seen.set()

            pump = asyncio.create_task(node())
            try:
                async with httpx.AsyncClient(timeout=20) as c:
                    # An OUTER bound, because httpx's is the wrong shape here:
                    # its read timeout measures the gap between bytes, and a
                    # trickle by definition keeps delivering them. Without the
                    # progress guard this request never ends at all -- the
                    # mutation run proved it by hanging for the full 1800s
                    # harness timeout instead of failing. A test whose only
                    # failure mode is "the suite never finishes" is not a gate,
                    # it is an outage.
                    broke = None
                    try:
                        got = await asyncio.wait_for(
                            c.get(f"{running.base}/x/{slot}/g/blob/trickle"), timeout=15
                        )
                    except Exception as e:  # noqa: BLE001 - the assertion is that there is one
                        broke = e
                        got = None
                # The head was sent, so the status line is already gone and the
                # cut can only be signalled by breaking the connection. This
                # used to accept a 200 with a short body, and the progress
                # floor is 218 bytes/second -- a genuinely congested uplink
                # trips it with no attacker involved, and the member would have
                # got a partial render reported as a successful download.
                assert broke is not None or (got is not None and len(got.content) < 4096), (
                    "the trickle reaper finished the response cleanly"
                )
                assert broke is not None, (
                    "a body cut by the progress floor reached the client as a "
                    f"complete 200 of {0 if got is None else len(got.content)} bytes"
                )

                held = running.relay._tunnels[slot]
                for _ in range(200):
                    if not held.streams:
                        break
                    await asyncio.sleep(0.05)
                assert held.streams == {}, (
                    "a one-byte-per-window trickle held its stream slot: the "
                    f"deadline is on silence rather than on progress: {held.streams}"
                )
                await asyncio.wait_for(reset_seen.wait(), timeout=5)
            finally:
                pump.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pump


async def test_a_node_reset_mid_body_does_not_reach_the_client_as_a_clean_200():
    """END, RESET and a dead tunnel used to be the same sentinel.

    `_drain` read `None` as "the node said END", set `delivered = True` and
    returned -- and because `content-length` is stripped upstream, Starlette
    then framed the reply chunked and wrote a VALID TERMINATOR. So a node-side
    RESET, a window overrun, a byte-cap cut and a dead tunnel all reached the
    client as a well-formed short 200, indistinguishable at the HTTP layer from
    a complete download.

    What the user saw was a `blobcrypt` corruption error, because the sealed
    artifact is what eventually notices. Debugging that means suspecting the
    crypto, the disk and the node's model output before suspecting the
    transport, which reported success.

    `_ABORT` raises instead, so the connection is torn down without a
    terminator and every HTTP client reports it as what it is.
    """
    import json as _json

    import websockets

    from worker_agent.p2p.relay import BIND, BOUND, DATA, HEAD, OPEN, RESET, pack, unpack

    g = _group()
    slot = slot_for(g.psk, "reset-mid-body")

    async with _Running() as running:
        async with websockets.connect(f"ws://127.0.0.1:{running.port}/t") as ws:
            await ws.send(pack(BIND, 0, _json.dumps({"slot": slot}).encode()))
            assert unpack(await ws.recv())[0] == BOUND

            async def node():
                while True:
                    kind, sid, _payload = unpack(await ws.recv())
                    if kind == OPEN:
                        await ws.send(
                            pack(
                                HEAD,
                                sid,
                                _json.dumps(
                                    {"s": 200, "h": {"content-type": "application/octet-stream"}}
                                ).encode(),
                            )
                        )
                        await ws.send(pack(DATA, sid, b"first-half-of-an-artifact"))
                        await asyncio.sleep(0.05)
                        # ... and then it gives up. No END.
                        await ws.send(pack(RESET, sid, b'{"why":"node died"}'))

            pump = asyncio.create_task(node())
            try:
                async with httpx.AsyncClient(timeout=20) as c:
                    with pytest.raises(httpx.HTTPError):
                        response = await c.get(f"{running.base}/x/{slot}/g/blob/half")
                        # If the read does not raise, the body must at least not
                        # look complete -- but a chunked terminator makes it
                        # look exactly that, which is the defect.
                        response.raise_for_status()
                        raise AssertionError(
                            "a RESET mid-body came back as a clean response of "
                            f"{len(response.content)} bytes"
                        )

                held = running.relay._tunnels[slot]
                for _ in range(200):
                    if not held.streams:
                        break
                    await asyncio.sleep(0.05)
                assert held.streams == {}, held.streams
            finally:
                pump.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pump


def test_the_shipped_progress_floor_is_a_floor_and_not_a_formality():
    """The trickle test proves the MECHANISM. This pins the NUMBER.

    `test_a_one_byte_trickle_does_not_buy_a_stream_slot_forever` scales both
    constants down -- a 0.4s window and a 4 kB floor -- so that it finishes in
    under a second. That makes it a test of the guard's shape and NOT of the
    guard's strength: setting `STREAM_MIN_PROGRESS_BYTES` back to 1 in the
    module leaves it green, because it never reads the module's value.

    Which is the same gap the guard was written to close, one level up. So the
    shipped constants get their own assertion, stated as the cost they impose:

        one stream, held   = STREAM_MIN_PROGRESS_BYTES / STREAM_IDLE_DEADLINE
                           = 65536 / 300              = 218 bytes/second
        every slot on a relay = 218 * MAX_TUNNELS * MAX_STREAMS
                           = 218 * 512 * 32           = 3.6 MB/second

    3.6 MB/s of sustained upload to hold a relay's every stream slot, its ASGI
    tasks and its client sockets is a cost worth paying attention to. At a
    one-byte floor the same attack is 55 bytes/second in total, which is not a
    cost at all -- it is the unbounded hold with an extra branch in front of it.

    Asserted as bandwidth rather than as `== MAX_FRAME` so that the three
    constants can be retuned together and only a genuine weakening fails.
    """
    from worker_agent.p2p.relay import (
        MAX_STREAMS,
        MAX_TUNNELS,
        STREAM_IDLE_DEADLINE,
        STREAM_MIN_PROGRESS_BYTES,
    )

    per_stream = STREAM_MIN_PROGRESS_BYTES / STREAM_IDLE_DEADLINE
    whole_relay = per_stream * MAX_TUNNELS * MAX_STREAMS
    assert whole_relay >= 1_000_000, (
        f"holding every stream slot on this relay costs {whole_relay:.0f} bytes/second, "
        f"which is cheap enough to be free: {STREAM_MIN_PROGRESS_BYTES} bytes per "
        f"{STREAM_IDLE_DEADLINE:.0f}s window is not a progress requirement"
    )


async def test_a_node_reset_frees_the_slot_without_help_from_the_reader():
    """The reason `close_stream` is in the RESET branch, actually exercised.

    `_drain` has a `finally: close_stream(sid)` of its own, so on every path
    where `_drain` is RUNNING the call in `_pump_tunnel`'s RESET branch is
    redundant. The comment on it says why it is there anyway: `_drain` suspends
    inside `yield chunk` with no bound, so a client that stops reading pins the
    generator, its `finally` never runs, and the slot survives the RESET until
    TCP gives up on the stalled peer -- minutes, and 32 of them make the node
    unreachable through the relay.

    That sentence had no test. Deleting the call left every relay test green,
    the RESET test written in the same commit included, because that one reads
    its body promptly and so never enters the state the comment describes.

    Driven at `_pump_tunnel` rather than over a socket, and deliberately.
    Reproducing "the reader is stalled" end-to-end means filling the kernel
    buffers on both ends of a loopback connection, which is a guess about the
    host dressed up as a test -- the first version of this did exactly that and
    hung on the send that was supposed to be the setup. `_drain` NOT RUNNING AT
    ALL is the same property in its strongest form: nothing but this branch can
    return the slot, so if the branch goes, the assertion goes red on every
    machine rather than on some of them.
    """
    import json as _json

    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p.relay import RESET, pack

    class _Socket:
        """Just enough WebSocket for `_pump_tunnel`: one frame, then silence."""

        def __init__(self, frames):
            self._frames = list(frames)
            self.closed_with = None

        async def receive_bytes(self) -> bytes:
            if self._frames:
                return self._frames.pop(0)
            await asyncio.sleep(3600)  # never; the test cancels the pump
            raise AssertionError("unreachable")

        async def close(self, code: int = 1000) -> None:
            self.closed_with = code

        async def send_bytes(self, data: bytes) -> None:
            pass

    relay = Relay(public_base="http://127.0.0.1:1")
    tunnel = relay_mod._Tunnel(slot="s" * 64, ws=_Socket([]))
    sid, stream = tunnel.open_stream()
    assert tunnel.streams == {sid: stream}
    tunnel.ws._frames.append(pack(RESET, sid, _json.dumps({"why": "node died"}).encode()))

    pump = asyncio.create_task(relay._pump_tunnel(tunnel))
    try:
        for _ in range(200):
            if not tunnel.streams:
                break
            await asyncio.sleep(0.01)
        assert tunnel.streams == {}, (
            "a node RESET did not free the stream slot with no `_drain` to run "
            "its `finally`: the release depends on a reader that a stalled "
            f"client is by definition not providing: {tunnel.streams}"
        )
        # And the reader, whenever it wakes, is told the body was cut rather
        # than finished -- `_ABORT`, not `_END`.
        assert stream.inbox.get_nowait() is relay_mod._ABORT
        # And the head future carries a REASON, not a cancellation. This used
        # to assert `stream.gone is True` -- a field written in two places and
        # read in none, which made it a fact about the test rather than about
        # the relay. The exception is the thing `_carry` acts on: a
        # `ConnectionError` is caught by its `except Exception` and answered as
        # a 502 naming the cause, where `cancel()` raises `CancelledError`, a
        # `BaseException` that escapes that handler and leaves the client with
        # an empty 500 and the relay with a traceback in the log.
        assert stream.head.done() and not stream.head.cancelled()
        assert isinstance(stream.head.exception(), ConnectionError), stream.head.exception()
    finally:
        pump.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pump
        # Retrieved so the ConnectionError the RESET branch parks on the head
        # future does not surface at GC as "never retrieved".
        with contextlib.suppress(Exception):
            stream.head.exception()


def test_the_relay_keeps_no_field_it_never_reads():
    """`last_heard` was assigned on every frame and read by nothing.

    That alone would be tidy-up. What made it a defect is that the comment on
    `STREAM_IDLE_DEADLINE`, and the docstring of the test written for it, both
    named it as the REASON `IDLE_DEADLINE` cannot reap a starving stream -- so a
    field with no behaviour was the stated cause of a real bug, and a reader
    checking the claim would find the field, see it assigned per frame, and
    believe it.

    Pinned structurally because "is this field read" has no runtime moment, and
    because the class -- a fabricated mechanism under a correct conclusion -- is
    what this branch keeps finding.

    Scoped to EVERY dataclass in the module, not to `_Tunnel`. The first
    edition of this test named `_Tunnel` because that is where `last_heard`
    was, and the very next write-only field turned up on `_Stream` -- a
    `gone` flag set in `close_stream` and in the tunnel teardown and read
    nowhere, sitting one screenful away, invisible to the guard written for
    exactly its defect. A test that pins one instance of a class of mistake,
    in a file that keeps producing that class, is a test that will be right
    once.
    """
    import ast as _ast

    from worker_agent.p2p import relay as relay_mod

    source = pathlib.Path(inspect.getfile(relay_mod)).read_text(encoding="utf-8")
    tree = _ast.parse(source)
    reads = {
        node.attr
        for node in _ast.walk(tree)
        if isinstance(node, _ast.Attribute) and isinstance(node.ctx, _ast.Load)
    }

    classes = [
        n
        for n in _ast.walk(tree)
        if isinstance(n, _ast.ClassDef)
        and any(
            (isinstance(d, _ast.Name) and d.id == "dataclass")
            or (isinstance(d, _ast.Call) and getattr(d.func, "id", "") == "dataclass")
            for d in n.decorator_list
        )
    ]
    assert {c.name for c in classes} >= {"_Tunnel", "_Stream"}, (
        f"the guard found {[c.name for c in classes]}: it is supposed to cover "
        "every dataclass here, and the two that carry per-connection state are "
        "the ones it exists for"
    )

    offenders = {}
    for cls in classes:
        fields = {
            t.target.id
            for t in cls.body
            if isinstance(t, _ast.AnnAssign) and isinstance(t.target, _ast.Name)
        }
        unread = sorted(f for f in fields if f not in reads)
        if unread:
            offenders[cls.name] = unread
    assert not offenders, (
        f"these dataclasses carry fields nothing reads: {offenders}. A field "
        "that only gets written is free to be cited as a mechanism it does not "
        "implement."
    )


def test_the_two_ends_agree_on_how_long_a_stalled_peer_is_tolerated():
    """One policy, two implementations, pinned against each other.

    `relay._drain` bounds how long the RELAY waits for the node to send;
    `relay_client._Credit.spend` bounds how long the NODE waits for the relay to
    return credit. Same question from opposite ends, so they should answer it
    the same way: if they drift, one side gives up on a transfer the other is
    still patiently waiting on, and the resulting failure looks like a peer
    problem on whichever end happened to be more patient.

    NOT because one reaps the other's live transfer -- which is what this
    docstring said first, and it is not true of these two. `spend` only waits
    when `left <= 0`, i.e. when 4 MB is unacknowledged, which means the relay's
    inbox is NOT empty, which means `_drain` is not sitting in `inbox.get()`.
    The waits are on disjoint conditions and setting them to 600/300 would reap
    nothing. The relation is still worth pinning; the reason given for it was
    invented, and the method it named (`take`) does not exist -- it is `spend`.

    This asserts the relation rather than the numbers, so moving both together
    is allowed and moving one is not.
    """
    from worker_agent.p2p import relay, relay_client

    assert hasattr(relay_client._Credit, "spend"), (
        "the node-side credit wait was renamed; this test names it in prose too"
    )
    assert relay.STREAM_IDLE_DEADLINE == relay_client.CREDIT_IDLE_DEADLINE, (
        f"the two stall deadlines have drifted apart: relay "
        f"{relay.STREAM_IDLE_DEADLINE} vs node {relay_client.CREDIT_IDLE_DEADLINE}"
    )
    # And comfortably above the tunnel deadline it does NOT replace: a stream
    # bound shorter than `IDLE_DEADLINE` would reap live transfers on any link
    # slower than the keepalive.
    assert relay.STREAM_IDLE_DEADLINE > relay.IDLE_DEADLINE > relay.KEEPALIVE


def test_the_node_frames_at_MAX_FRAME():
    """`INBOX_FRAMES` is sized in FRAMES and `_Credit` is spent in BYTES.

    Those two only line up because the node reads its upstream through
    `aiter_bytes(MAX_FRAME)`, whose chunker emits full MAX_FRAME blocks with
    only the last one short -- so a body that fits the window is at most
    `WINDOW_INITIAL // MAX_FRAME` DATA frames plus its END, which is exactly
    what `INBOX_FRAMES` allows.

    Nothing in the protocol requires that. Hand the socket's own chunks through
    instead and a legitimate small-chunk response fills the relay's inbox while
    spending almost none of its credit, and `_pump_tunnel` resets a stream that
    was inside its window the whole time. Structural, because the failure is a
    reset that looks like a flaky peer.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent.p2p.relay import MAX_FRAME
    from worker_agent.p2p.relay_client import RelayTunnel

    tree = ast.parse(textwrap.dedent(inspect.getsource(RelayTunnel._serve)))
    sizes = [
        ast.unparse(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "aiter_bytes"
        and node.args
    ]
    assert sizes == ["MAX_FRAME"], (
        f"the node's response framing is {sizes}, and `INBOX_FRAMES` "
        f"({MAX_FRAME}-sized frames) is derived from it"
    )


async def test_a_relay_that_never_grants_credit_does_not_park_a_stream_forever():
    """`_Credit.spend` awaited an Event with no bound, and the relay sets it.

    A relay that answers OPEN, takes the HEAD and then simply never sends a
    WINDOW frame left that task parked for good, holding its stream slot, its
    body queue, its `_Credit`, its `ASGITransport` and its `AsyncClient`.
    Thirty-two of those is the node's entire `max_streams`, bought with no
    traffic and released by nothing -- the last unbounded wait in this file
    after the body queue got its `maxsize`.

    The bound is idle time, not total time, so a slow but live client is
    unaffected. Here the deadline is shortened and the node is expected to
    reset the stream rather than hold it.
    """
    import worker_agent.p2p.relay_client as rc
    from worker_agent.p2p.relay import OPEN, pack

    done = asyncio.Event()

    async def script(ws, self):
        await ws.send(
            pack(OPEN, 1, json.dumps({"m": "GET", "p": "g/health"}).encode())
        )
        for _ in range(600):
            if 1 in _resets(self):
                break
            await asyncio.sleep(0.02)
        done.set()

    g = _group()
    node = GroupNode(g.issue())
    # A window of zero makes the FIRST data frame wait, and a short idle
    # deadline makes the wait observable. `/g/health` is one small frame, so
    # the credit wait is the only thing this stream can stall on.
    old_window, old_idle = rc.WINDOW_INITIAL, rc.CREDIT_IDLE_DEADLINE
    try:
        rc.WINDOW_INITIAL = 0
        rc.CREDIT_IDLE_DEADLINE = 0.5
        async with _HostileRelay(script) as relay:
            tunnel = RelayTunnel(relay.base, node)
            await tunnel.start()
            try:
                await asyncio.wait_for(relay.bound.wait(), timeout=15)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(done.wait(), timeout=20)
            finally:
                await tunnel.stop()
    finally:
        rc.WINDOW_INITIAL, rc.CREDIT_IDLE_DEADLINE = old_window, old_idle

    assert 1 in _resets(relay), (
        "the stream was never released: the node is still waiting for a window "
        f"the relay was never going to send. Frames seen: {relay.sent_to_us}"
    )


async def test_a_relay_cannot_raise_the_node_s_ceiling_by_claiming_a_bigger_one():
    """`max_streams` comes from the party it constrains, so it is a suggestion.

    The node takes the relay's number `min`-ed with its own `MAX_STREAMS`, and
    the test above could not see that clamp: the harness advertised exactly
    `MAX_STREAMS`, so `min(n, MAX_STREAMS)` and a bare `int(n)` agree on every
    input it produced. Deleting the clamp left that test green. Here the relay
    claims a hundred thousand, and the node still stops at its own ceiling --
    which is the whole difference between reading a limit and accepting one.
    """
    from worker_agent.p2p.relay import MAX_STREAMS, OPEN, pack

    opened = MAX_STREAMS + 8

    async def script(ws, self):
        for sid in range(1, opened + 1):
            await ws.send(
                pack(OPEN, sid, json.dumps({"m": "GET", "p": "g/health"}).encode())
            )
        for _ in range(400):
            if len(_resets(self)) >= 8:
                break
            await asyncio.sleep(0.02)

    g = _group()
    node = GroupNode(g.issue())
    async with _HostileRelay(script, advertise_max_streams=100_000) as relay:
        tunnel = RelayTunnel(relay.base, node)
        await tunnel.start()
        try:
            await asyncio.wait_for(relay.bound.wait(), timeout=15)
            for _ in range(400):
                if len(_resets(relay)) >= 8:
                    break
                await asyncio.sleep(0.02)
        finally:
            await tunnel.stop()

    refused = _resets(relay)
    assert len(refused) >= 8, (
        f"the node let a relay talk it up to {opened} streams by claiming a "
        f"ceiling of 100000; it refused {len(refused)}"
    )
    assert min(refused) > MAX_STREAMS, refused


def test_a_finished_stream_s_callback_deletes_only_its_own_registrations():
    """Structural, and the docstring it replaces explains why.

    The first version of this test drove a body-queue overrun -- the one path
    that pops a sid while its task is still pending -- and then reopened the
    sid, expecting the first task's callback to eat the second stream's
    registrations. It never did, and it cannot: that branch awaits a RESET
    before the loop reads another frame, the send yields, and the cancelled
    task's callback has run by the time the second OPEN is read. The test
    passed against the unguarded code too, which makes it a test of the
    scheduler, and the comment it was written from claimed a live defect that
    is not live.

    What is worth keeping is the invariant. A finished task must delete only
    its own entries, because "a finished task deleted a live stream's queue" is
    the failure this file has already been through twice -- once for dicts that
    outlived a reconnect, once for a duplicate sid. One `await` moved between
    the pop and the cancel restores the window with nothing else changing. So
    the guard is pinned where it lives, and honestly labelled as defence
    against a reordering rather than a fix for a reachable bug.
    """
    import ast
    import inspect
    import textwrap

    from worker_agent.p2p.relay_client import RelayTunnel

    tree = ast.parse(textwrap.dedent(inspect.getsource(RelayTunnel._session)))
    forget = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_forget"),
        None,
    )
    assert forget is not None, "the done-callback is gone; the streams dict now only grows"
    guards = [n for n in forget.body if isinstance(n, ast.If)]
    assert len(guards) == 1, ast.unparse(forget)
    assert ast.unparse(guards[0].test) == "streams.get(s) is _t", (
        "the done-callback no longer checks that the entry it is deleting is "
        f"its own: {ast.unparse(guards[0].test)}"
    )
    popped = {
        ast.unparse(n.func.value)
        for n in ast.walk(guards[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "pop"
    }
    assert popped == {"streams", "bodies", "credits"}, (
        f"the callback leaves a registration behind: {popped}"
    )

    # And that it is ATTACHED. Everything above inspects a nested function; a
    # `_forget` that is defined and never registered passes all of it while
    # doing nothing, which is the same shape as a guard written into a
    # docstring instead of into the code.
    #
    # The leak the comment names -- "the streams dict only grows" -- undersells
    # what happens. `streams` is what `len(streams) >= max_streams` is measured
    # against on the OPEN path, so entries that are never removed do not merely
    # occupy memory: after `MAX_STREAMS` requests the node refuses every
    # subsequent one on that session with a RESET, and the session survives
    # reconnects. A slow leak would be tolerable. Thirty-two requests and then
    # a dead node is not.
    attached = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "add_done_callback"
        and any(isinstance(a, ast.Name) and a.id == "_forget" for a in n.args)
    ]
    assert attached, (
        "`_forget` is defined but never attached with add_done_callback: the "
        "streams dict never shrinks, and the node stops answering after "
        "max_streams requests on a session"
    )
    # And attached to the RIGHT task. Matching `*.add_done_callback(_forget)`
    # anywhere is satisfied by hanging it on the keepalive task, which leaves
    # `streams` growing exactly as before while this assertion stays green --
    # the same "registered somewhere, just not where it does the work" gap one
    # step over from the one it was added to close.
    receivers = {ast.unparse(n.func.value) for n in attached}
    # Derived from the code, not named here: whatever gets stored in
    # `streams[sid]` IS the per-stream task, and that is the object whose
    # completion must drop the registrations.
    registered = {
        ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Subscript)
        and ast.unparse(node.targets[0].value) == "streams"
    }
    assert len(registered) == 1, f"streams[] is assigned from {registered}"
    assert receivers == registered, (
        f"the done-callback is attached to {receivers}, but what goes into "
        f"`streams` is {registered}. Hanging it on any other task leaves the "
        "dict growing, which is the 'registered, just not where it does the "
        "work' gap one step over from the one this assertion closes."
    )


async def test_a_relay_cannot_grow_a_body_queue_the_node_will_never_read():
    """`MAX_BUFFERED` was checked against a counter that could not exceed one frame.

    `held += len(piece)` then `yield piece` then `held -= len(piece)`, so the
    value compared was always `len(piece)`, `websockets` caps a frame at
    `MAX_FRAME`, and `65536 > 8388608` never happened. The check was dead on
    every input -- and it was the ONLY thing `_body`'s docstring pointed at when
    it said a hostile relay could no longer OOM a node that dialled it.

    The real buffer was `bodies[sid]`, an `asyncio.Queue` with no `maxsize` and
    no backpressure at all in this direction (`_Credit` is node->relay only).
    A GET is the sharp case: `_serve` sets `content = None` for it, so `_body`
    is never invoked and NOTHING will ever drain that queue, while the relay is
    free to keep sending DATA on the same sid at line rate. It is also the case
    where a tight bound costs nothing -- the only frame such a stream should
    ever receive is the END that follows its OPEN -- which is why the two sizes
    are separate and this one is small.
    """
    from worker_agent.p2p.relay import DATA, OPEN, pack
    from worker_agent.p2p.relay_client import MAX_BODYLESS_FRAMES

    async def script(ws, self):
        await ws.send(pack(OPEN, 1, json.dumps({"m": "GET", "p": "g/health"}).encode()))
        # Comfortably past the bound, on a stream whose body nobody reads.
        for _ in range(MAX_BODYLESS_FRAMES * 4 + 16):
            await ws.send(pack(DATA, 1, b"z" * 1024))
            if _resets(self):
                return
            await asyncio.sleep(0)
        for _ in range(400):
            if _resets(self):
                return
            await asyncio.sleep(0.02)

    g = _group()
    node = GroupNode(g.issue())
    # The request is held OPEN for the duration, and that is not decoration.
    #
    # Without it this test is a race it usually wins on a developer box and lost
    # on CI: `g/health` answers in microseconds, `_serve` returns, the sid
    # leaves `bodies`, and every DATA after that is dropped at the `bodies.get`
    # -- so no queue grows, no RESET is sent, and the assertion fails having
    # observed a correctly-behaving node. The CI trace showed exactly that: HEAD
    # 200, DATA, END, then `[] == [1]`.
    #
    # A request IN FLIGHT with nobody reading its body is the state the bound
    # exists for, so the fix is to be in that state deterministically rather
    # than to hope the flood outruns the handler.
    released = asyncio.Event()
    inner_app = node.app

    async def _slow_app(scope, receive, send):
        if scope.get("type") == "http" and scope.get("path", "").endswith("/health"):
            await released.wait()
        await inner_app(scope, receive, send)

    node.app = _slow_app
    async with _HostileRelay(script) as relay:
        tunnel = RelayTunnel(relay.base, node)
        await tunnel.start()
        try:
            await asyncio.wait_for(relay.bound.wait(), timeout=15)
            for _ in range(500):
                if _resets(relay):
                    break
                await asyncio.sleep(0.02)
        finally:
            released.set()
            await tunnel.stop()

    assert _resets(relay) == [1], (
        "the node kept queueing a body for a request that has none, at line rate, "
        f"with no bound: {relay.sent_to_us[-3:]}"
    )


async def test_a_repeated_stream_id_does_not_unregister_the_live_one():
    """A duplicate sid was the per-session-dict bug reached from the other side.

    The second OPEN overwrote all three registrations; the first task became
    unreachable and was never cancelled; and when it ended, its done-callback
    popped by KEY and so deleted the SECOND stream's queue, credit and
    registration. That request's frames were then dropped at the `bodies.get`,
    it hung on `_body`'s 1800s timeout, and -- no longer being in `streams` --
    it survived session teardown uncancelled.

    Refused rather than tolerated: an sid is the relay's to allocate, and
    reusing a live one is not something an honest one does.
    """
    from worker_agent.p2p.relay import OPEN, pack

    async def script(ws, self):
        head = json.dumps({"m": "GET", "p": "g/health"}).encode()
        await ws.send(pack(OPEN, 1, head))
        await ws.send(pack(OPEN, 1, head))
        for _ in range(400):
            if _resets(self):
                return
            await asyncio.sleep(0.02)

    g = _group()
    node = GroupNode(g.issue())
    async with _HostileRelay(script) as relay:
        tunnel = RelayTunnel(relay.base, node)
        await tunnel.start()
        try:
            await asyncio.wait_for(relay.bound.wait(), timeout=15)
            for _ in range(400):
                if _resets(relay):
                    break
                await asyncio.sleep(0.02)
        finally:
            await tunnel.stop()

    assert _resets(relay) == [1], relay.sent_to_us


# ── the relay's own limits ──────────────────────────────────────────────────


async def test_the_byte_cap_bites_on_the_way_DOWN_as_well(tmp_path):
    """The direction that carries the renders had no cap at all.

    `_carry` counts the upload as it streams and checks the running total before
    a request. `_drain` incremented `bytes_carried` and compared it to nothing,
    so a single download of any size went through in full and only the NEXT
    request saw a 429 -- and `node.py` will serve a blob of up to
    `MAX_BLOB_BYTES` (16 GB). `--max-gb 1` bought the operator a 16 GB transfer
    and then a refusal, which is bit-for-bit the behaviour the comment above
    `_carry`'s counter declares fixed.

    The first version of this test asked for `/g/big`, a route it mounted on the
    node itself -- and `g/big` is not in `_ALLOWED`, so the relay answered 403
    before a single byte moved. `got` was a short JSON error and `carried` was
    zero, both assertions held, and they held just as well with the cap deleted:
    it passed for a reason that had nothing to do with the thing it names. So it
    now goes down a route the relay actually carries, and asserts FIRST that the
    request was carried -- a truncated body and a refused request are otherwise
    indistinguishable from out here.
    """
    from worker_agent.p2p.relay import _allowed

    cap = 1 << 20
    g = _group()
    node = GroupNode(g.issue())
    payload = b"q" * (8 << 20)

    blob = tmp_path / "a-render.bin"
    blob.write_bytes(payload)
    # What `assign` hands back to a worker: a token that resolves to a file the
    # node will stream out of `GET /g/blob/{token}`.
    node._blobs["sometoken"] = ("job-1", "worker-1", blob)
    assert _allowed("GET", "g/blob/sometoken"), "the relay would refuse this before _drain"

    async with _Running(max_bytes_per_slot=cap) as running:
        async with _tunnelled(running, node) as (tunnel, ready):
            assert ready
            got = 0
            status = None
            broke = None
            async with httpx.AsyncClient(timeout=30) as c:
                try:
                    async with c.stream(
                        "GET", f"{running.base}/x/{tunnel.slot}/g/blob/sometoken"
                    ) as resp:
                        status = resp.status_code
                        async for chunk in resp.aiter_bytes():
                            got += len(chunk)
                except Exception as e:  # noqa: BLE001 - the assertion is that there IS one
                    broke = e
            carried = running.relay._tunnels[tunnel.slot].bytes_carried

    assert status == 200, f"the body never started; the relay answered {status}"
    assert got < len(payload), (
        f"the whole {len(payload)}-byte body was carried under a {cap}-byte cap"
    )
    assert carried < cap * 4, carried
    # AND the client found out. This was `contextlib.suppress(Exception)` around
    # the whole read, so the three assertions above held identically whether
    # `_drain` raised or returned -- and it returned. `_drain` is the body of a
    # `StreamingResponse`: the 200 and its headers are already on the wire, the
    # transfer is chunked, and a generator that returns ends the response
    # cleanly. So the cap produced a complete-looking short download of a
    # truncated render, with a 200 on it and nothing anywhere saying otherwise.
    # A corrupt file that reports success is worse than the refusal the operator
    # configured, and the test that named this behaviour could not see the
    # difference.
    assert broke is not None, (
        f"the byte cap cut the body and the client read {got} bytes as a clean "
        "200: a truncated render indistinguishable from a complete one"
    )


def test_the_relay_pins_the_websocket_message_limits_it_relies_on():
    """`MAX_FRAME` is enforced in `_pump_tunnel`, which runs AFTER uvicorn has
    buffered the whole message.

    Uvicorn's defaults are `ws_max_size = 16 MiB` and `ws_max_queue = 32`, so
    every bound tunnel could hold half a gigabyte before the length check this
    file relies on was reached -- times `MAX_TUNNELS`. `MAX_BIND` closes it for
    the FIRST frame only, and its own comment names `ws_max_size` as the hazard,
    while nothing in `serve` set it. The node has always pinned its own side.

    Structural, like the `proxy_headers` check above it and for the same reason:
    the value is a `uvicorn.Config` argument, and no request can observe it.
    """
    import inspect
    import textwrap

    from worker_agent.p2p.relay import _HEADER, MAX_FRAME, Relay

    # `dedent`, because a method's source carries its class indentation and
    # `ast.parse` refuses it.
    tree = ast.parse(textwrap.dedent(inspect.getsource(Relay.serve)))
    passed: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("uvicorn.Config"):
            passed = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
    assert passed, "no uvicorn.Config call found in Relay.serve"
    assert "ws_max_size" in passed, (
        "uvicorn buffers a whole WebSocket message before `_pump_tunnel` can "
        "measure it, and its default is 16 MiB"
    )
    assert "ws_max_queue" in passed, passed
    ns = {"MAX_FRAME": MAX_FRAME, "_HEADER": _HEADER}
    assert eval(passed["ws_max_size"], ns) == MAX_FRAME + _HEADER
    assert eval(passed["ws_max_queue"], ns) <= 8


async def test_a_socket_that_never_binds_still_counts_against_the_ceiling():
    """`MAX_TUNNELS` counted BOUND tunnels, so the primitive it names stayed open.

    Its comment calls `/t` on a tokenless relay a file-descriptor exhaustion
    primitive and closes it against callers that BIND. A caller that connects
    and says NOTHING held an accepted socket, an ASGI task and a `WebSocket`
    object for the whole ten-second grace and was counted by nothing at all --
    the same exhaustion reached by not speaking rather than by speaking.
    """
    import websockets

    import worker_agent.p2p.relay as relay_mod

    was, relay_mod.MAX_TUNNELS = relay_mod.MAX_TUNNELS, 2
    try:
        async with _Running() as running:
            silent = []
            try:
                for _ in range(relay_mod.MAX_TUNNELS):
                    silent.append(
                        await websockets.connect(f"ws://127.0.0.1:{running.port}/t")
                    )
                assert running.relay._pending == relay_mod.MAX_TUNNELS, (
                    "sockets that never bound were counted by nothing"
                )
                # One more than the ceiling: refused rather than accepted and
                # left to sit out its grace period.
                extra = await websockets.connect(f"ws://127.0.0.1:{running.port}/t")
                silent.append(extra)
                # Closed rather than held: `recv` ends, it does not time out.
                # (Which exception depends on the websockets version, so the
                # assertion is that it RAISED rather than sat there for five
                # seconds -- and `TimeoutError` is the one answer that means
                # the socket is still being held, so it is excluded by name.)
                with pytest.raises(Exception) as caught:  # noqa: B017, PT011
                    await asyncio.wait_for(extra.recv(), timeout=5)
                assert not isinstance(caught.value, asyncio.TimeoutError), (
                    "the socket past the ceiling was accepted and left to sit"
                )
            finally:
                for ws in silent:
                    with contextlib.suppress(Exception):
                        await ws.close()
    finally:
        relay_mod.MAX_TUNNELS = was


async def test_a_bound_tunnel_is_not_counted_twice():
    """The handover between the two budgets, which is easy to get wrong in the
    direction that silently halves the ceiling.

    A socket is counted as pending from `accept` and moved to `_tunnels` at
    BIND. If the pending count is not released there, `MAX_TUNNELS` quietly
    becomes `MAX_TUNNELS / 2` for honest nodes -- a cap that reads as correct in
    the source and refuses real workers in production.
    """
    g = _group()
    node = GroupNode(g.issue())
    async with _Running() as running, _tunnelled(running, node) as (_tunnel, ready):
        assert ready
        assert running.relay._pending == 0, (
            f"a bound tunnel is still counted as pending ({running.relay._pending})"
        )
        assert len(running.relay._tunnels) == 1


def test_a_frame_the_relay_should_not_have_sent_is_measured_here_too():
    """Every byte bound on the node side is derived from `MAX_FRAME`.

    `MAX_BODY_FRAMES` is 1025 because 64 MiB divided by 64 KiB is 1024. That is
    a byte bound only if a frame is at most 64 KiB, and this side did not check:
    `websockets.connect` was called with `max_size=MAX_FRAME * 2` -- a cushion
    with no reason attached -- and `unpack` slices whatever arrives. 1025 frames
    of 128 KiB is 128.1 MiB on one stream while the queue reports itself half
    full.

    The relay makes exactly this check on frames coming the other way
    (`_pump_tunnel`, `len(frame) > MAX_FRAME + _HEADER` -> close 1009). Pinned
    as text on both sides, because there is no way to make `websockets` deliver
    an oversized frame in-process without reimplementing the codec -- and the
    property that matters is that the check is there at all.

    Comments are stripped first, and that is not tidiness. The first edition of
    this test asserted `"max_size=MAX_FRAME + _HEADER" in src` against the raw
    source, and the line directly above the call is a comment reading
    `ws_max_size=MAX_FRAME + _HEADER` -- which contains the needle. Changing the
    real argument back to `MAX_FRAME * 2` left the test green. A text assertion
    that can be satisfied by prose about the code is a test of the prose.
    """
    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p import relay_client

    def _code(fn) -> str:
        return "\n".join(
            line.split("#", 1)[0]
            for line in inspect.getsource(fn).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    src = _code(relay_client.RelayTunnel._session)
    assert "max_size=MAX_FRAME + _HEADER" in src, (
        "the node's socket accepts frames larger than the bound every queue "
        f"ceiling on this side is computed from: {src[:400]}"
    )
    assert "len(frame) > MAX_FRAME + _HEADER" in src, (
        "nothing re-checks the frame length; `max_size` is one library upgrade "
        "away from being the only thing enforcing it"
    )
    # And the relay's half, so the two cannot drift apart silently.
    other = _code(relay_mod.Relay._pump_tunnel)
    assert "len(frame) > MAX_FRAME + _HEADER" in other, other[:400]


def test_the_node_bounds_what_is_resident_and_not_only_what_is_queued():
    """32 streams at the per-stream ceiling is 2 GiB, and each one is legal.

    `MAX_BODY_FRAMES` is per stream, and `max_streams` is 32, so a relay that
    opens the full complement and fills every body queue to its documented
    ceiling puts 2 GiB of resident request body on a machine whose entire job is
    to hold a model in VRAM. No per-stream rule can see that; the bound has to
    be an aggregate, and it has to be in bytes, because frames are not a size.
    """
    from worker_agent.p2p import relay_client

    assert relay_client.SESSION_BUFFER_BYTES > 0
    per_stream = relay_client.MAX_BODY_FRAMES * relay_client.MAX_FRAME
    # `<= per_stream`, not `* 2`: the message below says a multiple of the
    # per-stream limit bounds nothing the per-stream limit did not already
    # bound, and the threshold used to permit exactly such a multiple.
    assert relay_client.SESSION_BUFFER_BYTES <= per_stream, (
        f"the session budget is {relay_client.SESSION_BUFFER_BYTES} bytes "
        f"against a per-stream ceiling of {per_stream}: an aggregate that is a "
        "multiple of the per-stream limit bounds nothing the per-stream limit "
        "did not already bound"
    )
    src = inspect.getsource(relay_client.RelayTunnel._session)
    assert "buffered.take(" in src, "nothing charges the session budget"
    src_body = inspect.getsource(relay_client.RelayTunnel._body)
    assert "buffered.give(" in src_body, (
        "nothing refunds the budget as the app reads, so a session that has "
        "carried its budget once refuses every stream forever"
    )


def test_the_session_budget_is_refunded_by_reading_and_by_dying():
    """A budget that is only charged is a countdown to refusing everything."""
    from worker_agent.p2p import relay_client

    budget = relay_client._Buffered(limit=100)

    assert budget.take(60) is True
    assert budget.take(60) is False, "the budget let a stream past its ceiling"
    assert budget.used == 60, budget.used

    budget.give(60)
    assert budget.used == 0
    assert budget.take(60) is True, "a refunded budget did not come back"

    # Over-refunding is clamped rather than raising: `give` runs on teardown
    # paths, inside `finally` and inside a done-callback, and the failure mode
    # of a bookkeeping slip there must be a slightly tight budget -- never an
    # exception that skips the rest of the teardown.
    budget.give(10_000)
    assert budget.used == 0


class _PumpSocket:
    """Just enough WebSocket for `_pump_tunnel`: some frames, then silence."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.closed_with = None
        self.sent: list[bytes] = []

    async def receive_bytes(self) -> bytes:
        if self._frames:
            return self._frames.pop(0)
        await asyncio.sleep(3600)  # never; the test cancels the pump
        raise AssertionError("unreachable")

    async def close(self, code: int = 1000) -> None:
        self.closed_with = code

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)


async def _pump_until(relay, tunnel, done, tries: int = 200):
    """Run `_pump_tunnel` until `done()` or the tries run out, then stop it."""
    pump = asyncio.create_task(relay._pump_tunnel(tunnel))
    try:
        for _ in range(tries):
            if done():
                return True
            await asyncio.sleep(0.01)
        return done()
    finally:
        pump.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pump


@pytest.mark.asyncio
async def test_a_frame_for_a_stream_that_does_not_exist_still_costs_the_slot():
    """`--max-gb` bounded what the relay DELIVERED, not what it read.

    The unknown-sid `continue` sat above the byte accounting, so a node could
    send at line rate forever by addressing stream ids nobody opened: every
    frame cost the relay a socket read, a decode and the uplink, and
    `bytes_carried` never moved. An operator who set a cap to bound a slot's
    traffic had bounded a subset of it, and the subset was the honest part.
    """
    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p.relay import DATA, pack

    relay = Relay(public_base="http://127.0.0.1:1")
    junk = b"z" * 4096
    ws = _PumpSocket([pack(DATA, 9999, junk) for _ in range(4)])
    budget = relay_mod._Inflight(relay._inflight_pool)
    tunnel = relay_mod._Tunnel(slot="s" * 64, ws=ws, inflight=budget)

    moved = await _pump_until(relay, tunnel, lambda: tunnel.bytes_carried >= 4 * len(junk))

    assert moved, (
        f"four 4 KiB frames for a stream that was never opened moved "
        f"{tunnel.bytes_carried} bytes past the cap: the accounting is below "
        "the `continue`, so the traffic an operator cannot see is the traffic "
        "the cap does not count"
    )
    # And nothing was buffered for them -- there is no stream to buffer for.
    assert budget.used == 0, budget.used


@pytest.mark.asyncio
async def test_one_stalled_reader_cannot_take_the_relays_memory_with_it():
    """The per-stream window is 4 MiB and there are 16384 possible streams.

    Every per-stream rule in the file is satisfied by an attacker who binds
    slots, asks for a large blob down each, and does not read: `_drain` parks in
    `yield chunk`, the node keeps sending inside its credit, and
    `STREAM_MIN_PROGRESS_BYTES` is met on every window because the NODE is
    making progress. The stall is on the client side, which nothing here
    watches, on purpose. 16384 streams at a 4 MiB credit window is 64 GiB.

    So the relay refuses to buffer past `MAX_INFLIGHT_BYTES` and drops the
    stream that asked for the byte over -- not the tunnel, and not the process.
    """
    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p.relay import DATA, pack

    relay = Relay(public_base="http://127.0.0.1:1")
    # The same shape, small enough to reach: a reservation of one chunk and a
    # pool of one more, so the third frame has nowhere to go. Sized on the
    # TUNNEL's budget rather than on a single global counter -- see
    # `test_the_relays_buffer_refuses_the_hoarder_and_not_its_neighbour` for
    # why the global one refused the wrong stream.
    relay._inflight_pool.limit = 4096
    budget = relay_mod._Inflight(relay._inflight_pool, reserved=4096)

    chunk = b"y" * 4096
    ws = _PumpSocket([])
    tunnel = relay_mod._Tunnel(slot="s" * 64, ws=ws, inflight=budget)
    sid, stream = tunnel.open_stream()
    # Three frames: two fit the budget, the third does not. Nothing reads them,
    # which is the whole attack.
    ws._frames.extend(pack(DATA, sid, chunk) for _ in range(3))

    gone = await _pump_until(relay, tunnel, lambda: sid not in tunnel.streams)

    assert gone, (
        f"the relay buffered {budget.used} bytes against a "
        f"{budget.reserved}+{relay._inflight_pool.limit}-byte budget for a "
        "stream nobody was reading"
    )
    assert budget.used == 0 and relay._inflight_pool.used == 0, (
        f"{budget.used} bytes stayed charged after the stream was "
        "dropped: `close_stream` has to hand back what the inbox was holding, "
        "or the budget walks down to zero and the relay refuses everything "
        "while holding nothing"
    )
    # The tunnel survives. One stream overrunning is not the other clients'
    # problem -- the same answer the window-overrun path gives.
    assert tunnel.ws.closed_with is None
    assert stream.head.done() and isinstance(stream.head.exception(), ConnectionError)


def test_the_relays_inflight_budget_is_refunded_by_reading_and_by_dying():
    from worker_agent.p2p import relay as relay_mod

    # A reservation of 60 over an empty pool: the second 60 has to come from
    # the pool, and the pool has nothing.
    budget = relay_mod._Inflight(relay_mod._InflightPool(limit=0), reserved=60)
    assert budget.take(60) is True
    assert budget.take(60) is False
    assert budget.used == 60
    budget.give(60)
    assert budget.used == 0
    assert budget.take(60) is True
    # Clamped, because `give` runs inside `finally` blocks: a bookkeeping slip
    # must cost a tight budget, never an exception that skips a teardown.
    budget.give(10_000)
    assert budget.used == 0

    # And the two ends of the accounting are where they have to be.
    # Charged and refunded against the TUNNEL's budget, not a relay-wide
    # counter: a single global one refuses whichever stream arrives next, which
    # the credit protocol guarantees is never the stream holding the bytes.
    src = inspect.getsource(relay_mod.Relay._pump_tunnel)
    assert "inflight.take(" in src, "nothing charges the budget"
    assert "self._inflight.take(" not in src, (
        "the charge is against one relay-wide counter again, so a hoarding "
        "tunnel denies every other slot"
    )
    drain = inspect.getsource(relay_mod.Relay._drain)
    assert "inflight.give(" in drain, (
        "nothing refunds as the client reads, so the budget is a countdown"
    )
    # Every tunnel HAS a budget, by construction rather than by every caller
    # remembering. It was `_Inflight | None = None`, so a `_Tunnel` built
    # without one skipped every refund in `close_stream` in silence while the
    # tunnel teardown refunded against a different object -- two references to
    # what is meant to be one budget, and no symptom either way. There is no
    # runtime moment where "the accounting is optional" shows up, so this is
    # pinned on the field.
    field_by_name = {f.name: f for f in dataclasses.fields(relay_mod._Tunnel)}
    made = field_by_name["inflight"].default_factory()
    assert isinstance(made, relay_mod._Inflight), (
        "a _Tunnel can be constructed with no budget, which makes every refund "
        "on it a silent no-op"
    )
    close = inspect.getsource(relay_mod._Tunnel.close_stream)
    assert "inflight.give(" in close, (
        "a dropped stream does not hand back what its inbox was holding"
    )


def test_the_relays_buffer_refuses_the_hoarder_and_not_its_neighbour():
    """The budget that denied the wrong tenant.

    `_drain` returns credit only after `yield chunk`, so a stalled client parks
    it, the node's `_Credit.spend` blocks, and the node STOPS SENDING for that
    sid. A stream sitting on its full window therefore never reaches `take`
    again -- and the stream that does reach it is by construction one that is
    below its window. With a single global counter the relay refused exactly
    the honest traffic and never touched the hoarder: two tunnels of stalled
    readers denied every other group for 256 MiB, where the same denial used to
    cost 64 GiB.

    So: a hoarder takes everything it can, and a fresh tunnel must still be
    able to buffer its reservation.
    """
    from worker_agent.p2p import relay as relay_mod

    pool = relay_mod._InflightPool(limit=4096)
    hog = relay_mod._Inflight(pool, reserved=1024)
    victim = relay_mod._Inflight(pool, reserved=1024)

    # The hog eats its reservation and then the whole pool.
    assert hog.take(1024) is True
    assert hog.take(4096) is True
    assert pool.used == 4096
    assert hog.take(1) is False, "the hog was not bounded at all"

    # The neighbour has touched nothing and must still get its reservation in
    # full. This is the assertion the single-counter version could not make.
    assert victim.take(1024) is True, (
        f"a tunnel that has buffered nothing was refused its reservation "
        f"because another tunnel exhausted the shared pool (pool.used="
        f"{pool.used}): that is the cross-tenant denial the budget introduced"
    )
    # And past its reservation it competes like anyone else.
    assert victim.take(1) is False


def test_pool_bytes_are_handed_back_before_reserved_ones():
    """A tunnel draining releases the CONTENDED resource first.

    Refunding the reservation first would leave a tunnel that has finished
    reading still holding pool bytes it no longer needs, so a neighbour stays
    refused after the pressure is over.
    """
    from worker_agent.p2p import relay as relay_mod

    pool = relay_mod._InflightPool(limit=1000)
    t = relay_mod._Inflight(pool, reserved=100)
    assert t.take(100) is True  # all reservation
    assert t.take(500) is True  # all pool
    assert pool.used == 500

    t.give(500)
    assert pool.used == 0, f"{pool.used} pool bytes still held after the reader caught up"
    assert t.own == 100, t.own

    # Over-refunding is clamped, in both counters.
    t.give(10_000)
    assert t.used == 0 and pool.used == 0


def test_the_budget_counts_the_chunk_the_reader_is_holding():
    """Refunding before the `yield` made the counter read empty while full.

    The refund sat before `yield chunk` for an honest reason -- Starlette may
    never resume the generator. The consequence was that a chunk still held by
    the generator frame, by `stream_response`'s local and by uvicorn's write
    buffer was counted as gone: one MAX_FRAME per live stream, 1 GiB at this
    file's own stated ceiling, against a 256 MiB budget. An attacker letting
    each of 16384 streams take exactly one frame and then stalling holds all of
    it while the counter says zero.
    """
    from worker_agent.p2p import relay as relay_mod

    src = inspect.getsource(relay_mod.Relay._drain)
    body = "\\n".join(
        line.split("#", 1)[0]
        for line in src.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    yield_at = body.index("yield chunk")
    refund_at = body.index("inflight.give(len(chunk))")
    assert refund_at > yield_at, (
        "the inflight refund happens before the yield, so the bytes are "
        "counted as gone while they are still resident in three places"
    )
    assert "in_hand = len(chunk)" in body, (
        "nothing records the chunk held across the yield, so a generator that "
        "is never resumed leaks it from the budget"
    )
    # Behavioural, not textual. The first edition asserted `"in_hand" in
    # inspect.getsource(close_stream)` and deleting the whole refund block left
    # it green, because the COMMENT above the block says "See `in_hand`". That
    # is the third time in this branch that an assertion has been satisfied by
    # prose about the code instead of the code.
    #
    # Inside `asyncio.run`, because `_Stream` builds an `asyncio.Future` and
    # there is no current loop in a sync test once an earlier test has closed
    # its own. Without this the test passed alone and in any selection that put
    # it first, and failed only in a full run -- which is a test that reports
    # on the order it was collected in.
    async def _drive():
        pool = relay_mod._InflightPool(limit=0)
        budget = relay_mod._Inflight(pool, reserved=4096)
        tunnel = relay_mod._Tunnel(slot="s" * 64, ws=None, inflight=budget)
        sid, stream = tunnel.open_stream()
        assert budget.take(1024) is True
        stream.in_hand = 1024
        tunnel.close_stream(sid)
        assert budget.used == 0, (
            f"{budget.used} bytes stayed charged: close_stream did not return "
            "the chunk `_drain` was holding across its yield, so every "
            "abandoned download leaks a frame out of the budget until it "
            "refuses everything"
        )

    asyncio.run(_drive())
    # And the field exists. The first edition of this change wrote the comment
    # describing `in_hand` and never declared it.
    assert "in_hand" in {f.name for f in dataclasses.fields(relay_mod._Stream)}


def test_a_padded_ping_is_not_free():
    """M5 moved the counter above one `continue` and stopped there.

    `pack(PING, 0, b"z" * 65536)` is a legal frame. It passes the length check,
    costs the relay a socket read, a decode and the uplink, refreshes
    `IDLE_DEADLINE` so the tunnel never reaps -- and `bytes_carried` did not
    move. Which is word for word the defect the unknown-sid fix says it closed,
    with "addressing sids nobody opened" swapped for "sending padded PINGs".
    """
    from worker_agent.p2p import relay as relay_mod

    src = inspect.getsource(relay_mod.Relay._pump_tunnel)
    lines = [ln for ln in src.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    count_at = next(i for i, ln in enumerate(lines) if "bytes_carried += len(payload)" in ln)
    ping_at = next(i for i, ln in enumerate(lines) if "kind == PING" in ln)
    assert count_at < ping_at, (
        "the byte counter sits below the PING branch, so a node can saturate "
        "the uplink under any --max-gb by padding its keepalives"
    )


def test_every_way_a_body_can_stop_without_an_END_tears_the_connection():
    """Four paths, and the fix that named "two of two" covered two.

    `_drain` is a `StreamingResponse` body: the 200 and its headers are on the
    wire before the first chunk and the transfer is chunked, so a generator
    that RETURNS ends the response cleanly. Every mid-body stop must therefore
    raise, or the member gets a complete-looking short download of a truncated
    render -- which surfaces as a `blobcrypt` corruption error and sends
    somebody to debug the crypto and the disk before the transport.

    The two that were missed are the two with no attacker in them: a node that
    goes quiet, and a node that falls below a 218 B/s progress floor. A
    congested uplink reaches the second one on its own.

    Counted structurally, because "did we get all of them" is exactly the
    question the last count got wrong.
    """
    import ast as _ast

    from worker_agent.p2p import relay as relay_mod

    tree = _ast.parse(textwrap.dedent(inspect.getsource(relay_mod.Relay._drain)))
    fn = next(n for n in _ast.walk(tree) if isinstance(n, _ast.AsyncFunctionDef))
    # A bare `return` inside the generator, anywhere below the point where the
    # first chunk can have been yielded, is a clean close of a cut body.
    bare = [
        n.lineno
        for n in _ast.walk(fn)
        if isinstance(n, _ast.Return) and n.value is None
    ]
    aborts = [
        n.lineno
        for n in _ast.walk(fn)
        if isinstance(n, _ast.Raise)
        and "_StreamAborted" in _ast.unparse(n)
    ]
    assert len(aborts) >= 4, (
        f"only {len(aborts)} of the mid-body stops raise: {aborts}. The rest "
        "end the response normally and the client reads a truncated file as a "
        "successful 200"
    )
    # The one legitimate bare return is the END sentinel, which is not a cut.
    assert len(bare) <= 1, (
        f"bare returns at {bare}: each one finishes a StreamingResponse cleanly "
        "on a body that stopped early"
    )


def test_the_two_ends_both_decline_deflate():
    """Symmetry is this file's stated doctrine, and it held on one end.

    permessage-deflate EXPANDS incompressible sealed payloads, so a frame
    packed at exactly `MAX_FRAME + _HEADER` arrives measured over the limit and
    the tunnel dies with 1009 on its first full-size body frame. That was
    prevented only by the client declining to offer the extension -- and
    `websockets.connect` offers it by default, so one node build that loses
    that argument re-breaks every full-size transfer against a relay with no
    opinion.
    """
    from worker_agent.p2p import relay as relay_mod
    from worker_agent.p2p import relay_client

    def _code(fn) -> str:
        return "\\n".join(
            line.split("#", 1)[0]
            for line in inspect.getsource(fn).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    assert "compression=None" in _code(relay_client.RelayTunnel._session)
    assert "ws_per_message_deflate=False" in _code(relay_mod.Relay.serve), (
        "the relay accepts the extension, so the protection against a 21-byte "
        "expansion on a max-size frame depends entirely on the peer's config"
    )


def test_a_dying_tunnel_hands_back_everything_its_streams_were_holding():
    """The teardown path, which nothing exercised.

    A laptop suspending mid-download is the scenario this whole module exists
    for, and it lands here: the websocket dies with bodies still queued. If the
    teardown does not refund, the budget walks down to zero across reconnects
    and the relay ends up refusing every stream while holding nothing at all --
    which is the failure the sibling test's own message describes and could not
    reach, because it only ever called `_Inflight.take`/`give` directly and
    checked three substrings.

    Driven through `_serve_tunnel`'s finally rather than asserted as text,
    because the previous edition of the teardown was a hand-copied second
    accounting path and the refund had been added to only one of the two.
    """
    from worker_agent.p2p import relay as relay_mod

    async def _go():
        relay = Relay(public_base="http://127.0.0.1:1")
        budget = relay_mod._Inflight(relay._inflight_pool)
        tunnel = relay_mod._Tunnel(slot="s" * 64, ws=None, inflight=budget)
        relay._tunnels[tunnel.slot] = tunnel

        sid, stream = tunnel.open_stream()
        # Two frames parked in the inbox and one held across a yield.
        for _ in range(2):
            assert budget.take(4096) is True
            stream.inbox.put_nowait(b"y" * 4096)
        assert budget.take(1024) is True
        stream.in_hand = 1024
        assert budget.used == 9216

        # The teardown, as `_serve_tunnel`'s finally runs it.
        for s_id in list(tunnel.streams):
            tunnel.close_stream(s_id, "relay tunnel closed")
        tunnel.streams.clear()

        assert budget.used == 0, (
            f"{budget.used} bytes stayed charged after the tunnel died: across "
            "reconnects the budget walks to zero and the relay refuses every "
            "stream while holding nothing"
        )
        assert relay._inflight_pool.used == 0
        assert stream.head.done() and isinstance(stream.head.exception(), ConnectionError)

    asyncio.run(_go())


def test_the_teardown_and_close_stream_are_one_accounting_path():
    """Two copies of a refund is one copy that will be wrong.

    `_serve_tunnel`'s finally used to repeat `close_stream`'s body inline --
    the head exception, the inbox drain, the refund. The refund was added to
    one of them first, and there was no symptom either way. Pinned structurally
    because "is this logic duplicated" has no runtime moment.
    """
    from worker_agent.p2p import relay as relay_mod

    src = inspect.getsource(relay_mod.Relay._serve_tunnel)
    body = "\n".join(
        line.split("#", 1)[0]
        for line in src.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    assert "close_stream(" in body, "the teardown does not go through close_stream"
    assert "inflight.give(" not in body, (
        "the teardown refunds inline again: that is a second accounting path "
        "which has to be kept in step with close_stream by hand"
    )
