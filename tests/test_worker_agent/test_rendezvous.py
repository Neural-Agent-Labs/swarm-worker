"""Discovery for groups that are not on one wire.

The rendezvous is a mailbox for opaque envelopes and is untrusted on purpose, so
most of what matters here is what it CANNOT do: read a frame, forge one, be
believed when it lies, or be turned into a database by whoever finds it.
"""

from __future__ import annotations

import time

import httpx
import pytest

from worker_agent.group import Discovery, Group, Ticket, verify
from worker_agent.p2p.beacon import encode
from worker_agent.p2p.discovery import for_ticket, rendezvous_nodes
from worker_agent.p2p.rendezvous import (
    MAX_PER_TOPIC,
    SEAL_MAGIC,
    Both,
    Rendezvous,
    build_app,
    seal,
    slot_for,
    topic,
    unseal,
)

SERVER = "http://rv.test"


def _group(profile: str = "custom", nodes=(SERVER,)) -> Group:
    return Group.create("Studio", Discovery(profile=profile, nodes=tuple(nodes)))


def _client(app=None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app or build_app()), base_url=SERVER
    )


def _ticket(g: Group) -> Ticket:
    return verify(g.issue())


def _envelope(g: Group, nid: str = "a", ep: str = "1.2.3.4:47900", *, psk=None) -> bytes:
    """What a member actually puts on a server: a beacon frame, sealed."""
    key = g.psk if psk is None else psk
    frame = encode({"gid": g.gid, "nid": nid, "ep": ep, "t": time.time()}, key)
    return seal(frame, key, nid).encode("ascii")


# -- the mailbox -----------------------------------------------------------


async def test_an_envelope_put_in_comes_back_out():
    app, g = build_app(), _group()
    env = _envelope(g)
    async with _client(app) as c:
        assert (await c.post(f"/r/{topic(g.gid)}", content=env)).json()["ok"] is True
        got = (await c.get(f"/r/{topic(g.gid)}")).json()
    assert got["peers"] == [env.decode()]


async def test_the_server_is_keyed_by_a_hash_not_by_the_group():
    """The group id IS the group's public key. An operator running a rendezvous
    should not end up holding a list of the groups using it."""
    g = _group()
    assert topic(g.gid) != g.gid
    assert len(topic(g.gid)) == 64
    assert g.gid not in topic(g.gid)


async def test_an_unknown_topic_is_empty_not_an_error():
    async with _client() as c:
        r = await c.get(f"/r/{'0' * 64}")
    assert r.status_code == 200 and r.json()["peers"] == []


@pytest.mark.parametrize("bad", ["short", "Z" * 64, "0" * 63])
async def test_announcing_under_a_junk_topic_is_refused(bad):
    async with _client() as c:
        r = await c.post(f"/r/{bad}", content=b"NALB1.a.b")
    assert r.status_code == 400


async def test_something_that_is_not_a_frame_is_refused():
    """The server cannot check the MAC -- it has no PSK, and giving it one would
    make it a member. It can still refuse what is not shaped like a frame."""
    async with _client() as c:
        for junk in (b"hello", b"NALB1.a.b", b"a.b.c", b"NALR1.a", b"NALR1..x"):
            r = await c.post(f"/r/{'a' * 64}", content=junk)
            assert r.status_code == 400, junk


async def test_re_announcing_replaces_rather_than_accumulates():
    app, g = build_app(), _group()
    async with _client(app) as c:
        for _ in range(5):
            # A fresh envelope each round -- the nonce differs every time, which
            # is exactly why the slot rather than the ciphertext is the key.
            await c.post(f"/r/{topic(g.gid)}", content=_envelope(g))
        peers = (await c.get(f"/r/{topic(g.gid)}")).json()["peers"]
    # Otherwise a member announcing every 30s fills its own group's slot list.
    assert len(peers) == 1


async def test_one_group_cannot_fill_the_server():
    app, g = build_app(), _group()
    async with _client(app) as c:
        for i in range(MAX_PER_TOPIC + 10):
            await c.post(f"/r/{topic(g.gid)}", content=_envelope(g, f"n{i}", f"1.2.3.4:{i}"))
        peers = (await c.get(f"/r/{topic(g.gid)}")).json()["peers"]
    assert len(peers) == MAX_PER_TOPIC


async def test_entries_expire():
    app, g = build_app(ttl=0.01), _group()
    async with _client(app) as c:
        await c.post(f"/r/{topic(g.gid)}", content=_envelope(g))
        time.sleep(0.05)
        peers = (await c.get(f"/r/{topic(g.gid)}")).json()["peers"]
    # A machine switched off at night must not still be advertised at breakfast.
    assert peers == []


async def test_health_is_not_swallowed_by_the_topic_route():
    """`/r/{topic}` would happily match a topic called "health"."""
    async with _client() as c:
        r = await c.get("/health")
    assert r.status_code == 200 and r.json()["service"] == "nal-group-rendezvous"


async def test_health_says_nothing_about_who_uses_it():
    app, g = build_app(), _group()
    async with _client(app) as c:
        await c.post(f"/r/{topic(g.gid)}", content=_envelope(g))
        body = (await c.get("/health")).json()
    # A count would let anyone watch a group's size over time.
    assert set(body) == {"ok", "service"}


# -- the client trusts the frame, never the server -------------------------


async def test_a_member_finds_another_member():
    app, g = build_app(), _group()
    async with _client(app) as c:
        host = Rendezvous(g.gid, g.psk, [SERVER], node_id="host",
                          endpoint="10.0.0.5:47900", client=c)
        await host.start()
        seeker = Rendezvous(g.gid, g.psk, [SERVER], node_id="seeker", client=c)
        await seeker.start()
        found = seeker.peers()
        await host.stop()
        await seeker.stop()
    assert [p.endpoint for p in found] == ["http://10.0.0.5:47900"]


async def test_a_hostile_server_cannot_add_a_peer():
    """The attack a phone book invites: hand out an address of your choosing.
    It cannot -- a frame it did not have the PSK to make dies on arrival."""
    app, g, other = build_app(), _group(), _group()
    async with _client(app) as c:
        # Correctly sealed and MAC'd -- with a key that is not this group's.
        forged = _envelope(other, "evil", "evil.example:47900")
        await c.post(f"/r/{topic(g.gid)}", content=forged)
        seeker = Rendezvous(g.gid, g.psk, [SERVER], node_id="seeker", client=c)
        await seeker.start()
        found = seeker.peers()
        await seeker.stop()
    assert found == []


async def test_a_frame_for_another_group_under_our_topic_is_ignored():
    app, g, other = build_app(), _group(), _group()
    async with _client(app) as c:
        # Correctly MAC'd for `other`, filed under our topic by a confused or
        # malicious client.
        f = seal(
            encode({"gid": other.gid, "nid": "x", "ep": "1.2.3.4:1", "t": time.time()}, g.psk),
            g.psk,
            "x",
        ).encode("ascii")
        await c.post(f"/r/{topic(g.gid)}", content=f)
        seeker = Rendezvous(g.gid, g.psk, [SERVER], node_id="seeker", client=c)
        await seeker.start()
        found = seeker.peers()
        await seeker.stop()
    assert found == []


async def test_a_member_does_not_discover_itself():
    app, g = build_app(), _group()
    async with _client(app) as c:
        me = Rendezvous(g.gid, g.psk, [SERVER], node_id="me", endpoint="1.2.3.4:47900",
                        client=c)
        await me.start()
        found = me.peers()
        await me.stop()
    assert found == []


async def test_a_machine_with_no_queue_listens_without_advertising():
    """A member that only executes work is not somewhere to send jobs."""
    app, g = build_app(), _group()
    async with _client(app) as c:
        worker = Rendezvous(g.gid, g.psk, [SERVER], node_id="w", client=c)
        await worker.start()
        stored = (await c.get(f"/r/{topic(g.gid)}")).json()["peers"]
        await worker.stop()
    assert stored == []


async def test_a_dead_server_is_not_an_outage():
    """One unreachable rendezvous must not take discovery down with it."""
    g = _group()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(503)), base_url=SERVER
    ) as c:
        rv = Rendezvous(g.gid, g.psk, [SERVER], node_id="w", client=c)
        reached = await rv.start()
        peers = rv.peers()
        await rv.stop()
    assert reached is False
    assert peers == []


async def test_static_peers_survive_a_useless_rendezvous():
    g = _group()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(503)), base_url=SERVER
    ) as c:
        rv = Rendezvous(g.gid, g.psk, [SERVER], node_id="w",
                        static_peers=["192.168.1.9:47900"], client=c)
        await rv.start()
        peers = rv.peers()
        await rv.stop()
    assert [p.endpoint for p in peers] == ["http://192.168.1.9:47900"]
    assert peers[0].static is True


def test_a_rendezvous_with_nowhere_to_go_is_refused():
    g = _group()
    with pytest.raises(ValueError):
        Rendezvous(g.gid, g.psk, [], node_id="w")


# -- the factory -----------------------------------------------------------


def test_lan_gets_the_beacon_alone():
    from worker_agent.p2p.beacon import Beacon

    d = for_ticket(_ticket(_group("lan", ())), node_id="x")
    assert isinstance(d, Beacon)


def test_custom_gets_both_because_a_group_spans_both():
    d = for_ticket(_ticket(_group("custom")), node_id="x")
    assert isinstance(d, Both)


def test_an_unimplemented_profile_does_not_pretend_to_be_lan():
    """A group that believes it is reachable across the internet and is not is
    worse than one that says it cannot do this."""
    from worker_agent.p2p.beacon import StaticOnly

    d = for_ticket(_ticket(_group("dht", ())), node_id="x", static_peers=["1.2.3.4:1"])
    assert isinstance(d, StaticOnly)


def test_nal_with_no_server_configured_falls_back_and_says_so(monkeypatch, caplog):
    import worker_agent.config as cfg
    from worker_agent.p2p.beacon import Beacon

    monkeypatch.setattr(cfg, "GROUP_RENDEZVOUS_URL", "", raising=False)
    with caplog.at_level("WARNING"):
        d = for_ticket(_ticket(_group("nal", ())), node_id="x")
    assert isinstance(d, Beacon)
    assert "rendezvous" in caplog.text.lower()


def test_nal_uses_the_configured_server(monkeypatch):
    import worker_agent.config as cfg

    monkeypatch.setattr(cfg, "GROUP_RENDEZVOUS_URL", "https://rv.nal", raising=False)
    assert rendezvous_nodes(_ticket(_group("nal", ()))) == ["https://rv.nal"]


def test_a_ticket_that_names_its_own_server_beats_config(monkeypatch):
    import worker_agent.config as cfg

    monkeypatch.setattr(cfg, "GROUP_RENDEZVOUS_URL", "https://ours", raising=False)
    assert rendezvous_nodes(_ticket(_group("nal", ("https://theirs",)))) == ["https://theirs"]


# -- invariants ------------------------------------------------------------


def test_the_rendezvous_never_learns_the_group_key():
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "worker_agent" / "p2p" / "rendezvous.py"
    ).read_text(encoding="utf-8")
    server = src[src.index("def build_app("):]
    # The server half must not touch a PSK, a ticket, or verification: holding
    # any of those would make it a member rather than a mailbox.
    for forbidden in ("psk", "verify(", "Ticket"):
        assert forbidden not in server, forbidden


def test_the_rendezvous_never_touches_an_account():
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "worker_agent" / "p2p" / "rendezvous.py"
    ).read_text(encoding="utf-8")
    assert "worker_agent.auth" not in src
    assert "api_key" not in src
    assert "Bearer" not in src


# -- the envelope ----------------------------------------------------------
#
# The beacon frame is signed, not encrypted: its body is base64 of plain JSON.
# On a LAN that is fine -- anyone who could read it could already watch the
# traffic. A rendezvous is a third party in someone else's datacenter, and
# handing it "which machines are in which group, at which address" in the clear
# would be a real thing to hand over.


def test_the_server_cannot_read_what_it_holds():
    g = _group()
    env = _envelope(g, "laptop-of-anna", "192.168.1.50:47900").decode()
    for secret in (g.gid, "laptop-of-anna", "192.168.1.50"):
        assert secret not in env, secret
    # And not merely absent from the outer text: the whole thing decodes to
    # ciphertext, so base64-decoding it reveals nothing either.
    import base64

    body = base64.urlsafe_b64decode(env.split(".")[2] + "==")
    assert b"192.168.1.50" not in body


def test_a_member_can_read_it():
    g = _group()
    frame = encode({"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": time.time()}, g.psk)
    assert unseal(seal(frame, g.psk, "a"), g.psk) == frame


def test_another_group_cannot():
    g, other = _group(), _group()
    frame = encode({"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": time.time()}, g.psk)
    assert unseal(seal(frame, g.psk, "a"), other.psk) is None


def test_a_tampered_envelope_does_not_open():
    """AES-GCM, so a flipped byte is a failure rather than garbage."""
    g = _group()
    frame = encode({"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": time.time()}, g.psk)
    env = seal(frame, g.psk, "a")
    head, slot, body = env.split(".")
    broken = f"{head}.{slot}.{'A' if body[0] != 'A' else 'B'}{body[1:]}"
    assert unseal(broken, g.psk) is None


@pytest.mark.parametrize("junk", ["", "x", "NALR1", "NALR1.a", "NALB1.a.b", "NALR1.a.!!!"])
def test_rubbish_does_not_open_and_does_not_raise(junk):
    assert unseal(junk, _group().psk) is None


def test_the_same_announcement_looks_different_every_time():
    """A fresh nonce per round. Otherwise a server could tell that nothing
    changed, and identical ciphertext across groups would leak equality."""
    g = _group()
    frame = encode({"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": time.time()}, g.psk)
    assert seal(frame, g.psk, "a") != seal(frame, g.psk, "a")


def test_the_slot_is_stable_for_a_member_and_opaque_to_the_server():
    g = _group()
    assert slot_for(g.psk, "node-a") == slot_for(g.psk, "node-a")
    assert slot_for(g.psk, "node-a") != slot_for(g.psk, "node-b")
    assert "node-a" not in slot_for(g.psk, "node-a")
    # Unforgeable from outside: a different group gets a different slot for the
    # same name, so nobody can overwrite a member's entry by guessing its id.
    assert slot_for(g.psk, "node-a") != slot_for(_group().psk, "node-a")


def test_the_envelope_is_versioned_apart_from_the_frame():
    """They wrap and are wrapped; they must be free to change separately."""
    g = _group()
    frame = encode({"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": time.time()}, g.psk)
    assert seal(frame, g.psk, "a").startswith(SEAL_MAGIC + ".")
    assert SEAL_MAGIC != "NALB1"


def test_the_inner_frame_is_byte_identical_to_the_multicast_one():
    """The reuse claim, asserted rather than assumed: a weakness in the
    verification path is then one weakness, not two."""
    g = _group()
    payload = {"gid": g.gid, "nid": "a", "ep": "1.2.3.4:1", "t": 1000.0}
    frame = encode(payload, g.psk)
    assert unseal(seal(frame, g.psk, "a"), g.psk) == frame
