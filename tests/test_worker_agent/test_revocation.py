"""Taking a ticket back when there is no server to take it back from.

A group ticket is an offline credential: signed once, checked anywhere, valid
until it expires. That is what lets a group work with no central service, and
it is exactly why deleting a row somewhere was never an option. The only
authority in a group is the founder's key, so a revocation has to be a second
signed statement from that key — and the only way it can travel is peer to
peer.

Which makes the interesting tests the distribution ones. Merging from a peer
nobody trusts has to be safe, a hostile peer must not be able to inject or
strip an entry, and a node that has never heard of a revocation has to keep
working rather than fail closed on the whole group.
"""

from __future__ import annotations

import time

import httpx
import pytest

from worker_agent.group import Discovery, Group, verify
from worker_agent.p2p.beacon import StaticOnly
from worker_agent.p2p.client import GroupTransport, GroupTransportError
from worker_agent.p2p.node import GroupNode
from worker_agent.revocation import (
    RevocationError,
    RevocationList,
    verify_revocation,
)

ENDPOINT = "http://test"


def _group(name: str = "Studio") -> Group:
    return Group.create(name, Discovery(profile="lan"))


def _client(node: GroupNode, ticket: str, **kw) -> GroupTransport:
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    return GroupTransport(ticket, client=http, discovery=StaticOnly([ENDPOINT]), **kw)


# -- the record itself ------------------------------------------------------


def test_a_revocation_is_signed_by_the_group_it_names():
    g = _group()
    rev = verify_revocation(g.revoke(jti="abc", why="leaked"), expected_gid=g.gid)
    assert rev.jti == "abc" and rev.why == "leaked"


def test_another_group_cannot_revoke_our_tickets():
    """The whole security property in one line: the signature is the authority,
    not who handed the record over."""
    ours, theirs = _group(), _group("Impostor")
    with pytest.raises(RevocationError, match="different group"):
        RevocationList(ours.gid).add(theirs.revoke(jti="abc"))


def test_a_forged_record_does_not_verify():
    g = _group()
    record = g.revoke(jti="abc", why="leaked")
    head, body, sig = record.split(".")
    tampered = f"{head}.{body}.{sig[:-4]}AAAA"
    with pytest.raises(RevocationError):
        verify_revocation(tampered)


def test_a_revocation_must_name_exactly_one_thing():
    g = _group()
    with pytest.raises(ValueError, match="exactly one"):
        g.revoke(jti="abc", subject="somebody")
    with pytest.raises(ValueError, match="exactly one"):
        g.revoke(why="nothing named")


def test_junk_is_not_a_revocation():
    with pytest.raises(RevocationError, match="not a NAL group revocation"):
        verify_revocation("nalgrp1.something.else")


# -- what it covers ---------------------------------------------------------


def test_revoking_one_ticket_leaves_the_others_alone():
    g = _group()
    doomed, spared = g.issue(), g.issue()
    known = RevocationList(g.gid, [g.revoke(jti=verify(doomed).nonce)])
    assert known.check(verify(doomed)) is not None
    assert known.check(verify(spared)) is None


def test_revoking_a_member_covers_every_ticket_pinned_to_it():
    """A machine is lost. Naming its tickets one by one means knowing all of
    them, which the founder does not."""
    g = _group()
    known = RevocationList(g.gid, [g.revoke(subject="laptop-7", why="stolen")])
    assert known.check(verify(g.issue(subject="laptop-7"))) is not None
    assert known.check(verify(g.issue(subject="desktop-1"))) is None
    assert known.check(verify(g.issue())) is None


def test_a_bearer_ticket_can_only_be_caught_by_time():
    """It has no subject, and its jti is known only to whoever holds the
    string — so without a time predicate the founder has nothing to name, and
    rotating the group key is the only remaining move."""
    g = _group()
    leaked = g.issue()
    assert verify(leaked).is_bearer
    known = RevocationList(g.gid, [g.revoke(before=int(time.time()) + 1, why="rotation")])
    assert known.check(verify(leaked)) is not None


def test_a_mass_revocation_does_not_catch_its_own_replacement():
    """The founder revokes everything and immediately issues a new ticket, in
    the same second. If that one is caught too, the rotation locks everybody
    out including the founder."""
    g = _group()
    now = int(time.time())
    known = RevocationList(g.gid, [g.revoke(before=now + 1, why="rotation")])
    replacement = verify(g.issue(now=now + 1))
    assert known.check(replacement) is None


# -- the list ---------------------------------------------------------------


def test_one_revocation_respelled_a_hundred_ways_is_still_one_entry():
    """The amplification this list would otherwise carry.

    Base64 decoding ignores characters outside the alphabet, so junk inserted
    into a record leaves the decoded bytes — and therefore the signature check
    — untouched. If the stored identity were the string as received, any member
    holding one public revocation could mint unlimited distinct entries, and
    the list is merged from peers, handed to peers, and written to the file
    that holds the founder's private key.
    """
    g = _group()
    real = g.revoke(jti="abc", why="leaked")
    head, body, sig = real.split(".")
    respellings = [f"{head}.{body}{'*' * n}.{sig}" for n in range(1, 50)]
    respellings += [f"{head}.{body}.{sig}{'!' * n}" for n in range(1, 50)]

    known = RevocationList(g.gid, [real])
    assert known.merge(respellings) == 0
    assert len(known) == 1


def test_a_peer_cannot_make_us_verify_a_million_signatures():
    """Each entry costs an Ed25519 verification in the request handler, and
    each accepted one is forwarded onward and written to disk."""
    from worker_agent.revocation import MAX_MERGE

    g = _group()
    known = RevocationList(g.gid)
    assert known.merge(["junk"] * (MAX_MERGE * 3)) == 0
    assert len(known) == 0


def test_the_same_revocation_twice_is_one_entry():
    g = _group()
    rec = g.revoke(jti="abc")
    known = RevocationList(g.gid, [rec, rec])
    assert len(known) == 1


def test_merging_reports_only_what_was_new():
    g = _group()
    a, b = g.revoke(jti="a"), g.revoke(jti="b")
    known = RevocationList(g.gid, [a])
    assert known.merge([a, b]) == 1
    assert known.merge([a, b]) == 0


def test_a_rotten_entry_on_disk_does_not_take_the_list_down():
    """Refusing to start because one stored entry no longer parses would take
    a working node down over the safest possible failure."""
    g = _group()
    good = g.revoke(jti="a")
    known = RevocationList(g.gid, ["garbage", good, ""])
    assert len(known) == 1


def test_a_hostile_peers_entries_are_dropped_not_believed():
    g, hostile = _group(), _group("Hostile")
    known = RevocationList(g.gid, [g.revoke(jti="a")])
    assert known.merge([hostile.revoke(jti="b"), "junk"]) == 0
    assert len(known) == 1


# -- through a real node ----------------------------------------------------


async def test_a_revoked_ticket_cannot_open_a_session():
    """The handshake is the first of the two places this is checked; the
    per-operation check that catches an already-open session is below."""
    g = _group()
    doomed = g.issue()
    node = GroupNode(g.issue(), revocations=[g.revoke(jti=verify(doomed).nonce)])
    transport = _client(node, doomed)
    try:
        with pytest.raises(GroupTransportError):
            await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()


async def test_a_valid_ticket_still_works_alongside_a_revoked_one():
    g = _group()
    doomed, fine = g.issue(), g.issue()
    node = GroupNode(g.issue(), revocations=[g.revoke(jti=verify(doomed).nonce)])
    transport = _client(node, fine)
    try:
        assert await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()


async def test_the_refusal_does_not_admit_the_ticket_was_ever_real():
    """A revoked ticket and a forged one get the same one-word answer. Saying
    "revoked" would confirm to whoever stole it that they stole something."""
    g = _group()
    doomed = g.issue()
    node = GroupNode(g.issue(), revocations=[g.revoke(jti=verify(doomed).nonce)])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT
    ) as http:
        from worker_agent.p2p.wire import client_hello

        hello, _ = client_hello(doomed, verify(doomed).psk)
        resp = await http.post("/g/hello", json=hello)
    assert resp.status_code == 403
    assert resp.json() == {"error": "rejected"}


async def test_a_node_that_knows_nothing_learns_from_a_member():
    """How a revocation travels at all. No server announces it; a peer that
    holds one hands it over on the next session."""
    g = _group()
    doomed, fine = g.issue(), g.issue()
    rev = g.revoke(jti=verify(doomed).nonce)

    fresh = GroupNode(g.issue())
    assert len(fresh.revocations) == 0

    informed = _client(fresh, fine, revocations=[rev])
    try:
        await informed.submit("t2v", "wan2gp", {})
    finally:
        await informed.aclose()
    assert len(fresh.revocations) == 1

    # and now it refuses the ticket it would have accepted a moment ago
    late = _client(fresh, doomed)
    try:
        with pytest.raises(GroupTransportError):
            await late.submit("t2v", "wan2gp", {})
    finally:
        await late.aclose()


async def test_a_member_learns_from_the_node_too():
    """Both directions, one exchange. A worker that polls for hours is the
    machine most likely to meet a peer holding something new."""
    g = _group()
    rev = g.revoke(jti="somebody-elses-ticket", why="leaked")
    node = GroupNode(g.issue(), revocations=[rev])

    seen: list[list[str]] = []
    transport = _client(node, g.issue(), on_revocations=seen.append)
    try:
        await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
    assert len(transport.revocations) == 1
    assert seen and rev in seen[-1]


async def test_the_exchange_happens_once_per_peer_not_once_per_call():
    """A worker polls the same node every few seconds for hours; syncing on
    every call would be pure noise on the wire."""
    g = _group()
    node = GroupNode(g.issue(), revocations=[g.revoke(jti="x")])
    calls: list[str] = []
    original = node._sync_revocations

    def counted(incoming):
        calls.append("sync")
        return original(incoming)

    node._sync_revocations = counted
    transport = _client(node, g.issue())
    try:
        for _ in range(3):
            await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
    assert len(calls) == 1


async def test_a_session_already_open_is_cut_off_the_moment_the_news_arrives():
    """The gap that made revocation nearly decorative.

    Checking only at the handshake bounds nothing: a worker polls every few
    seconds and posts progress every two, so its session is never idle long
    enough to be swept and it never handshakes again. A ticket revoked while
    that worker was connected kept claiming jobs, reading prompts and
    completing work for as long as the process lived.
    """
    g = _group()
    doomed = g.issue()
    node = GroupNode(g.issue())
    working = _client(node, doomed)
    informer = _client(node, g.issue(), revocations=[g.revoke(jti=verify(doomed).nonce)])
    try:
        assert await working.submit("t2v", "wan2gp", {})  # fine so far

        await informer.submit("t2v", "wan2gp", {})  # hands the node the news

        with pytest.raises(GroupTransportError):
            await working.submit("t2v", "wan2gp", {})
    finally:
        await working.aclose()
        await informer.aclose()


async def test_a_revoked_node_cannot_collect_work_from_members_who_know():
    """The other direction, and the one the module used to get wrong.

    A revoked machine still holds the group key, so nothing stopped it running
    a queue and taking prompts and artifacts from members who honestly believed
    they had cut it off. It names itself in the handshake now, and a member
    that holds the revocation declines.
    """
    g = _group()
    node_ticket = g.issue()
    node = GroupNode(node_ticket)
    member = _client(
        node, g.issue(), revocations=[g.revoke(jti=verify(node_ticket).nonce, why="stolen")]
    )
    try:
        with pytest.raises(GroupTransportError, match="revoked ticket"):
            await member.submit("t2v", "wan2gp", {})
    finally:
        await member.aclose()


async def test_a_submit_only_member_can_still_learn_and_teach():
    """Exchanging revocations is not running work, and gating it on the
    capability to run work silently disabled it for a whole class of member —
    the class most likely to be a person rather than a rendering box."""
    g = _group()
    rev = g.revoke(jti="somebody-elses", why="leaked")
    node = GroupNode(g.issue(), revocations=[rev])
    seen: list[list[str]] = []
    transport = _client(
        node,
        g.issue(caps={"submit"}),
        require_cap="submit",
        on_revocations=seen.append,
    )
    try:
        await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
    assert seen and rev in seen[-1]


async def test_a_node_that_learns_from_a_peer_hands_it_on_to_be_saved():
    """It used to learn and then forget: `GroupNode` took a list in and had no
    way out, so the machine holding the queue — the one an operator is told to
    inform first — lost it on the next restart."""
    g = _group()
    rev = g.revoke(jti="abc", why="leaked")
    saved: list[list[str]] = []
    node = GroupNode(g.issue(), on_revocations=saved.append)
    transport = _client(node, g.issue(), revocations=[rev])
    try:
        await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
    assert saved and rev in saved[-1]


async def test_a_sync_that_failed_is_retried_rather_than_written_off():
    """One unreachable moment used to disable the exchange with that peer for
    the life of the process — days, for a worker."""
    g = _group()
    node = GroupNode(g.issue(), revocations=[g.revoke(jti="x")])
    calls: list[str] = []
    original = node._sync_revocations

    def flaky(incoming):
        calls.append("sync")
        if len(calls) == 1:
            raise ValueError("peer had a bad moment")
        return original(incoming)

    node._sync_revocations = flaky
    transport = _client(node, g.issue())
    try:
        await transport.submit("t2v", "wan2gp", {})
        assert len(transport.revocations) == 0  # the first one did not land
        transport._drop_session()
        await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
    assert len(calls) == 2
    assert len(transport.revocations) == 1


async def test_a_node_too_old_to_know_the_operation_is_not_an_outage():
    """Forward compatibility, and the reason the sync failure path is silent:
    an older peer answers "unknown operation", and the work must go on."""
    g = _group()
    node = GroupNode(g.issue())

    async def refuse(op, args, live):
        if op == "revocations":
            raise ValueError("unknown operation 'revocations'")
        return await GroupNode._dispatch(node, op, args, live)

    node._dispatch = refuse
    transport = _client(node, g.issue(), revocations=[g.revoke(jti="x")])
    try:
        assert await transport.submit("t2v", "wan2gp", {})
    finally:
        await transport.aclose()
