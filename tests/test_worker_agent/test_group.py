"""A group ticket is the whole authorization in offline mode.

On the hub a bad token is caught by nal-users. In a group there is no server
to ask, so every one of these checks is the last line of defence — a ticket
that verifies is a stranger who gets to run code on your GPU.

The tests below are mostly about failing closed.
"""
from __future__ import annotations

import json
import time

import pytest

from worker_agent.group import (
    CAP_EXECUTE,
    CAP_SUBMIT,
    DEFAULT_TTL,
    PREFIX,
    Discovery,
    Group,
    TicketError,
    _b64d,
    _b64e,
    peek,
    verify,
)


def test_a_group_is_its_public_key():
    """No registry, no names to collide over."""
    a, b = Group.create("Studio"), Group.create("Studio")
    assert a.gid != b.gid
    assert len(_b64d(a.gid)) == 32


def test_founder_secret_round_trips():
    """Losing the process must not lose the group — a founder who cannot
    re-open their own group can never issue another ticket."""
    g = Group.create("Studio", Discovery(profile="dht"))
    again = Group.from_secret("Studio", g.secret, Discovery(profile="dht"))
    assert again.gid == g.gid
    assert verify(again.issue(), expected_gid=g.gid).gid == g.gid


def test_issued_ticket_verifies_against_its_group():
    g = Group.create("Studio")
    t = verify(g.issue(), expected_gid=g.gid)
    assert t.name == "Studio"
    assert t.allows(CAP_SUBMIT) and t.allows(CAP_EXECUTE)
    assert t.is_bearer
    assert t.seconds_remaining() > DEFAULT_TTL - 60


def test_ticket_from_another_group_is_refused():
    """The core check. Without the pin, "verifies" would mean nothing more
    than "someone signed something"."""
    mine, theirs = Group.create("Mine"), Group.create("Theirs")
    with pytest.raises(TicketError, match="different group"):
        verify(theirs.issue(), expected_gid=mine.gid)


def test_a_ticket_forged_for_someone_elses_gid_fails_the_signature():
    """The attack the pin alone does not stop: claim the victim's gid, sign
    with your own key. Only checking the signature against the gid *in the
    ticket* catches it."""
    victim, attacker = Group.create("Victim"), Group.create("Attacker")
    body = json.loads(_b64d(attacker.issue().split(".")[1]))
    body["gid"] = victim.gid
    forged = ".".join(
        [
            PREFIX,
            _b64e(json.dumps(body, separators=(",", ":"), sort_keys=True).encode()),
            attacker.issue().split(".")[2],
        ]
    )
    with pytest.raises(TicketError, match="signature"):
        verify(forged, expected_gid=victim.gid)


def test_tampering_with_any_field_breaks_the_signature():
    """Signing covers the exact bytes carried, so there is no field that can
    be edited in flight — capabilities included."""
    g = Group.create("Studio")
    original = g.issue(caps=[CAP_SUBMIT])
    body = json.loads(_b64d(original.split(".")[1]))
    body["cap"] = [CAP_SUBMIT, CAP_EXECUTE]  # privilege escalation attempt
    tampered = ".".join(
        [
            PREFIX,
            _b64e(json.dumps(body, separators=(",", ":"), sort_keys=True).encode()),
            original.split(".")[2],
        ]
    )
    with pytest.raises(TicketError):
        verify(tampered, expected_gid=g.gid)


def test_expired_ticket_is_refused():
    g = Group.create("Studio")
    t = g.issue(ttl=60, now=1_000_000)
    verify(t, expected_gid=g.gid, now=1_000_030)  # still inside
    with pytest.raises(TicketError, match="expired"):
        verify(t, expected_gid=g.gid, now=1_000_000 + 60 + 301)


def test_expiry_allows_clock_skew_in_a_group_that_is_not_ntp_synced():
    """Machines in a trusted group are somebody's laptops. A minute of drift
    must not read as a forged ticket."""
    g = Group.create("Studio")
    t = g.issue(ttl=60, now=1_000_000)
    verify(t, expected_gid=g.gid, now=1_000_000 + 60 + 120)


def test_ticket_from_the_future_is_refused_beyond_skew():
    g = Group.create("Studio")
    t = g.issue(ttl=600, now=2_000_000)
    with pytest.raises(TicketError, match="not valid yet"):
        verify(t, expected_gid=g.gid, now=2_000_000 - 3600)


def _resign(g: Group, **fields) -> str:
    """Mint a ticket with `fields` overridden and a VALID signature.

    Tampering tests elsewhere in this file keep the original signature, so they
    stop at the signature check and never reach the field being tested. To ask
    what `verify` does about a field's VALUE, the founder has to have signed it.
    """
    original = g.issue()
    body = json.loads(_b64d(original.split(".")[1]))
    body.update(fields)
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode()
    return ".".join([PREFIX, _b64e(raw), _b64e(g._key.sign(raw))])


def test_a_ticket_with_no_id_is_refused():
    """An empty `jti` verifies cleanly and then breaks three things at once.

    `GroupNode` writes it as `job.claimed_key`, and its own guard reads a falsy
    claim key as "not claimed" — so every `progress`, `complete`, `fail` and
    `release` for that job is refused and the render is thrown away after it has
    been paid for in GPU time. `revoke --jti` cannot name the ticket, so it
    cannot be taken back. And `_evict_sessions` groups on the id, so every such
    ticket collapses into one bucket.

    A founder cannot mint this — `issue` always sets one — so it can only arrive
    from a re-signed or hand-rolled ticket. That is precisely the case worth
    refusing at the door rather than discovering four layers in.
    """
    g = Group.create("Studio")
    for empty in ("", None, 0, []):
        with pytest.raises(TicketError, match="no id"):
            verify(_resign(g, jti=empty), expected_gid=g.gid)


def test_the_id_survives_verification_intact():
    """`revoke --jti` and the eviction buckets both match on this string, so a
    ticket whose id is dropped or rewritten in transit is not revocable."""
    g = Group.create("Studio")
    raw = g.issue()
    body = json.loads(_b64d(raw.split(".")[1]))
    assert verify(raw, expected_gid=g.gid).nonce == body["jti"]


def test_garbage_is_refused_rather_than_crashing():
    """These arrive by chat message, so malformed input is the normal case,
    not an attack. Every one must land on TicketError, never a traceback."""
    for bad in (
        "",
        "hello",
        "nalgrp1.notbase64!!.x",
        "nalgrp1.aGVsbG8.x",  # valid b64, not JSON
        "nalgrp9.aGVsbG8.eA",  # wrong prefix
        f"{PREFIX}." + _b64e(b'"a string, not an object"') + ".eA",
        f"{PREFIX}." + _b64e(b"{}") + ".eA",
    ):
        with pytest.raises(TicketError):
            verify(bad)


def test_unknown_version_is_refused():
    """Better to refuse than to guess at a scheme this build predates."""
    g = Group.create("Studio")
    body = json.loads(_b64d(g.issue().split(".")[1]))
    body["v"] = 99
    t = ".".join(
        [PREFIX, _b64e(json.dumps(body, separators=(",", ":")).encode()), "eA"]
    )
    with pytest.raises(TicketError, match="version"):
        verify(t, expected_gid=g.gid)


def test_unknown_capabilities_are_dropped_not_fatal():
    """A newer founder may grant a verb this build has never heard of.
    Refusing the whole ticket would partition a group on a version skew."""
    g = Group.create("Studio")
    body = json.loads(_b64d(g.issue(caps=[CAP_EXECUTE]).split(".")[1]))
    body["cap"] = [CAP_EXECUTE, "teleport"]
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode()
    t = ".".join([PREFIX, _b64e(raw), _b64e(g._key.sign(raw))])
    parsed = verify(t, expected_gid=g.gid)
    assert parsed.caps == frozenset({CAP_EXECUTE})
    assert not parsed.allows("teleport")


def test_a_ticket_granting_only_unknown_capabilities_is_refused():
    """The other side of dropping: it must not silently become a ticket that
    grants nothing but still verifies."""
    g = Group.create("Studio")
    body = json.loads(_b64d(g.issue().split(".")[1]))
    body["cap"] = ["teleport"]
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode()
    t = ".".join([PREFIX, _b64e(raw), _b64e(g._key.sign(raw))])
    with pytest.raises(TicketError, match="grants nothing"):
        verify(t, expected_gid=g.gid)


def test_issue_rejects_capabilities_it_cannot_mean():
    g = Group.create("Studio")
    with pytest.raises(ValueError):
        g.issue(caps=["rm -rf"])
    with pytest.raises(ValueError, match="admits nobody"):
        g.issue(caps=[])
    with pytest.raises(ValueError, match="ttl"):
        g.issue(ttl=0)


def test_subject_pins_a_ticket_to_one_member():
    g = Group.create("Studio")
    member = Group.create("member-key").gid
    t = verify(g.issue(subject=member), expected_gid=g.gid)
    assert t.subject == member
    assert not t.is_bearer


def test_two_tickets_issued_in_the_same_second_are_distinguishable():
    """Otherwise a group that wants a revocation list has nothing to put on it."""
    g = Group.create("Studio")
    a = verify(g.issue(now=1_000_000), expected_gid=g.gid, now=1_000_000)
    b = verify(g.issue(now=1_000_000), expected_gid=g.gid, now=1_000_000)
    assert a.nonce and a.nonce != b.nonce


def test_peek_reads_without_trusting():
    """The UI needs to show "this claims to be group X" before the user
    decides. peek must not be able to raise on a bad signature, because it
    never looks at one."""
    g = Group.create("Studio")
    body = json.loads(_b64d(g.issue().split(".")[1]))
    body["name"] = "Totally Legit Studio"
    t = ".".join([PREFIX, _b64e(json.dumps(body, separators=(",", ":")).encode()), "eA"])
    assert peek(t)["name"] == "Totally Legit Studio"
    with pytest.raises(TicketError):
        verify(t, expected_gid=g.gid)


def test_default_discovery_touches_nothing():
    """The default must be the one that involves no server at all — a group
    that quietly phones home by default is not the feature that was asked for."""
    d = Discovery()
    assert d.profile == "lan"
    assert not d.contacts_nal
    assert d.relays == ()


def test_only_the_nal_profile_contacts_nal():
    assert Discovery(profile="nal").contacts_nal
    for p in ("lan", "dht"):
        assert not Discovery(profile=p).contacts_nal
    assert not Discovery(profile="custom", nodes=("dns.example",)).contacts_nal


def test_custom_discovery_without_nodes_is_refused():
    """It would degrade to no discovery at all, and the group would simply
    never form with nothing saying why."""
    with pytest.raises(ValueError, match="at least one node"):
        Discovery(profile="custom")


def test_unknown_discovery_profile_is_refused():
    with pytest.raises(ValueError, match="unknown discovery profile"):
        Discovery(profile="carrier-pigeon")


def test_discovery_survives_the_ticket_round_trip():
    """A member has to learn how to reach the group from the ticket itself —
    there is nowhere else to look it up."""
    d = Discovery(profile="custom", nodes=("dns.studio.lan",), relays=("relay.studio.lan",))
    g = Group.create("Studio", d)
    assert verify(g.issue(), expected_gid=g.gid).discovery == d


def test_a_ticket_with_a_broken_discovery_block_is_refused():
    g = Group.create("Studio")
    body = json.loads(_b64d(g.issue().split(".")[1]))
    body["dis"] = {"profile": "carrier-pigeon"}
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode()
    t = ".".join([PREFIX, _b64e(raw), _b64e(g._key.sign(raw))])
    with pytest.raises(TicketError, match="discovery"):
        verify(t, expected_gid=g.gid)


def test_verify_without_a_pin_answers_only_the_weaker_question():
    """Documented behaviour, pinned so it cannot drift into looking safe:
    a ticket from a group you never heard of passes an unpinned verify."""
    stranger = Group.create("Stranger")
    assert verify(stranger.issue()).gid == stranger.gid


def test_default_ttl_is_finite():
    """A ticket is pasted into a chat. A permanent one is a permanent key to
    someone's GPU sitting in scrollback."""
    assert 0 < DEFAULT_TTL <= 30 * 24 * 3600
    g = Group.create("Studio")
    assert verify(g.issue(), expected_gid=g.gid).expires_at > int(time.time())


def test_group_ids_are_displayed_in_a_form_that_cannot_look_like_a_flag():
    """Found by running the CLI: base64url includes "-" and "_", so about one
    id in thirty starts with a character argparse reads as an option name —
    `--gid -H5Tpe...` failed with "expected one argument". Those groups would
    have been un-pinnable, which is the one check that makes a ticket mean
    anything."""
    from worker_agent.group import GID_PREFIX, fmt_gid, parse_gid

    hostile = "-H5TpeI5Wl52BbPus0CqFmziSPQx0bpVK64YWJwJZTA"
    shown = fmt_gid(hostile)
    assert shown.startswith(f"{GID_PREFIX}.")
    assert not shown.startswith("-")
    assert parse_gid(shown) == hostile


def test_gid_formatting_is_idempotent():
    """Callers must never have to know which form they were handed."""
    from worker_agent.group import fmt_gid, parse_gid

    g = Group.create("Studio")
    assert fmt_gid(fmt_gid(g.gid)) == fmt_gid(g.gid)
    assert parse_gid(parse_gid(g.gid)) == g.gid


def test_verify_accepts_a_pin_in_either_form():
    """The id a user copies off the screen is the prefixed one."""
    from worker_agent.group import fmt_gid

    g = Group.create("Studio")
    t = g.issue()
    assert verify(t, expected_gid=g.gid).gid == g.gid
    assert verify(t, expected_gid=fmt_gid(g.gid)).gid == g.gid


def test_an_unparseable_pin_is_a_rejection_not_a_pass():
    """Failing open here would turn a typo'd pin into "trust anybody"."""
    g = Group.create("Studio")
    for bad in ("", "nalgid1.", "not-a-key", "nalgid1.YQ"):
        with pytest.raises(TicketError):
            verify(g.issue(), expected_gid=bad)
