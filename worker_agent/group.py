"""Group identity: what replaces the NAL account when there is no hub.

Today a worker can only prove who it is by logging in to nal-users
(`auth.py`, SRP-6a or an OAuth device grant) and carrying a bearer token to
the hub. A trusted group has no hub to carry a token to, and the user's
requirement is explicit: **no central service and no billing**. So a group
needs an identity scheme that is verifiable with nothing but the bytes in
front of you.

## The scheme

A **group is a keypair.** Its Ed25519 public key *is* its identity — there is
no registry to look a group up in, and no name to collide over. Two groups
that pick the same `name` are still different groups.

A **ticket** is what you hand someone to let them in. It is a signed
statement by the group key, encoded so it survives a chat message:

    nalgrp1.<base64url(payload json)>.<base64url(signature)>

Verification is entirely local: decode, check the signature against the group
key **named in the ticket itself**, check the clock. That is self-certifying,
which is the point and also the whole of the trust model:

> Anyone can mint a ticket for a group they invented. A ticket is only
> meaningful against a `gid` you already decided to trust — because a founder
> handed it to you out of band. Joining a group *is* the act of pinning its
> `gid`; everything after that is verified against the pin.

This is the same shape as an Iroh ticket or a Tailscale auth key, and it is
why `verify()` takes `expected_gid`. Calling it without one answers "is this
ticket internally consistent", never "should I trust this peer".

## What this module is not

* **Not a transport.** It issues and checks credentials. Nothing here opens a
  socket. The transport seam is `worker_agent.transport.Transport`; a group
  transport plugs in there.
* **Not billing.** A group settles nothing, reports nothing, and has no
  concept of `earned`. `docs/P2P_GROUPS.md` explains why that is a decision
  and not an omission.
* **Not a replacement for the hub's authorization.** On the hub the bearer
  token is checked by nal-users. In a group there is no server to ask, so the
  ticket is the whole authorization.

## Choosing crypto

Ed25519 via `cryptography`, already a declared dependency (`pyproject.toml`),
already used for AES-GCM in `app/services/crypto.py`. Signatures are 64 bytes
and keys are 32, which is what keeps a ticket short enough to paste.

Signing covers the payload's **exact encoded bytes**, which are then carried
verbatim in the ticket. Nothing re-serializes JSON to check a signature, so
there is no canonicalization to get wrong — the classic way these schemes
fail open.
"""

from __future__ import annotations

import base64
import json
import logging
import secrets
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

logger = logging.getLogger("worker-agent.group")

PREFIX = "nalgrp1"
TICKET_VERSION = 1

# A group id is a raw base64url public key, and base64url's alphabet includes
# "-" and "_" -- so roughly one id in thirty starts with a character that
# argparse, most shells and every chat client treat as something other than a
# value. `nalgid1.` fixes that and says what the string is at a glance.
# The ticket payload keeps the bare form: it is signed, and prefixing it there
# would change the wire format for cosmetics.
GID_PREFIX = "nalgid1"

# A ticket carrying no expiry is a permanent key to someone's GPU, handed out
# in a chat message. Default to a fortnight and make forever an explicit act.
DEFAULT_TTL = 14 * 24 * 3600
# Machines in a trusted group are not NTP-synced. Enough leeway that a laptop
# a few minutes off does not silently fail to join.
CLOCK_SKEW = 300

# What a ticket may permit. Deliberately two verbs, not a permission system:
# a group is trusted by construction, and anything finer belongs to whoever
# builds a group that is not.
CAP_SUBMIT = "submit"  # may put jobs into the group
CAP_EXECUTE = "execute"  # may take jobs out of it and run them
_KNOWN_CAPS = frozenset({CAP_SUBMIT, CAP_EXECUTE})

# Every group also carries a symmetric pre-shared key, minted with the group and
# copied into every ticket. `p2p/wire.py` salts its key derivation with it, so a
# party that does not hold it cannot read a single frame.
#
# Putting it IN the ticket is the deliberate part. The alternative -- a second
# secret distributed separately -- would mean two things to get right in a chat
# message instead of one, and a member who had the ticket but not the key would
# fail with a decryption error that looks nothing like "you were not invited".
# One credential, one failure mode: the ticket IS membership.
PSK_BYTES = 32

# Where members find each other. The point of having four is that only ONE of
# them involves NAL at all, and none of them route jobs.
#
#   lan     mDNS on the local segment. No server exists anywhere. This is the
#           studio-with-a-switch case and it is the default.
#   dht     WITHDRAWN. @dropped(2026-08-25: never implemented, and the sealed rendezvous is strictly better at the job it was for. A DHT record is a signed, world-readable entry, so an observer watches a group's members appear and disappear; the rendezvous holds ciphertext keyed by sha256(gid) and cannot attribute it. It also would not have helped reachability, which is the actual blocker -- its UDP dies on the same NATs. Still ACCEPTED on parse, because tickets the founder already signed must keep verifying; refused by `group create`.)
#   nal     A NAL-run rendezvous (iroh-dns-server). NAL learns that a node id
#           exists and roughly when; it never sees a job, a prompt, a result,
#           or who is in which group. Convenience, not control.
#   custom  Operator-supplied rendezvous and/or relay nodes -- run your own,
#           point the group at it, and NAL is out of the picture entirely.
DISCOVERY_PROFILES = ("lan", "dht", "nal", "custom")
# What `group create` will accept today. Verification never hardens
# retroactively -- a profile removed from here stays in DISCOVERY_PROFILES so
# that already-signed tickets naming it continue to verify.
OFFERED_PROFILES = ("lan", "nal", "custom")
WITHDRAWN_PROFILES = {
    "dht": (
        "never implemented, and withdrawn: use --discovery custom --node <url> "
        "for a rendezvous you run, or --discovery nal"
    )
}
DEFAULT_DISCOVERY = "lan"


class TicketError(ValueError):
    """A ticket that cannot be trusted. Never distinguishes *why* to a peer."""


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass(frozen=True)
class Discovery:
    """How members of this group find each other."""

    profile: str = DEFAULT_DISCOVERY
    # Rendezvous nodes for `custom`; ignored by `lan` and `dht`.
    nodes: tuple[str, ...] = ()
    # Relays forward encrypted traffic for peers that cannot connect directly
    # (symmetric NAT, hostile corporate network). A relay sees ciphertext and
    # node ids, never job content -- but it is still a third party, so an
    # empty list means "direct or not at all".
    relays: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.profile not in DISCOVERY_PROFILES:
            raise ValueError(
                f"unknown discovery profile {self.profile!r}; "
                f"expected one of {', '.join(DISCOVERY_PROFILES)}"
            )
        if self.profile == "custom" and not self.nodes:
            # Otherwise this silently degrades to "no discovery at all", and
            # the group simply never forms with nothing saying why.
            raise ValueError("discovery profile 'custom' requires at least one node")

    @property
    def contacts_nal(self) -> bool:
        """True if forming this group touches NAL infrastructure at all.

        Worth being able to answer directly: it is the whole question behind
        "is this really offline".
        """
        return self.profile == "nal"

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"profile": self.profile}
        if self.nodes:
            d["nodes"] = list(self.nodes)
        if self.relays:
            d["relays"] = list(self.relays)
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> Discovery:
        d = d or {}
        return cls(
            profile=d.get("profile", DEFAULT_DISCOVERY),
            nodes=tuple(d.get("nodes", ())),
            relays=tuple(d.get("relays", ())),
        )


@dataclass(frozen=True)
class Ticket:
    """A decoded, signature-checked group ticket.

    Holding one of these does NOT mean the group is trusted — see the module
    docstring. It means the bytes are self-consistent and unexpired.
    """

    gid: str
    name: str
    caps: frozenset[str]
    issued_at: int
    expires_at: int
    discovery: Discovery
    # Required, not defaulted. `verify` refuses a ticket without one, and two
    # places downstream treat a falsy nonce as a valid value rather than a
    # missing one: `GroupNode` writes it as `job.claimed_key` and reads a falsy
    # claim key as "not claimed", and `_evict_sessions` groups on it, so every
    # empty-nonce ticket would collapse into a single holder. A default here
    # would leave that invariant resting on convention while letting any other
    # construction site quietly break it.
    nonce: str
    subject: str | None = None
    # None for a ticket minted before groups had a transport. Such a ticket
    # still proves membership; it simply cannot open a channel, and
    # `GroupTransport` says exactly that rather than failing in the handshake.
    psk: bytes | None = None

    def allows(self, cap: str) -> bool:
        return cap in self.caps

    @property
    def is_bearer(self) -> bool:
        """No label saying who this was for.

        Every ticket is bearer in the sense that matters -- possession is
        membership, labelled or not, because the label is not checked. What a
        label changes is what the founder can aim at afterwards: with one,
        `revoke --subject` takes back everything issued to that name; without
        one, the only handles are the ticket's own id and a rotation cutoff.
        """
        return self.subject is None

    def seconds_remaining(self, now: int | None = None) -> int:
        return max(0, self.expires_at - int(now if now is not None else time.time()))


@dataclass
class Group:
    """A group you are the founder of — i.e. you hold the private key.

    Members do not need this class; they only ever hold a ticket string and a
    pinned `gid`.
    """

    name: str
    _key: Ed25519PrivateKey = field(repr=False)
    discovery: Discovery = field(default_factory=Discovery)
    psk: bytes = field(default=b"", repr=False)

    @classmethod
    def create(cls, name: str, discovery: Discovery | None = None) -> Group:
        return cls(
            name=name,
            _key=Ed25519PrivateKey.generate(),
            discovery=discovery or Discovery(),
            psk=secrets.token_bytes(PSK_BYTES),
        )

    @classmethod
    def from_secret(
        cls,
        name: str,
        secret: str,
        discovery: Discovery | None = None,
        psk: str | None = None,
    ) -> Group:
        """Rebuild a group from a stored founder secret (see `secret`).

        `psk` is optional so a store written before groups had a transport
        still loads. Such a group can issue tickets that prove membership but
        cannot open a channel; `psk_b64` returns "" and the CLI says so.
        """
        raw = _b64d(secret)
        if len(raw) != 32:
            raise ValueError("group secret must be 32 bytes")
        key = b""
        if psk:
            key = _b64d(psk)
            if len(key) != PSK_BYTES:
                raise ValueError(f"group pre-shared key must be {PSK_BYTES} bytes")
        return cls(
            name=name,
            _key=Ed25519PrivateKey.from_private_bytes(raw),
            discovery=discovery or Discovery(),
            psk=key,
        )

    @property
    def psk_b64(self) -> str:
        """The transport key, as stored and as carried in a ticket."""
        return _b64e(self.psk) if self.psk else ""

    @property
    def gid(self) -> str:
        """The group's identity: its public key. Safe to publish."""
        return _b64e(public_bytes(self._key.public_key()))

    @property
    def secret(self) -> str:
        """The founder secret. Whoever has this IS the group — it can mint
        tickets for anyone, forever. Store it like a private key, because it
        is one."""
        from cryptography.hazmat.primitives import serialization

        return _b64e(
            self._key.private_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PrivateFormat.Raw,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    def issue(
        self,
        *,
        caps: Iterable[str] = (CAP_SUBMIT, CAP_EXECUTE),
        ttl: int = DEFAULT_TTL,
        subject: str | None = None,
        now: int | None = None,
    ) -> str:
        """Mint a ticket.

        `subject` is a LABEL naming who the ticket is for -- "laptop-7",
        "the studio machine". Nothing verifies it and nothing checks it at
        the handshake, so it does not restrict who may use the ticket; a
        labelled ticket is still a bearer ticket. What it buys is revocation
        in one move: `revoke --subject laptop-7` takes back every ticket ever
        issued to that name, including the ones the founder has forgotten.
        """
        caps = frozenset(caps)
        unknown = caps - _KNOWN_CAPS
        if unknown:
            raise ValueError(f"unknown capabilities: {sorted(unknown)}")
        if not caps:
            raise ValueError("a ticket with no capabilities admits nobody")
        if ttl <= 0:
            raise ValueError("ttl must be positive")

        issued = int(now if now is not None else time.time())
        payload = {
            "v": TICKET_VERSION,
            "gid": self.gid,
            "name": self.name,
            "cap": sorted(caps),
            "iat": issued,
            "exp": issued + ttl,
            "dis": self.discovery.to_json(),
            # Makes two tickets issued in the same second distinguishable, so
            # a group that wants to keep a revocation list has something to
            # put on it.
            "jti": _b64e(secrets.token_bytes(9)),
        }
        if self.psk:
            payload["psk"] = _b64e(self.psk)
        if subject is not None:
            payload["sub"] = subject

        # separators: no incidental whitespace. The bytes signed here are the
        # bytes carried in the ticket -- nothing re-encodes them later.
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        sig = self._key.sign(body)
        return f"{PREFIX}.{_b64e(body)}.{_b64e(sig)}"

    def revoke(
        self,
        *,
        jti: str | None = None,
        subject: str | None = None,
        before: int | None = None,
        why: str = "",
        now: int | None = None,
    ) -> str:
        """Sign a statement taking a ticket, a member, or an era back.

        Lives here because it needs the private key, and because "who may
        revoke" has exactly the same answer as "who may issue" -- the founder,
        and nobody else. The record format and the checking live in
        `worker_agent.revocation`, imported lazily so `group.py` stays free of
        a dependency on the module that depends on it.
        """
        from worker_agent.revocation import issue_revocation

        return issue_revocation(
            self._key, self.gid, jti=jti, sub=subject, before=before, why=why, now=now
        )


def fmt_gid(gid: str) -> str:
    """The form to show a human and to accept on a command line."""
    return gid if gid.startswith(f"{GID_PREFIX}.") else f"{GID_PREFIX}.{gid}"


def parse_gid(s: str) -> str:
    """Accept either form and return the bare key. Idempotent on purpose --
    callers should never have to know which form they were handed."""
    s = s.strip()
    if s.startswith(f"{GID_PREFIX}."):
        s = s[len(GID_PREFIX) + 1 :]
    if not s:
        raise ValueError("empty group id")
    try:
        raw = _b64d(s)
    except Exception as e:
        raise ValueError(f"group id is not valid base64url: {s!r}") from e
    if len(raw) != 32:
        raise ValueError("a group id is a 32-byte Ed25519 public key")
    return s


def public_bytes(pub: Ed25519PublicKey) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def peek(ticket: str) -> dict[str, Any]:
    """Decode a ticket WITHOUT checking anything.

    For showing a user "this claims to be group X" before they decide to
    trust it. Never make an authorization decision on this — that is what
    `verify` is for, and the name is deliberately alarming.
    """
    parts = ticket.strip().split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        raise TicketError("not a NAL group ticket")
    try:
        return json.loads(_b64d(parts[1]))
    except Exception as e:
        raise TicketError("malformed ticket payload") from e


def verify(
    ticket: str,
    *,
    expected_gid: str | None = None,
    now: int | None = None,
    skew: int = CLOCK_SKEW,
) -> Ticket:
    """Check a ticket and return it, or raise `TicketError`.

    `expected_gid` is the pin from when you joined. Omitting it checks only
    that the ticket is internally consistent, which answers a much weaker
    question than callers usually think — see the module docstring.
    """
    parts = ticket.strip().split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        raise TicketError("not a NAL group ticket")

    try:
        body = _b64d(parts[1])
        sig = _b64d(parts[2])
    except Exception as e:
        raise TicketError("malformed ticket encoding") from e

    try:
        payload = json.loads(body)
    except Exception as e:
        raise TicketError("malformed ticket payload") from e
    if not isinstance(payload, dict):
        raise TicketError("malformed ticket payload")

    if payload.get("v") != TICKET_VERSION:
        raise TicketError(f"unsupported ticket version {payload.get('v')!r}")

    gid = payload.get("gid")
    if not isinstance(gid, str) or not gid:
        raise TicketError("ticket names no group")

    # Pin check BEFORE signature: a ticket for the wrong group is not a
    # cryptographic question, and checking it first keeps the failure honest.
    if expected_gid is not None:
        try:
            # Accept the prefixed display form too, so a pin copied off the
            # screen works as-is. A pin we cannot even parse is a mismatch,
            # never a pass.
            pin = parse_gid(expected_gid)
        except ValueError as e:
            raise TicketError(f"unusable group id to check against: {e}") from e
        if gid != pin:
            raise TicketError("ticket is for a different group")

    try:
        raw = _b64d(gid)
        if len(raw) != 32:
            raise ValueError("bad key length")
        Ed25519PublicKey.from_public_bytes(raw).verify(sig, body)
    except InvalidSignature as e:
        raise TicketError("ticket signature does not match its group") from e
    except Exception as e:
        raise TicketError("ticket carries an unusable group key") from e

    iat, exp = payload.get("iat"), payload.get("exp")
    if not isinstance(iat, int) or not isinstance(exp, int):
        raise TicketError("ticket has no usable validity window")
    if exp <= iat:
        raise TicketError("ticket expires before it was issued")

    ts = int(now if now is not None else time.time())
    if ts > exp + skew:
        raise TicketError("ticket has expired")
    if ts + skew < iat:
        raise TicketError("ticket is not valid yet")

    caps = payload.get("cap") or []
    if not isinstance(caps, list) or not all(isinstance(c, str) for c in caps):
        raise TicketError("ticket has a malformed capability list")
    # Unknown capabilities are dropped, not rejected: a newer founder may
    # issue a verb this build has never heard of, and refusing the whole
    # ticket would partition the group on a version skew. Dropping is safe --
    # the worst case is a member who cannot do the new thing yet.
    known = frozenset(c for c in caps if c in _KNOWN_CAPS)
    if not known:
        raise TicketError("ticket grants nothing this build understands")

    subject = payload.get("sub")
    if subject is not None and not isinstance(subject, str):
        raise TicketError("ticket has a malformed subject")

    # A ticket with no id is refused here rather than three places downstream.
    #
    # `jti` is not decoration: it is the only stable, unforgeable name a holder
    # has, and three separate mechanisms are keyed on it. An empty one verifies
    # cleanly and then misbehaves silently at each of them. `GroupNode` writes
    # it as `job.claimed_key`, and its own guard reads a falsy claim key as "not
    # claimed" — so every `progress`, `complete`, `fail` and `release` on that
    # job is refused, the render is discarded after the fact, and the claim
    # sweep re-queues it to be lost again. `revoke --jti` cannot name it.
    # `_evict_sessions` collapses every such ticket into one bucket.
    #
    # Only a ticket from a build before `jti` existed can reach this, and those
    # expire on their own within `DEFAULT_TTL`. One loud rejection at the
    # handshake is a better answer than a member that appears to work.
    jti = payload.get("jti")
    if not isinstance(jti, str) or not jti:
        raise TicketError("ticket carries no id")

    try:
        discovery = Discovery.from_json(payload.get("dis"))
    except ValueError as e:
        raise TicketError(f"ticket has unusable discovery settings: {e}") from e

    # A malformed key is a rejection, not a silently absent one: a ticket that
    # claims a transport key and carries rubbish would otherwise degrade to
    # "identity only" and fail much later, somewhere far less obvious.
    psk_raw = payload.get("psk")
    psk: bytes | None = None
    if psk_raw is not None:
        if not isinstance(psk_raw, str):
            raise TicketError("ticket has a malformed transport key")
        try:
            psk = _b64d(psk_raw)
        except Exception as e:
            raise TicketError("ticket has a malformed transport key") from e
        if len(psk) != PSK_BYTES:
            raise TicketError("ticket has a transport key of the wrong length")

    return Ticket(
        gid=gid,
        name=str(payload.get("name") or ""),
        caps=known,
        issued_at=iat,
        expires_at=exp,
        discovery=discovery,
        subject=subject,
        nonce=jti,
        psk=psk,
    )
