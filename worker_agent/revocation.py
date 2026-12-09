"""Taking a ticket back, without a server to take it back from.

A ticket is a signed, offline-verifiable credential, which is what lets a group
work with no central service and is exactly why it cannot simply be deleted
somewhere. Until now the only way to un-invite a machine was to rotate the
group key, which invalidates every ticket the founder ever issued -- so nobody
did it, and a leaked ticket stayed good until it expired.

The shape of the fix follows from the constraint. A revocation is a second
signed statement from the same founder key, and a node checks incoming tickets
against the ones it holds. No server is consulted, and none can be: the only
authority in a group is the key.

Distribution is the interesting half. Revocations are **append-only and
independently verifiable**, so any two nodes can merge their lists by taking
the union and be certain of the result: nobody can forge an entry without the
founder key, and nobody can drop one, because dropping it is indistinguishable
from never having heard it -- and the node that *has* heard it still refuses
the ticket. Merging is therefore safe from any peer, including a hostile one:
the worst it can do is hand over entries you already trust, or withhold ones
you learn from the next peer instead.

What a revocation names
-----------------------
Three predicates, because there are three situations:

    jti     one ticket. The precise case: this credential leaked.
    sub     one member. A machine leaves, or is lost, and every ticket ever
            pinned to it should stop working.
    before  every ticket issued before a moment. The mass case -- what you
            reach for instead of rotating the group key, which is the thing
            this module exists to avoid.

`before` is the one that makes bearer tickets revocable at all. A bearer ticket
has no subject and its `jti` is only known to whoever holds the string, so
without a time predicate the founder would have nothing to name.

What revocation does not do
---------------------------
It stops a ticket being *accepted*. It does not take the group's pre-shared key
away from whoever already has it, because there is only one PSK and it is
minted with the group. So a revoked machine can no longer join a queue, and no
longer serve one to any member that holds the revocation (`client.py` checks
the ticket the peer presents) — but it still holds the key, and therefore can
still read traffic it is party to and derive `blob_key` for any token it sees.

Only rotating the group key takes that back, and rotating is exactly what this
module exists to let a founder avoid for the ordinary cases. For a machine that
is *hostile* rather than merely gone, rotate: revoke everything with `before`,
then re-issue. `group revoke` says so at the point of use.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from worker_agent.group import Ticket, _b64d, _b64e, parse_gid

__all__ = [
    "REV_PREFIX",
    "REV_VERSION",
    "Revocation",
    "RevocationError",
    "RevocationList",
    "issue_revocation",
]

logger = logging.getLogger("worker-agent.revocation")

REV_PREFIX = "nalrev1"
REV_VERSION = 1
# How many entries one machine will hold for one group, and how many it will
# read out of a single exchange. A real group revokes a handful of tickets in
# its lifetime; these are not budgets, they are ceilings on what a peer can
# make this machine spend.
MAX_REVOCATIONS = 4096
MAX_MERGE = 1024


class RevocationError(ValueError):
    """A revocation record that cannot be trusted."""


@dataclass(frozen=True)
class Revocation:
    """One signed statement that some ticket or member is no longer welcome."""

    gid: str
    at: int
    why: str
    jti: str | None = None
    sub: str | None = None
    before: int | None = None
    raw: str = ""

    def covers(self, ticket: Ticket) -> bool:
        if self.jti and ticket.nonce == self.jti:
            return True
        if self.sub and ticket.subject == self.sub:
            return True
        # `<` rather than `<=`: "revoke everything issued before now" must not
        # also revoke the replacement ticket the founder mints in the same
        # second, which is precisely what a rotation does next.
        return bool(self.before and ticket.issued_at < self.before)

    def describe(self) -> str:
        what = (
            f"ticket {self.jti}" if self.jti
            else f"member {self.sub}" if self.sub
            else f"everything issued before {self.before}"
        )
        return f"{what} — {self.why or 'no reason given'}"


def issue_revocation(
    key: Ed25519PrivateKey,
    gid: str,
    *,
    jti: str | None = None,
    sub: str | None = None,
    before: int | None = None,
    why: str = "",
    now: int | None = None,
) -> str:
    """Sign a revocation. Only a founder can: it takes the private key."""
    named = [x for x in (jti, sub, before) if x]
    if len(named) != 1:
        raise ValueError("a revocation names exactly one of jti, sub or before")
    payload: dict[str, Any] = {
        "v": REV_VERSION,
        "gid": gid,
        "at": int(now if now is not None else time.time()),
        "why": why,
    }
    if jti:
        payload["jti"] = jti
    if sub:
        payload["sub"] = sub
    if before:
        payload["before"] = int(before)
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return f"{REV_PREFIX}.{_b64e(body)}.{_b64e(key.sign(body))}"


def verify_revocation(record: str, *, expected_gid: str | None = None) -> Revocation:
    """Check a revocation against the group's own public key.

    Same shape as `group.verify` on purpose: a record is only ever trusted
    because the group's key signed it, never because of who handed it over.
    """
    parts = record.strip().split(".")
    if len(parts) != 3 or parts[0] != REV_PREFIX:
        raise RevocationError("not a NAL group revocation")
    try:
        body = _b64d(parts[1])
        sig = _b64d(parts[2])
        payload = json.loads(body)
    except Exception as e:
        raise RevocationError("malformed revocation") from e
    if not isinstance(payload, dict) or payload.get("v") != REV_VERSION:
        raise RevocationError("unsupported revocation version")

    gid = payload.get("gid")
    if not isinstance(gid, str) or not gid:
        raise RevocationError("revocation names no group")
    if expected_gid is not None and gid != parse_gid(expected_gid):
        raise RevocationError("revocation is for a different group")

    try:
        raw = _b64d(gid)
        if len(raw) != 32:
            raise ValueError("bad key length")
        Ed25519PublicKey.from_public_bytes(raw).verify(sig, body)
    except InvalidSignature as e:
        raise RevocationError("revocation signature does not match its group") from e
    except Exception as e:
        raise RevocationError("revocation carries an unusable group key") from e

    jti, sub, before = payload.get("jti"), payload.get("sub"), payload.get("before")
    if len([x for x in (jti, sub, before) if x is not None]) != 1:
        raise RevocationError("a revocation must name exactly one thing")
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before <= 0):
        raise RevocationError("a revocation's `before` must be a positive timestamp")
    return Revocation(
        gid=gid,
        at=int(payload.get("at") or 0),
        why=str(payload.get("why") or ""),
        jti=str(jti) if jti is not None else None,
        sub=str(sub) if sub is not None else None,
        before=int(before) if before is not None else None,
        # Re-encoded from the decoded bytes rather than kept as received, and
        # that is a security property, not tidiness. `_b64d` ignores characters
        # outside the alphabet and a 64-byte signature has 4 unused bits in its
        # last character, so one genuine revocation has unboundedly many
        # spellings that all verify. Stored as received, they would all be
        # distinct entries in a list that is merged from peers, forwarded to
        # peers, and written to the file holding the founder key -- an
        # amplification anyone holding a single public record could drive.
        # Canonicalising here makes the identity of a record its content.
        raw=f"{REV_PREFIX}.{_b64e(body)}.{_b64e(sig)}",
    )


class RevocationList:
    """The revocations one machine currently knows about, for one group.

    Deliberately not a set of trusted *sources* -- there is no such thing here.
    Every entry is verified on the way in, so the list is exactly as
    trustworthy whether it was typed by the founder, read off disk, or handed
    over by a peer nobody has any reason to believe.
    """

    def __init__(self, gid: str, records: list[str] | None = None) -> None:
        self.gid = parse_gid(gid)
        self._by_raw: dict[str, Revocation] = {}
        for rec in records or []:
            # Junk on disk or from a peer is dropped, not fatal: refusing to
            # start because one entry rotted would take a working node down
            # over the safest possible failure.
            try:
                self.add(rec)
            except RevocationError:
                continue

    def add(self, record: str) -> Revocation:
        rev = verify_revocation(record, expected_gid=self.gid)
        self._by_raw[rev.raw] = rev
        return rev

    def merge(self, records: list[str]) -> int:
        """Take what a peer knows. Returns how many entries were new.

        Two caps, both against the same shape of abuse: every entry costs one
        Ed25519 verification, done synchronously in whatever is handling the
        request, and every accepted entry is then forwarded to every other peer
        and written to disk. A peer that sends a million strings should cost us
        a bounded amount of work and nothing permanent.
        """
        before = len(self._by_raw)
        for rec in records[:MAX_MERGE]:
            if len(self._by_raw) >= MAX_REVOCATIONS:
                logger.warning(
                    "Revocation list is at its %d-entry ceiling; ignoring the rest",
                    MAX_REVOCATIONS,
                )
                break
            try:
                self.add(rec)
            except RevocationError:
                continue
        if len(records) > MAX_MERGE:
            logger.warning(
                "A peer offered %d revocations; only the first %d were read",
                len(records),
                MAX_MERGE,
            )
        return len(self._by_raw) - before

    def check(self, ticket: Ticket) -> Revocation | None:
        """The revocation covering this ticket, if any."""
        for rev in self._by_raw.values():
            if rev.covers(ticket):
                return rev
        return None

    def records(self) -> list[str]:
        """The wire and on-disk form: the signed strings, sorted for stability."""
        return sorted(self._by_raw)

    def all(self) -> list[Revocation]:
        return sorted(self._by_raw.values(), key=lambda r: r.at)

    def __len__(self) -> int:
        return len(self._by_raw)

    def __bool__(self) -> bool:
        return bool(self._by_raw)
