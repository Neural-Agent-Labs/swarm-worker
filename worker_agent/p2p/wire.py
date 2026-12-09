"""The encrypted channel between two members of a group.

## Why there is a handshake at all

A group ticket is a bearer credential. If members talked plain HTTP on the LAN,
the first request anyone sent would carry that ticket in cleartext past every
other machine on the switch, and whoever read it would be a member forever — a
bearer ticket cannot be revoked without rotating the whole group. So the ticket
is never sent in a form that is useful to a listener, and job content is never
sent in the clear.

## The construction

Each group has a 32-byte pre-shared key, minted with the group and carried in
every ticket (`group.py`, payload field `psk`). Holding the ticket and holding
the PSK are therefore the same fact, which is the point: the ticket *is*
membership, and there is no second secret to distribute.

A session is established as:

    client -> server   {v, epk_c, n_c, sealed}
    server -> client   {sid, epk_s, n_s, confirm}

where `sealed` is `{gid, ticket}` under a key derived from the PSK alone, and
`confirm` carries the server's own ticket, and

    k_hello = HKDF-SHA256(ikm=psk, info="nal-group-hello-v1", len=32)
    sealed  = AES-256-GCM(k_hello, nonce=n_c[:12], aad=epk_c || n_c)

    dh  = X25519(esk, epk_peer)                     -- ephemeral on BOTH sides
    okm = HKDF-SHA256(ikm=dh, salt=psk,
                      info="nal-group-session-v1" || n_c || n_s, len=64)
    k_c2s, k_s2c = okm[:32], okm[32:]

The sealed hello is not decoration. Version 1 of this handshake put `ticket`
in the plaintext body, and a ticket *contains the PSK* — so the opening
message of every session handed the entire group to any passive listener on
the switch, permanently and undetectably, which is the exact attack the first
paragraph above says the handshake exists to prevent. Sealing it costs one
extra HKDF and no round trip, and it also keeps `gid` off the wire, which is
what allows a group to run through a relay that cannot attribute the traffic
it carries.

`k_hello` has no forward secrecy, and does not need any: what it protects is
a credential that an attacker who later learns the PSK already holds. Its only
job is to keep the PSK from being readable *before* anybody has it.

Version 1 is refused rather than accepted for a release. Accepting it would
hand a downgrade attack the whole group, and there is no installed base whose
sessions the leniency would save.

Two properties fall out of the session keys, and they are why this shape
rather than "encrypt with the PSK":

* **Mutual authentication.** The PSK is the HKDF salt, so a party without it
  derives different keys and cannot read a single frame. The server proves it
  first, with `confirm`; the client proves it with its first real request.
* **Forward secrecy.** Both DH keys are ephemeral, so traffic captured today
  stays unreadable even if the PSK — or a ticket carrying it — leaks later.
  That matters precisely because tickets get pasted into chat clients.

The server also checks the ticket signature against its own pinned `gid`. In
the normal case that is redundant against the PSK check, and it is deliberate:
it gives an attributable rejection ("expired ticket") instead of an opaque
decryption failure, and it is the only thing that enforces expiry and
capabilities at all.

## Frames

Every frame is AES-256-GCM. The nonce is a 64-bit counter, never repeated under
one key, and the two directions use different keys — so their counters are free
to overlap. The AAD binds session id, direction and counter, which makes a
frame useless if replayed into another session, the other direction, or another
position in the same stream.

A reply reuses its request's counter under the other direction's key. That
binds response to request for free: a server cannot answer request 7 with the
answer it prepared for request 6.

## What this is not

Not TLS and not Noise. It is a PSK-salted ephemeral-ephemeral DH feeding one
AEAD — small enough to read in a sitting, which is why it was chosen over a
larger hand-rolled protocol and over plaintext. It has no certificate story and
no post-compromise recovery: rotating the group is the recovery story, and that
is a stated property rather than an oversight.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from worker_agent.group import Ticket, TicketError, peek, verify

HANDSHAKE_VERSION = 2
_INFO = b"nal-group-session-v1"
_HELLO_INFO = b"nal-group-hello-v1"
_CONFIRM = "nal-group-confirm"

# Counter 0 is spent on the server's confirm frame, so real traffic starts at 1
# in both directions.
_SEQ_CONFIRM = 0
_SEQ_FIRST = 1
# A session that has run 2**32 frames has been up for months. Refusing past
# that is cheaper than reasoning about a 64-bit counter wrapping.
_SEQ_MAX = 2**32


class WireError(RuntimeError):
    """A frame or handshake that cannot be trusted.

    The caller logs the detail; the peer is told only that it failed, so a
    prober cannot tell an expired ticket from a wrong group from a bad key.
    """


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _hello_key(psk: bytes) -> AESGCM:
    """The key the opening message is sealed under.

    Derived from the PSK with nothing ephemeral mixed in, because both sides
    must be able to compute it before they have exchanged anything. That makes
    it the one key in this module with no forward secrecy — see the module
    docstring for why that is the right trade for what it carries.
    """
    return AESGCM(
        HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_HELLO_INFO).derive(psk)
    )


def _derive(dh: bytes, psk: bytes, n_c: bytes, n_s: bytes) -> tuple[bytes, bytes]:
    okm = HKDF(
        algorithm=hashes.SHA256(),
        length=64,
        salt=psk,
        info=_INFO + n_c + n_s,
    ).derive(dh)
    return okm[:32], okm[32:]


class Session:
    """One key pair-of-directions, plus the counters that keep nonces unique."""

    def __init__(self, sid: str, tx_key: bytes, rx_key: bytes, *, is_client: bool):
        self.sid = sid
        self.is_client = is_client
        self._tx = AESGCM(tx_key)
        self._rx = AESGCM(rx_key)
        self._next_seq = _SEQ_FIRST
        self._seen_seq = _SEQ_CONFIRM
        # The ticket the other end presented, when it presented one. Filled in
        # by the handshake; empty on a peer that identified itself only by
        # holding the group key.
        self.peer_ticket = ""

    def _nonce(self, seq: int) -> bytes:
        return b"\x00\x00\x00\x00" + struct.pack(">Q", seq)

    def _aad(self, seq: int, *, outbound: bool) -> bytes:
        # Direction is named from the CLIENT's point of view on both ends, so
        # the two sides compute the same AAD for the same frame.
        c2s = outbound if self.is_client else not outbound
        return f"{self.sid}|{'c2s' if c2s else 's2c'}|{seq}".encode()

    def next_seq(self) -> int:
        seq = self._next_seq
        if seq >= _SEQ_MAX:
            raise WireError("session exhausted; reconnect")
        self._next_seq += 1
        return seq

    def seal(self, obj: Any, seq: int) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return _b64e(self._tx.encrypt(self._nonce(seq), raw, self._aad(seq, outbound=True)))

    def open(self, blob: str, seq: int) -> Any:
        try:
            raw = self._rx.decrypt(
                self._nonce(seq), _b64d(blob), self._aad(seq, outbound=False)
            )
        except (InvalidTag, ValueError, TypeError, base64.binascii.Error) as e:
            raise WireError("frame failed authentication") from e
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise WireError("frame decrypted to malformed JSON") from e

    def accept_seq(self, seq: Any) -> int:
        """Server side: a counter must be strictly increasing.

        Without this a listener could replay a captured `complete` frame and
        finish a job that never ran. Strictly-increasing costs one integer and
        removes the whole class. (`bool` is excluded explicitly — it is an
        `int` subclass, and `True` would otherwise pass as counter 1.)
        """
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise WireError("frame counter is not a number")
        if seq < _SEQ_FIRST or seq >= _SEQ_MAX:
            raise WireError("frame counter out of range")
        if seq <= self._seen_seq:
            raise WireError("frame counter replayed or reordered")
        self._seen_seq = seq
        return seq


# -- handshake, client side ------------------------------------------------


@dataclass
class PendingHandshake:
    esk: X25519PrivateKey
    n_c: bytes
    psk: bytes


def client_hello(ticket: str, psk: bytes) -> tuple[dict[str, Any], PendingHandshake]:
    """Build the opening message.

    Only the ephemeral public key and the nonce travel in the clear; the ticket
    and the group id go inside `sealed`. The AAD binds the sealed credential to
    this exact ephemeral key, so a recorded hello cannot be spliced onto a
    fresh one.
    """
    if len(psk) != 32:
        raise WireError("group pre-shared key must be 32 bytes")
    esk = X25519PrivateKey.generate()
    n_c = os.urandom(16)
    epk_c = esk.public_key().public_bytes_raw()
    inner = json.dumps(
        {"gid": str(peek(ticket).get("gid") or ""), "ticket": ticket},
        separators=(",", ":"),
    ).encode("utf-8")
    hello = {
        "v": HANDSHAKE_VERSION,
        "epk": _b64e(epk_c),
        "n": _b64e(n_c),
        # n_c is 16 fresh random bytes per handshake, so the 12 used as the
        # nonce repeat only on a 96-bit collision.
        "sealed": _b64e(_hello_key(psk).encrypt(n_c[:12], inner, epk_c + n_c)),
    }
    return hello, PendingHandshake(esk=esk, n_c=n_c, psk=psk)


def client_finish(reply: dict[str, Any], pending: PendingHandshake) -> Session:
    """Check the server's answer and produce a live session."""
    if not isinstance(reply, dict):
        raise WireError("server sent no handshake reply")
    sid = reply.get("sid")
    if not isinstance(sid, str) or not sid:
        raise WireError("server named no session")
    try:
        epk_s = X25519PublicKey.from_public_bytes(_b64d(str(reply["epk"])))
        n_s = _b64d(str(reply["n"]))
    except (KeyError, ValueError, TypeError) as e:
        raise WireError("server handshake reply is malformed") from e

    dh = pending.esk.exchange(epk_s)
    k_c2s, k_s2c = _derive(dh, pending.psk, pending.n_c, n_s)
    session = Session(sid, tx_key=k_c2s, rx_key=k_s2c, is_client=True)

    # Where a server that is not in the group falls over: without the PSK it
    # cannot produce a confirm we can open.
    confirm = reply.get("confirm")
    if not isinstance(confirm, str):
        raise WireError("server did not prove it holds the group key")
    opened = session.open(confirm, _SEQ_CONFIRM)
    if not isinstance(opened, dict) or opened.get("ok") != _CONFIRM:
        raise WireError("server confirm did not match")
    # The server's own ticket, sealed so it does not leak the PSK back the
    # other way. It is what lets a client refuse to hand work to a machine the
    # founder has since revoked; `peer_ticket` is empty when the peer chose not
    # to identify itself, and the caller decides what that is worth.
    session.peer_ticket = str(opened.get("ticket") or "")
    return session


# -- handshake, server side ------------------------------------------------


def server_accept(
    hello: dict[str, Any],
    *,
    expected_gid: str,
    psk: bytes,
    own_ticket: str = "",
    now: int | None = None,
) -> tuple[dict[str, Any], Session, Ticket]:
    """Validate an opening message; produce the reply, a session and the ticket.

    Raises `WireError` for anything wrong. The caller answers every failure
    identically.

    `own_ticket` is this node's own ticket, returned to the client inside the
    sealed confirm. It is optional because a node can decline to identify
    itself; a client that gets nothing simply cannot check it for revocation.
    """
    if len(psk) != 32:
        raise WireError("group pre-shared key must be 32 bytes")
    if not isinstance(hello, dict) or hello.get("v") != HANDSHAKE_VERSION:
        raise WireError("unsupported handshake version")

    try:
        epk_raw = _b64d(str(hello["epk"]))
        epk_c = X25519PublicKey.from_public_bytes(epk_raw)
        n_c = _b64d(str(hello["n"]))
        sealed = _b64d(str(hello["sealed"]))
    except (KeyError, ValueError, TypeError) as e:
        raise WireError("handshake is malformed") from e
    if len(n_c) != 16:
        raise WireError("handshake is malformed")

    # Opening this proves the client holds the group key, before any DH is
    # done — so a prober that cannot open the group gets no work out of us.
    try:
        inner = json.loads(_hello_key(psk).decrypt(n_c[:12], sealed, epk_raw + n_c))
    except (InvalidTag, ValueError, TypeError, json.JSONDecodeError) as e:
        raise WireError("handshake was not sealed under this group's key") from e
    ticket_str = inner.get("ticket") if isinstance(inner, dict) else None
    if not isinstance(ticket_str, str):
        raise WireError("handshake carried no ticket")

    try:
        ticket = verify(ticket_str, expected_gid=expected_gid, now=now)
    except TicketError as e:
        raise WireError(f"ticket rejected: {e}") from e

    esk = X25519PrivateKey.generate()
    n_s = os.urandom(16)
    dh = esk.exchange(epk_c)
    k_c2s, k_s2c = _derive(dh, psk, n_c, n_s)

    sid = _b64e(os.urandom(16))
    session = Session(sid, tx_key=k_s2c, rx_key=k_c2s, is_client=False)
    reply = {
        "sid": sid,
        "epk": _b64e(esk.public_key().public_bytes_raw()),
        "n": _b64e(n_s),
        "confirm": session.seal({"ok": _CONFIRM, "ticket": own_ticket}, _SEQ_CONFIRM),
    }
    return reply, session, ticket
