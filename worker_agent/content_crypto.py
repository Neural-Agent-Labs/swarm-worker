"""Content the hub routes but cannot read.

The at-rest encryption in nal-net protects a *copy* of the database. It does
not protect anything from the hub itself, which holds the key. This module is
the other half: a workspace's content is sealed under a key the hub never sees,
so it can queue a job, meter it and bill it while the prompt and the result
stay closed to it.

Where the key comes from
------------------------
It comes from the invite, and nowhere else. `WorkspaceInvite` in nal-net was
already built to store only `sha256(code)` -- "a database leak does not hand
out group membership" -- so the invite string is already a channel that runs
past the hub rather than through it. This extends it by one segment:

    nn1.<workspace_hex>.<redeem>          what exists today
    nn1.<workspace_hex>.<redeem>.<key>    what the owner hands out

`<redeem>` is the hub's, generated and hashed by it exactly as now. `<key>` is
minted by the owner's client, appended locally, and **never sent anywhere**:
`split_invite` strips it before the redemption call. Every holder of the invite
derives the same PSK, so no exchange, no per-worker sealing, and no requirement
that the owner be online when a worker joins.

The consequence is deliberate and worth saying out loud: **anyone holding the
invite can read everything in that workspace.** That is what a workspace is,
and it is the same position `p2p/blobcrypt.py` takes for groups -- inside a
trusted group there is nothing to hide from each other. What is bought is
secrecy from everyone *outside* it, the hub included.

Why some fields stay in the clear
---------------------------------
The hub has to keep billing honest. `_sanitize_output_metrics` clamps what a
worker claims against what the consumer authorised, and it derives those bounds
from numbers in `params` -- durations, image counts, megapixels, frames,
tokens. Seal those and the clamp falls back to a loose ceiling, which is a
fraud control turned off in exchange for hiding an integer nobody cares about.

So the split is by allow-list, and it is inverted on purpose: everything is
sealed *except* the named clear fields. A new content field then gets sealed by
default -- which is the property worth having, because the other direction
leaks prompts.

Be clear about what that costs, though: a new *billing* field added in nal-net
and not added here gets sealed too, `_authorized_metric_bound` returns None,
and the clamp drops to `_MAX_METRIC`'s loose ceiling. nal-net logs that
fallback (it did not, until this was written down), so it is visible in the
worker-claim logs rather than only in a bill -- but nothing fails, and no test
across the two repositories catches it. Re-read that function when you touch
CLEAR_PARAM_FIELDS.

Conventions are borrowed rather than invented: one PSK, a distinct HKDF `info`
per use, AES-256-GCM with the field bound into the AAD -- the same shape as
`p2p/rendezvous._seal_key` and `p2p/blobcrypt.blob_key`.

This file is vendored byte-for-byte into the NAL Worker
(`wan2gp/worker_agent/content_crypto.py`), whose CI downloads it and fails on
any difference. Edit it HERE. A change made in the worker's copy will be
reverted by the next sync and will have broken its pipeline in the meantime.

Why this is its own package
---------------------------
Both ends of an encrypted workspace run this code: the client that seals a job
and the worker that opens it. Two implementations of an envelope format is two
chances to disagree about a byte, and the disagreement shows up as "decryption
failed" on a machine that is not the one with the bug.

It could not live in `nal-sdk-base` or `nal-contracts`. Both require Python >=
3.13 and the portable worker ships CPython 3.11 -- and more to the point,
nal-sdk-base pulls fastapi, uvicorn, sqlalchemy, asyncpg and pulsar, none of
which belong in a desktop package. So: one dependency, `cryptography`, a floor
of 3.10, and nothing here imports anything of NAL's.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import secrets
import uuid
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

logger = logging.getLogger(__name__)

__all__ = [
    "AAD_PARAMS",
    "mint_key_half",
    "AAD_RESULT",
    "CLEAR_PARAM_FIELDS",
    "ENVELOPE_PREFIX",
    "ContentKeyUnavailable",
    "derive_psk",
    "key_id",
    "open_params",
    "open_params_with_key",
    "envelope_key_id",
    "open_text",
    "seal_params",
    "seal_text",
    "split_invite",
]

# Must match `_INVITE_PREFIX` in nal-net's workspace_service. It is "nn1",
# not anything more descriptive, and getting it wrong is silent: split_invite
# simply reports "no key half" and the workspace quietly stays unencrypted.
INVITE_PREFIX = "nn1"
ENVELOPE_PREFIX = "wsenc:v1:"

_PSK_INFO = b"nal-workspace-psk-v1"
_TEXT_INFO = b"nal-workspace-content-v1"
_ID_INFO = b"nal-workspace-keyid-v1"
_NONCE = 12

# Binds an envelope to the field it belongs in. Without a distinct value per
# field, a sealed result could be pasted into `params` and would open cleanly --
# the same defect the hub-side at-rest code guards against with its own AAD.
AAD_PARAMS = b"nal-net:workspace:params"
AAD_RESULT = b"nal-net:workspace:result_text"

# Everything else in `params` is sealed. See the module docstring for why the
# list is of what stays open rather than of what gets closed.
#
# Mirrors `_authorized_metric_bound` in nal-net (src/api/jobs.py). This is a
# COPY, and nothing enforces it: the test beside it asserts against a literal
# in this same repository, so a metric name ADDED in nal-net leaves it green.
# It catches a deletion from here and nothing else. A name that drifts out of
# that function and this list gets sealed, nal-net's clamp silently falls back
# to its loose ceiling (jobs.py:289-293 -- no log, no error), and the first
# sign is a bill. Re-read that function when you touch this.
CLEAR_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "duration_seconds",
        "duration_secs",
        "duration",
        "num_images",
        "n",
        "image_count",
        "megapixels",
        "frame_count",
        "input_tokens",
        "max_tokens",
        # gpu.decide: how many questions a sealed typed-decision call asks.
        # The questions themselves are content and get sealed, so this count
        # is the only thing the hub can bill `decision` on; sealed, the hub
        # falls back to billing ONE decision per call (nal-net
        # `jobs._decisions_authorized`), clamped to 256.
        "decisions",
        # token_out cap. `max_tokens` is the OpenAI spelling; `num_predict` is
        # Ollama's, which is where every chat client actually puts it. Sealing
        # it let nal-net's token_out clamp fall back to its loose 32000 ceiling
        # on an encrypted workspace -> overbill (security-audit 2026-10-11). A
        # numeric cap, not content, so it is safe to keep in the clear half.
        "num_predict",
        # Routing, not content: the hub keys its queues on these.
        "model",
        "width",
        "height",
        "steps",
        "seed",
    }
)


class ContentKeyUnavailable(RuntimeError):
    """A sealed value was read without the key that opens it."""


def mint_key_half() -> str:
    """A fresh key half for a new encrypted workspace.

    Exists because the alternative was an operator typing one. `derive_psk`
    runs HKDF, which has no work factor and is the right primitive only for a
    high-entropy input; a memorable passphrase there is brute-forceable offline
    against `key_id` alone, which travels in the clear on every envelope and
    needs no ciphertext to attack. 32 bytes removes the question.
    """
    return secrets.token_urlsafe(32)


def split_invite(raw: str) -> tuple[str, str | None]:
    """`(what the hub may see, the key half)`.

    The whole point of the four-segment form is that the fourth never reaches
    the server, so splitting is the caller's first act on a pasted invite and
    the hub is handed the three-segment string it already understands.

    A three-segment invite -- one minted before this existed, or for a
    workspace that is not encrypted -- returns `(raw, None)`, which is how a
    caller distinguishes "no encryption here" from "key withheld".
    """
    parts = (raw or "").strip().split(".")
    if len(parts) == 4 and parts[0] == INVITE_PREFIX and parts[3]:
        return ".".join(parts[:3]), parts[3]
    return (raw or "").strip(), None


def derive_psk(key_half: str, workspace_id: uuid.UUID | str) -> bytes:
    """The workspace key, from the invite's key half.

    Salted with the workspace id so the same key half pasted against a
    different workspace derives a different secret, and a key lifted from one
    invite cannot be replayed into another workspace's traffic.
    """
    if not key_half:
        raise ContentKeyUnavailable("this invite carries no key half")
    wsid = workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=wsid.bytes,
        info=_PSK_INFO,
    ).derive(key_half.encode("utf-8"))


def key_id(psk: bytes) -> str:
    """A short public name for a key, safe to store beside the ciphertext.

    Rotation mints a new invite and therefore a new PSK, while jobs sealed
    under the old one stay in the table. Without a name on each envelope a
    worker holding two generations has to try both and cannot tell a rotated
    key from a corrupted payload. Derived through HKDF rather than hashed
    directly so it reveals nothing usable about the PSK.
    """
    return HKDF(algorithm=hashes.SHA256(), length=8, salt=None, info=_ID_INFO).derive(psk).hex()


def _content_key(psk: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_TEXT_INFO).derive(psk)


def seal_text(plaintext: str, psk: bytes, aad: bytes) -> str:
    """`wsenc:v1:<key_id>:<base64url(nonce||ciphertext)>`.

    The key id sits outside the ciphertext on purpose: the hub reads it to
    route and to report, and learns nothing from it.
    """
    nonce = os.urandom(_NONCE)
    blob = AESGCM(_content_key(psk)).encrypt(nonce, plaintext.encode("utf-8"), aad)
    body = base64.urlsafe_b64encode(nonce + blob).decode("ascii")
    return f"{ENVELOPE_PREFIX}{key_id(psk)}:{body}"


def envelope_key_id(value: str) -> str | None:
    """Which key seals this value, without holding any key. `None` if it is not
    an envelope at all — which is the normal answer for an unencrypted
    workspace, and not an error."""
    if not isinstance(value, str) or not value.startswith(ENVELOPE_PREFIX):
        return None
    rest = value[len(ENVELOPE_PREFIX) :]
    name, _, body = rest.partition(":")
    return name if body else None


def open_text(value: str, keys: dict[str, bytes], aad: bytes) -> str:
    """Open an envelope with whichever of `keys` sealed it.

    `keys` is `{key_id: psk}` so a worker that has joined the same workspace
    twice, or held a key across a rotation, opens both generations without
    guessing. A value that is not an envelope is returned untouched: an
    unencrypted workspace is a legitimate configuration, not a failure.

    `aad` must be the one it was sealed with. Passing the wrong field's AAD
    fails exactly like a wrong key, which is the point of having them.
    """
    name = envelope_key_id(value)
    if name is None:
        if isinstance(value, str) and value.startswith(ENVELOPE_PREFIX):
            # It announced itself as an envelope and then failed to be one.
            # Returning it verbatim -- which is what "not an envelope" means
            # everywhere else here -- would hand a truncated ciphertext to the
            # caller as though it were the content, and nothing downstream
            # could tell the difference.
            raise ContentKeyUnavailable("this value claims to be sealed but is malformed")
        return value
    psk = keys.get(name)
    if psk is None:
        raise ContentKeyUnavailable(
            f"this content is sealed under workspace key {name}, which this "
            f"worker does not hold — rejoin the workspace with a current invite"
        )
    body = value[len(ENVELOPE_PREFIX) + len(name) + 1 :]
    try:
        # The decode belongs inside: a body that is not base64 raises
        # binascii.Error, which escaped as itself and was caught by nobody. On
        # the worker that meant the claim was neither completed nor handed
        # back, so a single malformed envelope stalled a job until a watchdog
        # reclaimed it -- a cheap and repeatable way to tie up a fleet.
        blob = base64.urlsafe_b64decode(body.encode("ascii"))
        opened = AESGCM(_content_key(psk)).decrypt(blob[:_NONCE], blob[_NONCE:], aad)
        return opened.decode("utf-8")
    except (binascii.Error, UnicodeError, ValueError) as exc:
        raise ContentKeyUnavailable(f"this value is not a readable envelope: {exc}") from exc
    except InvalidTag as exc:
        raise ContentKeyUnavailable(
            f"workspace key {name} did not open this content — it was sealed "
            f"for a different field, or the payload was altered"
        ) from exc


def seal_params(params: dict[str, Any], psk: bytes) -> dict[str, Any]:
    """Params with the content sealed and the billing numbers left readable.

    The sealed half travels as one envelope rather than field by field, so the
    hub cannot see *which* fields were supplied, nor how many, nor how long any
    of them was — a per-field scheme leaks a surprising amount of shape.
    """
    clear = {k: v for k, v in params.items() if k in CLEAR_PARAM_FIELDS}
    sealed = {k: v for k, v in params.items() if k not in CLEAR_PARAM_FIELDS}
    if not sealed:
        return clear
    clear["sealed"] = seal_text(json.dumps(sealed, sort_keys=True), psk, AAD_PARAMS)
    return clear


def open_params(params: dict[str, Any], keys: dict[str, bytes]) -> dict[str, Any]:
    """The inverse. Params with no `sealed` key pass through unchanged."""
    return open_params_with_key(params, keys)[0]


def open_params_with_key(
    params: dict[str, Any], keys: dict[str, bytes]
) -> tuple[dict[str, Any], str | None]:
    """`(params, the key_id that opened them)`, or `(params, None)` if unsealed.

    The caller needs the second half to answer under the same key it was asked
    under. Deriving that from anything else -- a routing label, a workspace
    field -- means asking the party the envelope exists to exclude.
    """
    if not isinstance(params, dict) or "sealed" not in params:
        return params, None

    key_used = envelope_key_id(params["sealed"])
    opened = json.loads(open_text(params["sealed"], keys, AAD_PARAMS))
    if not isinstance(opened, dict):
        raise ContentKeyUnavailable("a sealed params envelope did not contain an object")

    # Only the fields the seal side deliberately left readable may override the
    # sealed ones. Letting *any* cleartext key win made this an unauthenticated
    # override channel: whoever could write the job could pair a victim's
    # untouched envelope with a `prompt` of their own, and the worker would run
    # theirs while the envelope still looked perfectly intact.
    #
    # The billing numbers still win, which is the reason this direction exists
    # at all -- they are what the hub metered, and a sealed copy disagreeing
    # with them would let a client bill for one job and run another.
    override = {k: v for k, v in params.items() if k != "sealed" and k in CLEAR_PARAM_FIELDS}
    ignored = [k for k in params if k != "sealed" and k not in CLEAR_PARAM_FIELDS]
    if ignored:
        logger.warning(
            "ignoring cleartext field(s) %s alongside a sealed envelope: only %s "
            "may be sent in the clear",
            sorted(ignored),
            "billing fields",
        )
    return {**opened, **override}, key_used
