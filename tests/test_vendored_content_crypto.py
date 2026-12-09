"""The vendored envelope module still works.

The 24 tests that actually specify this format live with the source, in
`nal-common-team/shared/nal-content-crypto`, and CI diffs this copy against it
byte for byte — duplicating them here would just create a second thing to keep
in sync.

What is worth checking locally is narrower and different in kind: that the copy
present in *this* checkout imports and round-trips. The CI guard proves the
bytes match; this proves the bytes run, which matters because a botched vendor
(a truncated copy, a stray merge marker, a half-applied edit) fails the whole
encrypted-workspace path and everything above it in the suite would still pass.
"""

from __future__ import annotations

import uuid

from worker_agent import content_crypto as cc

WS = uuid.UUID("9a9b3902-c513-4e5b-ace4-dba3c5fc55d6")


def test_the_vendored_copy_round_trips():
    psk = cc.derive_psk("k", WS)
    original = {"prompt": "секрет", "duration_seconds": 5}
    sealed = cc.seal_params(original, psk)
    assert "секрет" not in str(sealed)
    assert cc.open_params(sealed, {cc.key_id(psk): psk}) == original


def test_the_vendored_copy_still_strips_the_key_half():
    """The one behaviour whose absence would be invisible: everything keeps
    working, and the hub quietly receives the workspace key."""
    for_hub, key = cc.split_invite(f"nn1.{WS.hex}.redeem.thekey")
    assert key == "thekey"
    assert "thekey" not in for_hub


def test_the_vendored_copy_exposes_what_the_worker_imports():
    """The agent, the panel and the key store reach for these by name. A vendor
    that dropped one would fail at the first sealed job rather than at import."""
    for name in (
        "split_invite", "derive_psk", "key_id", "seal_params", "open_params",
        "seal_text", "open_text", "envelope_key_id",
        "AAD_PARAMS", "AAD_RESULT", "CLEAR_PARAM_FIELDS", "ContentKeyUnavailable",
    ):
        assert hasattr(cc, name), f"vendored content_crypto has no {name}"
