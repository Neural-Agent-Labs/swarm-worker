"""Keeping — and not leaking — the keys to encrypted workspaces.

The load-bearing test in this file is the first one. Everything else is
housekeeping; that one is the reason the feature is worth anything, because a
panel that forwards the whole pasted invite hands the hub the key and turns
end-to-end encryption back into at-rest encryption without changing a single
visible behaviour.
"""

from __future__ import annotations

import base64
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from worker_agent import content_crypto as cc
from worker_agent import workspace_keys

WS = uuid.UUID("9a9b3902-c513-4e5b-ace4-dba3c5fc55d6")
OTHER = uuid.UUID("11111111-2222-3333-4444-555555555555")


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A throwaway key store, so a test never reads the developer's own."""
    monkeypatch.setattr(workspace_keys, "WORKER_DIR", tmp_path)
    monkeypatch.setattr(workspace_keys, "STORE", tmp_path / "workspace_keys.json")
    return tmp_path / "workspace_keys.json"


# ------------------------------------------------------- the key never travels


def test_joining_sends_the_hub_three_segments_and_keeps_the_fourth(store, monkeypatch):
    """The whole feature in one assertion.

    The panel used to forward exactly what was pasted. For an encrypted
    workspace that string ends in the key that opens every prompt and result,
    so forwarding it would give the hub the one value it must never hold — and
    nothing about the worker's behaviour would look any different.
    """
    from worker_gui import server

    sent: dict = {}

    def fake_hub(method, path, payload=None):
        sent["payload"] = payload
        return {"ok": True, "data": {"workspace_id": str(WS), "name": "studio"}}

    monkeypatch.setattr(server, "_hub_call", fake_hub)
    client = TestClient(server.app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        "/api/workspaces/join", json={"invite": f"nn1.{WS.hex}.redeemhalf.thesecretkey"}
    )

    assert resp.status_code == 200
    assert sent["payload"] == {"invite": f"nn1.{WS.hex}.redeemhalf"}
    assert "thesecretkey" not in json.dumps(sent["payload"])
    # ...and it was not merely dropped on the floor:
    assert workspace_keys.all_keys()


def test_the_stored_key_cannot_be_pasted_back_into_a_join(store):
    """Only the derived PSK is kept. A stolen store opens that workspace's
    traffic — it was always going to — but it cannot be replayed as an invite
    to impersonate a member joining."""
    workspace_keys.remember(WS, "thesecretkey")
    on_disk = store.read_text(encoding="utf-8")
    assert "thesecretkey" not in on_disk


def test_an_ordinary_invite_still_joins_and_stores_nothing(store, monkeypatch):
    """Unencrypted workspaces, and every invite minted before this existed."""
    from worker_gui import server

    monkeypatch.setattr(
        server, "_hub_call",
        lambda m, p, b=None: {"ok": True, "data": {"workspace_id": str(WS), "name": "open"}},
    )
    client = TestClient(server.app, base_url="http://127.0.0.1:8765")
    assert client.post("/api/workspaces/join", json={"invite": f"nn1.{WS.hex}.code"}).status_code == 200
    assert workspace_keys.all_keys() == {}


def test_a_rejected_join_stores_no_key(store, monkeypatch):
    """Holding a key for a workspace we were refused entry to is pointless, and
    it would show up in the panel as a group this worker is in."""
    from worker_gui import server

    monkeypatch.setattr(
        server, "_hub_call", lambda m, p, b=None: {"ok": False, "error": "Malformed invite"}
    )
    client = TestClient(server.app, base_url="http://127.0.0.1:8765")
    client.post("/api/workspaces/join", json={"invite": f"nn1.{WS.hex}.code.key"})
    assert workspace_keys.all_keys() == {}


# ------------------------------------------------------------------- the store


def test_a_stored_key_opens_what_was_sealed_with_it(store):
    kid = workspace_keys.remember(WS, "thesecretkey")
    psk = cc.derive_psk("thesecretkey", WS)
    sealed = cc.seal_params({"prompt": "секрет"}, psk)
    assert workspace_keys.all_keys()[kid] == psk
    assert cc.open_params(sealed, workspace_keys.all_keys()) == {"prompt": "секрет"}


def test_rejoining_with_the_same_invite_does_not_pile_up_entries(store):
    workspace_keys.remember(WS, "same")
    workspace_keys.remember(WS, "same")
    assert len(workspace_keys.all_keys()) == 1


def test_a_rotation_keeps_the_old_key_too(store):
    """Jobs queued under the previous invite are still in the queue. Dropping
    the old key would fail every one of them at the moment of rotation."""
    old = workspace_keys.remember(WS, "old-invite")
    new = workspace_keys.remember(WS, "new-invite")
    held = workspace_keys.all_keys()
    assert old in held and new in held


def test_sealing_a_result_uses_the_current_key(store):
    """Opening follows the envelope; sealing has to choose, and after a
    rotation the right choice is the newest."""
    workspace_keys.remember(WS, "old-invite")
    new = workspace_keys.remember(WS, "new-invite")
    assert workspace_keys.key_for(WS)[0] == new


def test_leaving_drops_only_that_workspaces_key(store):
    workspace_keys.remember(WS, "one")
    kept = workspace_keys.remember(OTHER, "two")
    assert workspace_keys.forget(WS) == 1
    assert list(workspace_keys.all_keys()) == [kept]


def test_leaving_a_workspace_we_hold_no_key_for_is_not_an_error(store):
    assert workspace_keys.forget(OTHER) == 0


def test_no_store_at_all_is_the_normal_case(store):
    """A worker serving only the public pool never has one, and nothing in the
    job path may treat that as a failure."""
    assert not store.exists()
    assert workspace_keys.all_keys() == {}
    assert workspace_keys.key_for(WS) is None


def test_a_corrupt_entry_is_skipped_rather_than_taking_the_others_down(store):
    good = workspace_keys.remember(WS, "fine")
    data = json.loads(store.read_text(encoding="utf-8"))
    data["deadbeefdeadbeef"] = {"workspace_id": str(OTHER), "psk": "!!not base64!!"}
    store.write_text(json.dumps(data), encoding="utf-8")
    held = workspace_keys.all_keys()
    assert good in held
    assert "deadbeefdeadbeef" not in held


def test_a_truncated_store_does_not_crash_the_worker(store):
    store.write_text("{not json", encoding="utf-8")
    assert workspace_keys.all_keys() == {}


def test_the_psk_is_stored_as_base64_of_32_bytes(store):
    kid = workspace_keys.remember(WS, "k")
    entry = json.loads(store.read_text(encoding="utf-8"))[kid]
    assert len(base64.b64decode(entry["psk"])) == 32
    assert entry["workspace_id"] == str(WS)


def test_an_unconfirmed_acl_does_not_fail_the_join(store, monkeypatch, caplog):
    """The one caller that REFUSES on `restrict`'s answer, against the answer
    that means "nothing is known to be wrong".

    `remember` raises rather than store a content key it believes is
    world-readable. That is right, and it is the reason `write_secret_json`
    reports at all. But `restrict` used to return `False` both for "the ACL is
    wrong" and for "the ACL was set and could not be read back" -- and the
    second is an ordinary event on Windows: a backup agent, an AV scanner, or
    the panel/worker-child read-modify-write this codebase documents, holding
    the file open for the millisecond of the read-back.

    So a worker joining an encrypted workspace whose key WAS correctly
    protected got an `OSError` saying it "could not store the content key with
    owner-only permissions" and was "refusing to leave a workspace key readable
    by other users". On that path the key was stored, it was owner-only, and
    nothing was refused: all three clauses false, on the security-critical path,
    which is the exact defect class this work keeps re-finding.
    """
    monkeypatch.setattr(workspace_keys, "write_secret_json", lambda *a, **k: None)

    with caplog.at_level("WARNING", logger="worker_agent.workspace_keys"):
        kid = workspace_keys.remember(WS, "an-invite")

    assert kid, "a join failed on an ACL nothing established was wrong"
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "could not read it back" in said, said


def test_an_acl_that_really_failed_still_refuses(store, monkeypatch):
    """The half that must not have been disabled by the fix above.

    A definite `False` means the file is on disk and readable by every login on
    the machine. That is the whole threat model undone, and it is worth failing
    the join over.
    """
    monkeypatch.setattr(workspace_keys, "write_secret_json", lambda *a, **k: False)

    with pytest.raises(OSError) as exc:
        workspace_keys.remember(WS, "an-invite")

    message = str(exc.value)
    # And it must not claim to have refused something it did not. `_save` has
    # already returned by this point: the key IS on disk. Telling an operator
    # the write was refused sends them away from the file they need to delete.
    assert "refusing" not in message.lower(), message
    assert "stored" in message.lower(), message
