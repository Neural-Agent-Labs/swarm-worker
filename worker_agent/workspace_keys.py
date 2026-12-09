"""Where this worker keeps the keys to the encrypted workspaces it has joined.

The key arrives once, in the fourth segment of an invite, and is never
retrievable from the hub — that is the whole point of it. So losing this file
means the worker can no longer open jobs from those workspaces and has to be
re-invited. It is stored the way `groups.json` stores P2P pre-shared keys: same
directory, same `write_secret_json`, same Windows ACL.

Only the derived PSK is kept, never the invite's key half. A stolen store then
opens that workspace's traffic, which it was always going to, but it cannot be
pasted back into a join call to impersonate a member.

Keys are indexed by `key_id` rather than by workspace, because a job's sealed
envelope names the key and does not always name the workspace. Rotation is
therefore free: joining again under a new invite adds a second entry, and jobs
queued under the old one keep opening until they drain.
"""

from __future__ import annotations

import base64
import json
import logging
import uuid
from pathlib import Path

from worker_agent.config import WORKER_DIR
from worker_agent.content_crypto import derive_psk, key_id
from worker_agent.secretfile import write_secret_json

logger = logging.getLogger(__name__)

STORE = WORKER_DIR / "workspace_keys.json"


def _load() -> dict:
    try:
        data = json.loads(STORE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict) -> bool | None:
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
    return write_secret_json(STORE, data)


def remember(workspace_id: uuid.UUID | str, key_half: str) -> str:
    """Derive and store the workspace key. Returns its `key_id`.

    Idempotent: rejoining the same workspace with the same invite overwrites
    one entry rather than accumulating them, while rejoining under a *rotated*
    invite adds a second, which is what lets already-queued jobs still open.
    """
    psk = derive_psk(key_half, workspace_id)
    kid = key_id(psk)
    data = _load()
    data[kid] = {
        "workspace_id": str(workspace_id),
        "psk": base64.b64encode(psk).decode("ascii"),
    }
    protected = _save(data)
    if protected is False:
        # `write_secret_json` returns whether it managed to restrict the file to
        # this user. It is not decoration: this file is the plaintext key to
        # every job in the workspace, and a world-readable copy of it on a
        # shared machine is the whole threat model undone.
        #
        # `is False`, not falsy. `None` means the ACL was SET and could not be
        # read back -- a backup agent or the panel/worker-child race holding the
        # file open for the millisecond of the read-back. Treating that as
        # "unprotected" failed the join of a workspace whose key was in fact
        # correctly protected, under a message asserting the opposite. That is
        # the same collapse-three-answers-into-two defect this round removed one
        # level down, arriving here through the value rather than the logic.
        raise OSError(
            f"stored the content key for {workspace_id} at {STORE}, but could not "
            f"restrict that file to this account — other users on this machine can "
            f"read it. Delete it and re-join once the machine can set an owner-only "
            f"ACL, or move {WORKER_DIR} somewhere only this account can reach"
        )
    if protected is None:
        # Loud, and not fatal. Refusing here would deny the join on no evidence.
        logger.warning(
            "stored the content key for %s at %s and set an owner-only ACL, but "
            "could not read it back to confirm it. Unverified rather than "
            "known-bad; if it recurs, check what else has the file open",
            workspace_id,
            STORE,
        )
    logger.info("stored content key %s for workspace %s", kid, workspace_id)
    return kid


def forget(workspace_id: uuid.UUID | str) -> int:
    """Drop every key for a workspace. Returns how many were dropped.

    Called on leaving. A worker that keeps the key of a group it has left can
    still read anything it has already been handed, which is unavoidable, but
    there is no reason for it to keep the ability.
    """
    wanted = str(workspace_id)
    data = _load()
    keep = {k: v for k, v in data.items() if v.get("workspace_id") != wanted}
    dropped = len(data) - len(keep)
    if dropped:
        _save(keep)
        logger.info("dropped %d content key(s) for workspace %s", dropped, wanted)
    return dropped


def all_keys() -> dict[str, bytes]:
    """`{key_id: psk}` for every encrypted workspace this worker has joined.

    Handed straight to `content_crypto.open_params`. Empty is the normal case:
    a worker serving only the public pool never has one, and nothing in the
    path treats that as an error.
    """
    out: dict[str, bytes] = {}
    for kid, entry in _load().items():
        try:
            out[kid] = base64.b64decode(entry["psk"])
        except (KeyError, TypeError, ValueError):
            logger.warning("workspace key %s in %s is unreadable — ignoring", kid, STORE.name)
    return out


def key_for(workspace_id: uuid.UUID | str) -> tuple[str, bytes] | None:
    """The newest key held for a workspace, for sealing a result.

    Opening picks the key the envelope names; sealing has to choose, and after
    a rotation the right choice is the current one. "Newest" is the last entry
    written, which is insertion order in the JSON object.
    """
    wanted = str(workspace_id)
    found = None
    for kid, entry in _load().items():
        if entry.get("workspace_id") == wanted:
            try:
                found = (kid, base64.b64decode(entry["psk"]))
            except (KeyError, TypeError, ValueError):
                continue
    return found


def store_path() -> Path:
    return STORE
