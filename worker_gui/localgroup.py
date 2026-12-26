"""Panel API for offline groups — the part that makes them a product.

## Why this file exists

Everything a group needs existed as a CLI, and the packaged product's entry
point is not a CLI. A community user unzips the package, double-clicks
`Launch_SWARM_Worker.bat`, and gets a browser panel: they will never type
`python -m worker_agent group join`. Without this router the whole feature was
unreachable by exactly the people it was built for.

## A naming trap, deliberately not inherited

`server.py` already calls the hub's **workspaces** "trusted groups"
(`/api/workspaces`). They are a different thing from these: a workspace lives
in nal-net, needs an account, and bills. What this router exposes needs no
account, contacts no NAL service, and settles nothing. Two different ideas
under one word is how the map's name-traps table gets another row, so the
routes here are `/api/localgroup/*` and the UI calls them **local groups** —
never "trusted groups", however tempting the symmetry.

## Several groups, and the two halves that scale differently

A machine can belong to any number of groups, and the two things it does with
them do not have the same shape:

* **Executing** spans all of them at once. `__main__._build_transport` gives
  the worker loop one `GroupTransport` per membership behind a
  `MultiTransport`, tier 0, sharing fairly, with the hub last. Nothing in this
  file is involved — the panel spawns the worker, it does not run it.
* **Holding a queue** is one group per port, and deliberately so:
  `GroupNode._restore` discards a queue file belonging to another group, the
  blob directory is per node, and merging two groups' queues into one process
  would create a cross-group leak surface for no gain.

So `_held` is a dict keyed by gid, each entry owning its own node, beacon,
port and error. Serving two groups from one machine is two nodes on two ports,
which is what the model already said and what the panel now lets you do.

The singular version of this file had a worse bug than a missing feature:
`leave` took no argument and emptied `membership` wholesale, so a user in two
groups who left one lost both, including the ticket they could not re-mint.

## The queue runs in this process

Serving is an asyncio task inside the panel rather than a spawned child,
because `_spawn` deliberately allows only one child at a time and a studio
machine usually wants to *both* hold the queue and run work. As a task it
shares the panel's event loop and dies with it, which is the right lifetime:
a node outliving its panel would only be a way to lose jobs less visibly.

## Firewall

`ensure_rules` is called when serving starts, and its result is reported rather
than assumed. On the two machines this was measured on, the host firewall was
the *entire* reason groups worked locally and not across a LAN — so a panel
that silently fails to open a port would reproduce precisely the bug this whole
pass was about.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("worker-gui.localgroup")

router = APIRouter(prefix="/api/localgroup")

DEFAULT_PORT = 47900
# One machine holding three groups' queues is already unusual; the cap exists
# so a scripted caller cannot walk the port range by looping /serve.
MAX_HELD = 8
# What `secrets.token_urlsafe(32)` produces, and nothing else. The same
# expression `group_cli` uses, for the same reason: a stored result URL is
# reflected into an outbound request, so its last path segment is checked
# rather than trusted.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,128}")


@dataclass
class _Held:
    """One group whose queue this machine is holding."""

    gid: str
    name: str
    port: int
    node: Any = None
    beacon: Any = None
    task: asyncio.Task | None = None
    error: str = ""
    tunnels: list[Any] = field(default_factory=list)

    @property
    def live(self) -> bool:
        return self.task is not None and not self.task.done()


# Keyed by gid, not by name: two groups may legitimately share a name, and the
# gid is the only thing that cannot collide.
_held: dict[str, _Held] = {}


class JoinBody(BaseModel):
    ticket: str
    gid: str | None = None
    peer: str | None = None


class CreateBody(BaseModel):
    name: str
    # How members find each other. The panel hardcoded "lan", which meant the
    # rendezvous and relay stack -- the entire answer to "my machines are in
    # two different buildings" -- was reachable only from the command line,
    # while the panel is the only interface the product ships to a user.
    discovery: str = "lan"
    nodes: list[str] = []
    relays: list[str] = []


class ServeBody(BaseModel):
    on: bool = True
    # 0 means "pick one". Anything else has to be a port a process may bind:
    # unchecked, a nonsense number was stored as this group's port before the
    # bind was attempted, and everything downstream believed it -- the doctor
    # reported on it, and pressing "Open the firewall" raised a consent dialog
    # to make a rule that could not exist.
    port: int = Field(default=0, ge=0, le=65535)
    gid: str | None = None


class InviteBody(BaseModel):
    days: int = 14
    execute_only: bool = False
    gid: str | None = None
    # Who it is for. A label, not a credential: it does not restrict use, it
    # gives the founder something to aim a revocation at later, and it makes
    # the list of sent invites mean something to a human.
    subject: str = ""


class GroupBody(BaseModel):
    gid: str | None = None
    # Only meaningful to /firewall: ask Windows for permission rather than
    # printing a command to paste. Requires a second, deliberate press.
    elevate: bool = False


class RevokeBody(BaseModel):
    gid: str | None = None
    jti: str | None = None
    subject: str | None = None
    # The mass case. Named the long way on purpose: it invalidates every
    # ticket this group ever issued, including the one this machine is a
    # member on, and a short flag makes that too easy to press.
    everything_before_now: bool = False
    why: str = ""


class PreferBody(BaseModel):
    gid: str
    priority: int = 0


class SubmitBody(BaseModel):
    model: str
    prompt: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    gid: str | None = None


class JobBody(BaseModel):
    job_id: str
    gid: str | None = None


def _store() -> dict[str, Any]:
    from worker_agent.group_cli import _load

    return _load()


def _pick(records: list[dict[str, Any]], gid: str | None) -> dict[str, Any] | None:
    """The membership a request means.

    An absent gid means "the preferred one", which keeps every one-group call
    working unchanged and is the right answer while somebody is in one group.
    A gid that does not match is an error rather than a fallback: silently
    acting on a different group than the one named is how `leave` used to lose
    a ticket.
    """
    if gid:
        want = gid.removeprefix("nalgid1.")
        for rec in records:
            if rec.get("gid") == want or str(rec.get("gid", "")).startswith(want):
                return rec
        return None
    return records[0] if records else None


# Below this is either reserved or needs privilege we do not ask for.
MIN_PORT = 1024


def _free_port(requested: int) -> int:
    """A port for a new node that no other held group is already on."""
    if requested:
        if not MIN_PORT <= requested <= 65535:
            raise ValueError(
                f"{requested} is not a port a group node can bind "
                f"(use {MIN_PORT}-65535, or 0 to pick one)"
            )
        return requested
    taken = {h.port for h in _held.values()}
    port = DEFAULT_PORT
    while port in taken:
        port += 1
    return port


@router.get("")
async def state() -> dict[str, Any]:
    """Everything the panel needs to draw the group section in one call."""
    from worker_agent.group import TicketError, fmt_gid, verify
    from worker_agent.group_cli import active_memberships

    store = _store()
    founded = [
        {"name": name, "gid": fmt_gid(rec["gid"])}
        for name, rec in sorted(store.get("groups", {}).items())
    ]

    groups: list[dict[str, Any]] = []
    for rec in active_memberships(store):
        gid = str(rec.get("gid") or "")
        held = _held.get(gid)
        entry: dict[str, Any] = {
            "gid": fmt_gid(gid) if gid else "",
            "priority": int(rec.get("priority") or 0),
            "founder": bool(rec.get("founder")),
            "peers": list(rec.get("peers") or []),
            "serving": bool(held and held.live),
            "serve_port": held.port if held else 0,
            "serve_error": held.error if held else "",
            "relays": [t.public_url for t in (held.tunnels if held else []) if t.public_url],
        }
        try:
            t = verify(rec["ticket"])
            entry.update(
                {
                    "name": t.name,
                    "caps": sorted(t.caps),
                    "hours_left": t.seconds_remaining() // 3600,
                    "expired": False,
                    # From the ticket, not from this machine's config: it is
                    # the founder's signed choice and the same for every
                    # member, which is exactly what makes it worth showing.
                    "discovery": t.discovery.profile,
                    "contacts_nal": t.discovery.contacts_nal,
                    "rendezvous": list(t.discovery.nodes),
                    "offered_relays": list(t.discovery.relays),
                }
            )
        except TicketError as e:
            # An expired ticket must not read as "no group" -- the user needs
            # to know a thing they set up has lapsed, not that it vanished.
            entry.update(
                {"name": rec.get("name") or "", "expired": True, "error": str(e), "caps": []}
            )

        # Two different lists, and conflating them is how the panel ends up
        # saying "no peers" on the exact machine that is hosting everyone.
        # `peers_seen` is other machines *serving* this group's queue nearby;
        # `members` is who is attached to OURS.
        entry["peers_seen"] = (
            [
                {"endpoint": p.endpoint, "static": p.static, "age": round(p.age, 1)}
                for p in held.beacon.peers()
            ]
            if held and held.beacon is not None
            else []
        )
        entry["members"] = held.node.members() if held and held.node is not None else []
        entry["queue"] = _queue_summary(held)
        # Only a founder can revoke, so only a founder is shown the list --
        # for anyone else it would be a row of buttons that always fail.
        entry["invites"] = _invites_for(gid) if rec.get("founder") else []
        groups.append(entry)

    return {
        "ok": True,
        "founded": founded,
        "groups": groups,
        # True when this machine is holding ANY group's queue. The per-group
        # flag is what the UI draws; this is for the one-line summary.
        "serving": any(h.live for h in _held.values()),
    }


def _founded(store: dict[str, Any], gid: str | None) -> tuple[str, dict[str, Any]] | str:
    """Which group founded on this machine the caller meant, or why not.

    Inviting and revoking both need this and both get it wrong in the same
    ways, so it is answered once. Ambiguity is refused rather than guessed:
    guessing mints a real credential for -- or takes one back from -- the
    wrong group, and neither can be undone.
    """
    founded = store.get("groups") or {}
    if not founded:
        return "This machine did not found a group, so it has no key to sign with"

    want = (gid or "").removeprefix("nalgid1.")
    match = (
        [n for n, r in founded.items() if str(r.get("gid", "")).startswith(want)]
        if want
        else list(founded)
    )
    if not match:
        return "No group founded here has that id"
    if len(match) > 1:
        return "Several groups founded here; say which one"
    return match[0], founded[match[0]]


def _invites_for(gid: str) -> list[dict[str, Any]]:
    """Tickets minted here for one group, already judged.

    The judging is `group_cli.judge_issued`, shared with `group issued`,
    because it is a question about the revocation list and the `before`
    cutoffs -- not something to answer a second time in JavaScript, and not
    something the panel and the command line may answer differently.
    """
    from worker_agent.group_cli import judge_issued

    return judge_issued(gid)


def _queue_summary(held: _Held | None) -> dict[str, int]:
    if held is None or held.node is None:
        return {}
    counts: dict[str, int] = {}
    for job in held.node.jobs():
        counts[job.state] = counts.get(job.state, 0) + 1
    return counts


def _discovery_from(body: CreateBody) -> Any:
    """A `Discovery` from what the form said, or a sentence to show the user.

    The choice is permanent for the group: it is signed into every ticket the
    founder ever issues, and a member reads it to decide where to look. There
    is no route that edits it afterwards, so the refusals here are the only
    place a mistake can still be caught cheaply.
    """
    from worker_agent.group import OFFERED_PROFILES, WITHDRAWN_PROFILES, Discovery

    profile = (body.discovery or "lan").strip().lower()
    if profile in WITHDRAWN_PROFILES:
        return f"The {profile!r} option is not available: {WITHDRAWN_PROFILES[profile]}"
    if profile not in OFFERED_PROFILES:
        return f"Unknown way of finding each other: {profile!r}"

    nodes = tuple(n.strip() for n in body.nodes if n and n.strip())
    relays = tuple(r.strip() for r in body.relays if r and r.strip())
    try:
        return Discovery(profile=profile, nodes=nodes, relays=relays)
    except ValueError as e:
        return str(e)


@router.post("/create")
async def create(body: CreateBody) -> dict[str, Any]:
    from worker_agent.group import Group
    from worker_agent.group_cli import _save

    name = (body.name or "").strip()
    if not name:
        return {"ok": False, "error": "Give the group a name"}
    store = _store()
    if name in store.get("groups", {}):
        # Never silently replace a founder key: it would orphan every ticket
        # already handed out, with nothing to tell members why they stopped.
        return {"ok": False, "error": f"A group called {name!r} already exists on this machine"}

    discovery = _discovery_from(body)
    if isinstance(discovery, str):
        return {"ok": False, "error": discovery}

    g = Group.create(name, discovery)
    store.setdefault("groups", {})[name] = {
        "gid": g.gid,
        "secret": g.secret,
        "psk": g.psk_b64,
        "discovery": discovery.to_json(),
        "created_at": int(time.time()),
    }
    _save(store)
    logger.info("Created local group %r (discovery=%s)", name, discovery.profile)
    return {
        "ok": True,
        "name": name,
        "gid": g.gid,
        "discovery": discovery.profile,
        "contacts_nal": discovery.contacts_nal,
    }


@router.post("/invite")
async def invite(body: InviteBody) -> dict[str, Any]:
    """Mint a ticket to paste to someone. Founder only, by construction."""
    from worker_agent.group import CAP_EXECUTE, CAP_SUBMIT, Discovery, Group

    found = _founded(_store(), body.gid)
    if isinstance(found, str):
        return {"ok": False, "error": found}
    name, rec = found
    g = Group.from_secret(
        name, rec["secret"], Discovery.from_json(rec.get("discovery")), psk=rec.get("psk")
    )
    caps = [CAP_EXECUTE] if body.execute_only else [CAP_SUBMIT, CAP_EXECUTE]
    from worker_agent.group_cli import future_cutoff_note, mint_ticket

    # Shared with `group issue`, and the sharing is the point: the id has to be
    # written down (it is the only handle revocation has, and the founder is
    # about to paste the ticket into a chat window and close the tab) and the
    # stamp has to clear any rotation. Two mint paths would each remember one
    # of those.
    # Read BEFORE minting: the mint records the ticket, and the question is
    # about the cutoffs that existed when the founder pressed the button.
    warning = future_cutoff_note(g.gid)
    ticket, t = mint_ticket(
        g,
        caps=caps,
        ttl=max(1, body.days) * 24 * 3600,
        subject=(body.subject or "").strip() or None,
    )

    return {
        "ok": True,
        # Not a 500 and not a silent success: the ticket is real and signed,
        # and no peer will accept it. The panel shows this instead of the
        # ticket, because a founder who pastes it into a chat window learns
        # nothing until the other machine fails to join.
        "warning": warning,
        "group": name,
        "ticket": ticket,
        "gid": g.gid,
        "bearer": True,
        "jti": t.nonce,
        "note": (
            "Anyone who reads this ticket is a member until it expires, so send "
            "it privately. If it goes astray you can take this one back on its "
            "own, without disturbing anybody else's."
        ),
    }


@router.post("/revoke")
async def revoke(body: RevokeBody) -> dict[str, Any]:
    """Take a ticket back. Founder only, because only the founder key signs.

    There was no way to do this from the panel at all, which made the feature
    theoretical: the panel is the only interface the packaged worker ships,
    and a founder who cannot reach revocation rotates the group instead --
    invalidating everybody's ticket to remove one machine.
    """
    from worker_agent.group import Discovery, Group
    from worker_agent.group_cli import _known_revocations, _remember_revocations
    from worker_agent.revocation import RevocationList

    found = _founded(_store(), body.gid)
    if isinstance(found, str):
        return {"ok": False, "error": found}
    name, rec = found
    g = Group.from_secret(
        name, rec["secret"], Discovery.from_json(rec.get("discovery")), psk=rec.get("psk")
    )

    before = int(time.time()) + 1 if body.everything_before_now else None
    try:
        record = g.revoke(
            jti=(body.jti or None),
            subject=(body.subject or None),
            before=before,
            why=body.why or "",
        )
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    known = RevocationList(g.gid, _known_revocations(g.gid))
    rev = known.add(record)
    _remember_revocations(g.gid, known.records())
    logger.info("Revoked in %r: %s", name, rev.describe())

    return {
        "ok": True,
        "group": name,
        "revoked": rev.describe(),
        "held": len(known),
        # Said plainly because this is the moment somebody decides they are
        # safe, and the gap between "cannot join" and "cannot decrypt" is
        # exactly the gap an operator assumes does not exist.
        "note": (
            "That ticket will stop being accepted as this spreads between "
            "machines. It does not take the group key off a machine that "
            "already used it: for one you no longer trust, take back "
            "everything and invite the rest again."
        ),
    }


@router.post("/join")
async def join(body: JoinBody) -> dict[str, Any]:
    from worker_agent.group import TicketError, verify
    from worker_agent.group_cli import _save

    ticket = (body.ticket or "").strip()
    if not ticket:
        return {"ok": False, "error": "Paste the ticket you were sent"}
    try:
        t = verify(ticket, expected_gid=(body.gid or None))
    except TicketError as e:
        return {"ok": False, "error": str(e)}
    if not t.psk:
        return {"ok": False, "error": "This ticket predates group networking — ask for a new one"}

    store = _store()
    membership = store.setdefault("membership", {})
    # Joining a group already joined replaces its ticket -- a renewal -- and
    # must not silently drop the priority the user set on it.
    previous = membership.get(t.gid) or {}
    membership[t.gid] = {
        "ticket": ticket,
        "name": t.name,
        "peers": [body.peer.strip()] if body.peer and body.peer.strip() else [],
        "joined_at": int(time.time()),
        "pinned": bool(body.gid),
        "priority": int(previous.get("priority") or 0),
    }
    _save(store)
    logger.info("Joined local group %r", t.name)
    return {
        "ok": True,
        "name": t.name,
        "gid": t.gid,
        "caps": sorted(t.caps),
        "hours_left": t.seconds_remaining() // 3600,
        "pinned": bool(body.gid),
    }


@router.post("/leave")
async def leave(body: GroupBody = GroupBody()) -> dict[str, Any]:
    """Leave ONE group.

    The gid is optional only while this machine is in exactly one group. With
    several it is required: the old version took no argument and emptied the
    whole membership map, so leaving one group threw away every other ticket
    too — and a ticket cannot be re-minted by the member who lost it.
    """
    from worker_agent.group_cli import _save

    store = _store()
    membership = store.get("membership") or {}
    if not membership:
        return {"ok": False, "error": "This machine has not joined a group"}

    want = (body.gid or "").removeprefix("nalgid1.")
    if want:
        match = [g for g in membership if g.startswith(want)]
    elif len(membership) == 1:
        match = list(membership)
    else:
        return {
            "ok": False,
            "error": "This machine is in several groups — say which one to leave",
        }
    if not match:
        return {"ok": False, "error": "Not a group this machine has joined"}
    if len(match) > 1:
        return {"ok": False, "error": "That id matches more than one group"}

    gid = match[0]
    name = (membership[gid].get("name") or gid[:8]) if gid in membership else gid[:8]
    # Stop holding it before forgetting it, or the node keeps serving a group
    # the panel no longer shows and the port stays busy.
    await _stop_serving(gid)
    membership.pop(gid, None)
    _save(store)
    logger.info("Left local group %r", name)
    return {"ok": True, "name": name, "gid": gid, "remaining": len(membership)}


@router.post("/prefer")
async def prefer(body: PreferBody) -> dict[str, Any]:
    """Which group's work this machine takes first.

    Without this the order is join order — an accident of setup, invisible
    anywhere, and different on every machine in the same two groups. Groups
    sharing a priority take turns rather than one starving the other.

    It takes effect on the worker's next start, because `_build_transport`
    reads the memberships once when it builds the `MultiTransport`. Say so in
    the response rather than letting the panel imply it is already live.
    """
    from worker_agent.group_cli import _save, active_memberships

    store = _store()
    membership = store.get("membership") or {}
    want = body.gid.removeprefix("nalgid1.")
    match = [g for g in membership if g.startswith(want)]
    if len(match) != 1:
        return {"ok": False, "error": "Not one group this machine has joined"}

    membership[match[0]]["priority"] = int(body.priority)
    _save(store)
    order = active_memberships(store)
    return {
        "ok": True,
        "order": [
            {
                "gid": r.get("gid", ""),
                "name": r.get("name") or "",
                "priority": int(r.get("priority") or 0),
            }
            for r in order
        ],
        "applies": "when the worker next starts",
    }


@router.post("/serve")
async def serve(body: ServeBody) -> dict[str, Any]:
    """Start or stop holding one group's queue on this machine."""
    from worker_agent.group import TicketError, verify
    from worker_agent.group_cli import (
        QUEUE_FILE,
        _known_revocations,
        _remember_revocations,
        active_memberships,
    )
    from worker_agent.p2p.beacon import GROUP_PORT, advertised_endpoint
    from worker_agent.p2p.discovery import for_ticket as discovery_for
    from worker_agent.p2p.discovery import relay_urls
    from worker_agent.p2p.firewall import ensure_rules
    from worker_agent.p2p.node import GroupNode

    records = active_memberships()
    membership = _pick(records, body.gid)
    if membership is None:
        return {
            "ok": False,
            "error": ("Not a group this machine has joined" if body.gid else "Join or create a group first"),
        }
    gid = str(membership.get("gid") or "")

    if not body.on:
        await _stop_serving(gid)
        return {"ok": True, "serving": False, "gid": gid}

    held = _held.get(gid)
    if held is not None and held.live:
        return {"ok": True, "serving": True, "gid": gid, "port": held.port,
                "note": "already holding the queue"}
    if len(_held) >= MAX_HELD:
        return {"ok": False, "error": f"This machine is already holding {MAX_HELD} queues"}

    try:
        known = _known_revocations(verify(membership["ticket"]).gid)
    except TicketError:
        # The node constructor verifies the ticket properly a line later and
        # reports it; not knowing the gid here only means starting with an
        # empty revocation list, which is what a fresh machine has anyway.
        known = []

    try:
        port = _free_port(body.port)
    except ValueError as e:
        # An error the panel can render, not a 500 with a traceback in a log
        # nobody is reading.
        return {"ok": False, "error": str(e)}
    fw_ok, fw_msg = ensure_rules(port, GROUP_PORT)

    try:
        # The queue file is per group, because `GroupNode._restore` discards a
        # file belonging to another gid -- two nodes sharing QUEUE_FILE would
        # take turns throwing away each other's queue on every restart.
        state_file = (
            QUEUE_FILE
            if len(records) == 1
            else QUEUE_FILE.with_name(f"group-queue-{gid[:12]}.json")
        )
        node = GroupNode(
            membership["ticket"],
            revocations=known,
            on_revocations=((lambda records: _remember_revocations(gid, records)) if gid else None),
            state_file=state_file,
        )
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    held = _Held(gid=gid, name=str(membership.get("name") or ""), port=port, node=node)
    _held[gid] = held

    # Relays first, and only then announce: a tunnel takes a moment to come up
    # and the address it produces is part of what this node advertises.
    # Announcing first would advertise the direct address only -- exactly the
    # case relays exist for.
    reachable: list[str] = []
    try:
        from worker_agent.p2p.relay_client import RelayTunnel

        held.tunnels = [RelayTunnel(url, node) for url in relay_urls(node.ticket)]
        for tunnel in held.tunnels:
            await tunnel.start()
        for tunnel in held.tunnels:
            await tunnel.wait_ready(10)
        reachable = [t.public_url for t in held.tunnels if t.public_url]
    except Exception as e:  # noqa: BLE001 - a relay is an optimisation, not a requirement
        logger.info("Relays unavailable for %r: %s", held.name, e)

    held.beacon = discovery_for(
        node.ticket,
        node_id=node.node_id,
        endpoint=advertised_endpoint("0.0.0.0", port),
        relays=reachable,
    )
    announced = await held.beacon.start()

    async def _run() -> None:
        try:
            await node.serve(host="0.0.0.0", port=port)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - surface it in the panel, not a traceback
            held.error = f"{type(e).__name__}: {e}"
            logger.exception("Group node for %r stopped", held.name)

    held.task = asyncio.create_task(_run())
    # Give the bind a moment so an "address in use" is reported now rather than
    # showing a green light next to a node that never started.
    await asyncio.sleep(0.4)
    if held.task.done() or held.error:
        error = held.error or "the node stopped immediately"
        await _stop_serving(gid)
        return {"ok": False, "error": error}

    return {
        "ok": True,
        "serving": True,
        "gid": gid,
        "name": held.name,
        "port": port,
        "announcing": announced,
        "relays": reachable,
        "firewall_ok": fw_ok,
        "firewall": fw_msg,
    }


async def _stop_serving(gid: str | None = None) -> None:
    """Stop holding one group's queue, or every one of them.

    `None` means all, and is what the panel's shutdown path wants: leaving a
    node running after the process that owns its event loop is going away
    would only lose jobs less visibly.
    """
    for key in list(_held) if gid is None else [gid]:
        held = _held.pop(key, None)
        if held is None:
            continue
        if held.task is not None:
            held.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await held.task
        for tunnel in held.tunnels:
            with contextlib.suppress(Exception):
                await tunnel.stop()
        if held.beacon is not None:
            with contextlib.suppress(Exception):
                await held.beacon.stop()


# One consent dialog at a time. Without this, every press of the button starts
# another `Start-Process -Verb RunAs`, i.e. another UAC prompt stacked on the
# last, each holding a thread-pool worker for the full timeout. The button only
# disables itself on success, so a slow answer produces a queue of dialogs.
_elevating = asyncio.Lock()

# Ports this machine has just been told it cannot open without Administrator,
# and when it was told. `elevate` is honoured only for one of these.
#
# The rule "the dialog appears on the second press, never the first" was
# documented, commented, and implemented entirely in index.html -- one line of
# JavaScript deciding whether to send `elevate: true`. Anything that can reach
# the route can skip it and raise a UAC prompt on the user's desktop with a
# single request. The server has to be the one holding the rule, and it can:
# the first press is a real check whose answer is a real prerequisite.
_needs_admin: dict[int, float] = {}

# Long enough to press the button again after reading the message; short
# enough that a stale answer from an hour ago does not authorise a prompt.
ELEVATE_WINDOW = 300.0


@router.post("/firewall")
async def firewall(body: GroupBody = GroupBody()) -> dict[str, Any]:
    from worker_agent.p2p.beacon import GROUP_PORT
    from worker_agent.p2p.firewall import (
        elevated_command,
        ensure_rules,
        is_admin,
        request_elevation,
    )

    want = (body.gid or "").removeprefix("nalgid1.")
    held = next((h for g, h in _held.items() if not want or g.startswith(want)), None)
    port = held.port if held else DEFAULT_PORT

    if body.elevate:
        # Raises the Windows consent dialog. Only on an explicit second press,
        # never on the first: a button that summons a UAC prompt unannounced is
        # indistinguishable from malware, and the first press is often enough
        # (the panel may already be running elevated).
        asked_at = _needs_admin.get(port, 0.0)
        if time.time() - asked_at > ELEVATE_WINDOW:
            return {
                "ok": False,
                "port": port,
                "message": (
                    "Check the firewall first. This asks Windows for permission, "
                    "and it only does that once something has actually reported "
                    "the rules missing."
                ),
                "needs_admin": True,
                "command": elevated_command(port, GROUP_PORT),
            }
        if _elevating.locked():
            return {
                "ok": False,
                "port": port,
                "message": (
                    "Windows is already asking. Answer the dialog that is open "
                    "-- it may be behind this window."
                ),
                "needs_admin": True,
                "command": elevated_command(port, GROUP_PORT),
            }
        async with _elevating:
            ok, message = await asyncio.to_thread(request_elevation, port, GROUP_PORT)
    else:
        ok, message = await asyncio.to_thread(ensure_rules, port, GROUP_PORT)
    needs_admin = not ok and not is_admin()
    if needs_admin:
        # This answer is what authorises the next press to raise the dialog.
        _needs_admin[port] = time.time()
    return {
        "ok": ok,
        "port": port,
        "message": message,
        "needs_admin": needs_admin,
        "command": elevated_command(port, GROUP_PORT),
    }


@router.post("/doctor")
async def doctor(body: GroupBody = GroupBody()) -> dict[str, Any]:
    """The panel's version of `group doctor`: findings as data, not printed.

    Returns the same verdicts the CLI prints so the panel can render them, and
    so a support conversation can be "send me what the panel says" rather than
    "run this command in a terminal".
    """
    from worker_agent.group import TicketError, verify
    from worker_agent.group_cli import active_memberships
    from worker_agent.p2p.beacon import GROUP_PORT
    from worker_agent.p2p.discovery import for_ticket as discovery_for
    from worker_agent.p2p.firewall import (
        elevated_command,
        is_windows,
        network_profiles,
        rules_present,
    )

    checks: list[dict[str, str]] = []

    def add(level: str, label: str, detail: str, fix: str = "") -> None:
        checks.append({"level": level, "label": label, "detail": detail, "fix": fix})

    membership = _pick(active_memberships(), body.gid)
    if membership is None:
        add("fail", "Group", "This machine is in no group", "Create or join one above")
        return {"ok": False, "checks": checks}

    gid = str(membership.get("gid") or "")
    held = _held.get(gid)
    port = held.port if held else DEFAULT_PORT

    try:
        t = verify(membership["ticket"])
        add(
            "ok",
            "Ticket",
            f"{t.name} — {', '.join(sorted(t.caps))}, {t.seconds_remaining() // 3600}h left",
        )
    except TicketError as e:
        add("fail", "Ticket", str(e), "Ask the founder for a fresh ticket")
        return {"ok": False, "checks": checks}

    if is_windows():
        public = [n for n, c in network_profiles() if c == "Public"]
        if public:
            add(
                "warn",
                "Network",
                f"{', '.join(public)} is a Public network — Windows leaves the "
                "public box unchecked in its allow dialog, so clicking Allow is not enough",
            )
        rules = rules_present(port, GROUP_PORT)
        if rules["udp"]:
            add("ok", "Firewall", f"inbound UDP {GROUP_PORT} allowed")
        else:
            add(
                "fail",
                "Firewall",
                f"inbound UDP {GROUP_PORT} is blocked — other machines are invisible from here",
                elevated_command(port, GROUP_PORT),
            )

    beacon = discovery_for(
        t, node_id="panel-doctor", static_peers=list(membership.get("peers") or [])
    )
    joined = await beacon.start()
    add(
        "ok" if joined else "fail",
        "Discovery",
        "listening on the LAN" if joined else "could not join the multicast group",
        "" if joined else "Add the other machine by address when joining",
    )
    await asyncio.sleep(6)
    peers = beacon.peers()
    await beacon.stop()

    if not peers:
        add(
            "fail",
            "Peers",
            "Nobody is holding work",
            "Turn on 'Hold the queue here' on the machine that should",
        )
        return {"ok": False, "checks": checks}

    for p in peers:
        add("ok", "Peer", f"{p.endpoint} ({'configured' if p.static else 'discovered'})")

    # Finding a peer is not the same as being able to work with it, and this is
    # the check worth having: a ticket for a different group, a node on an older
    # protocol or one that simply refuses will all leave every step above green.
    # The CLI doctor ends here too; a panel that stopped one step short would
    # report "all fine" about a group that cannot talk.
    from worker_agent.p2p.client import GroupTransport

    transport = GroupTransport(
        membership["ticket"],
        require_cap="",  # reachability, not what this machine may do
        static_peers=[p.endpoint for p in peers],
    )
    try:
        await transport.status("panel-doctor-probe")
        add("ok", "Handshake", "encrypted session established and answered")
    except Exception as e:  # noqa: BLE001 - a doctor must never traceback
        add(
            "fail",
            "Handshake",
            f"{type(e).__name__}: {e}",
            "The other machine is visible but would not talk to us — check both "
            "sides run the same version and the ticket is for this group",
        )
    finally:
        await transport.aclose()

    return {"ok": not any(c["level"] == "fail" for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# Giving the group something to do
# ---------------------------------------------------------------------------
#
# Everything above is carriage. Until these four routes existed the panel could
# create a group, hold its queue, invite machines, diagnose the firewall and
# reach members behind NAT -- and had no way whatsoever to put a job in. The
# only submitter was `python -m worker_agent group submit`, an argparse
# subcommand in a product whose own README says there are no commands to type.
#
# Encrypting artifacts made that worse rather than better: `result_url` used to
# hand a browser the file, and now correctly returns ciphertext. So collecting
# a render was only possible through `group fetch` too. The product had gone
# from "no submit UI, but you can at least download" to neither.
#
# `/result` streams through `open_stream`, so the browser gets plaintext and
# the key never leaves this process. It is also why this belongs here and not
# on `local_api.py` (port 11435): that server answers
# `Access-Control-Allow-Origin: *` with no authentication, and a submit
# endpoint there would let any page the user happens to visit spend their GPU.


def _submitting_transport(membership: dict[str, Any], held: _Held | None):
    """A transport that can queue work into this group.

    `require_cap="submit"` rather than the default: a member who may only
    submit is a legitimate thing to be, and demanding `execute` here would
    refuse the exact ticket a person on a laptop is meant to hold.
    """
    from worker_agent.group import CAP_SUBMIT
    from worker_agent.p2p.beacon import StaticOnly
    from worker_agent.p2p.client import GroupTransport

    static = list(membership.get("peers") or [])
    if held is not None and held.live:
        # This machine is holding the queue, so do not go looking for it on the
        # network -- the beacon deliberately skips the machine it runs on, and
        # a node does not announce itself to itself.
        return GroupTransport(
            membership["ticket"],
            require_cap=CAP_SUBMIT,
            discovery=StaticOnly([f"http://127.0.0.1:{held.port}"]),
        )
    return GroupTransport(
        membership["ticket"], require_cap=CAP_SUBMIT, static_peers=static
    )


@router.post("/submit")
async def submit(body: SubmitBody) -> dict[str, Any]:
    """Queue one job into the group."""
    from worker_agent.group_cli import active_memberships
    from worker_agent.p2p.client import GroupTransportError

    membership = _pick(active_memberships(), body.gid)
    if membership is None:
        return {"ok": False, "error": "Join or create a group first"}
    model = (body.model or "").strip()
    if not model:
        return {"ok": False, "error": "Pick something for the group to run"}

    params = dict(body.params or {})
    if body.prompt.strip():
        params["prompt"] = body.prompt.strip()

    gid = str(membership.get("gid") or "")
    held = _held.get(gid)
    try:
        transport = _submitting_transport(membership, held)
    except ValueError as e:
        # A ticket without `submit` -- an execute-only invite. Worth saying
        # exactly that rather than letting it read as a broken group.
        return {"ok": False, "error": str(e)}
    try:
        job_id = await transport.submit(model, model, params)
    except GroupTransportError as e:
        return {
            "ok": False,
            "error": (
                f"Nobody in this group is reachable right now ({e}). Turn on "
                "'Hold this group's queue here' on the machine that should keep it."
            ),
        }
    finally:
        await transport.aclose()
    return {"ok": True, "job_id": job_id, "model": model}


@router.post("/jobs")
async def jobs(body: GroupBody = GroupBody()) -> dict[str, Any]:
    """What this group is working on, newest first.

    Only answers for a group whose queue is on THIS machine. Asking a remote
    node for the whole list is a route the node does not have, and inventing
    one would mean any member could enumerate everyone else's prompts.
    """
    from worker_agent.group_cli import active_memberships

    membership = _pick(active_memberships(), body.gid)
    if membership is None:
        return {"ok": False, "error": "Join or create a group first", "jobs": []}
    held = _held.get(str(membership.get("gid") or ""))
    if held is None or held.node is None:
        return {
            "ok": True,
            "jobs": [],
            "elsewhere": True,
            "note": "The queue is on another machine, so this list lives there.",
        }

    rows = []
    for job in sorted(held.node.jobs(), key=lambda j: j.submitted_at, reverse=True)[:100]:
        rows.append(
            {
                "job_id": job.job_id,
                "model": job.model,
                "state": job.state,
                "progress": round(job.progress, 3),
                "error": job.error,
                "prompt": str(job.params.get("prompt") or "")[:200],
                "submitted_at": job.submitted_at,
                "worker": job.claimed_by,
                # A job is only collectable once there is something sealed to
                # collect. The panel uses this to decide whether to offer a
                # download rather than guessing from `state`.
                "result_url": str((job.result or {}).get("result_url") or ""),
            }
        )
    # What the group can actually run, so the picker offers only that. Without
    # it a user can queue a model nobody has, and `_take` skips it forever with
    # nothing on screen saying why.
    servable: list[str] = []
    for worker in held.node.workers():
        servable.extend(worker.get("available_models") or [])
    return {
        "ok": True,
        "jobs": rows,
        "elsewhere": False,
        "servable": sorted(set(servable)),
        "workers": len(held.node.workers()),
    }


@router.post("/cancel")
async def cancel(body: JobBody) -> dict[str, Any]:
    from worker_agent.group_cli import active_memberships

    membership = _pick(active_memberships(), body.gid)
    if membership is None:
        return {"ok": False, "error": "Join or create a group first"}
    held = _held.get(str(membership.get("gid") or ""))
    if held is None or held.node is None:
        return {"ok": False, "error": "The queue is on another machine"}
    if not held.node.cancel_local(body.job_id):
        return {"ok": False, "error": "That job is not waiting any more"}
    return {"ok": True}


@router.get("/result/{job_id}")
async def result(job_id: str, gid: str = ""):
    """Hand the browser the finished artifact, in the clear.

    The node stores what it cannot read, so this is where the seal comes off:
    the key is derived here from the group PSK and the blob token, and only
    plaintext crosses to the browser. The alternative -- giving the browser the
    key -- would put a group secret in a page.
    """
    from urllib.parse import urlsplit

    import httpx
    from fastapi.responses import StreamingResponse

    from worker_agent.group import verify
    from worker_agent.group_cli import active_memberships
    from worker_agent.p2p.blobcrypt import BlobCryptError, blob_key, open_stream

    membership = _pick(active_memberships(), gid or None)
    if membership is None:
        return JSONResponse({"error": "Join or create a group first"}, status_code=404)
    held = _held.get(str(membership.get("gid") or ""))
    if held is None or held.node is None:
        return JSONResponse({"error": "The queue is on another machine"}, status_code=404)

    job = held.node.job(job_id)
    if job is None or job.state != "done":
        return JSONResponse({"error": "No finished result for that job"}, status_code=404)
    url = str((job.result or {}).get("result_url") or "")
    if not url:
        return JSONResponse({"error": "That job finished without an artifact"}, status_code=404)

    token = urlsplit(url).path.rsplit("/", 1)[-1]
    if not _TOKEN_RE.fullmatch(token):
        return JSONResponse({"error": "The stored result URL is not one of ours"}, status_code=400)
    key = blob_key(verify(membership["ticket"]).psk, token)
    name = str(job.params.get("filename") or f"{job_id[:8]}-{job.model}").replace('"', "")

    async def unsealed():
        async with httpx.AsyncClient(timeout=1800) as c, c.stream("GET", url) as r:
            if r.status_code != 200:
                return
            try:
                async for plain in open_stream(r.aiter_bytes(), key):
                    yield plain
            except BlobCryptError as e:
                # Nothing partial is passed off as complete: the stream simply
                # ends, and the browser reports a truncated download rather
                # than saving a file that failed to authenticate.
                logger.warning("Refusing to finish %s: %s", job_id[:8], e)
                return

    return StreamingResponse(
        unsealed(),
        media_type="application/octet-stream",
        headers={"content-disposition": f'attachment; filename="{name}"'},
    )
