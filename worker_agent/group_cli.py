"""`python -m worker_agent group ...` — the whole operator surface for groups.

Two halves. The credential half (`create`, `issue`, `inspect`, `join`) touches
no network at all: it writes keys, signs, decodes. The network half (`serve`,
`submit`, `peers`) uses `worker_agent.p2p`.

    python -m worker_agent group create "Studio LAN" [--discovery lan|nal|custom]
    python -m worker_agent group issue  [--days N] [--submit-only|--execute-only]
    python -m worker_agent group inspect <ticket> [--gid nalgid1.…]
    python -m worker_agent group join   <ticket> [--peer HOST:PORT]...
    python -m worker_agent group serve  [--port N]
    python -m worker_agent group submit --model M [--type T] [--param k=v]...
    python -m worker_agent group fetch  <result_url> [-o FILE]
    python -m worker_agent group peers  [--wait N]
    python -m worker_agent group rendezvous [--port N]   # off-LAN discovery
    python -m worker_agent group relay [--port N]        # for members behind NAT
    python -m worker_agent group revoke --jti ID | --subject S | --everything-before-now
    python -m worker_agent group prefer <name> [--priority N]
    python -m worker_agent group show

No NAL account is involved in any of them, which is why `__main__.py` routes
`group` before the login gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from worker_agent.config import WORKER_DIR
from worker_agent.group import (
    CAP_EXECUTE,
    CAP_SUBMIT,
    CLOCK_SKEW,
    OFFERED_PROFILES,
    WITHDRAWN_PROFILES,
    Discovery,
    Group,
    Ticket,
    TicketError,
    fmt_gid,
    parse_gid,
    peek,
    verify,
)
from worker_agent.secretfile import write_secret_json

# The founder secret is a private key, and a joined ticket is a live
# credential. Both live beside the worker's own config rather than anywhere
# shareable, and `create` refuses to clobber a key.
GROUPS_FILE = WORKER_DIR / "groups.json"
# The queue this machine holds for its group. Separate from GROUPS_FILE because
# it holds no keys and is rewritten constantly, and mixing the two would mean
# rewriting the founder key every time somebody queues a render.
QUEUE_FILE = WORKER_DIR / "group-queue.json"
# Repeated here rather than imported: `worker_agent.p2p.relay` pulls in FastAPI,
# and the credential half of this CLI deliberately imports nothing that touches
# a network. `test_ports_agree` pins the two together instead.
RELAY_PORT = 47903
# What `secrets.token_urlsafe(32)` produces, and nothing else.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,128}")


def _load() -> dict[str, Any]:
    if not GROUPS_FILE.exists():
        return {"groups": {}, "membership": {}}
    try:
        data = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"  Could not read {GROUPS_FILE}: {e}")
        sys.exit(1)
    data.setdefault("groups", {})
    data.setdefault("membership", {})
    return data


def _save(data: dict[str, Any]) -> None:
    """Write the store, which holds an Ed25519 founder key and every group PSK.

    Windows used to get nothing here: `chmod(0o600)` maps onto the read-only
    attribute there, which is not an access control, so the file stayed
    readable by every account on the machine. `write_secret_json` sets a real
    ACL instead — see `worker_agent/secretfile.py`, which the account config
    now shares.
    """
    protected = write_secret_json(GROUPS_FILE, data)
    if protected is False:
        print(
            f"  Note: saved {GROUPS_FILE}, but could not restrict it to your "
            "account. Other users on this machine may be able to read the "
            "group key."
        )
    elif protected is None:
        print(
            f"  Note: saved {GROUPS_FILE} and set an owner-only ACL, but could "
            "not read it back to confirm it. Nothing is known to be wrong; "
            "nothing was confirmed either."
        )


def _group_from_store(store: dict[str, Any], name: str | None) -> tuple[str, Group]:
    groups = store.get("groups", {})
    if not groups:
        print("  No groups on this machine. Create one:\n")
        print('      python -m worker_agent group create "My Studio"\n')
        sys.exit(1)
    if name is None:
        if len(groups) > 1:
            print(f"  Several groups here — pass --name: {', '.join(sorted(groups))}")
            sys.exit(1)
        name = next(iter(groups))
    if name not in groups:
        print(f"  No group called {name!r}. Have: {', '.join(sorted(groups))}")
        sys.exit(1)
    rec = groups[name]
    return name, Group.from_secret(
        name, rec["secret"], Discovery.from_json(rec.get("discovery")), psk=rec.get("psk")
    )


def active_memberships(store: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every joined group this machine should work for, most preferred first.

    A worker EXECUTES for all of them at once — one transport each, polled in
    tier order (`transport_multi`). HOLDING a queue is still one group per
    port, and deliberately so: `GroupNode._restore` discards a queue file
    belonging to another group, the blob directory is per node, and merging two
    groups' queues into one process would create a cross-group leak surface for
    no gain.

    Order comes from a `priority` on the membership record, not from join
    order. Join order is an accident of setup, invisible in the panel, and
    different on every machine in the same two groups.

    A machine that founded a group is a member of it too, so a founder never
    has to `join` its own group.
    """
    store = store if store is not None else _load()
    records: list[dict[str, Any]] = []
    for gid, rec in (store.get("membership") or {}).items():
        entry = dict(rec)
        entry.setdefault("gid", gid)
        records.append(entry)
    # A founded group has no `membership` record -- `create` writes the key and
    # nothing else -- so its record is synthesised here from the founder key.
    # This used to run only when `membership` was empty and to stop at the
    # first group, which meant founding a group and then joining somebody
    # else's made your own group vanish: not served, not listed, no invite
    # button, no transport built for it. Founding two did the same to the
    # second. Every founded group this machine still holds a key for belongs
    # in this list.
    have = {str(r.get("gid") or "") for r in records}
    for name, rec in (store.get("groups") or {}).items():
        if not rec.get("psk"):
            continue
        g = Group.from_secret(
            name, rec["secret"], Discovery.from_json(rec.get("discovery")), psk=rec["psk"]
        )
        if g.gid in have:
            continue
        have.add(g.gid)
        records.append(
            {
                "ticket": g.issue(now=ticket_stamp(g.gid)),
                "name": name,
                "gid": g.gid,
                "peers": [],
                "founder": True,
            }
        )
    records.sort(key=lambda r: (int(r.get("priority") or 0), str(r.get("name") or "")))
    return records


def active_membership(store: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The single group a one-group operation should use.

    Kept because most of the CLI genuinely wants one — `serve` holds one
    queue, `fetch` opens one blob, `revocations` lists one group. Execution is
    the only thing that spans several, and it calls `active_memberships`.
    """
    records = active_memberships(store)
    return records[0] if records else None


def _cmd_create(args: argparse.Namespace) -> None:
    store = _load()
    if args.name in store.get("groups", {}):
        print(f"  A group called {args.name!r} already exists here.")
        print("  Refusing to overwrite its key — that would orphan every ticket")
        print("  already issued, with no way to tell members why they stopped working.")
        sys.exit(1)

    if args.discovery in WITHDRAWN_PROFILES:
        # Refused here rather than in `Discovery`, which must keep parsing it:
        # tickets the founder already signed name it, and verification that
        # hardens retroactively locks people out of their own groups.
        print(f"\n  The {args.discovery!r} discovery profile has been withdrawn —")
        print(f"  {WITHDRAWN_PROFILES[args.discovery]}.\n")
        sys.exit(1)
    try:
        discovery = Discovery(
            profile=args.discovery,
            nodes=tuple(args.node or ()),
            relays=tuple(args.relay or ()),
        )
    except ValueError as e:
        print(f"  {e}")
        sys.exit(1)

    g = Group.create(args.name, discovery)
    store.setdefault("groups", {})[args.name] = {
        "gid": g.gid,
        "secret": g.secret,
        "psk": g.psk_b64,
        "discovery": discovery.to_json(),
        "created_at": int(time.time()),
    }
    _save(store)

    print(f"\n  Group {args.name!r} created.")
    print(f"      id         {fmt_gid(g.gid)}")
    print(f"      discovery  {discovery.profile}", end="")
    if discovery.nodes:
        print(f" via {', '.join(discovery.nodes)}", end="")
    print()
    if discovery.contacts_nal:
        print("      note       this profile uses NAL's rendezvous to find peers.")
        print("                 NAL sees that node ids exist; never jobs or results.")
    else:
        print("      note       no NAL service is involved in this group at all.")
    print(f"\n  The founder key is in {GROUPS_FILE}.")
    print("  Whoever holds that file IS the group — back it up, do not share it.")
    print("\n  Hand out the work:\n")
    print("      python -m worker_agent group serve      # hold a queue here")
    print("      python -m worker_agent group issue      # invite a machine\n")


def _cmd_issue(args: argparse.Namespace) -> None:
    store = _load()
    name, g = _group_from_store(store, args.name)

    caps = [CAP_SUBMIT, CAP_EXECUTE]
    if args.submit_only:
        caps = [CAP_SUBMIT]
    elif args.execute_only:
        caps = [CAP_EXECUTE]

    note = future_cutoff_note(g.gid)
    ticket, t = mint_ticket(
        g, caps=caps, ttl=args.days * 24 * 3600, subject=args.subject
    )
    if note:
        print()
        print(f"  WARNING: {note}")

    print(f"\n  Ticket for {name!r} — {', '.join(sorted(t.caps))}")
    print(f"  Valid for {args.days} day(s).")
    print(f"  Ticket id {t.nonce} - `group revoke --jti {t.nonce}` takes it back.")
    if not t.psk:
        print("  NOTE: no transport key — this group predates group networking.")
        print("  The ticket proves membership but cannot open a channel.")
    # Printed for EVERY ticket, labelled or not. `--subject` groups tickets for
    # revocation; nothing checks it at the handshake, so a labelled ticket is
    # exactly as much a bearer credential as an unlabelled one -- and warning
    # only on the unlabelled ones taught the opposite.
    print("  Anyone who reads this ticket is a member until it expires, so send")
    print("  it privately. Taking it back stops it being accepted; it does not")
    print("  take the group key off a machine that already used it.")
    if t.subject:
        print(f"  Labelled {t.subject!r}: `group revoke --subject {t.subject}`")
        print("  takes back every ticket issued to that name.")
    print()
    print(f"  {ticket}")
    print()
    print("  On the other machine:\n")
    print("      python -m worker_agent group join <ticket>\n")


def _cmd_inspect(args: argparse.Namespace) -> None:
    """Show a ticket. Verifies against a pin if you give one, and is loud
    about the difference — that distinction is the entire trust model."""
    try:
        claimed = peek(args.ticket)
    except TicketError as e:
        print(f"\n  Not a readable ticket: {e}\n")
        sys.exit(1)

    print()
    print(f"  claims group   {claimed.get('name')!r}")
    print(f"  claims id      {fmt_gid(str(claimed.get('gid') or ''))}")

    if args.gid:
        try:
            t = verify(args.ticket, expected_gid=args.gid)
        except TicketError as e:
            print(f"\n  REJECTED against the id you pinned: {e}\n")
            sys.exit(1)
        print(f"  VERIFIED against your pinned id — {', '.join(sorted(t.caps))},")
        print(f"  {t.seconds_remaining() // 3600}h left, discovery {t.discovery.profile}.")
        print(f"  ticket id      {t.nonce}")
        print()
        return

    try:
        t = verify(args.ticket)
    except TicketError as e:
        print(f"\n  Not usable: {e}\n")
        sys.exit(1)
    print(f"  capabilities   {', '.join(sorted(t.caps))}")
    # The value `group revoke --jti` wants. Its help text said to get it from
    # here, and nothing printed it -- not this command, not `group issue`, not
    # the panel's invite. So the one targeted remedy was unusable and the only
    # thing a founder could actually do was rotate the whole group.
    print(f"  ticket id      {t.nonce}")
    print(f"  expires in     {t.seconds_remaining() // 3600}h")
    print(f"  discovery      {t.discovery.profile}")
    print(f"  transport key  {'yes' if t.psk else 'no (identity only)'}")
    print()
    print("  This checks only that the ticket signs itself consistently.")
    print("  It does NOT mean the group is one you should join — anyone can")
    print("  mint a ticket for a group they invented. Re-run with --gid <id>")
    print("  using the id the founder gave you separately.")
    print()


def _cmd_join(args: argparse.Namespace) -> None:
    """Store a ticket so this machine works for the group.

    `--gid` is optional and should not be: pinning is the only thing that makes
    a ticket mean anything. It is not mandatory because the founder often sends
    both in one message and demanding the pin twice would train people to paste
    whatever is nearest — so instead, joining without one says what was skipped.
    """
    try:
        t = verify(args.ticket, expected_gid=args.gid)
    except TicketError as e:
        print(f"\n  Cannot join: {e}\n")
        sys.exit(1)
    if not t.psk:
        print("\n  This ticket has no transport key, so it cannot open a channel.")
        print("  It was issued before groups could talk. Ask for a new one.\n")
        sys.exit(1)

    store = _load()
    store.setdefault("membership", {})[t.gid] = {
        "ticket": args.ticket,
        "name": t.name,
        "peers": list(args.peer or []),
        "joined_at": int(time.time()),
        "pinned": bool(args.gid),
    }
    _save(store)

    print(f"\n  Joined {t.name!r} ({fmt_gid(t.gid)}).")
    print(f"      capabilities  {', '.join(sorted(t.caps))}")
    print(f"      expires in    {t.seconds_remaining() // 3600}h")
    print(f"      discovery     {t.discovery.profile}")
    if args.peer:
        print(f"      peers         {', '.join(args.peer)}")
    if not args.gid:
        print()
        print("  You did NOT pin the group id, so this machine trusted the ticket")
        print("  to describe its own group. If the founder gave you an id, re-run")
        print("  with --gid to check it.")
    print()
    print("  This machine now works for the group. Start it with:\n")
    print("      python -m worker_agent\n")


def _cmd_show(args: argparse.Namespace) -> None:
    store = _load()
    groups = store.get("groups", {})
    members = store.get("membership", {})
    if not groups and not members:
        print("\n  No groups on this machine.\n")
        return
    print()
    for name, rec in sorted(groups.items()):
        d = Discovery.from_json(rec.get("discovery"))
        print(f"  {name}   (founder — this machine holds the key)")
        print(f"      id         {fmt_gid(rec['gid'])}")
        print(f"      discovery  {d.profile}")
        if not rec.get("psk"):
            print("      transport  none — created before groups could talk")
    for gid, rec in sorted(members.items()):
        try:
            t = verify(rec["ticket"])
            left = f"{t.seconds_remaining() // 3600}h left"
        except (TicketError, KeyError):
            left = "EXPIRED or unreadable — rejoin"
        print(f"  {rec.get('name') or '(unnamed)'}   (joined)")
        print(f"      id         {fmt_gid(gid)}")
        print(f"      ticket     {left}")
        if rec.get("peers"):
            print(f"      peers      {', '.join(rec['peers'])}")
        if int(rec.get("priority") or 0):
            print(f"      priority   {int(rec['priority'])} (lower goes first)")
        if not rec.get("pinned"):
            print("      note       joined without pinning the group id")
    if len(members) > 1:
        print()
        print("  This machine works for all of them. Groups on the same priority")
        print("  take turns; set one lower to put it first:\n")
        print("      python -m worker_agent group prefer <name> --priority 0")
    print()


def _cmd_prefer(args: argparse.Namespace) -> None:
    """Decide which group's work this machine takes first.

    Without this the order was join order — an accident of setup, invisible
    anywhere, and different on every machine in the same two groups. Groups
    sharing a priority take turns rather than one starving the other; see
    `transport_multi`.
    """
    store = _load()
    members = store.get("membership", {})
    match = [
        gid
        for gid, rec in members.items()
        if (rec.get("name") or "") == args.name or gid.startswith(args.name)
    ]
    if not match:
        have = ", ".join(sorted(r.get("name") or g[:8] for g, r in members.items()))
        print(f"\n  This machine has not joined {args.name!r}. Joined: {have or 'nothing'}\n")
        sys.exit(1)
    if len(match) > 1:
        print(f"\n  {args.name!r} matches more than one group — name it by id.\n")
        sys.exit(1)

    members[match[0]]["priority"] = args.priority
    _save(store)
    order = active_memberships(store)
    print(f"\n  {args.name!r} is now priority {args.priority}. This machine polls:\n")
    for i, rec in enumerate(order, 1):
        mine = int(rec.get("priority") or 0)
        shared = sum(1 for r in order if int(r.get("priority") or 0) == mine)
        note = " (takes turns with the others on this priority)" if shared > 1 else ""
        label = rec.get("name") or rec.get("gid", "")[:8]
        print(f"      {i}. {label}   priority {mine}{note}")
    print("\n  NAL NET is always last, so group work is never billed.\n")


def _revocation_wiring(rec: dict[str, Any]) -> dict[str, Any]:
    """What a `GroupTransport` needs to both use and remember revocations.

    Every command that opens a session is also an opportunity to learn what a
    peer knows, and forgetting it again when the process exits would make the
    list spread only as far as one command. Returns empty rather than failing
    on an unreadable ticket: the transport is about to report that properly.
    """
    try:
        gid = verify(rec["ticket"]).gid
    except (TicketError, KeyError):
        return {}
    return {
        "revocations": _known_revocations(gid),
        "on_revocations": lambda records: _remember_revocations(gid, records),
    }


def _cmd_revoke(args: argparse.Namespace) -> None:
    """Take a ticket back, without a server to take it back from.

    Only a founder can: the record is signed with the same key that signed the
    ticket, which is the only authority a group has. Before this the sole way
    to un-invite a machine was to rotate the group key, invalidating every
    ticket ever issued -- so nobody did, and a leaked ticket stayed good until
    it expired.
    """
    from worker_agent.revocation import RevocationList

    store = _load()
    name, g = _group_from_store(store, args.name)

    before = None
    if args.everything_before_now:
        # `int(time.time()) + 1` so the replacement ticket a founder mints in
        # the same second is not caught by its own rotation.
        before = int(time.time()) + 1

    try:
        record = g.revoke(
            jti=args.jti, subject=args.subject, before=before, why=args.why
        )
    except ValueError as e:
        print(f"\n  {e}\n")
        sys.exit(1)

    known = RevocationList(g.gid, _known_revocations(g.gid))
    rev = known.add(record)
    _remember_revocations(g.gid, known.records())

    print(f"\n  Revoked in {name!r}: {rev.describe()}")
    print(f"  This machine now holds {len(known)} revocation(s).")
    print("  Nodes learn it when they next talk to a peer that has it, so start")
    print("  with the machine holding the queue:\n")
    print("      python -m worker_agent group serve\n")
    # Said here because this is where somebody decides they are safe, and the
    # gap between "cannot join" and "cannot decrypt" is exactly the gap an
    # operator will assume does not exist.
    print("  This stops that ticket being accepted. It does not take the group")
    print("  key away from a machine that already has it — for a machine you no")
    print("  longer trust, rotate: revoke --everything-before-now, then re-issue.\n")


def _cmd_revocations(args: argparse.Namespace) -> None:
    """What this machine believes has been taken back."""
    from worker_agent.revocation import RevocationList

    rec = _membership_or_die()
    try:
        gid = verify(rec["ticket"]).gid
    except TicketError as e:
        print(f"\n  Your ticket is unreadable: {e}\n")
        sys.exit(1)
    known = RevocationList(gid, _known_revocations(gid))
    if not known:
        print("\n  Nothing revoked in this group, as far as this machine knows.\n")
        return
    print()
    for rev in known.all():
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(rev.at))
        print(f"  {when}   {rev.describe()}")
    print()
    print("  A revocation spreads peer to peer; a node that has never met one")
    print("  that holds it will still accept the ticket.\n")


def _cmd_issued(args: argparse.Namespace) -> None:
    """What this machine handed out, and what is still good.

    The list `revoke --jti` needs. Before this the founder had to have kept the
    ticket string itself to know its id, which nobody does -- the whole point
    of a ticket is that you send it away.
    """
    store = _load()
    name, g = _group_from_store(store, args.name)
    entries = judge_issued(g.gid)
    if not entries:
        print(f"\n  No tickets recorded for {name!r} on this machine.\n")
        print("  Only tickets minted after this machine started keeping the")
        print("  record show up here; older ones were never written down.\n")
        return

    print(f"\n  Tickets issued for {name!r}:\n")
    for e in entries:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(e["at"]))
        state = f"{e['hours_left']}h left" if e["state"] == "live" else e["state"]
        who = e["subject"] or "bearer"
        print(f"  {e['jti']:>12}  {when}  {state:>10}  {who}  {', '.join(e['caps'])}")
    print("\n  Take one back:\n")
    print("      python -m worker_agent group revoke --jti <id>\n")


# -- network half ----------------------------------------------------------


def _membership_or_die() -> dict[str, Any]:
    rec = active_membership()
    if rec is None:
        print("\n  This machine is not in a group.\n")
        print("      python -m worker_agent group create \"My Studio\"   # start one")
        print("      python -m worker_agent group join <ticket>        # join one\n")
        sys.exit(1)
    return rec


def _known_revocations(gid: str) -> list[str]:
    """What this machine has been told, for one group.

    Kept per-gid at the top of the store rather than inside a group or
    membership record, because a founder and a plain member hold the same list
    and neither is more authoritative: every entry carries the founder's
    signature, so where it came from does not matter.
    """
    store = _load()
    return list(store.get("revocations", {}).get(parse_gid(gid), []))


def _remember_revocations(gid: str, records: list[str]) -> None:
    store = _load()
    store.setdefault("revocations", {})[parse_gid(gid)] = sorted(set(records))
    _save(store)


# How many issued tickets a group remembers. A founder who invites a machine a
# week fills this in four years; a script that mints one per job would fill it
# in an afternoon, and the oldest entries are the ones already expired.
MAX_REMEMBERED_ISSUES = 500


def issued_for(gid: str) -> list[dict[str, Any]]:
    """Tickets this machine minted for one group, newest first.

    Kept because otherwise a bearer ticket is unrevocable in practice. It CAN
    be revoked -- `revoke --jti` has always existed -- but the jti lives only
    inside the ticket string, so once the founder has pasted it into a chat
    window and closed the tab, the only way to take it back is to rotate the
    group and invalidate everybody else's too. Remembering what was handed out
    is the difference between a revocation feature and a revocation feature
    nobody can reach.

    The ticket itself is deliberately NOT stored: it carries the group's PSK,
    and a file listing every credential ever issued would be a worse leak than
    the one this protects against.
    """
    store = _load()
    return list(store.get("issued", {}).get(parse_gid(gid), []))


def judge_issued(gid: str) -> list[dict[str, Any]]:
    """Every ticket minted here for one group, each with its fate.

    Shared by `group issued` and the panel's card, because they were deciding
    this separately and had already diverged: the CLI checked only `jti` and
    the rotation cutoffs, so a ticket taken back with `revoke --subject
    laptop-7` still printed as live with hours remaining. Two answers to
    "is this still good" is one answer too many when the question is whether
    a stolen laptop can still join.

    The verdict must match what `RevocationList.check()` says at handshake
    time -- that is the one that actually stops anybody. `at` is the ticket's
    own `iat`, not when it was written down, because `Revocation.covers`
    compares against `iat`.
    """
    from worker_agent.revocation import RevocationList

    if not gid:
        return []
    known = RevocationList(gid, _known_revocations(gid))
    by_jti = {r.jti for r in known.all() if r.jti}
    by_name = {r.sub for r in known.all() if r.sub}
    cutoffs = [r.before for r in known.all() if r.before]
    now = int(time.time())

    out: list[dict[str, Any]] = []
    for e in issued_for(gid):
        at = int(e.get("at") or 0)
        until = int(e.get("until") or 0)
        subject = str(e.get("subject") or "")
        if (
            e.get("jti") in by_jti
            # An empty label is not a name: without this guard the first
            # revocation by name sweeps up every unlabelled ticket.
            or (subject and subject in by_name)
            or any(at < c for c in cutoffs)
        ):
            state = "revoked"
        elif until and until + CLOCK_SKEW <= now:
            # The node accepts a ticket for CLOCK_SKEW past its expiry
            # (`group.verify`), so calling it expired here first meant the
            # panel and the terminal both said "expired" about a ticket that
            # still worked for five more minutes.
            state = "expired"
        else:
            state = "live"
        out.append(
            {
                "jti": str(e.get("jti") or ""),
                "subject": subject,
                "caps": list(e.get("caps") or []),
                "at": at,
                "hours_left": max(0, (until - now) // 3600) if until else 0,
                "state": state,
            }
        )
    return out


def ticket_stamp(gid: str) -> int:
    """The `iat` every ticket minted here gets.

    `max(now, cutoff)`, clamped to `now + CLOCK_SKEW`. Both halves are load
    bearing and both were learned the hard way -- see `mint_ticket` for the
    rotation half and `future_cutoff_note` for the clamp.

    A separate function because the founder's own membership ticket is minted
    on a different path (`active_memberships` synthesises it from the founder
    key, since `create` writes no membership record) and skipped this rule
    entirely. The result: for the one second after any rotation, a founder's
    own node ran on a ticket its own members refused, reporting "is running on
    a revoked ticket" -- and after a clock-skewed rotation it stayed that way.
    """
    floor = _rotation_floor(gid)
    now = int(time.time())
    return max(now, min(floor, now + CLOCK_SKEW))


def future_cutoff_note(gid: str) -> str:
    """Empty, or why tickets minted here will be refused.

    A cutoff is only as trustworthy as the clock that wrote it. A founder key
    restored on a machine with a dead CMOS battery, or a VM rolled back to an
    old snapshot, signs a perfectly valid "take back everything before" dated
    years ahead. The signature is real, every peer merges it, and nothing in
    `verify_revocation` bounds `before` from above.

    Without the clamp in `ticket_stamp` the group could never issue another
    invite at all: `verify` refused the founder's own fresh ticket as "not
    valid yet" and `/invite` returned 500 forever, with no way back, since
    revocations are only ever unioned. With the clamp it can issue -- but the
    ticket is still dated inside the revoked window, so peers refuse it. That
    turned a loud failure into a silent one, which is why this string exists
    and why every caller has to put it somewhere a person will read.
    """
    floor = _rotation_floor(gid)
    now = int(time.time())
    if floor <= now + CLOCK_SKEW:
        return ""
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(floor))
    return (
        f"This group holds a 'take back everything issued before' cutoff dated {when}, "
        "which is in the future. Until then, tickets minted here are refused by every "
        "peer that holds that cutoff. Check the clock on the machine that issued it."
    )


def mint_ticket(
    g: Group, *, caps: list[str], ttl: int, subject: str | None = None
) -> tuple[str, Ticket]:
    """Issue a ticket for `g`, record it, and hand back both forms.

    The one place a ticket is created outside tests, because two things have
    to happen with it and both are easy to leave out.

    The stamp is `max(now, every rotation cutoff this machine knows)`.
    "Take back everything issued before now" is written as `now + 1`, since
    `Revocation.covers` compares with `<` and a cutoff of exactly `now` would
    miss the tickets issued during that same second -- which is the whole
    point of a rotation. The consequence is that the replacement ticket a
    founder mints immediately afterwards is issued INSIDE the second it just
    revoked, and is therefore born dead: the member joins, and is refused by
    every peer holding the revocation, for a reason nothing displays. Pushing
    the stamp to the cutoff costs at most one second of validity and removes
    the case entirely.

    The push is clamped to `now + CLOCK_SKEW` because a cutoff is only ever as
    trustworthy as the clock that wrote it. A founder key restored on a machine
    with a dead CMOS battery, or a VM rolled back to an old snapshot, signs a
    perfectly valid revocation dated years ahead; the signature is real, every
    peer merges it, and nothing in `verify_revocation` bounds `before` from
    above. Without the clamp the stamp follows it, `verify` refuses its own
    fresh ticket as "not valid yet", and the group can never issue another
    invite -- with no way back, since revocations are only ever unioned.
    """
    ticket = g.issue(caps=caps, ttl=ttl, subject=subject, now=ticket_stamp(g.gid))
    t = verify(ticket, expected_gid=g.gid)
    remember_issued(
        g.gid,
        jti=t.nonce,
        caps=sorted(t.caps),
        until=t.expires_at,
        subject=t.subject,
        at=t.issued_at,
    )
    return ticket, t


def _rotation_floor(gid: str) -> int:
    """The latest "everything before this" cutoff this machine knows of."""
    from worker_agent.revocation import RevocationList

    known = RevocationList(gid, _known_revocations(gid))
    return max((r.before for r in known.all() if r.before), default=0)


def remember_issued(
    gid: str,
    *,
    jti: str,
    caps: list[str],
    until: int,
    subject: str | None = None,
    at: int | None = None,
) -> None:
    """Note that a ticket was minted, so it can be named later.

    `at` is the ticket's OWN stamp, not the moment it was written down. The
    two differ by a second when a rotation pushed the stamp forward, and
    `Revocation.covers` judges by the ticket's -- so a record keeping wall
    clock would show a live ticket as revoked, or the reverse.
    """
    store = _load()
    key = parse_gid(gid)
    entries = [e for e in store.get("issued", {}).get(key, []) if e.get("jti") != jti]
    entries.insert(
        0,
        {
            "jti": jti,
            "caps": sorted(caps),
            "at": int(at if at is not None else time.time()),
            "until": int(until),
            "subject": subject or "",
        },
    )
    store.setdefault("issued", {})[key] = entries[:MAX_REMEMBERED_ISSUES]
    _save(store)


def _cmd_serve(args: argparse.Namespace) -> None:
    """Hold the queue for a group on this machine."""
    from worker_agent.p2p.discovery import for_ticket as discovery_for
    from worker_agent.p2p.node import GroupNode

    rec = _membership_or_die()
    try:
        gid = verify(rec["ticket"]).gid
        node = GroupNode(
            rec["ticket"],
            revocations=_known_revocations(gid),
            # The machine holding the queue is the one an operator is told to
            # inform first, and it was the one that forgot: it learned from
            # peers into memory and had no way to write any of it down.
            on_revocations=lambda records: _remember_revocations(gid, records),
            state_file=QUEUE_FILE,
        )
    except (ValueError, TicketError) as e:
        print(f"\n  Cannot serve: {e}\n")
        sys.exit(1)
    if node.revocations:
        print(
            f"  Holding {len(node.revocations)} revocation(s) - those tickets "
            "are refused at the handshake."
        )

    # Both checks happen BEFORE the banner. Printing "holding the queue" and
    # then dying on a missing import or a taken port tells the operator the
    # opposite of what happened, and the traceback scrolls past the banner.
    try:
        import uvicorn  # noqa: F401
    except ImportError:
        print("\n  uvicorn is not installed, so this machine cannot hold a queue.")
        print("      pip install -e .\n")
        sys.exit(1)

    # Open the firewall before claiming to be reachable. Measured on two real
    # machines: without this the node is invisible from anywhere else and
    # nothing in the system says why.
    from worker_agent.p2p.beacon import GROUP_PORT, advertised_endpoint
    from worker_agent.p2p.firewall import ensure_rules

    fw_ok, fw_msg = ensure_rules(args.port, GROUP_PORT)
    if not fw_ok:
        print(f"\n  WARNING — {fw_msg}\n")

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((args.host, args.port))
    except OSError as e:
        print(f"\n  Cannot listen on {args.host}:{args.port} — {e}")
        print("  Something else is using it, or pass --port.\n")
        sys.exit(1)
    finally:
        probe.close()

    async def main() -> None:
        # Relays first: a tunnel takes a moment to come up, and the address it
        # produces is part of what this node announces. Announcing before they
        # are ready would advertise the direct address only — exactly the case
        # the relays exist for.
        from worker_agent.p2p.discovery import relay_urls
        from worker_agent.p2p.relay_client import RelayTunnel

        tunnels = [RelayTunnel(url, node) for url in relay_urls(node.ticket)]
        for tunnel in tunnels:
            await tunnel.start()
        for tunnel in tunnels:
            await tunnel.wait_ready(10)
        reachable = [t.public_url for t in tunnels if t.public_url]

        beacon = discovery_for(
            node.ticket,
            node_id=node.node_id,
            endpoint=advertised_endpoint(args.host, args.port),
            relays=reachable,
        )
        announced = await beacon.start()
        print(f"\n  Holding the queue for {node.ticket.name!r}.")
        print(f"      listening  0.0.0.0:{args.port}")
        print(f"      announcing {'on the LAN' if announced else 'OFF (multicast unavailable)'}")
        for url in reachable:
            print(f"      relay      {url}")
        if tunnels and not reachable:
            print("      relay      NOT connected — members off this network cannot reach you")
        print(f"      firewall   {fw_msg}")
        if not announced:
            print("      members must be pointed here by hand:")
            print(f"          python -m worker_agent group join <ticket> --peer <this-ip>:{args.port}")
        print("      billing    none. A group settles nothing.\n")
        # stdout is block-buffered when this is not a terminal (a service
        # wrapper, a log file), so without this the banner surfaces only when
        # the process ends — i.e. exactly when it has stopped being true.
        sys.stdout.flush()
        try:
            await node.serve(host=args.host, port=args.port)
        finally:
            await beacon.stop()
            for tunnel in tunnels:
                await tunnel.stop()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n  Stopped. Queued jobs are saved — they come back when you serve again.\n")


def _cmd_submit(args: argparse.Namespace) -> None:
    from worker_agent.p2p.client import GroupTransport, GroupTransportError

    rec = _membership_or_die()
    params: dict[str, Any] = {}
    for item in args.param or []:
        if "=" not in item:
            print(f"  --param needs key=value, got {item!r}")
            sys.exit(1)
        key, value = item.split("=", 1)
        params[key] = value

    async def main() -> None:
        transport = GroupTransport(
            rec["ticket"], static_peers=list(rec.get("peers") or []) + list(args.peer or []),
            require_cap=CAP_SUBMIT,
            **_revocation_wiring(rec),
        )
        try:
            job_id = await transport.submit(args.type, args.model, params)
            print(f"\n  Queued {job_id}")
            print(f"      python -m worker_agent group status {job_id}\n")
        except GroupTransportError as e:
            print(f"\n  Could not queue it: {e}\n")
            sys.exit(1)
        finally:
            await transport.aclose()

    asyncio.run(main())


def _cmd_status(args: argparse.Namespace) -> None:
    from worker_agent.p2p.client import GroupTransport, GroupTransportError

    rec = _membership_or_die()

    async def main() -> None:
        transport = GroupTransport(
            rec["ticket"],
            static_peers=list(rec.get("peers") or []),
            require_cap=CAP_SUBMIT,
            **_revocation_wiring(rec),
        )
        try:
            info = await transport.status(args.job_id)
        except GroupTransportError as e:
            print(f"\n  {e}\n")
            sys.exit(1)
        finally:
            await transport.aclose()
        if not info.get("found"):
            print("\n  No peer in this group knows that job.\n")
            return
        print(f"\n  {args.job_id}  {info.get('state')}  {info.get('progress', 0) * 100:.0f}%")
        if info.get("error"):
            print(f"      error   {info['error']}")
        if info.get("result"):
            print(f"      result  {json.dumps(info['result'])[:400]}")
        print()

    asyncio.run(main())


def _cmd_fetch(args: argparse.Namespace) -> None:
    """Download a result and unseal it.

    A group result URL is not something `curl` can usefully follow any more:
    the artifact is encrypted before it leaves the worker that made it, under a
    key only members can derive. That is the point — a peer node is somebody's
    PC, and the token guarding the URL is a bearer credential — but it does
    mean the group needs its own way to collect a finished render, which is
    this.
    """
    import httpx

    from worker_agent.p2p.blobcrypt import BlobCryptError, blob_key, open_stream

    rec = _membership_or_die()
    try:
        ticket = verify(rec["ticket"])
    except TicketError as e:
        print(f"\n  Your ticket is no longer usable: {e}\n")
        sys.exit(1)
    if not ticket.psk:
        print("\n  This ticket carries no transport key, so nothing sealed can be opened.\n")
        sys.exit(1)

    # Parsed as a URL, not as "whatever follows the last slash". The token is
    # key material — a query string, a fragment or trailing whitespace would
    # otherwise be folded into it, derive a different key, and be reported as
    # "wrong key or tampered": a security-flavoured message for a typo.
    token = urlsplit(args.url.strip()).path.rstrip("/").rsplit("/", 1)[-1]
    if not token or not _TOKEN_RE.fullmatch(token):
        print(f"\n  {args.url!r} does not look like a group result URL.\n")
        sys.exit(1)
    out = Path(args.output or token)

    async def main() -> None:
        key = blob_key(ticket.psk, token)
        # Written to .part and renamed only after the terminator frame
        # authenticates, so a failed download never leaves a plausible-looking
        # file where a real result should be.
        tmp = out.with_suffix(out.suffix + ".part")
        if out.parent != Path(""):
            out.parent.mkdir(parents=True, exist_ok=True)
        try:
            async with httpx.AsyncClient(timeout=1800) as c, c.stream("GET", args.url) as r:
                if r.status_code != 200:
                    print(f"\n  The node answered {r.status_code} for that URL.\n")
                    sys.exit(1)
                with open(tmp, "wb") as fh:
                    async for plain in open_stream(r.aiter_bytes(), key):
                        fh.write(plain)
        except BlobCryptError as e:
            tmp.unlink(missing_ok=True)
            print(f"\n  Refusing that download: {e}\n")
            sys.exit(1)
        except httpx.HTTPError as e:
            tmp.unlink(missing_ok=True)
            print(f"\n  Could not reach the node: {e}\n")
            sys.exit(1)
        tmp.replace(out)
        print(f"\n  Saved {out}  ({out.stat().st_size} bytes, authenticated)\n")

    asyncio.run(main())


def _cmd_peers(args: argparse.Namespace) -> None:
    """Who is holding work right now. Also the answer to 'is multicast even
    working on this network', which is otherwise invisible."""
    from worker_agent.p2p.discovery import for_ticket as discovery_for

    rec = _membership_or_die()
    t = verify(rec["ticket"])

    async def main() -> None:
        beacon = discovery_for(
            t, node_id="probe", static_peers=list(rec.get("peers") or [])
        )
        ok = await beacon.start()
        if not ok:
            print("\n  Multicast is not available on this machine or network.")
            print("  Only peers given with --peer can be reached.\n")
        print(f"\n  Listening {args.wait}s for members of {t.name!r} ...")
        await asyncio.sleep(args.wait)
        found = beacon.peers()
        await beacon.stop()
        if not found:
            print("  Nobody is holding work.")
            print("  On the machine that should be: python -m worker_agent group serve\n")
            return
        for p in found:
            how = "configured" if p.static else f"seen {p.age:.0f}s ago"
            print(f"      {p.endpoint}   ({how})")
        print()

    asyncio.run(main())


def _cmd_doctor(args: argparse.Namespace) -> None:
    from worker_agent.p2p.doctor import main_doctor

    # Deliberately does NOT exit early when there is no membership — "you are
    # in no group" is itself a diagnosis, and the first one people need.
    main_doctor(active_membership(), args.port, args.wait)


def _cmd_firewall(args: argparse.Namespace) -> None:
    from worker_agent.p2p.doctor import main_firewall

    main_firewall(args.port, args.discovery_port)


def _cmd_rendezvous(args: argparse.Namespace) -> None:
    """Run a rendezvous server. Anyone can; that is what `custom` means.

    Needs no group and no ticket, and is not given one. It holds opaque HMAC'd
    frames keyed by the hash of a group id -- it cannot read them, forge one,
    route work, or say which groups it is holding. Running one for your own
    groups is a phone book, not a service they depend on.
    """
    import uvicorn

    from worker_agent.p2p.rendezvous import SERVER_TTL, build_app

    print()
    print(f"  Rendezvous for NAL groups on {args.host}:{args.port}")
    print(f"      entries expire after {int(SERVER_TTL)}s; nothing is stored on disk")
    print("      it cannot read, forge or route anything it holds")
    print()
    print("  Point a group at it when creating one:")
    print(
        '      group create "Name" --discovery custom '
        f"--node https://<this host>:{args.port}"
    )
    print()
    sys.stdout.flush()
    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="warning")


def _cmd_relay(args: argparse.Namespace) -> None:
    """Run a relay so members who cannot reach each other directly still can.

    Needs no group and no ticket, and — as with the rendezvous — is not given
    one. It knows opaque slots and moves bytes between the two sides of one; it
    has no concept of a destination, so there is no configuration under which it
    forwards anything anywhere else. See `worker_agent/p2p/relay.py`.

    It does carry every byte, which is real bandwidth. That is why this is a
    thing you run on your own always-on machine rather than something NAL
    provides by default.
    """
    from worker_agent.p2p.relay import (
        MAX_STREAMS,
        Relay,
        parse_trusted_proxy,
        require_forwarded_for_support,
    )

    # Every check before the banner, for the same reason `group node` does it:
    # printing "Trusting X-Forwarded-For from <x> and nowhere else" and then
    # dying out of `asyncio.run` tells the operator the opposite of what
    # happened, and the traceback scrolls the banner away.
    #
    # uvicorn FIRST, and that order is not cosmetic either. The proxy probe
    # imports `uvicorn.middleware.proxy_headers`, so with the checks the other
    # way round a machine without uvicorn got a raw `ModuleNotFoundError` --
    # which is an `ImportError`, not a `ValueError` or `RuntimeError`, so the
    # handler below did not catch it -- instead of the message eleven lines
    # down. That is the same defect, moved.
    try:
        import uvicorn  # noqa: F401
    except ImportError:
        print("\n  uvicorn is not installed, so this machine cannot run a relay.")
        print("      pip install -e .\n")
        sys.exit(1)
    try:
        allow = parse_trusted_proxy(args.trusted_proxy)
        if allow:
            # Its own loop: this runs before `asyncio.run(relay.serve(...))`
            # starts one, and the probe is a coroutine because the thing it
            # probes is ASGI.
            asyncio.run(require_forwarded_for_support())
    except (ValueError, RuntimeError) as exc:
        print(f"\n  {exc}\n")
        sys.exit(2)

    base = args.public_url.rstrip("/") if args.public_url else ""
    relay = Relay(
        public_base=base,
        max_bytes_per_slot=args.max_gb * (1 << 30) if args.max_gb else 0,
        token=args.token or "",
    )

    print()
    print(f"  Relay for NAL groups on {args.host}:{args.port}")
    print("      it cannot read an RPC, open an artifact, or tell which group a slot is")
    # "per slot", not "per member". Both numbers are counted on the `_Tunnel`,
    # and one node's tunnel carries every member of that group -- so the printed
    # promise named a unit the relay does not measure, and named it to the
    # operator deciding whether the cap is big enough.
    print(f"      at most {MAX_STREAMS} concurrent transfers per slot (a slot is one node)")
    if args.max_gb:
        print(f"      at most {args.max_gb} GB per slot per run")
    if args.token:
        print("      a token is required to bind — this relay is private")
    if not base:
        print()
        print("  No --public-url given, so members will be told a path only.")
        print("  Pass the address OTHER machines reach this one on — it is what")
        print("  members use to name the path they reach this relay by.")
    # Said plainly rather than implied by an https:// in the example. This
    # serves plain HTTP: a slot, a --token and every blob token are in the
    # clear on the wire without a TLS terminator, and the earlier version
    # printed an https:// address next to a server that does not speak it.
    # A terminator changes who the relay thinks its peers are, and that is
    # the value the node buckets on when it decides whose session to evict.
    # Printed next to the terminator advice because that is where an operator
    # decides it, and silence here is the wrong default in both directions.
    if allow:
        print()
        print(f"  Trusting X-Forwarded-For from {', '.join(allow)} and nowhere else.")
        # Conditional, because this end cannot see the terminator's config. If
        # it does not set the header, every member still collapses to its
        # address; if it PASSES THROUGH what the peer sent instead of appending,
        # the peer names itself. Both are deployment facts, and stating them as
        # achieved -- which the previous two lines did -- is the same class of
        # unverified security claim this flag's validation exists to stop.
        print("      IF it sets the header (append, do not pass through), members")
        print("      behind it keep their own addresses, so an attacker holding")
        print("      someone's ticket does not also inherit their bucket")
        print("      IF each member was invited with its OWN ticket - one invite")
        print("      copied to several machines puts them in one bucket anyway")
        print("      NONE of these may be an address a MEMBER connects from, and")
        print("      that includes ANY address of this machine - loopback and the")
        print("      LAN address alike - if a member also runs on this host")
    print()
    if base.startswith("https://"):
        print("  Put a TLS terminator in front of this — it serves plain HTTP.")
        if not allow:
            print("  Pass --trusted-proxy <its address> too. Without it every member")
            print("  behind the terminator shares one address. That does not merge")
            print("  them so long as each was invited with its own ticket - a node")
            print("  buckets on the ticket first - but it does hand an attacker")
            print("  holding a member's ticket that member's bucket free.")
    else:
        print("  This serves plain HTTP. Slots, --token and blob tokens are visible")
        print("  to anything on the path. Put a TLS terminator in front of it and")
        print("  pass that address as --public-url before using it off a LAN.")
    print()
    print("  Point a group at it when creating one:")
    print(
        '      group create "Name" --discovery custom --node https://<rendezvous> '
        f"--relay {base or f'https://<this host>:{args.port}'}"
    )
    print()
    sys.stdout.flush()
    # Through `Relay.serve`, never `uvicorn.run`: the proxy-header decision
    # lives there, and a second entry point is a second default. This was
    # `uvicorn.run(relay.app, ...)` and `serve` was unreachable, so the
    # mitigation was real, tested, and never executed by the product.
    asyncio.run(relay.serve(host=args.host, port=args.port, trusted_proxy=args.trusted_proxy))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m worker_agent group",
        description="Offline trusted groups: no central service, no billing.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="create a group (you become its founder)")
    c.add_argument("name")
    # OFFERED, not DISCOVERY_PROFILES: a withdrawn profile is still parsed
    # from an existing ticket, but is not something to create a new group on.
    c.add_argument("--discovery", choices=OFFERED_PROFILES, default="lan")
    c.add_argument("--node", action="append", help="rendezvous node (custom profile)")
    c.add_argument("--relay", action="append", help="relay for peers behind hostile NAT")
    c.set_defaults(func=_cmd_create)

    i = sub.add_parser("issue", help="mint a ticket to hand to a member")
    i.add_argument("--name", help="which group, if this machine founded several")
    i.add_argument("--days", type=int, default=14)
    i.add_argument(
        "--subject",
        help="who this ticket is for, e.g. laptop-7 (a label; groups it for "
        "revocation, does not restrict who can use it)",
    )
    i.add_argument("--submit-only", action="store_true", help="may queue work, not run it")
    i.add_argument("--execute-only", action="store_true", help="may run work, not queue it")
    i.set_defaults(func=_cmd_issue)

    n = sub.add_parser("inspect", help="read a ticket someone sent you")
    n.add_argument("ticket")
    n.add_argument("--gid", help="the group id the founder gave you out of band")
    n.set_defaults(func=_cmd_inspect)

    j = sub.add_parser("join", help="use a ticket: this machine joins the group")
    j.add_argument("ticket")
    j.add_argument("--gid", help="the group id the founder gave you out of band")
    j.add_argument("--peer", action="append", help="HOST:PORT of a node, if multicast is blocked")
    j.set_defaults(func=_cmd_join)

    sv = sub.add_parser("serve", help="hold the group's queue on this machine")
    sv.add_argument("--port", type=int, default=47900)
    sv.add_argument("--host", default="0.0.0.0")
    sv.set_defaults(func=_cmd_serve)

    sm = sub.add_parser("submit", help="queue a job for the group")
    sm.add_argument("--model", required=True)
    sm.add_argument("--type", default="", help="job type; defaults to the model")
    sm.add_argument("--param", action="append", help="key=value, repeatable")
    sm.add_argument("--peer", action="append", help="HOST:PORT of a node")
    sm.set_defaults(func=_cmd_submit)

    ft = sub.add_parser("fetch", help="download and unseal a finished result")
    ft.add_argument("url", help="the result_url a completed job reported")
    ft.add_argument("-o", "--output", help="where to write it (default: the token)")
    ft.set_defaults(func=_cmd_fetch)

    st = sub.add_parser("status", help="ask after a job you queued")
    st.add_argument("job_id")
    st.set_defaults(func=_cmd_status)

    pr = sub.add_parser("peers", help="who in this group is holding work")
    pr.add_argument("--wait", type=int, default=7, help="seconds to listen")
    pr.set_defaults(func=_cmd_peers)

    d = sub.add_parser("doctor", help="why is my group not forming")
    d.add_argument("--port", type=int, default=47900, help="the node port to check")
    d.add_argument("--wait", type=int, default=8, help="seconds to listen for a peer")
    d.set_defaults(func=_cmd_doctor)

    fw = sub.add_parser("firewall", help="open the inbound ports a group needs")
    fw.add_argument("--port", type=int, default=47900)
    fw.add_argument("--discovery-port", type=int, default=47901)
    fw.set_defaults(func=_cmd_firewall)

    rv = sub.add_parser("rendezvous", help="run a rendezvous server for groups off one LAN")
    rv.add_argument("--port", type=int, default=47902)
    rv.add_argument("--host", default="0.0.0.0")
    rv.set_defaults(func=_cmd_rendezvous)

    rk = sub.add_parser("revoke", help="take back a ticket (founder only)")
    rk.add_argument("--jti", help="the ticket id from `group inspect`")
    rk.add_argument("--subject", help="every ticket issued to this name")
    rk.add_argument(
        "--everything-before-now",
        action="store_true",
        help="every ticket issued so far - the alternative to rotating the key",
    )
    rk.add_argument("--why", default="", help="recorded in the signed statement")
    rk.add_argument("--name", help="which group, if this machine founded several")
    rk.set_defaults(func=_cmd_revoke)

    iss = sub.add_parser("issued", help="tickets this machine handed out")
    iss.add_argument("--name", help="which group, if this machine founded several")
    iss.set_defaults(func=_cmd_issued)

    rl = sub.add_parser("revocations", help="what this machine knows has been revoked")
    rl.set_defaults(func=_cmd_revocations)

    pf = sub.add_parser("prefer", help="which group's work this machine takes first")
    pf.add_argument("name", help="group name, or the start of its id")
    pf.add_argument(
        "--priority",
        type=int,
        default=0,
        help="lower goes first; groups sharing a number take turns (default 0)",
    )
    pf.set_defaults(func=_cmd_prefer)

    rly = sub.add_parser("relay", help="run a relay for members behind NAT")
    rly.add_argument("--host", default="0.0.0.0")
    rly.add_argument("--port", type=int, default=RELAY_PORT)
    rly.add_argument(
        "--public-url",
        default="",
        help="the address other machines reach this one on, e.g. https://relay.example:47903",
    )
    rly.add_argument(
        "--max-gb", type=int, default=0, help="cap bytes carried per slot (0 = no cap)"
    )
    rly.add_argument(
        "--token", default="", help="require this token to bind a slot (a private relay)"
    )
    rly.add_argument(
        "--trusted-proxy",
        default="",
        help="IP address of the TLS terminator in front of this relay, if any; "
        "comma-separated for several. Not a network — a range that can contain a "
        "member lets that member name itself",
    )
    rly.set_defaults(func=_cmd_relay)

    s = sub.add_parser("show", help="groups founded or joined on this machine")
    s.set_defaults(func=_cmd_show)
    return p


def _make_output_unbreakable() -> None:
    """No `print` in this CLI may raise because of the console code page.

    This module prints em dashes in about sixty places, and a stream whose
    encoding cannot represent one turns `print` into `UnicodeEncodeError` --
    which, unlike a lost log line, kills the command and replaces the output
    with a traceback.

    The mechanism is narrower than the comment that used to sit beside
    `secretfile._warn_unrestricted`, which said a redirected stream on a
    Russian-locale box is cp866. It is not: a redirected stream takes
    `locale.getpreferredencoding(False)`, cp1251 on ru-RU, and cp1251 encodes
    U+2014 as 0x97. The pages that refuse it are the OEM ones -- cp866, cp437,
    cp850 -- which a stream gets when PYTHONIOENCODING or
    PYTHONLEGACYWINDOWSSTDIO names one, and on locales whose ANSI page lacks
    it. A worker runs on machines nobody here configured.

    So: fix the stream once rather than the strings sixty times, and keep the
    output readable (`backslashreplace`, not `replace`) when it happens.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            # Not a TextIOWrapper, or already detached. Nothing to harden, and
            # failing to harden output is not a reason to refuse to run.
            pass


def main(argv: list[str] | None = None) -> None:
    _make_output_unbreakable()
    args = build_parser().parse_args(argv)
    args.func(args)
