"""One place that decides how a group finds itself.

There were four: the `serve` command, the `peers` command, the panel's serve
route and the panel's doctor each built a `Beacon` by hand with slightly
different arguments. That was survivable while LAN multicast was the only
option; the moment a second mechanism exists it becomes four places to add it
to and four places to get it wrong — and the doctor diagnosing a different
discovery than the worker actually uses is the worst possible bug in a tool
whose entire job is to tell you why discovery failed.

So the profile in the ticket is read exactly once, here.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from worker_agent.group import WITHDRAWN_PROFILES, Ticket
from worker_agent.p2p.beacon import Beacon, StaticOnly
from worker_agent.p2p.rendezvous import Both, Rendezvous

logger = logging.getLogger("worker-agent.p2p.discovery")


def rendezvous_nodes(ticket: Ticket) -> list[str]:
    """Which rendezvous servers this ticket says to use.

    `custom` carries its own list and is refused at creation without one.
    `nal` means "the one NAL runs", which is a deployment detail rather than
    something to bake into a ticket, so it comes from config — and if that is
    unset we say so instead of inventing a hostname that would simply fail to
    resolve on every member at once.
    """
    profile = ticket.discovery.profile
    if profile == "custom":
        return list(ticket.discovery.nodes)
    if profile == "nal":
        if ticket.discovery.nodes:
            return list(ticket.discovery.nodes)
        try:
            from worker_agent import config

            url = str(getattr(config, "GROUP_RENDEZVOUS_URL", "") or "").strip()
        except Exception:  # noqa: BLE001
            url = ""
        return [url] if url else []
    return []


def relay_urls(ticket: Ticket) -> list[str]:
    """Relays this group offers, most preferred first.

    The founder's choice travels in the ticket (`Discovery.relays`, which has
    existed since the ticket format was written). `NAL_NET_GROUP_RELAY_URL`
    covers the `nal` profile for the same reason the rendezvous has an
    override: a deployment address does not belong baked into every ticket a
    founder ever signed.

    Capped, because a node holds one idle WebSocket per relay and three is
    already more redundancy than a group needs.
    """
    urls = [u for u in ticket.discovery.relays if u]
    if ticket.discovery.profile == "nal":
        from_env = os.environ.get("NAL_NET_GROUP_RELAY_URL", "").strip()
        if from_env and from_env not in urls:
            urls.append(from_env)
    return urls[:3]


def for_ticket(
    ticket: Ticket,
    *,
    node_id: str,
    endpoint: str = "",
    relays: list[str] | None = None,
    static_peers: list[str] | None = None,
    client: Any | None = None,
) -> Any:
    """Build the discovery this ticket asks for.

    `endpoint` is what this machine announces as. Leave it empty on a machine
    that only executes work: it then listens and never advertises, which is
    correct — a member with no queue is not somewhere to send jobs.

    Everything returned here answers the same four calls — `start`, `peers`,
    `wait_for_peer`, `stop` — so no caller has to know which mechanism it got.
    """
    profile = ticket.discovery.profile
    psk = ticket.psk or b""
    statics = list(static_peers or [])

    lan = Beacon(ticket.gid, psk, node_id=node_id, endpoint=endpoint, static_peers=statics)

    if profile == "lan":
        return lan

    if profile in ("custom", "nal"):
        nodes = rendezvous_nodes(ticket)
        if not nodes:
            logger.warning(
                "Discovery profile %r names no rendezvous server%s — falling back "
                "to the local network only.",
                profile,
                " and NAL_NET_GROUP_RENDEZVOUS_URL is unset" if profile == "nal" else "",
            )
            return lan
        remote = Rendezvous(
            ticket.gid,
            psk,
            nodes,
            node_id=node_id,
            endpoint=endpoint,
            # Relay addresses go out through the sealed envelope only; the
            # multicast beacon never carries one. See `Rendezvous.relays`.
            relays=list(relays or []),
            client=client,
        )
        # Both, not either. A group normally has some machines on one wire and
        # some elsewhere, and asking the user to pick a profile per machine is
        # asking them to model their own network.
        return Both(lan, remote)

    # `dht` is named in the ticket format, was never implemented, and has been
    # withdrawn -- see the note in `group.py`. Behaviour here is deliberately
    # unchanged: quietly degrading to LAN would be the worst outcome, a group
    # that believes it is reachable across the internet and is not.
    if not statics:
        if profile in WITHDRAWN_PROFILES:
            logger.warning(
                "This group was created with the %r discovery profile, which was "
                "never implemented and has been withdrawn. Ask the founder to "
                "re-create it (%s), or pass peers by address with --peer.",
                profile,
                WITHDRAWN_PROFILES[profile],
            )
        else:
            logger.warning(
                "Discovery profile %r is not implemented — this machine can only "
                "reach peers given by address.",
                profile,
            )
    return StaticOnly(statics)


__all__ = ["for_ticket", "relay_urls", "rendezvous_nodes"]
