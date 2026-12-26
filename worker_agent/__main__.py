"""Entry point: python -m worker_agent"""

import asyncio
import logging
import sys
from typing import NamedTuple

from worker_agent.console import make_console_utf8

# Before anything prints. See worker_agent/console.py: on a Windows console
# with a legacy code page the dashboard's box characters are unencodable, and
# the UnicodeEncodeError comes out of `run_worker` before the poll loop -- so
# the worker registers, opens its local API, and never asks for a job. The
# guard lives in a module rather than here because this entry point is not the
# only way in: anything importing `run_worker` needs it too, and that is how
# the failure was found a second time.
make_console_utf8()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# The agent long-polls the hub every ~10s and the local engine every ~2.7s, and
# httpx logs one INFO line per request. That is roughly 25 lines a minute of
# pure noise, which is the entire reason a real failure scrolls out of the log
# before anyone reads it. Failures still surface: httpx logs errors on its own
# logger at WARNING and the agent logs the outcome itself.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _do_login() -> None:
    """`python -m worker_agent login` — password-free web onboarding via the
    OAuth device flow. Opens the browser, the user approves, the worker stores
    the token. No password or API key is ever typed on the command line."""
    from worker_agent.auth import AuthError, login_device
    from worker_agent.config import get_active_config, save_config

    cfg = get_active_config()
    try:
        info = login_device(open_browser="--no-browser" not in sys.argv)
    except AuthError as e:
        print(f"\n  Login failed: {e}\n")
        sys.exit(1)

    cfg.api_key = info["api_key"]
    cfg.user_id = int(info["user_id"])
    cfg.email = info["email"]
    if hasattr(cfg, "refresh_token"):
        cfg.refresh_token = info.get("refresh_token", "")
    save_config(cfg)
    print(f"\n  Logged in as {cfg.email} (user_id={cfg.user_id}).")
    print("  Start the worker with:  python -m worker_agent\n")


def _build_transport(
    cfg, *, group_recs, use_hub: bool, use_free: bool = False, hub_serve: str | None = None
):
    """Decide where this worker gets its jobs.

    Returns None to mean "the default", which `run_worker` reads as the hub —
    that keeps the ordinary logged-in-worker path exactly as it was, including
    who owns and closes the transport.

    The choice is the feature: a machine can be in one or more groups with no
    NAL account at all, on the network with no group, or — the case this was
    asked for — both at once, taking network work only while its own groups
    are quiet.
    """
    from worker_agent.p2p.client import GroupTransport

    log = logging.getLogger("worker-agent")
    # Paired at construction, not zipped afterwards. `zip(group_recs, groups,
    # strict=False)` silently mis-aligned as soon as ONE ticket was unusable:
    # with records [A, B, C] and B skipped, `groups` is [tA, tC] and the zip
    # yields (A, tA) and (B, tC) -- transport C built with B's name and B's
    # priority, so it lands in the wrong tier and every log line about it names
    # the wrong group. `strict=False` guarantees no exception, so the operator
    # sees only the "cannot be used" line for B and none of the consequences.
    # Billing is unaffected -- `key` reads the transport's own gid -- but the
    # user's explicit priority is silently disregarded.
    groups: list[tuple[dict, object]] = []
    for rec in group_recs:
        try:
            from worker_agent.group_cli import _revocation_wiring

            groups.append(
                (
                    rec,
                    GroupTransport(
                        rec["ticket"],
                        static_peers=list(rec.get("peers") or []),
                        # A worker polls its group for hours. It is the machine
                        # most likely to meet a peer holding a revocation nobody
                        # here has seen, so it is the one that should write it
                        # down.
                        **_revocation_wiring(rec),
                    ),
                )
            )
        except ValueError as e:
            # One unusable ticket must not take the other groups down with it.
            # Named, so the operator knows which one to fix.
            log.error(
                "Group %r cannot be used (%s) — skipping it. "
                "Fix with: python -m worker_agent group join <ticket>",
                rec.get("name") or rec.get("gid", "")[:8],
                e,
            )

    if not groups and group_recs:
        print("\n  None of this machine's group tickets are usable.\n")
        sys.exit(1)

    # The hubs, in the order they are asked: the paid network, then the free
    # pool. Each is its own tier after every group, so a group's work is never
    # billed, and free work only fills time the paid hub had nothing for.
    hubs = _hub_sources(cfg, use_hub=use_hub, use_free=use_free, hub_serve=hub_serve)

    if not groups:
        if not hubs:
            return None
        if len(hubs) == 1 and hubs[0][0] == "nal-net":
            if hub_serve is None:
                # The paid hub alone: "the default", exactly as it always was.
                return None
            # The paid hub alone, narrowed by the owner's choice. `run_worker`
            # builds its default transport without one, so hand it ours.
            log.info("Working for SWARM, narrowed to: %s.", hub_serve)
            return hubs[0][1]
        if len(hubs) == 1:
            log.info("Working for one hub: %s.", cfg.free_pool_url)
            return hubs[0][1]

    if len(groups) == 1 and not hubs:
        # One group, no hub: hand the loop the transport directly. A
        # MultiTransport around a single source would work identically and
        # would put a file on disk for an ownership map that cannot be
        # ambiguous.
        only = groups[0][1]
        log.info(
            "Working for group %r only — nothing leaves this network.",
            only.group_name or only.gid[:8],
        )
        return only

    from worker_agent.config import WORKER_DIR
    from worker_agent.transport_multi import MultiTransport, Source

    # Tier 0 is every group, sharing fairly among themselves; the hubs come
    # last, always, which is what keeps a group's work from ever being billed.
    # A `priority` on the membership record moves a group into its own earlier
    # tier — `active_memberships` has already sorted by it.
    sources = [
        Source(
            name=f"group:{rec.get('name') or rec.get('gid', '')[:8]}",
            transport=transport,
            tier=int(rec.get("priority") or 0),
            # The gid, not the name: two groups may legitimately share a name,
            # and this key decides where a finished job is reported.
            key=f"group:{transport.gid}",
        )
        for rec, transport in groups
    ]
    # The key is where a finished job is reported, so the two hubs must never
    # share one: a free job reported to the paid hub would be refused there,
    # and the other way round would deliver paid work to a pool that pays nothing.
    for key, transport in hubs:
        last = max((s.tier for s in sources), default=-1) + 1
        sources.append(Source(name=key, transport=transport, tier=last, key=key))
    log.info(
        "Working for %s — in that order.",
        ", then ".join(
            ([f"{len(groups)} group(s)"] if groups else []) + [key for key, _ in hubs]
        ),
    )

    return MultiTransport(sources, state_file=WORKER_DIR / "job-owners.json")


class SourcePlan(NamedTuple):
    use_hub: bool
    use_free: bool
    group_recs: list
    # The paid hub's `serve` parameter; None means "send none" (everything).
    hub_serve: str | None
    # The owner's saved choice was applied (no source flag overrode it).
    by_choice: bool


def _paid_hub_serve(serve: dict, *, local_gids: set[str]) -> str | None:
    """The paid hub's `serve` parameter for the owner's choice.

    None for the default choice -- no parameter at all, so a worker whose owner
    never touched the checkboxes sends exactly the request it always sent. An
    empty string means "nothing on the paid hub", and the caller then does not
    poll it at all rather than send a request that can only come back empty.

    Private work before open work: the hub dequeues in the order named.
    """
    from worker_agent.config import serve_is_default

    if serve_is_default(serve):
        return None
    tokens: list[str] = []
    if serve["own"]:
        tokens.append("mine")
    if serve["groups"] is None:
        tokens.append("groups")
    else:
        # A chosen id that is not one of this machine's local groups is a hub
        # workspace. Naming one the owner has since left is harmless: the hub
        # intersects every token with the memberships it holds.
        tokens.extend(g for g in serve["groups"] if g not in local_gids)
    if serve["public"]:
        tokens.append("public")
    return ",".join(tokens)


def _plan_sources(cfg, *, group_only, hub_only, free_only, no_free, memberships) -> SourcePlan:
    """Where this worker takes work from: the flags, else the owner's choice.

    A source flag (`--group-only`, `--hub-only`, `--free-only`) is someone at a
    command line saying exactly what to serve, so it wins and the saved choice
    is not consulted -- no filtering, no `serve` parameter. `--no-free-pool`
    only ever narrows, so it combines with the saved choice.

    With no source flag the saved choice decides (`WorkerConfig.serve`):

    * the free pool only if `free_pool` is ticked (and a pool is configured);
    * local groups: all of them for `groups: null`, else only the chosen gids;
    * the paid hub iff it has something to serve: own account, public, all
      groups (`null` includes hub groups), or at least one chosen id that is
      not a local gid -- i.e. a hub workspace.
    """
    hub_ready = cfg.is_authenticated and cfg.is_provisioned
    if group_only or hub_only or free_only:
        group_recs = [] if (hub_only or free_only) else memberships()
        use_hub = hub_ready and not group_only and not free_only
        use_free = cfg.free_pool_ready and not group_only and not no_free
        return SourcePlan(use_hub, use_free, group_recs, None, False)

    serve = cfg.serve
    every_group = memberships()
    local_gids = {str(r.get("gid") or "") for r in every_group}
    if serve["groups"] is None:
        group_recs = every_group
    else:
        chosen = set(serve["groups"])
        group_recs = [r for r in every_group if str(r.get("gid") or "") in chosen]
    hub_serve = _paid_hub_serve(serve, local_gids=local_gids)
    use_hub = hub_ready and hub_serve != ""
    use_free = cfg.free_pool_ready and serve["free_pool"] and not no_free
    return SourcePlan(use_hub, use_free, group_recs, hub_serve if use_hub else None, True)


def _choose_sources(cfg, *, group_only, hub_only, free_only, no_free, memberships):
    """`(use_hub, use_free, group_recs)` -- see `_plan_sources`.

    `--hub-only` keeps its meaning -- no groups -- and still serves both hubs.
    `--free-only` is the free pool and nothing else; `--no-free-pool` is
    everything but.
    """
    plan = _plan_sources(
        cfg,
        group_only=group_only,
        hub_only=hub_only,
        free_only=free_only,
        no_free=no_free,
        memberships=memberships,
    )
    return plan.use_hub, plan.use_free, plan.group_recs


def _hub_sources(
    cfg, *, use_hub: bool, use_free: bool, hub_serve: str | None = None
) -> list[tuple[str, object]]:
    """`(key, transport)` for each hub this worker serves, paid first.

    Only the paid hub is told `serve`. The free pool is one pool: whether it is
    served is decided by whether it is polled at all.
    """
    from worker_agent.transport import HubTransport

    hubs: list[tuple[str, object]] = []
    if use_hub:
        hubs.append(("nal-net", HubTransport(cfg.hub_url, cfg.api_key, serve=hub_serve)))
    if use_free:
        hubs.append(("nal-net-free", HubTransport(cfg.free_pool_url, cfg.free_pool_credential)))
    return hubs


def _refuse_the_choice(cfg, plan: SourcePlan, *, hub_ready: bool) -> str:
    """Why the owner's choice cannot start a worker, or "" when it can.

    Refused rather than started: a worker that polls nothing looks, from the
    panel, exactly like one that is simply not being sent work.

    Only about the saved choice. A machine that has no work source at all --
    not logged in, in no group, no pool key -- is left to the "not set up yet"
    message below, which knows how to get it set up.
    """
    from worker_agent.config import serve_is_empty

    if not plan.by_choice:
        return ""
    serve = cfg.serve
    if serve_is_empty(serve):
        return (
            "\n  Nothing is ticked under 'Where my card works', so this card would work"
            "\n  for nobody. Tick at least one in the panel and start again.\n"
        )
    if plan.use_hub or plan.use_free or plan.group_recs:
        return ""
    reachable_before = hub_ready or cfg.free_pool_ready or bool(serve["groups"])
    if not reachable_before:
        return ""
    lines = ["", "  Nothing ticked under 'Where my card works' can be served from here:"]
    if serve["free_pool"] and not cfg.free_pool_ready:
        lines.append("  - the SWARM free pool is not configured (log in, or set SWARM_HUB_KEY);")
    if not serve["free_pool"] and cfg.free_pool_ready:
        lines.append("  - the SWARM free pool is not ticked;")
    if (serve["own"] or serve["public"]) and not hub_ready:
        lines.append("  - your own account and public SWARM need you to be logged in;")
    if serve["groups"]:
        lines.append("  - the ticked groups are not ones this machine can reach any more;")
    lines.append("  Change the choice in the panel, and start again.")
    lines.append("")
    return "\n".join(lines)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "login":
        _do_login()
        return

    # Groups need no NAL account, so this has to come BEFORE the login gate
    # below — requiring a login to create an offline group would defeat the
    # point of having one.
    if len(sys.argv) > 1 and sys.argv[1] == "group":
        from worker_agent.group_cli import main as group_main

        group_main(sys.argv[2:])
        return

    argv = sys.argv[1:]
    group_only = "--group-only" in argv
    hub_only = "--hub-only" in argv
    free_only = "--free-only" in argv

    from worker_agent.config import get_active_config
    from worker_agent.group_cli import active_memberships

    cfg = get_active_config()
    plan = _plan_sources(
        cfg,
        group_only=group_only,
        hub_only=hub_only,
        free_only=free_only,
        no_free="--no-free-pool" in argv,
        memberships=active_memberships,
    )
    use_hub, use_free, group_recs = plan.use_hub, plan.use_free, plan.group_recs
    hub_ready = cfg.is_authenticated and cfg.is_provisioned

    refusal = _refuse_the_choice(cfg, plan, hub_ready=hub_ready)
    if refusal:
        print(refusal)
        sys.exit(1)

    if free_only and not use_free:
        print("\n  --free-only, but no free pool is configured.")
        print("  Set SWARM_HUB_KEY to a pool key, or log in: python -m worker_agent login\n")
        sys.exit(1)

    if not group_recs and not hub_ready and not use_free:
        # There are two ways to run a worker now, and a message that only knows
        # about one of them sends people to log in for something that needs no
        # account at all.
        if not cfg.is_authenticated:
            print("\n  This worker is not set up yet. Two ways to run it:\n")
            print("  Join a trusted group — no account, nothing leaves your network:")
            print("      python -m worker_agent group join <ticket>\n")
            print("  Or work for the shared SWARM network, with a NAL account:")
            print("      python -m worker_agent login\n")
            print("  Or serve your own hub (SWARM Lite) with the key it gave you:")
            print("      set SWARM_HUB_URL=http://your-hub:8787 and SWARM_HUB_KEY=nfp_...")
            print("      then  python launcher.py start-earn\n")
        else:
            print("\n  Worker not provisioned with the SWARM hub.")
            print("  Run the launcher and select 'Start working' to provision,")
            print("  or join a group: python -m worker_agent group join <ticket>\n")
        sys.exit(1)

    if group_only and not group_recs:
        print("\n  --group-only, but this machine is not in a group.\n")
        sys.exit(1)

    from worker_agent.agent import run_worker

    transport = _build_transport(
        cfg,
        group_recs=group_recs,
        use_hub=use_hub,
        use_free=use_free,
        hub_serve=plan.hub_serve,
    )

    async def _run() -> None:
        try:
            await run_worker(cfg, transport)
        finally:
            # run_worker closes only what it opened, so a transport built here
            # is ours to close.
            if transport is not None:
                await transport.aclose()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
