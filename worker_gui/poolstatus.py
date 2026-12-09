"""Whether the card is actually taking work in each pool the owner ticked.

Pure: everything it knows is handed in, so the rules can be tested without a
worker, a hub or a disk. `server._pools_status` gathers the facts.

Three sources, and the rules that bind them:

* **the saved choice** (`WorkerConfig.serve`) -- only ever says "not ticked",
  or that a ticked pool cannot be reached from here (not logged in, no free
  pool configured). It never says a pool is working: ticked is not working.
* **the agent's own view** (`.worker/pool-status.json`, see
  `worker_agent/pool_status.py`) -- the last answer each source gave, the job
  in hand, and whether the machine is ready. Missing, stale, or written by an
  earlier run, it is UNKNOWN, never "offline".
* **the hub's row for this worker** (`GET /api/workers/mine`, on the paid hub
  and on the free pool, which answers the same route) -- whether the
  dispatcher will hand it work, and why not. A hub that cannot be reached
  adds nothing and removes nothing: it is reported beside the agent's view,
  not instead of it.
"""

from __future__ import annotations

from typing import Any

PAID_HUB = "nal-net"
FREE_POOL = "nal-net-free"

# The owner's words. `state` is the stable code the page keys on.
TEXT = {
    "not_ticked": "",
    "working": "Working",
    "waiting": "Waiting for jobs",
    "busy_elsewhere": "Busy with a job from another pool",
    "not_ready": "Not ready",
    "starting": "Starting",
    "stopped": "Worker stopped",
    "not_logged_in": "Not logged in",
    "not_configured": "Free pool not configured",
    "rate_limited": "Rate-limited",
    "rejected": "Refused",
    "unreachable": "Hub unreachable",
    "no_peers": "No group peers reachable",
    "not_served": "Not served by the running worker",
    "error": "Error",
    "unknown": "Unknown",
}

# Good, in progress, and bad -- for the colour of the tag, nothing else.
TONE = {
    "working": "ok",
    "waiting": "ok",
    "busy_elsewhere": "ok",
    "starting": "part",
    "unknown": "part",
    "stopped": "part",
    "not_served": "part",
    "not_ticked": "",
}

# What a readiness reason means to the person who can fix it.
_READINESS_WORDS = {
    "draining": "paused -- not taking new work",
    "disk_full": "disk_full",
}

_AGENT_WHY = {
    "stopped": "The worker is not running.",
    "missing": "The worker has not reported its state yet (an older agent, or it is still starting).",
    "stale": "The worker's last report is too old to go by.",
}


def _entry(state: str, detail: str = "", **extra: Any) -> dict[str, Any]:
    text = TEXT.get(state, state)
    out = {"state": state, "text": text, "tone": TONE.get(state, "no"), "detail": detail}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def _readiness_text(readiness: dict[str, Any] | None) -> str:
    reason = str((readiness or {}).get("reason") or "unspecified")
    evidence = (readiness or {}).get("evidence") or {}
    words = _READINESS_WORDS.get(reason, reason)
    if reason == "disk_full" and evidence:
        free, need = evidence.get("free_gb"), evidence.get("required_gb")
        if free is not None and need is not None:
            words += f" ({free} GB free, {need} GB needed on {evidence.get('path', 'a volume')})"
    return words


def _hub_view(hub: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the hub said about this worker, shaped for the page. None: not asked."""
    if hub is None:
        return None
    if not hub.get("ok"):
        return {"known": False, "error": str(hub.get("error") or "the hub did not answer")[:200]}
    row = hub.get("row")
    if row is None:
        return {"known": True, "listed": False}
    view: dict[str, Any] = {
        "known": True,
        "listed": True,
        "online": row.get("online"),
        "heartbeating": row.get("heartbeating"),
        "not_ready_reason": row.get("not_ready_reason"),
    }
    # The paid hub says whether this machine is paid, and why not. Absent on the
    # free pool and on a hub one version behind -- absent, not False.
    if "payable" in row:
        view["payable"] = row.get("payable")
        view["payout_blocked_reason"] = row.get("payout_blocked_reason")
    return view


def _from_agent(
    key: str,
    agent: dict[str, Any],
    labels: dict[str, str],
) -> dict[str, Any]:
    """This pool's state from a fresh agent report."""
    sources = agent.get("sources") or {}
    rec = sources.get(key)
    if not isinstance(rec, dict):
        return _entry(
            "not_served",
            "The running worker was started without this pool -- it applies when the worker restarts.",
        )
    job = agent.get("job") or {}
    if agent.get("busy") and job.get("source") == key:
        return _entry("working", f"job {str(job.get('id', ''))[:8]}")
    readiness = agent.get("readiness")
    if isinstance(readiness, dict) and readiness.get("ready") is False:
        entry = _entry("not_ready", _readiness_text(readiness), reason=readiness.get("reason"))
        entry["text"] = f"Not ready: {readiness.get('reason') or 'unspecified'}"
        return entry
    outcome = str(rec.get("outcome") or "")
    detail = str(rec.get("detail") or "")
    status = rec.get("status_code")
    if status is not None:
        detail = f"HTTP {status}" + (f": {detail}" if detail else "")
    if agent.get("busy"):
        other = labels.get(str(job.get("source") or ""), str(job.get("source") or "another pool"))
        if outcome in ("waiting", "working", "starting"):
            return _entry("busy_elsewhere", f"busy with a job from {other}")
    if outcome == "working":
        # The job it was working on has ended; the source did not stop answering.
        outcome = "waiting"
    if outcome == "unreachable" and key.startswith("group:"):
        entry = _entry("unreachable", detail)
        entry["text"] = "Group unreachable"
        return entry
    if outcome in TEXT:
        return _entry(outcome, detail)
    return _entry("unknown", f"unrecognised report {outcome!r}")


def _refine_with_hub(entry: dict[str, Any], hub: dict[str, Any] | None) -> dict[str, Any]:
    """Add the hub's word to a hub pool's entry. Never blanks the agent's."""
    view = _hub_view(hub)
    if view is None:
        return entry
    entry["hub"] = view
    if not view.get("known") or not view.get("listed"):
        return entry
    if entry["state"] == "waiting" and view.get("online") is False:
        # The agent polls happily and the dispatcher skips it: the hub's reason
        # is the one that explains an idle card.
        reason = view.get("not_ready_reason")
        entry.update(
            _entry(
                "not_ready",
                f"the hub is not handing it work{': ' + str(reason) if reason else ''}",
                hub=view,
            )
        )
        entry["text"] = f"Not ready: {reason}" if reason else "Not ready (says the hub)"
    return entry


def _from_hub_only(hub: dict[str, Any] | None, why: str) -> dict[str, Any]:
    """No usable agent report: unknown, with whatever the hub can add."""
    entry = _entry("unknown", _AGENT_WHY.get(why, ""))
    view = _hub_view(hub)
    if view is not None:
        entry["hub"] = view
        if view.get("listed"):
            if view.get("online") is True:
                entry["detail"] += " The hub says it is taking work."
            elif view.get("not_ready_reason"):
                entry["detail"] += f" The hub says it is not ready: {view['not_ready_reason']}."
            elif view.get("heartbeating") is False:
                entry["detail"] += " The hub has not heard from it recently."
    return entry


def merge(
    *,
    choice: dict[str, Any],
    groups: list[dict[str, Any]],
    logged_in: bool,
    free_pool_ready: bool,
    worker_running: bool,
    agent: dict[str, Any] | None,
    agent_why: str = "",
    hubs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every pool's state.

    `choice` is `WorkerConfig.serve`. `groups` is the listed groups, each
    `{id, kind: "hub"|"local", name, selected}`. `agent` is the agent's report
    when it is fresh and from this run, else None with `agent_why` one of
    `"stopped"`, `"missing"`, `"stale"`. `hubs` maps `"nal-net"` /
    `"nal-net-free"` to `{"ok": True, "row": dict | None}` or
    `{"ok": False, "error": str}`; a hub not asked is simply absent.
    """
    hubs = hubs or {}
    labels = {PAID_HUB: "NAL NET", FREE_POOL: "the free pool"}
    for key, rec in ((agent or {}).get("sources") or {}).items():
        if isinstance(rec, dict) and rec.get("label"):
            labels[key] = str(rec["label"])

    def one(ticked: bool, key: str, gate: str) -> dict[str, Any]:
        if not ticked:
            return _entry("not_ticked")
        if gate:
            return _entry(gate)
        hub = hubs.get(key) if key in (PAID_HUB, FREE_POOL) else None
        if not worker_running:
            entry = _entry("stopped", _AGENT_WHY["stopped"])
            view = _hub_view(hub)
            if view is not None:
                entry["hub"] = view
            return entry
        if agent is None:
            return _from_hub_only(hub, agent_why or "missing")
        entry = _from_agent(key, agent, labels)
        if key in (PAID_HUB, FREE_POOL):
            entry = _refine_with_hub(entry, hub)
        return entry

    hub_gate = "" if logged_in else "not_logged_in"
    free_gate = "" if free_pool_ready else "not_configured"
    all_groups = choice.get("groups") is None
    chosen = set(choice.get("groups") or [])

    group_entries: dict[str, dict[str, Any]] = {}
    for g in groups:
        gid = str(g.get("id") or "")
        if not gid:
            continue
        ticked = all_groups or gid in chosen
        if g.get("kind") == "local":
            group_entries[gid] = one(ticked, f"group:{gid}", "")
        else:
            group_entries[gid] = one(ticked, PAID_HUB, hub_gate)

    return {
        "own": one(bool(choice.get("own")), PAID_HUB, hub_gate),
        "public": one(bool(choice.get("public")), PAID_HUB, hub_gate),
        "free_pool": one(bool(choice.get("free_pool")), FREE_POOL, free_gate),
        "groups": group_entries,
    }


__all__ = ["FREE_POOL", "PAID_HUB", "TEXT", "merge"]
