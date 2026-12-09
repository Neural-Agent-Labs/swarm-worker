"""The owner sees, per ticked pool, whether the card is actually taking work there.

What would be wrong from the owner's chair if these broke:

* a pool shows "working" because its box is ticked, while nothing polls it
  (config is not status);
* the worker has not reported, and the panel says "offline" -- when the truth
  is that nobody knows (absence is never zero);
* the paid hub is unreachable and every other pool's line goes blank with it;
* the console says nothing when a pool starts refusing or rate-limiting.
"""

from __future__ import annotations

import logging
import time
from unittest.mock import MagicMock, patch

import httpx
import pytest

from worker_agent import pool_status
from worker_agent.agent import _pool_sources
from worker_agent.config import WorkerConfig
from worker_agent.transport import TransportPollError
from worker_agent.transport_multi import MultiTransport, Source
from worker_gui import poolstatus

LOCAL = "a1b2c3d4e5f60718"
HUB_WS = "0b6f3c1e-3a55-4d1f-9a0e-2f6f0c8e9a11"

EVERYTHING = {"own": True, "public": True, "free_pool": True, "groups": None}
GROUPS = [
    {"id": HUB_WS, "kind": "hub", "name": "Studio"},
    {"id": LOCAL, "kind": "local", "name": "Home"},
]


def _agent(**sources) -> dict:
    """A fresh agent report with these per-source outcomes."""
    return {
        "worker_id": "nal-worker-87-rtx",
        "busy": False,
        "job": None,
        "readiness": {"ready": True, "reason": None, "evidence": {}},
        "sources": {k.replace("_", "-") if k.startswith("nal") else k: v for k, v in sources.items()},
    }


def _merge(**kw):
    args = {
        "choice": EVERYTHING,
        "groups": GROUPS,
        "logged_in": True,
        "free_pool_ready": True,
        "worker_running": True,
        "agent": None,
        "agent_why": "",
        "hubs": {},
    }
    args.update(kw)
    return poolstatus.merge(**args)


# ── the merge: config, agent, hub ────────────────────────────────────────────


def test_a_ticked_pool_the_worker_never_reported_on_is_unknown_not_offline():
    out = _merge(agent=None, agent_why="missing")
    for entry in (out["own"], out["public"], out["free_pool"], *out["groups"].values()):
        assert entry["state"] == "unknown", entry
        assert entry["state"] not in ("working", "waiting", "stopped")


def test_the_hub_saying_online_does_not_turn_an_unknown_agent_into_working():
    hubs = {"nal-net": {"ok": True, "row": {"id": "w", "online": True, "heartbeating": True}}}
    out = _merge(agent=None, agent_why="stale", hubs=hubs)
    assert out["own"]["state"] == "unknown"
    assert "taking work" in out["own"]["detail"]


def test_ticked_is_not_working():
    # A fresh agent that polls nothing for the free pool: the box is ticked,
    # and the line must not claim otherwise.
    agent = _agent(**{"nal_net": {"outcome": "waiting"}})
    out = _merge(agent=agent)
    assert out["free_pool"]["state"] == "not_served"
    assert out["own"]["state"] == "waiting"


def test_an_unticked_pool_says_nothing():
    choice = {"own": True, "public": False, "free_pool": False, "groups": []}
    out = _merge(choice=choice, agent=_agent(**{"nal_net": {"outcome": "waiting"}}))
    assert out["public"]["state"] == "not_ticked"
    assert out["free_pool"]["state"] == "not_ticked"
    assert all(e["state"] == "not_ticked" for e in out["groups"].values())


def test_one_source_failing_does_not_blank_the_others():
    agent = _agent(
        **{
            "nal_net": {"outcome": "unreachable", "detail": "ConnectError"},
            "nal_net_free": {"outcome": "waiting"},
            f"group:{LOCAL}": {"outcome": "no_peers"},
        }
    )
    out = _merge(agent=agent)
    assert out["own"]["state"] == "unreachable"
    assert out["own"]["text"] == "Hub unreachable"
    assert out["free_pool"]["state"] == "waiting"
    assert out["groups"][LOCAL]["state"] == "no_peers"
    assert out["groups"][HUB_WS]["state"] == "unreachable"


def test_a_hub_that_cannot_be_asked_leaves_the_agents_view_standing():
    agent = _agent(**{"nal_net": {"outcome": "waiting"}, "nal_net_free": {"outcome": "waiting"}})
    hubs = {
        "nal-net": {"ok": False, "error": "unreachable: timed out"},
        "nal-net-free": {"ok": True, "row": {"worker_id": "w", "online": True}},
    }
    out = _merge(agent=agent, hubs=hubs)
    assert out["own"]["state"] == "waiting"
    assert out["own"]["hub"]["known"] is False
    assert out["free_pool"]["state"] == "waiting"
    assert out["free_pool"]["hub"]["online"] is True


def test_the_hub_not_dispatching_explains_an_idle_card():
    agent = _agent(**{"nal_net": {"outcome": "waiting"}, "nal_net_free": {"outcome": "waiting"}})
    hubs = {
        "nal-net": {
            "ok": True,
            "row": {"id": "w", "online": False, "heartbeating": True, "not_ready_reason": "disk_full"},
        }
    }
    out = _merge(agent=agent, hubs=hubs)
    assert out["own"]["state"] == "not_ready"
    assert out["own"]["text"] == "Not ready: disk_full"
    # The free pool's hub was not asked; its line is the agent's alone.
    assert out["free_pool"]["state"] == "waiting"


def test_a_machine_that_is_not_ready_is_not_ready_everywhere_and_says_why():
    agent = _agent(**{"nal_net": {"outcome": "waiting"}, "nal_net_free": {"outcome": "waiting"}})
    agent["readiness"] = {
        "ready": False,
        "reason": "disk_full",
        "evidence": {"path": "C:\\", "free_gb": 1.2, "required_gb": 20.0},
    }
    out = _merge(agent=agent)
    assert out["own"]["text"] == "Not ready: disk_full"
    assert out["free_pool"]["text"] == "Not ready: disk_full"
    assert "1.2 GB free" in out["own"]["detail"]


def test_working_is_the_pool_the_job_came_from_and_the_others_are_busy():
    agent = _agent(**{"nal_net": {"outcome": "working"}, "nal_net_free": {"outcome": "waiting"}})
    agent["busy"] = True
    agent["job"] = {"id": "job-12345678", "source": "nal-net"}
    out = _merge(agent=agent)
    assert out["own"]["state"] == "working"
    assert out["free_pool"]["state"] == "busy_elsewhere"


def test_config_facts_are_said_as_config_facts():
    out = _merge(logged_in=False, free_pool_ready=False, agent=_agent())
    assert out["own"]["state"] == "not_logged_in"
    assert out["public"]["text"] == "Not logged in"
    assert out["groups"][HUB_WS]["state"] == "not_logged_in"
    assert out["free_pool"]["text"] == "Free pool not configured"


def test_a_rate_limited_free_pool_says_so():
    agent = _agent(
        **{
            "nal_net": {"outcome": "waiting"},
            "nal_net_free": {"outcome": "rate_limited", "status_code": 429, "detail": "limit"},
        }
    )
    out = _merge(agent=agent)
    assert out["free_pool"]["text"] == "Rate-limited"
    assert "HTTP 429" in out["free_pool"]["detail"]


def test_a_stopped_worker_is_stopped():
    out = _merge(worker_running=False, agent=None, agent_why="stopped")
    assert out["own"]["state"] == "stopped"


# ── the agent's side: what it writes, and what it logs ───────────────────────


@pytest.mark.parametrize(
    ("exc", "outcome"),
    [
        (TransportPollError(429, "limit"), pool_status.RATE_LIMITED),
        (TransportPollError(403, "Worker not owned by you"), pool_status.REJECTED),
        (TransportPollError(401), pool_status.REJECTED),
        (TransportPollError(0), pool_status.UNREACHABLE),
        (TransportPollError(503), pool_status.UNREACHABLE),
        (TransportPollError(404, "Unknown worker"), pool_status.ERROR),
        (httpx.ConnectError("refused"), pool_status.UNREACHABLE),
        (TimeoutError(), pool_status.UNREACHABLE),
        (ValueError("?"), pool_status.ERROR),
    ],
)
def test_a_failed_poll_is_classified_for_the_owner(exc, outcome):
    assert pool_status.classify_error(exc)[0] == outcome


def test_a_change_is_logged_once_and_a_repeat_is_not(tmp_path, caplog):
    board = pool_status.PoolBoard(tmp_path / "s.json")
    board.declare("nal-net-free", "NAL NET free pool")
    with caplog.at_level(logging.INFO, logger="worker-agent.pools"):
        board.polled("nal-net-free", pool_status.RATE_LIMITED, status_code=429, detail="limit")
        board.polled("nal-net-free", pool_status.RATE_LIMITED, status_code=429, detail="limit")
        board.polled("nal-net-free", pool_status.WAITING)
        board.polled("nal-net-free", pool_status.WAITING)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "Pool NAL NET free pool: rate-limited (HTTP 429) -- limit",
        "Pool NAL NET free pool: connected, waiting for jobs",
    ]


def test_the_file_carries_the_job_in_hand_and_lets_go_of_it(tmp_path):
    path = tmp_path / "pool-status.json"
    board = pool_status.PoolBoard(path, worker_id="w1")
    board.declare("nal-net", "NAL NET")
    board.job_started("job-1", "nal-net")
    assert board.flush() is True
    data = pool_status.read(path)
    assert data["busy"] is True and data["job"]["source"] == "nal-net"
    assert data["sources"]["nal-net"]["outcome"] == pool_status.WORKING
    board.job_done()
    board.flush()
    data = pool_status.read(path)
    assert data["busy"] is False and data["job"] is None
    assert data["sources"]["nal-net"]["outcome"] == pool_status.WAITING
    assert data["worker_id"] == "w1"


def test_a_status_file_that_cannot_be_written_never_stops_the_worker(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    board = pool_status.PoolBoard(blocker / "pool-status.json")
    assert board.flush() is False


def test_the_heartbeat_rewrites_an_unchanged_board(tmp_path):
    now = [1000.0]
    board = pool_status.PoolBoard(tmp_path / "s.json", clock=lambda: now[0])
    board.flush()
    assert board.due() is False
    now[0] += pool_status.HEARTBEAT_SECONDS
    assert board.due() is True


class _Src:
    def __init__(self, answer):
        self.answer = answer

    async def poll(self, worker_id, capabilities, timeout):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_each_source_of_a_multi_source_worker_reports_its_own_outcome(tmp_path):
    board = pool_status.PoolBoard(tmp_path / "s.json")
    multi = MultiTransport(
        [
            Source("nal-net", _Src(TransportPollError(503, "bad gateway")), tier=0, key="nal-net"),
            Source("nal-net-free", _Src(None), tier=1, key="nal-net-free"),
        ]
    )
    multi.board = board
    assert await multi.poll("w", "t2i", 4) is None
    assert board.sources["nal-net"]["outcome"] == pool_status.UNREACHABLE
    assert board.sources["nal-net"]["status_code"] == 503
    assert board.sources["nal-net-free"]["outcome"] == pool_status.WAITING


@pytest.mark.asyncio
async def test_a_job_is_attributed_to_the_source_that_gave_it(tmp_path):
    multi = MultiTransport(
        [
            Source("group:Home", _Src(None), tier=0, key=f"group:{LOCAL}"),
            Source("nal-net-free", _Src({"job_id": "j-1"}), tier=1, key="nal-net-free"),
        ]
    )
    job = await multi.poll("w", "t2i", 4)
    assert job["job_id"] == "j-1"
    assert multi.source_key_of("j-1") == "nal-net-free"
    assert multi.source_key_of("never") is None


def test_a_lone_transport_is_named_as_the_pool_it_is():
    cfg = WorkerConfig(hub_url="https://hub.example", free_pool_url="https://free.example/")
    free = MagicMock(spec=["base_url"], base_url="https://free.example")
    paid = MagicMock(spec=["base_url"], base_url="https://hub.example")
    group = MagicMock(spec=["gid", "group_name"], gid=LOCAL, group_name="Home")
    assert _pool_sources(free, cfg) == [("nal-net-free", "NAL NET free pool")]
    assert _pool_sources(paid, cfg) == [("nal-net", "NAL NET")]
    assert _pool_sources(group, cfg) == [(f"group:{LOCAL}", "group Home")]


# ── the route: file freshness, and both hubs asked separately ────────────────


@pytest.fixture
def panel(tmp_path, monkeypatch):
    from worker_gui import server

    for key in ("API_KEY", "USER_ID", "EMAIL", "HUB_URL", "FREE_POOL_URL", "FREE_POOL_KEY"):
        monkeypatch.delenv(f"NAL_NET_{key}", raising=False)
    cfg = WorkerConfig(
        api_key="key-123",
        user_id=87,
        email="qa@example.com",
        hub_url="https://hub.example",
        free_pool_url="https://free.example",
    )
    cfg.serve = {"own": True, "public": False, "free_pool": True, "groups": []}
    monkeypatch.setattr("worker_agent.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(server, "_worker_running", lambda: True)
    monkeypatch.setattr(server, "_proc_started_at", time.time() - 30)
    monkeypatch.setattr("worker_agent.group_cli.active_memberships", lambda: [])
    monkeypatch.setattr(server, "_gpu", lambda: {})
    monkeypatch.setattr(server, "_hub_groups_cache", None)
    return server


def _write_agent(path, *, updated_at, sources):
    board = pool_status.PoolBoard(path, worker_id="w-87", clock=lambda: updated_at)
    for key, outcome in sources.items():
        board.declare(key)
        board.polled(key, outcome)
    board.flush()


def _hub_get(paid, free):
    def get(url, **kw):
        if url.startswith("https://hub.example"):
            if isinstance(paid, Exception):
                raise paid
            return paid
        if isinstance(free, Exception):
            raise free
        return free

    return get


def _resp(payload, status=200):
    r = MagicMock()
    r.status_code = status
    r.json = MagicMock(return_value=payload)
    return r


def test_the_route_keeps_the_free_pool_when_the_paid_hub_is_down(panel, tmp_path):
    _write_agent(
        pool_status.STATUS_FILE,
        updated_at=time.time(),
        sources={"nal-net": "unreachable", "nal-net-free": "waiting"},
    )
    free_rows = {"workers": [{"worker_id": "w-87", "online": True, "heartbeating": True}]}
    get = _hub_get(httpx.ConnectError("no route"), _resp(free_rows))
    with patch("httpx.get", get), patch("httpx.request", MagicMock(return_value=_resp([]))):
        out = panel._pools_status()
    assert out["ok"] is True and out["agent"] == "fresh"
    pools = out["pools"]
    assert pools["own"]["state"] == "unreachable"
    assert pools["own"]["hub"]["known"] is False
    assert pools["free_pool"]["state"] == "waiting"
    assert pools["free_pool"]["hub"]["online"] is True


def test_a_report_from_before_this_run_is_unknown(panel, tmp_path):
    _write_agent(
        pool_status.STATUS_FILE,
        updated_at=panel._proc_started_at - 5,
        sources={"nal-net": "waiting", "nal-net-free": "waiting"},
    )
    with patch("httpx.get", MagicMock(side_effect=httpx.ConnectError("x"))), patch(
        "httpx.request", MagicMock(return_value=_resp([]))
    ):
        out = panel._pools_status()
    assert out["agent"] == "stale"
    assert out["busy"] is None
    assert out["pools"]["own"]["state"] == "unknown"
    assert out["pools"]["free_pool"]["state"] == "unknown"


def test_a_report_gone_quiet_is_unknown(panel, tmp_path):
    _write_agent(
        pool_status.STATUS_FILE,
        updated_at=time.time() - pool_status.STALE_AFTER_SECONDS - 1,
        sources={"nal-net": "waiting"},
    )
    agent, why = panel._agent_report()
    assert agent is None and why == "stale"


def test_no_report_at_all_is_unknown(panel):
    agent, why = panel._agent_report()
    assert agent is None and why == "missing"


@pytest.mark.asyncio
async def test_the_route_is_there_and_does_not_500(panel, monkeypatch):
    monkeypatch.setattr(panel, "_pools_status", MagicMock(side_effect=RuntimeError("boom")))
    out = await panel.pools_status()
    assert out["ok"] is False and "boom" in out["error"]


def test_asking_a_hub_never_raises_and_never_invents_an_absent_row(panel):
    # Asserted on the helper itself, not through the route: the route has a
    # second guard around it, and a test through both proves only the outer one.
    with patch("httpx.get", MagicMock(side_effect=httpx.ConnectError("no route"))):
        out = panel._ask_hub_about("https://hub.example", "k", "w-87")
    assert out["ok"] is False and "unreachable" in out["error"]
    with patch("httpx.get", MagicMock(return_value=_resp({}, status=502))):
        assert panel._ask_hub_about("https://hub.example", "k", "w-87") == {
            "ok": False,
            "error": "HTTP 502",
        }
    # A shape we cannot read is "could not find out", not "the hub has no row".
    with patch("httpx.get", MagicMock(return_value=_resp({"rows": []}))):
        out = panel._ask_hub_about("https://hub.example", "k", "w-87")
    assert out["ok"] is False
    # Both hubs' row keys are understood.
    for row in ({"id": "w-87", "online": True}, {"worker_id": "w-87", "online": True}):
        with patch("httpx.get", MagicMock(return_value=_resp({"workers": [row]}))):
            assert panel._ask_hub_about("https://hub.example", "k", "w-87")["row"] == row
    with patch("httpx.get", MagicMock(return_value=_resp({"workers": [{"id": "other"}]}))):
        assert panel._ask_hub_about("https://hub.example", "k", "w-87") == {"ok": True, "row": None}
