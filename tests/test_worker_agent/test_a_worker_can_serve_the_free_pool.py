"""A worker serves the free pool after the paid hub, and never mixes them up.

The free pool is a second hub (on Cloudflare) speaking the same worker
protocol. What must hold:

* paid work first: the free pool is the LAST source, so it only fills time the
  paid hub had nothing for;
* a finished job is reported to the hub that handed it out -- a free job
  reported to the paid hub would be refused there, a paid job reported to the
  free pool would deliver paid work to a pool that pays nothing;
* a pool key alone is enough to serve the free pool, with no NAL login, and
  such machines do not all register under one name;
* serving the free pool does not take away the paid hub's personal group.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from worker_agent import __main__ as m
from worker_agent.config import WorkerConfig, apply_env_overrides
from worker_agent.transport import HubTransport
from worker_agent.transport_multi import MultiTransport, Source


def _cfg(**kw) -> WorkerConfig:
    base = {
        "api_key": "nal-token",
        "user_id": 87,
        "email": "qa@example.com",
        "hub_url": "https://paid.example/v1/net",
        "free_pool_url": "https://free.example",
        "free_pool_key": "",
    }
    base.update(kw)
    return WorkerConfig(**base)


def _choose(cfg, **flags):
    called = []

    def memberships():
        called.append(True)
        return [{"gid": "g1"}]

    opts = {"group_only": False, "hub_only": False, "free_only": False, "no_free": False}
    opts.update(flags)
    use_hub, use_free, recs = m._choose_sources(cfg, memberships=memberships, **opts)
    return use_hub, use_free, recs, bool(called)


# ── which sources ────────────────────────────────────────────────────────────


def test_a_logged_in_worker_serves_both_hubs_by_default():
    use_hub, use_free, _, _ = _choose(_cfg())
    assert (use_hub, use_free) == (True, True)


def test_no_free_pool_leaves_the_paid_hub_alone():
    assert _choose(_cfg(), no_free=True)[:2] == (True, False)


def test_free_only_serves_nothing_else_and_does_not_read_the_groups():
    use_hub, use_free, recs, asked_groups = _choose(_cfg(), free_only=True)
    assert (use_hub, use_free, recs) == (False, True, [])
    assert not asked_groups


def test_group_only_serves_neither_hub():
    assert _choose(_cfg(), group_only=True)[:2] == (False, False)


def test_a_pool_key_is_enough_without_a_nal_login():
    cfg = _cfg(api_key="", user_id=0, email="", free_pool_key="nfp_abc")
    use_hub, use_free, _, _ = _choose(cfg)
    assert (use_hub, use_free) == (False, True)
    assert cfg.free_pool_credential == "nfp_abc"


@pytest.mark.parametrize("url", ["off", "OFF", "", "   "])
def test_the_free_pool_can_be_switched_off_by_url(url):
    assert _choose(_cfg(free_pool_url=url))[:2] == (True, False)


def test_nothing_to_show_the_free_pool_means_no_free_pool():
    cfg = _cfg(api_key="", user_id=0, email="", free_pool_key="")
    assert _choose(cfg)[:2] == (False, False)


def test_the_environment_sets_the_free_pool(monkeypatch):
    monkeypatch.setenv("NAL_NET_FREE_POOL_URL", "https://pool.example")
    monkeypatch.setenv("NAL_NET_FREE_POOL_KEY", "nfp_env")
    cfg = apply_env_overrides(_cfg())
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("https://pool.example", "nfp_env")


# ── how they are wired ───────────────────────────────────────────────────────


def _auth(transport: HubTransport) -> str:
    return transport._client.headers["Authorization"]


def test_both_hubs_become_two_sources_paid_first_with_their_own_keys():
    multi = m._build_transport(_cfg(free_pool_key="nfp_k"), group_recs=[], use_hub=True, use_free=True)
    assert isinstance(multi, MultiTransport)
    paid, free = sorted(multi.sources, key=lambda s: s.tier)
    assert (paid.key, free.key) == ("nal-net", "nal-net-free")
    assert paid.tier < free.tier
    assert paid.transport.base_url == "https://paid.example/v1/net"
    assert free.transport.base_url == "https://free.example"
    assert _auth(paid.transport) == "Bearer nal-token"
    assert _auth(free.transport) == "Bearer nfp_k"


def test_the_paid_hub_alone_is_still_the_default_path():
    assert m._build_transport(_cfg(), group_recs=[], use_hub=True, use_free=False) is None


def test_the_free_pool_alone_is_handed_over_directly():
    t = m._build_transport(_cfg(), group_recs=[], use_hub=False, use_free=True)
    assert isinstance(t, HubTransport)
    assert t.base_url == "https://free.example"


def test_groups_first_then_the_paid_hub_then_the_free_pool(monkeypatch):
    class _Group:
        def __init__(self, ticket, **kw):
            self.gid = ticket
            self.group_name = ticket

    monkeypatch.setattr("worker_agent.p2p.client.GroupTransport", _Group)
    monkeypatch.setattr("worker_agent.group_cli._revocation_wiring", lambda rec: {}, raising=False)
    recs = [{"gid": "g1", "name": "g1", "ticket": "g1", "priority": 0}]
    multi = m._build_transport(_cfg(), group_recs=recs, use_hub=True, use_free=True)
    order = [s.key for s in sorted(multi.sources, key=lambda s: s.tier)]
    assert order == ["group:g1", "nal-net", "nal-net-free"]
    assert len({s.tier for s in multi.sources}) == 3


# ── what happens at run time ────────────────────────────────────────────────


class _FakeHub:
    def __init__(self, name, job=None):
        self.name = name
        self.job = job
        self.polled = 0
        self.completed: list[str] = []
        self.personal = 0

    async def register(self, payload):
        return {"ok": self.name}

    async def poll(self, worker_id, capabilities, timeout):
        self.polled += 1
        job, self.job = self.job, None
        return job

    async def progress(self, job_id, worker_id, payload):
        pass

    async def upload_url(self, job_id, worker_id, filename, content_type):
        return {}

    async def complete(self, job_id, worker_id, body):
        self.completed.append(job_id)
        return {"earned": 0}

    async def fail(self, job_id, worker_id, payload):
        pass

    async def release(self, job_id, worker_id, payload):
        pass

    async def ensure_personal_workspace(self):
        self.personal += 1
        return {"id": self.name}

    async def aclose(self):
        pass


def _multi(paid, free, tmp_path):
    return MultiTransport(
        [Source(name="nal-net", transport=paid, tier=0, key="nal-net"),
         Source(name="nal-net-free", transport=free, tier=1, key="nal-net-free")],
        state_file=tmp_path / "owners.json",
    )


def test_paid_work_is_taken_before_the_free_pool_is_asked(tmp_path):
    paid = _FakeHub("paid", job={"job_id": "p1"})
    free = _FakeHub("free", job={"job_id": "f1"})
    multi = _multi(paid, free, tmp_path)
    job = asyncio.run(multi.poll("w", "m", 10))
    assert job["job_id"] == "p1"
    assert free.polled == 0


def test_a_free_job_is_reported_to_the_free_pool(tmp_path):
    paid = _FakeHub("paid")
    free = _FakeHub("free", job={"job_id": "f1"})
    multi = _multi(paid, free, tmp_path)

    async def run():
        job = await multi.poll("w", "m", 10)
        await multi.complete(job["job_id"], "w", {"result_text": "x"})

    asyncio.run(run())
    assert free.completed == ["f1"]
    assert paid.completed == []


def test_the_personal_group_survives_a_second_hub(tmp_path):
    paid = _FakeHub("paid")
    free = _FakeHub("free")
    multi = _multi(paid, free, tmp_path)
    assert asyncio.run(multi.ensure_personal_workspace()) == {"id": "paid"}
    assert paid.personal == 1


def test_a_deaf_hub_does_not_stop_the_personal_group_on_the_next(tmp_path):
    class _Deaf(_FakeHub):
        async def ensure_personal_workspace(self):
            raise httpx.ConnectError("down")

    paid = _Deaf("paid")
    free = _FakeHub("free")
    assert asyncio.run(_multi(paid, free, tmp_path).ensure_personal_workspace()) == {"id": "free"}


# ── names ───────────────────────────────────────────────────────────────────


def test_a_logged_in_worker_keeps_its_name():
    from worker_agent.agent import default_worker_name

    assert default_worker_name(87, "RTX 5060 Ti") == "nal-worker-87-rtx-5060-ti"


def test_machines_without_an_account_do_not_share_a_name(monkeypatch):
    from worker_agent import agent

    monkeypatch.setattr("worker_agent.config.machine_id", lambda: "a1b2c3")
    assert agent.default_worker_name(0, "RTX 3090") == "nal-worker-a1b2c3-rtx-3090"
