"""The owner chooses which pools their card serves, and the worker obeys.

Four checkboxes in the panel -- own account, closed groups (all or some),
public NAL NET, the free pool -- become `WorkerConfig.serve`, and from there:

* which sources the worker polls at all (the free pool, each local group, the
  paid hub);
* what the paid hub is told with `serve` on each poll, so it only hands out
  work from the chosen pools.

What must never change: a worker whose owner never touched the checkboxes
sends the paid hub exactly the request it always sent -- no `serve` at all.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from worker_agent import __main__ as m
from worker_agent.config import (
    WorkerConfig,
    default_serve,
    load_config,
    normalize_serve,
    own_only_serve,
    save_config,
    serve_is_empty,
)
from worker_agent.transport import HubTransport
from worker_agent.transport_multi import MultiTransport

HUB_WS = "0b6f3c1e-3a55-4d1f-9a0e-2f6f0c8e9a11"
LOCAL_GID = "a1b2c3d4e5f60718"


def _serve(**kw) -> dict:
    s = default_serve()
    s.update(kw)
    return s


def _cfg(serve: dict | None = None, **kw) -> WorkerConfig:
    base = {
        "api_key": "nal-token",
        "user_id": 87,
        "email": "qa@example.com",
        "hub_url": "https://paid.example/v1/net",
        "free_pool_url": "https://free.example",
        "free_pool_key": "",
    }
    base.update(kw)
    if serve is not None:
        base["serve"] = serve
    return WorkerConfig(**base)


def _memberships():
    return [
        {"gid": LOCAL_GID, "name": "Studio", "ticket": "t1"},
        {"gid": "ffff000011112222", "name": "Neighbours", "ticket": "t2"},
    ]


def _plan(cfg, **flags) -> m.SourcePlan:
    opts = {"group_only": False, "hub_only": False, "free_only": False, "no_free": False}
    opts.update(flags)
    return m._plan_sources(cfg, memberships=_memberships, **opts)


# ── the saved choice ─────────────────────────────────────────────────────────


def test_the_choice_survives_a_save_and_a_load(tmp_path):
    path = tmp_path / "config.json"
    chosen = _serve(own=True, public=False, free_pool=False, groups=[HUB_WS, LOCAL_GID])
    save_config(_cfg(chosen), path)
    assert load_config(path).serve == chosen


def test_a_config_written_before_the_choice_existed_serves_everything(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"api_key": "k", "user_id": 1, "email": "e"}), encoding="utf-8")
    assert load_config(path).serve == {"own": True, "public": True, "free_pool": True, "groups": None}


@pytest.mark.parametrize(
    "bad",
    [
        "own",
        ["own"],
        {"own": "false"},
        {"public": 1},
        {"groups": "all"},
        {"groups": [1, 2]},
        {"groups": [""]},
    ],
)
def test_a_hand_edited_choice_of_the_wrong_type_narrows_to_own_and_says_so(tmp_path, caplog, bad):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"api_key": "k", "serve": bad}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="worker-agent.config"):
        cfg = load_config(path)
    assert cfg is not None, "a typo in the choice must never stop the worker loading"
    # Fail closed: a typo must never widen the choice to strangers' work.
    assert cfg.serve == own_only_serve()
    assert not cfg.serve["public"] and not cfg.serve["free_pool"] and cfg.serve["groups"] == []
    assert "where this card works" in caplog.text


def test_a_partial_choice_fills_in_the_rest_from_the_default():
    assert normalize_serve({"public": False}) == _serve(public=False)


def test_group_ids_are_trimmed_and_deduplicated():
    assert normalize_serve({"groups": [" a ", "a", "b"]})["groups"] == ["a", "b"]


def test_nothing_ticked_is_empty_and_all_groups_is_not():
    assert serve_is_empty(_serve(own=False, public=False, free_pool=False, groups=[]))
    assert not serve_is_empty(_serve(own=False, public=False, free_pool=False, groups=None))
    assert not serve_is_empty(_serve(own=False, public=False, free_pool=False, groups=["x"]))


# ── what the paid hub is told ────────────────────────────────────────────────


def test_the_default_choice_sends_no_serve_at_all():
    plan = _plan(_cfg())
    assert plan.use_hub is True
    assert plan.hub_serve is None


def test_the_default_choice_without_the_free_pool_still_sends_no_serve():
    """The paid hub never hears about the free pool, so unticking it changes
    nothing in the paid hub's request."""
    plan = _plan(_cfg(_serve(free_pool=False)))
    assert (plan.use_hub, plan.use_free, plan.hub_serve) == (True, False, None)


def test_own_account_alone_sends_mine():
    plan = _plan(_cfg(_serve(own=True, public=False, free_pool=False, groups=[])))
    assert plan.use_hub is True
    assert plan.hub_serve == "mine"
    assert (plan.use_free, plan.group_recs) == (False, [])


def test_public_alone_sends_public():
    plan = _plan(_cfg(_serve(own=False, public=True, free_pool=False, groups=[])))
    assert plan.hub_serve == "public"


def test_all_groups_alone_sends_groups_and_keeps_every_local_group():
    plan = _plan(_cfg(_serve(own=False, public=False, free_pool=False, groups=None)))
    assert plan.hub_serve == "groups"
    assert [r["gid"] for r in plan.group_recs] == [LOCAL_GID, "ffff000011112222"]


def test_a_chosen_hub_group_is_named_to_the_hub_and_local_ones_are_not():
    plan = _plan(_cfg(_serve(own=True, public=True, free_pool=False, groups=[HUB_WS, LOCAL_GID])))
    assert plan.hub_serve == f"mine,{HUB_WS},public"
    assert [r["gid"] for r in plan.group_recs] == [LOCAL_GID]


def test_a_chosen_local_group_alone_leaves_both_hubs_out():
    plan = _plan(_cfg(_serve(own=False, public=False, free_pool=False, groups=[LOCAL_GID])))
    assert (plan.use_hub, plan.use_free, plan.hub_serve) == (False, False, None)
    assert [r["gid"] for r in plan.group_recs] == [LOCAL_GID]


def test_the_free_pool_alone_is_the_only_source():
    plan = _plan(_cfg(_serve(own=False, public=False, free_pool=True, groups=[])))
    assert (plan.use_hub, plan.use_free, plan.group_recs) == (False, True, [])


def test_no_free_pool_on_the_command_line_still_narrows_the_choice():
    plan = _plan(_cfg(), no_free=True)
    assert (plan.use_hub, plan.use_free) == (True, False)


@pytest.mark.parametrize("flag", ["hub_only", "free_only", "group_only"])
def test_a_source_flag_wins_over_the_saved_choice(flag):
    """Someone at a command line said exactly what to serve: no filtering by
    the panel's choice, and no `serve` narrowing on the hub."""
    cfg = _cfg(_serve(own=True, public=False, free_pool=False, groups=[]))
    plan = _plan(cfg, **{flag: True})
    assert plan.by_choice is False
    assert plan.hub_serve is None
    if flag == "free_only":
        assert (plan.use_hub, plan.use_free) == (False, True)
    if flag == "hub_only":
        assert (plan.use_hub, plan.use_free) == (True, True)


def test_a_worker_without_a_login_never_polls_the_paid_hub_whatever_is_ticked():
    cfg = _cfg(_serve(own=True, public=True), api_key="", user_id=0, email="", free_pool_key="nfp_k")
    plan = _plan(cfg)
    assert (plan.use_hub, plan.use_free, plan.hub_serve) == (False, True, None)


# ── refusing a choice that serves nobody ─────────────────────────────────────


def test_nothing_ticked_refuses_to_start():
    cfg = _cfg(_serve(own=False, public=False, free_pool=False, groups=[]))
    msg = m._refuse_the_choice(cfg, _plan(cfg), hub_ready=True)
    assert "Where my card works" in msg


def test_a_ticked_free_pool_that_is_not_configured_refuses_and_says_why():
    cfg = _cfg(_serve(own=False, public=False, free_pool=True, groups=[]), free_pool_url="off")
    msg = m._refuse_the_choice(cfg, _plan(cfg), hub_ready=True)
    assert "free pool is not configured" in msg


def test_a_choice_that_serves_something_starts():
    cfg = _cfg(_serve(own=True, public=False, free_pool=False, groups=[]))
    assert m._refuse_the_choice(cfg, _plan(cfg), hub_ready=True) == ""


def test_the_main_entry_point_exits_on_an_empty_choice(monkeypatch, capsys):
    cfg = _cfg(_serve(own=False, public=False, free_pool=False, groups=[]))
    monkeypatch.setattr("worker_agent.config.get_active_config", lambda: cfg)
    monkeypatch.setattr("worker_agent.group_cli.active_memberships", lambda: [])
    monkeypatch.setattr("sys.argv", ["worker_agent"])
    with pytest.raises(SystemExit) as exc:
        m.main()
    assert exc.value.code == 1
    assert "Nothing is ticked" in capsys.readouterr().out


# ── the transports that get built ────────────────────────────────────────────


def _build(cfg, plan):
    return m._build_transport(
        cfg,
        group_recs=plan.group_recs,
        use_hub=plan.use_hub,
        use_free=plan.use_free,
        hub_serve=plan.hub_serve,
    )


def test_the_default_paid_hub_alone_is_still_the_default_path():
    cfg = _cfg(_serve(free_pool=False))
    assert _build(cfg, _plan(cfg)._replace(group_recs=[])) is None


def test_a_narrowed_paid_hub_alone_is_handed_over_with_its_serve():
    cfg = _cfg(_serve(own=True, public=False, free_pool=False, groups=[]))
    t = _build(cfg, _plan(cfg))
    assert isinstance(t, HubTransport)
    assert (t.base_url, t.serve) == ("https://paid.example/v1/net", "mine")


def test_the_free_pool_is_never_told_serve():
    cfg = _cfg(_serve(own=True, public=False, free_pool=True, groups=[]))
    multi = _build(cfg, _plan(cfg))
    assert isinstance(multi, MultiTransport)
    by_key = {s.key: s.transport for s in multi.sources}
    assert by_key["nal-net"].serve == "mine"
    assert by_key["nal-net-free"].serve is None


# ── the wire ─────────────────────────────────────────────────────────────────


def _seen_params(serve):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(204)

    client = httpx.AsyncClient(base_url="http://hub", transport=httpx.MockTransport(handler))
    t = HubTransport("http://hub", "tok", client=client, serve=serve)

    async def run():
        await t.poll("w1", "t2i", 10)
        await t.aclose()

    asyncio.run(run())
    return seen


def test_a_poll_without_a_choice_carries_no_serve():
    assert "serve" not in _seen_params(None)


def test_a_poll_with_a_choice_carries_it():
    assert _seen_params(f"mine,{HUB_WS}")["serve"] == f"mine,{HUB_WS}"
