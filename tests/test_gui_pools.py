"""The panel's "Where my card works": list the choice, save it, apply it.

What a worker owner would notice if these broke: the section 500s because the
hub is down (it must still list the local groups), the personal "My devices"
workspace shows up twice (once as a checkbox, once as a group), an empty choice
is saved and the worker then silently refuses to start, or a saved choice does
nothing until someone thinks to restart the worker.
"""

from __future__ import annotations

import contextlib
from unittest.mock import MagicMock, patch

import pytest

from worker_agent.config import WorkerConfig, default_serve
from worker_gui import server

HUB_WS = "0b6f3c1e-3a55-4d1f-9a0e-2f6f0c8e9a11"
LOCAL_GID = "a1b2c3d4e5f60718"

MEMBERSHIPS = [
    {"workspace_id": "personal-ws", "name": "My devices", "type": "private", "personal": True},
    {"workspace_id": HUB_WS, "name": "Studio", "type": "private", "personal": False},
]


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    # This machine may really be configured; the panel's view must come from
    # the config the test hands it, not from the developer's environment.
    for key in ("API_KEY", "USER_ID", "EMAIL", "HUB_URL", "FREE_POOL_URL", "FREE_POOL_KEY"):
        monkeypatch.delenv(f"NAL_NET_{key}", raising=False)


class _Store:
    """A config file that lives in memory, and `_mutate_config` over it."""

    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.saves = 0

    def load(self, *a, **kw):
        return self.cfg

    def mutate(self, apply):
        apply(self.cfg)
        self.saves += 1
        return self.cfg


def _logged_in(serve=None) -> WorkerConfig:
    cfg = WorkerConfig(
        api_key="key-123",
        user_id=87,
        email="qa@example.com",
        hub_url="https://hub.example",
        free_pool_url="https://free.example",
    )
    if serve is not None:
        cfg.serve = serve
    return cfg


def _response(status=200, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json = MagicMock(return_value=payload if payload is not None else {})
    return r


def _panel(store: _Store, *, hub=None, local=None, restart=None):
    hub = hub if hub is not None else MagicMock(return_value=_response(200, MEMBERSHIPS))
    local = local if local is not None else [{"gid": LOCAL_GID, "name": "Home"}]
    restart = restart if restart is not None else MagicMock(return_value=False)
    return [
        patch("worker_agent.config.load_config", store.load),
        patch.object(server, "_mutate_config", store.mutate),
        patch("httpx.request", hub),
        patch("worker_agent.group_cli.active_memberships", MagicMock(return_value=local)),
        patch.object(server, "_restart_worker", restart),
        patch.object(server, "_worker_running", MagicMock(return_value=False)),
    ]


@contextlib.contextmanager
def _all(patches):
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield


# ── listing ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_default_choice_is_everything_and_lists_both_kinds_of_group():
    with _all(_panel(_Store(_logged_in()))):
        out = await server.pools_get()
    assert out["ok"] is True
    assert (out["own"], out["public"], out["free_pool"], out["all_groups"]) == (True, True, True, True)
    assert [(g["id"], g["kind"], g["selected"]) for g in out["groups"]] == [
        (HUB_WS, "hub", True),
        (LOCAL_GID, "local", True),
    ]
    assert "hub_error" not in out


@pytest.mark.asyncio
async def test_the_personal_workspace_is_the_own_account_box_not_a_group():
    with _all(_panel(_Store(_logged_in()))):
        out = await server.pools_get()
    assert "personal-ws" not in [g["id"] for g in out["groups"]]
    assert "My devices" not in [g["name"] for g in out["groups"]]


@pytest.mark.asyncio
async def test_an_unreachable_hub_still_lists_the_local_groups():
    down = MagicMock(side_effect=OSError("no route"))
    with _all(_panel(_Store(_logged_in()), hub=down)):
        out = await server.pools_get()
    assert out["ok"] is True
    assert [g["id"] for g in out["groups"]] == [LOCAL_GID]
    assert "Hub unreachable" in out["hub_error"]


@pytest.mark.asyncio
async def test_a_chosen_group_the_hub_cannot_list_right_now_stays_ticked():
    """Saving from a page that had silently dropped it would un-choose a group
    the owner never touched."""
    serve = default_serve() | {"groups": [HUB_WS]}
    down = MagicMock(side_effect=OSError("no route"))
    with _all(_panel(_Store(_logged_in(serve)), hub=down)):
        out = await server.pools_get()
    by_id = {g["id"]: g for g in out["groups"]}
    assert by_id[HUB_WS]["selected"] is True
    assert by_id[HUB_WS]["unlisted"] is True
    assert by_id[LOCAL_GID]["selected"] is False


@pytest.mark.asyncio
async def test_without_a_login_the_local_groups_are_listed_and_nothing_breaks():
    cfg = WorkerConfig()
    call = MagicMock()
    with _all(_panel(_Store(cfg), hub=call)):
        out = await server.pools_get()
    call.assert_not_called()
    assert out["logged_in"] is False
    assert [g["id"] for g in out["groups"]] == [LOCAL_GID]


# ── saving ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_choice_is_saved():
    store = _Store(_logged_in())
    body = server.PoolsBody(
        own=True, public=False, free_pool=False, all_groups=False, groups=[HUB_WS, LOCAL_GID]
    )
    with _all(_panel(store)):
        out = await server.pools_set(body)
    assert out["ok"] is True
    assert store.cfg.serve == {
        "own": True,
        "public": False,
        "free_pool": False,
        "groups": [HUB_WS, LOCAL_GID],
    }
    assert out["own"] is True and out["public"] is False


@pytest.mark.asyncio
async def test_all_groups_is_saved_as_null_so_later_groups_are_included():
    store = _Store(_logged_in(default_serve() | {"groups": [HUB_WS]}))
    body = server.PoolsBody(own=False, public=False, free_pool=False, all_groups=True, groups=[])
    with _all(_panel(store)):
        out = await server.pools_set(body)
    assert out["ok"] is True
    assert store.cfg.serve["groups"] is None


@pytest.mark.asyncio
async def test_an_empty_choice_is_refused_and_not_saved():
    store = _Store(_logged_in())
    body = server.PoolsBody(own=False, public=False, free_pool=False, all_groups=False, groups=[])
    with _all(_panel(store)):
        out = await server.pools_set(body)
    assert out["ok"] is False
    assert "Tick at least one" in out["error"]
    assert store.saves == 0
    assert store.cfg.serve == default_serve()


@pytest.mark.asyncio
async def test_a_group_id_that_could_smuggle_a_token_is_refused():
    """The hub splits `serve` on commas: an id with one in it would name two."""
    store = _Store(_logged_in())
    body = server.PoolsBody(
        own=True, public=False, free_pool=False, all_groups=False, groups=["x,public"]
    )
    with _all(_panel(store)):
        out = await server.pools_set(body)
    assert out["ok"] is False
    assert store.saves == 0


@pytest.mark.asyncio
async def test_a_changed_choice_restarts_a_running_worker():
    restart = MagicMock(return_value=True)
    store = _Store(_logged_in())
    body = server.PoolsBody(own=True, public=False, free_pool=False, all_groups=False, groups=[])
    with _all(_panel(store, restart=restart)):
        out = await server.pools_set(body)
    restart.assert_called_once()
    assert out["restarted"] is True


@pytest.mark.asyncio
async def test_saving_the_same_choice_again_does_not_restart():
    restart = MagicMock(return_value=True)
    store = _Store(_logged_in())
    body = server.PoolsBody(own=True, public=True, free_pool=True, all_groups=True, groups=[])
    with _all(_panel(store, restart=restart)):
        out = await server.pools_set(body)
    restart.assert_not_called()
    assert out["restarted"] is False


@pytest.mark.asyncio
async def test_an_agent_too_old_to_store_the_choice_is_not_given_a_green_tick():
    class _Old:
        serve = None

    def mutate(apply):
        return _Old()

    store = _Store(_logged_in())
    body = server.PoolsBody(own=True, public=False, free_pool=False, all_groups=True, groups=[])
    with _all(_panel(store)), patch.object(server, "_mutate_config", mutate):
        out = await server.pools_set(body)
    assert out["ok"] is False
    assert "too old" in out["error"]


# ── the restart itself ───────────────────────────────────────────────────────


def test_a_worker_replaced_on_purpose_is_not_restarted_again_as_a_crash(monkeypatch):
    proc = MagicMock()
    proc.pid = 4242
    proc.stdout = None
    proc.wait = MagicMock(return_value=1)
    timer = MagicMock()
    monkeypatch.setattr(server, "_want_worker", True)
    monkeypatch.setattr(server.threading, "Timer", timer)
    server._replaced_on_purpose.add(4242)
    server._pump(proc, "worker")
    timer.assert_not_called()
    assert 4242 not in server._replaced_on_purpose


def test_a_worker_that_is_being_stopped_is_not_brought_back_by_a_save(monkeypatch):
    spawn = MagicMock()
    monkeypatch.setattr(server, "_want_worker", False)
    monkeypatch.setattr(server, "_spawn", spawn)
    assert server._restart_worker("test") is False
    spawn.assert_not_called()
