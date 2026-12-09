"""A pool key is the whole credential of a self-hosted hub.

`launcher.py start-earn` refused to start unless the machine was logged in to
NAL or belonged to a local group, so the documented way to join your own hub
(`NAL_NET_FREE_POOL_URL` + `NAL_NET_FREE_POOL_KEY`, then `start-earn`) stopped
with "Not logged in to NAL NET" -- although `worker_agent` itself has always
served a free pool from a pool key alone.
"""

from __future__ import annotations

import pytest

import launcher
from worker_agent.config import WorkerConfig


def _cfg(**kw) -> WorkerConfig:
    return WorkerConfig(**kw)


def test_a_pool_key_alone_is_work_to_do():
    cfg = _cfg(free_pool_url="https://hub.example.org", free_pool_key="nfp_abc")
    assert not cfg.is_authenticated
    assert launcher._work_sources(cfg, groups=[]) == ["your hub https://hub.example.org"]


def test_nothing_configured_is_still_refused():
    cfg = _cfg(free_pool_url="https://hub.example.org", free_pool_key="")
    assert launcher._work_sources(cfg, groups=[]) == []
    assert launcher._work_sources(None, groups=[]) == []


def test_an_account_and_a_group_are_still_sources():
    cfg = _cfg(api_key="k", user_id=87, email="a@b.c", free_pool_key="")
    sources = launcher._work_sources(cfg, groups=[{"name": "home"}])
    assert sources[0] == "NAL NET"
    assert "local group home" in sources


def test_start_earn_gates_on_the_same_function():
    """The refusal in cmd_start_earn must be the one this file tests, not a twin."""
    import ast
    import inspect

    src = ast.parse(inspect.getsource(launcher.cmd_start_earn))
    calls = [n for n in ast.walk(src) if isinstance(n, ast.Call) and ast.unparse(n.func) == "_work_sources"]
    assert calls, "cmd_start_earn must decide through _work_sources"
    # The old twin: a refusal built from `logged_in` and `groups` alone.
    refusals = [
        ast.unparse(n.test) for n in ast.walk(src)
        if isinstance(n, ast.If) and "groups" in ast.unparse(n.test) and "logged_in" in ast.unparse(n.test)
    ]
    assert refusals == [], f"a second gate survives: {refusals}"


@pytest.mark.parametrize("url", ["", "   "])
def test_a_key_without_a_hub_address_is_not_a_source(url):
    cfg = _cfg(free_pool_url=url, free_pool_key="nfp_abc")
    assert launcher._work_sources(cfg, groups=[]) == []


def test_a_fresh_install_reads_the_key_from_the_environment(tmp_path, monkeypatch):
    """No saved config yet: the env vars from `cli.ts add` are all there is."""
    import worker_agent.config as wc

    monkeypatch.setattr(wc, "CONFIG_FILE", tmp_path / "missing.json")
    monkeypatch.setenv("NAL_NET_FREE_POOL_URL", "http://hub.lan:8787")
    monkeypatch.setenv("NAL_NET_FREE_POOL_KEY", "nfp_env")
    cfg = launcher._earn_config()
    assert cfg.free_pool_key == "nfp_env"
    assert launcher._work_sources(cfg, groups=[]) == ["your hub http://hub.lan:8787"]
