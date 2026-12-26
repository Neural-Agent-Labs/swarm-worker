"""`SWARM_HUB_URL` and `SWARM_HUB_KEY` join a self-hosted hub.

The product is called SWARM and the hub you run yourself is SWARM Lite, so the
two variables a person types should say that. The names they had before,
`NAL_NET_FREE_POOL_URL` and `NAL_NET_FREE_POOL_KEY`, are in shell profiles,
systemd units and in what a hub prints today: they keep working, and they win
when both are set.

Each case is asserted on the config the agent runs with, not on the helper
that reads the variable: there are two ways in (`WorkerConfig()`'s own default
for the address, and the overlay on top of a saved file) and only one of them
handles the key.
"""

from __future__ import annotations

import json

import pytest

import launcher
import worker_agent.config as wc

URL_OLD, KEY_OLD = "NAL_NET_FREE_POOL_URL", "NAL_NET_FREE_POOL_KEY"
URL_NEW, KEY_NEW = "SWARM_HUB_URL", "SWARM_HUB_KEY"


@pytest.fixture(autouse=True)
def no_saved_config(tmp_path, monkeypatch):
    monkeypatch.setattr(wc, "CONFIG_FILE", tmp_path / "config.json")
    for name in (URL_OLD, KEY_OLD, URL_NEW, KEY_NEW):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / "config.json"


def test_the_two_swarm_names_alone_are_work_to_do(monkeypatch):
    monkeypatch.setenv(URL_NEW, "http://hub.lan:8787")
    monkeypatch.setenv(KEY_NEW, "nfp_new")
    cfg = launcher._earn_config()
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("http://hub.lan:8787", "nfp_new")
    assert cfg.free_pool_ready
    assert launcher._work_sources(cfg, groups=[]) == ["your hub http://hub.lan:8787"]


def test_the_old_names_win_when_both_are_set(monkeypatch):
    monkeypatch.setenv(URL_NEW, "http://new.lan:8787")
    monkeypatch.setenv(KEY_NEW, "nfp_new")
    monkeypatch.setenv(URL_OLD, "http://old.lan:8787")
    monkeypatch.setenv(KEY_OLD, "nfp_old")
    cfg = launcher._earn_config()
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("http://old.lan:8787", "nfp_old")


@pytest.mark.parametrize("blank", ["", "   "])
def test_an_old_name_set_to_nothing_does_not_hide_the_new_one(monkeypatch, blank):
    """An empty variable is what a compose file passes for a value nobody gave."""
    monkeypatch.setenv(URL_OLD, blank)
    monkeypatch.setenv(KEY_OLD, blank)
    monkeypatch.setenv(URL_NEW, "http://hub.lan:8787")
    monkeypatch.setenv(KEY_NEW, "nfp_new")
    assert wc.WorkerConfig().free_pool_url == "http://hub.lan:8787"
    cfg = launcher._earn_config()
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("http://hub.lan:8787", "nfp_new")


def test_the_swarm_names_outrank_a_saved_config(no_saved_config, monkeypatch):
    """The environment wins over the file, under either name."""
    no_saved_config.write_text(
        json.dumps({"free_pool_url": "https://saved.example", "free_pool_key": "nfp_saved"}),
        encoding="utf-8",
    )
    monkeypatch.setenv(URL_NEW, "http://hub.lan:8787")
    monkeypatch.setenv(KEY_NEW, "nfp_new")
    cfg = launcher._earn_config()
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("http://hub.lan:8787", "nfp_new")


def test_a_blank_swarm_name_changes_nothing(no_saved_config, monkeypatch):
    no_saved_config.write_text(
        json.dumps({"free_pool_url": "https://saved.example", "free_pool_key": "nfp_saved"}),
        encoding="utf-8",
    )
    monkeypatch.setenv(URL_NEW, "")
    monkeypatch.setenv(KEY_NEW, " ")
    cfg = launcher._earn_config()
    assert (cfg.free_pool_url, cfg.free_pool_key) == ("https://saved.example", "nfp_saved")


def test_without_either_name_the_address_is_the_default():
    cfg = launcher._earn_config()
    assert cfg.free_pool_url == wc.FREE_POOL_DEFAULT_URL
    assert cfg.free_pool_key == ""


def test_an_old_address_set_to_nothing_still_turns_the_pool_off(monkeypatch):
    """What an empty address has always meant, when nothing else is said."""
    monkeypatch.setenv(URL_OLD, "")
    assert wc.WorkerConfig().free_pool_url == ""


def test_no_other_setting_gained_a_second_name(monkeypatch):
    """The alias is for the self-host slot only: `SWARM_HUB_URL` must not move
    the address an account signs in to."""
    monkeypatch.setenv(URL_NEW, "http://hub.lan:8787")
    monkeypatch.delenv("NAL_NET_HUB_URL", raising=False)
    assert launcher._earn_config().hub_url == "https://api.nal.digital/v1/net"
