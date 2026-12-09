"""A worker that downloads no weights is not withdrawn for want of 20 GB.

`NAL_NET_MIN_FREE_GB` (20 GB by default) took the whole worker off every pool
even when all it served was decisions and LLM turns through a local server --
jobs that write a few KB. The floor now follows what the worker advertises;
an explicit value still wins; anything unclassified keeps the generous floor.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from worker_agent import readiness
from worker_agent.agent import _served_runtime_ids


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("NAL_NET_MIN_FREE_GB", raising=False)
    # Whatever a test sets, the module goes back to what it was.
    monkeypatch.setattr(readiness, "_MIN_FREE_GB", readiness._MIN_FREE_GB)


def test_only_light_runtimes_get_the_small_floor():
    assert readiness.disk_floor_for(["ollama", "system_one"]) == (readiness.LIGHT_MIN_FREE_GB, "light")
    assert readiness.LIGHT_MIN_FREE_GB < readiness.HEAVY_MIN_FREE_GB


@pytest.mark.parametrize("served", [["wan2gp"], ["ollama", "t2i"], ["system_one", "ace_step"]])
def test_any_generative_runtime_keeps_20_gb(served):
    assert readiness.disk_floor_for(served) == (20.0, "generative")


@pytest.mark.parametrize("served", [[], ["some_runtime_nobody_classified"]])
def test_what_we_cannot_classify_keeps_the_generous_floor(served):
    assert readiness.disk_floor_for(served) == (20.0, "generative")


@pytest.mark.parametrize("served", [["ollama"], ["wan2gp"]])
def test_an_explicit_value_always_wins(monkeypatch, served):
    monkeypatch.setenv("NAL_NET_MIN_FREE_GB", "7.5")
    assert readiness.disk_floor_for(served) == (7.5, "env")


def test_a_mistyped_value_falls_back_to_what_is_served_not_to_zero(monkeypatch):
    monkeypatch.setenv("NAL_NET_MIN_FREE_GB", "20gb")
    assert readiness.disk_floor_for(["ollama"]) == (readiness.LIGHT_MIN_FREE_GB, "light")
    assert readiness.disk_floor_for(["wan2gp"]) == (20.0, "generative")


def _usage(free_gb):
    return SimpleNamespace(total=0, used=0, free=int(free_gb * 1024**3))


def test_the_check_enforces_the_floor_it_was_given(monkeypatch, tmp_path):
    monkeypatch.setattr(readiness.shutil, "disk_usage", lambda p: _usage(5.0))
    readiness.use_disk_floor_for(["system_one", "ollama"])
    assert readiness._check_disk([tmp_path]) is None

    readiness.use_disk_floor_for(["wan2gp", "ollama"])
    full = readiness._check_disk([tmp_path])
    assert full is not None and full.reason == "disk_full"
    assert full.evidence["required_gb"] == 20.0


def test_the_agent_counts_only_runtimes_that_advertise_something():
    enabled = [
        SimpleNamespace(id="wan2gp", capabilities=["t2v", "i2v"]),
        SimpleNamespace(id="ollama", capabilities=["llama3.1"]),
    ]
    # Everything generative filtered away (NAL_NET_MODELS=llama3.1): light.
    assert _served_runtime_ids(enabled, ["llama3.1"]) == ["ollama"]
    assert _served_runtime_ids(enabled, ["t2v", "llama3.1"]) == ["wan2gp", "ollama"]
    # Advertising nothing is "could not tell": every enabled runtime counts.
    assert _served_runtime_ids(enabled, []) == ["wan2gp", "ollama"]
