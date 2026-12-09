"""Bonsai 2 on the network, and on the same machine as the local agent.

Bonsai 2 is the model we lead with, and it reached the worker in two new shapes
the prism runtime had never seen:

* **A new quantisation, `PQ2_0`.** The tag list knew `Q2_0` and `TQ1_0`, so
  `Ternary-Bonsai-2-27B-PQ2_0.gguf` was published as `bonsai-2-27b-pq2_0` --
  the file's quantisation on the wire as the model's name, renamed again the
  day somebody re-quantises it.
* **Behind the local agent's router.** The agent's llama-server router holds
  both Bonsais under the names we publish and loads whichever a request
  names. That makes it the one server both can share -- and it means a network
  job naming the other model would unload the one the owner is using.

Also pinned: a stranger's `max_tokens` is capped on the owner's card, and of
the chat template's kwargs only the thinking switch passes.
"""

from __future__ import annotations

import ast
import asyncio
import inspect

import pytest

import runtimes.prism_runtime as prism

# ── the name ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "filename, slug",
    [
        ("Ternary-Bonsai-2-27B-PQ2_0.gguf", "bonsai-2-27b"),
        ("Ternary-Bonsai-8B-PQ2_0.gguf", "bonsai-8b"),
        ("Ternary-Bonsai-2-27B-Q4_K_M.gguf", "bonsai-2-27b"),
        ("Ternary-Bonsai-2-27B-IQ2_XS.gguf", "bonsai-2-27b"),
        # The router's own ids are already slugs and must come through intact.
        ("bonsai-2-27b", "bonsai-2-27b"),
        ("bonsai-8b", "bonsai-8b"),
    ],
)
def test_bonsai_2_is_published_by_its_name_not_its_file(filename, slug):
    assert prism.slug_for(filename) == slug


def test_the_generation_is_part_of_the_name():
    """`2` is the difference between Bonsai and Bonsai 2 -- a pattern that
    strips quantisations must not strip that."""
    assert prism.slug_for("Ternary-Bonsai-2-27B-PQ2_0.gguf") != prism.slug_for("Ternary-Bonsai-27B-Q2_0.gguf")


# ── behind the local agent's router ─────────────────────────────────────────

ROUTER = [
    {"id": "bonsai-2-27b", "status": "unloaded"},
    {"id": "bonsai-8b", "status": "loaded"},
]


def test_behind_a_router_only_the_loaded_model_is_advertised(monkeypatch):
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: ROUTER)
    assert prism.PrismAdapter().capabilities() == ["bonsai-8b"]


def test_a_single_model_server_is_read_as_before(monkeypatch):
    monkeypatch.setattr(
        prism, "served_models", lambda *a, **k: [{"id": "Ternary-Bonsai-2-27B-PQ2_0.gguf", "status": None}]
    )
    assert prism.PrismAdapter().capabilities() == ["bonsai-2-27b"]


def test_a_job_for_the_loaded_model_is_taken(monkeypatch):
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: ROUTER)
    assert asyncio.run(prism.PrismAdapter().decline_reason("bonsai-8b")) is None


def test_a_job_that_would_unload_the_owners_model_is_handed_back(monkeypatch):
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: ROUTER)
    reason = asyncio.run(prism.PrismAdapter().decline_reason("bonsai-2-27b"))
    assert reason and "bonsai-8b" in reason and "does not swap" in reason


def test_a_single_model_server_never_declines(monkeypatch):
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: [{"id": "x.gguf", "status": None}])
    assert asyncio.run(prism.PrismAdapter().decline_reason("anything")) is None


def test_a_server_that_does_not_answer_is_not_a_reason_to_decline(monkeypatch):
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: None)
    assert asyncio.run(prism.PrismAdapter().decline_reason("bonsai-8b")) is None


def test_the_request_names_the_server_id_for_the_slug(monkeypatch):
    monkeypatch.setattr(
        prism, "served_models", lambda *a, **k: [{"id": "Ternary-Bonsai-2-27B-PQ2_0.gguf", "status": "loaded"}]
    )
    assert prism.PrismAdapter()._server_id("bonsai-2-27b") == "Ternary-Bonsai-2-27B-PQ2_0.gguf"


def test_served_models_reads_the_routers_status(monkeypatch):
    class _Resp:
        status_code = 200

        def json(self):
            return {"data": [
                {"id": "bonsai-2-27b", "status": {"value": "unloaded"}},
                {"id": "bonsai-8b", "aliases": [], "status": {"value": "loaded"}},
                {"id": "Plain.gguf"},
            ]}

    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())
    assert prism.served_models("http://x") == [
        {"id": "bonsai-2-27b", "status": "unloaded"},
        {"id": "bonsai-8b", "status": "loaded"},
        {"id": "Plain.gguf", "status": None},
    ]


# ── where the server is ─────────────────────────────────────────────────────


def test_the_configured_server_wins(monkeypatch):
    monkeypatch.setenv(prism.PRISM_URL_ENV, "http://10.0.0.5:9000")
    monkeypatch.setattr(prism, "is_running", lambda url: True)
    assert prism.find_server() == ("http://10.0.0.5:9000", True)


def test_the_local_agent_is_found_when_the_worker_has_no_server_of_its_own(monkeypatch):
    monkeypatch.delenv(prism.PRISM_URL_ENV, raising=False)
    monkeypatch.setattr(prism, "is_running", lambda url: url == prism.LOCAL_AGENT_URL)
    assert prism.find_server() == (prism.LOCAL_AGENT_URL, True)


def test_the_workers_own_server_is_preferred(monkeypatch):
    monkeypatch.delenv(prism.PRISM_URL_ENV, raising=False)
    monkeypatch.setattr(prism, "is_running", lambda url: True)
    assert prism.find_server() == (prism.DEFAULT_URL, True)


def test_nothing_answering_is_reported_as_nothing(monkeypatch):
    monkeypatch.delenv(prism.PRISM_URL_ENV, raising=False)
    monkeypatch.setattr(prism, "is_running", lambda url: False)
    assert prism.find_server() == (prism.DEFAULT_URL, False)


# ── what a network caller may ask for ───────────────────────────────────────


def _sent(monkeypatch, params):
    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, path, json=None):
            sent.update(json)
            return _Resp()

    sent: dict = {}
    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(prism, "served_models", lambda *a, **k: [])
    a = prism.PrismAdapter()
    a._jobs["j"] = {"state": "running", "progress": 0.0, "result": None, "error": None, "metrics": {}}
    asyncio.run(a._process("j", "llm", {"messages": [{"role": "user", "content": "hi"}], **params}))
    return sent


def test_a_huge_budget_is_capped_on_the_owners_card(monkeypatch):
    assert _sent(monkeypatch, {"max_tokens": 1_000_000})["max_tokens"] == prism.MAX_TOKENS_CAP


@pytest.mark.parametrize("bad", [True, -5, 0, "9999", 3.5])
def test_a_budget_that_is_not_a_count_gets_the_default(monkeypatch, bad):
    assert _sent(monkeypatch, {"max_tokens": bad})["max_tokens"] == prism.DEFAULT_MAX_TOKENS


def test_the_thinking_switch_passes_and_nothing_else_does(monkeypatch):
    sent = _sent(monkeypatch, {"chat_template_kwargs": {"enable_thinking": False, "system_override": "x"}})
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_no_switch_means_no_kwargs(monkeypatch):
    assert "chat_template_kwargs" not in _sent(monkeypatch, {"chat_template_kwargs": {"enable_thinking": "no"}})


# ── the agent honours a decline ─────────────────────────────────────────────


def test_the_agent_hands_back_a_job_its_runtime_declines():
    """By the loop's source, like the other release paths in this repo: the
    runtime's reason feeds the same branch that posts /release."""
    from worker_agent import agent

    source = inspect.getsource(agent.run_worker)
    tree = ast.parse("async def _():\n" + "\n".join("    " + line for line in inspect.cleandoc("\n" + source).splitlines()))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "decline_reason"]
    assert calls, "run_worker never asks the runtime whether to decline"
    after = source[source.index("decline_reason"):]
    assert after.index("if reason:") < after.index('endpoint="release"')
