"""A finished chat turn has to come back carrying the numbers it is billed on.

`runtimes/ollama_runtime.py` was the only serving adapter in this repository
with no `result_metadata`, and the consequence was not a missing statistic.
The hub's completion path opens with

    output_metrics = metadata.get("output_metrics")
    if not billing_user_id or not isinstance(output_metrics, dict) or not output_metrics:
        return None            # nal-net/src/api/jobs.py::_usage_event_for

so every chat turn NAL NET served for somebody else completed, returned its
answer, and was billed **nothing** -- while the hub still owed the worker 80%
of its own quote. nal-users had already written the hazard down, in the comment
above the rates this path was supposed to use:

    "revenue below payout is not a cheap price, it is an unfunded obligation"

Everything else was in place and had been for two days: `gpu.llm` rates of
$0.000002 per token each way, a $0.01 minimum charge per request, an allowlist
naming `token_in` and `token_out`, and clamps against what the caller
authorised. All of it was waiting for a worker to say how many tokens it had
written, and no worker ever did.

The spellings are the contract, so this file pins them as literals. Ollama says
`prompt_eval_count` / `eval_count`; the hub bills `token_in` / `token_out` and a
key that is not a catalog unit resolves to no rate at all -- which fails the way
the original defect failed, silently and in the user's favour.
"""

from __future__ import annotations

import asyncio

import runtimes.ollama_runtime as ollama


def test_ollamas_names_become_the_names_the_hub_bills():
    """The translation, and the only place it happens."""
    assert ollama.token_metrics({"prompt_eval_count": 12, "eval_count": 208}) == {
        "token_in": 12,
        "token_out": 208,
    }


def test_the_billed_keys_are_spelled_the_way_the_hub_spells_them():
    """A cross-service contract, pinned as literals on purpose.

    `nal-net/src/api/jobs.py` accepts `frozenset({"token_in", "token_out"})`
    for `gpu.llm` and deliberately refuses the obvious synonyms, so a rename
    here does not fail loudly -- it bills nothing.
    """
    keys = set(ollama.token_metrics({"prompt_eval_count": 1, "eval_count": 2}))

    assert keys == {"token_in", "token_out"}


def test_counts_that_are_not_there_are_not_reported_as_zero():
    """Absence is not a measurement of zero.

    Reporting zeros would still bill the minimum charge, which is exactly what
    makes it tempting and exactly why it is wrong: it reaches a number we like
    by claiming a measurement we did not make.
    """
    assert ollama.token_metrics({"model": "qwen3:8b", "done_reason": "stop"}) == {}


def test_a_partial_reply_reports_only_what_it_measured():
    """Half a measurement is still a measurement of that half."""
    assert ollama.token_metrics({"prompt_eval_count": 7}) == {"token_in": 7}


def test_a_boolean_is_not_a_token_count():
    """`isinstance(True, int)` is True in Python, and this is a hub-facing
    number that gets clamped and charged."""
    assert ollama.token_metrics({"prompt_eval_count": True, "eval_count": 5}) == {
        "token_out": 5
    }


def test_a_negative_count_is_refused():
    """Nothing legitimate writes minus four tokens."""
    assert ollama.token_metrics({"prompt_eval_count": -4, "eval_count": 5}) == {
        "token_out": 5
    }


def test_a_string_count_is_refused():
    """A count arriving as text is a shape we did not expect; the hub would
    clamp it after coercion, and quietly billing a guess is the failure this
    whole file is about."""
    assert ollama.token_metrics({"prompt_eval_count": "12", "eval_count": 5}) == {
        "token_out": 5
    }


def _completed(monkeypatch, payload):
    """Drive one job through `_process` against a stubbed Ollama."""

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return payload

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, path, json=None):
            return _Resp()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    a = ollama.OllamaAdapter()
    monkeypatch.setattr(a, "installed_tags", lambda: ["qwen3:8b"])
    a._jobs["j"] = {"state": "running", "progress": 0.0, "result": None,
                    "error": None, "metrics": {}}
    asyncio.run(a._process("j", "qwen3", {"model": "qwen3", "prompt": "hi"}))
    return a


def test_a_completed_turn_hands_the_metrics_to_the_completion_path(monkeypatch):
    """The wiring, asserted on the exact shape `_adapter_metadata` forwards.

    `worker_agent/agent.py` calls `result_metadata()` and puts what comes back
    into `complete_body["metadata"]`; the hub then reads `output_metrics` out
    of that. Anything nested differently is dropped without complaint.
    """
    a = _completed(monkeypatch, {
        "message": {"content": "ok"}, "prompt_eval_count": 16, "eval_count": 105,
    })

    assert asyncio.run(a.result_metadata("j")) == {
        "output_metrics": {"token_in": 16, "token_out": 105}
    }


def test_an_unmeasured_turn_hands_back_nothing_at_all(monkeypatch):
    """Not `{"output_metrics": {}}` -- the hub tests the dict for truth, so an
    empty one and an absent one mean the same thing to it, but only one of them
    says out loud that we measured nothing."""
    a = _completed(monkeypatch, {"message": {"content": "ok"}})

    assert asyncio.run(a.result_metadata("j")) == {}


def test_an_unknown_job_does_not_raise(monkeypatch):
    """`_adapter_metadata` catches exceptions and carries on, so a raise here
    would turn into a billing metric that silently vanishes."""
    a = ollama.OllamaAdapter()

    assert asyncio.run(a.result_metadata("never-existed")) == {}


def test_the_adapter_exposes_the_method_the_agent_looks_for():
    """`_adapter_metadata` gates on `hasattr(adapter, "result_metadata")`.

    That is how this was missed for as long as it was: the absence of the
    method is indistinguishable from an adapter that genuinely has nothing to
    report, and neither one logs anything.
    """
    assert hasattr(ollama.OllamaAdapter(), "result_metadata")
