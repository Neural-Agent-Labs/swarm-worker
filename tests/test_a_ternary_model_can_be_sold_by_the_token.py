"""The ternary Bonsai models, made routable and billable.

They were running on this machine and invisible to NAL NET: `llama-server` from
the prism-llama fork holding `Ternary-Bonsai-27B-Q2_0.gguf` on 127.0.0.1:8090,
answering in five seconds, while the hub's catalogue had no text model at all
and the only text runtime this worker had was Ollama, which cannot load these
weights.

Three things this file pins, each of which failed differently when tried live:

**The slug is ours.** `/v1/models` answers with a filename. Publishing it would
put a quantisation and a file extension on the wire as the product's name, and
would rename the model on the hub the day somebody re-quantises it. The first
normaliser split on underscores as well as hyphens and therefore shattered
`Q2_0` into `q2` and `0` — the exact token it was written to strip — producing
`bonsai-27b-q2-0`. Same family as [[one-name-for-a-comic-layer]].

**An empty answer is not an answer.** These are reasoning models: the chain of
thought goes to `reasoning_content` and `content` stays empty until it closes.
Measured live — a 60-token budget produced `finish_reason: "length"`, a full
reasoning block and `content: ""`. An adapter that returns that marks the job
completed with a blank reply and bills every thinking token. Refusing is the
honest outcome.

**Tokens have to come back.** `gpu.llm` is priced per token in nal-users and
nal-net accepts exactly `token_in` / `token_out`; a key that is not a catalog
unit resolves to no rate, silently.
"""

from __future__ import annotations

import asyncio

import runtimes.prism_runtime as prism

#: Every weights file actually on this machine, and the two names we publish
#: for them. The point of the table is that the right-hand side has only two
#: distinct values: quantisation, drafter and language-mix are properties of a
#: file, and none of them is a different model to talk to.
REAL_FILES = {
    "Ternary-Bonsai-27B-Q2_0.gguf": "bonsai-27b",
    "Ternary-Bonsai-27B-dspark-Q4_1.gguf": "bonsai-27b",
    "Bonsai-27B-TQ1_0.gguf": "bonsai-27b",
    "Bonsai-27B-TQ1_0-ru_en_code.gguf": "bonsai-27b",
    "Bonsai-27B-HYBRID.gguf": "bonsai-27b",
    "Ternary-Bonsai-8B-Q2_0.gguf": "bonsai-8b",
    "Bonsai-8B-TQ1_0.gguf": "bonsai-8b",
    "Bonsai-8B-TQ1_0-ru_en_code.gguf": "bonsai-8b",
    "Bonsai-8B-Q1_0.gguf": "bonsai-8b",
}


def test_every_build_on_this_machine_lands_on_one_of_two_names():
    assert {f: prism.slug_for(f) for f in REAL_FILES} == REAL_FILES


def test_the_published_name_carries_no_quantisation_and_no_extension():
    """The regression that shipped in the first draft, stated as a property.

    Asserting the table above alone would not catch a normaliser that stopped
    stripping and started passing filenames through, if somebody "fixed" the
    table to match.
    """
    for filename in REAL_FILES:
        slug = prism.slug_for(filename)
        assert "gguf" not in slug
        assert "q2" not in slug and "tq1" not in slug and "q1" not in slug
        assert slug == slug.lower()
        assert " " not in slug


def test_two_sizes_are_two_models():
    """The control against a normaliser that strips too much.

    `27b` and `8b` are the whole difference between the models, so a table that
    collapsed them would be worse than no normalisation at all.
    """
    assert prism.slug_for("Ternary-Bonsai-27B-Q2_0.gguf") != prism.slug_for(
        "Ternary-Bonsai-8B-Q2_0.gguf"
    )


def test_an_operator_can_say_the_name_outright(monkeypatch):
    """A heuristic an owner cannot override eventually costs them their card."""
    monkeypatch.setenv(prism.MODELS_ENV, "bonsai-27b, house-model")
    monkeypatch.setattr(prism, "loaded_models", lambda *a, **k: ["Whatever.gguf"])

    assert prism.PrismAdapter().capabilities() == ["bonsai-27b", "house-model"]


def test_a_server_holding_nothing_advertises_nothing(monkeypatch):
    monkeypatch.setattr(prism, "loaded_models", lambda *a, **k: [])

    assert prism.PrismAdapter().capabilities() == []


def test_a_server_holding_nothing_is_not_enabled(monkeypatch):
    """Up and serving nothing is not the same as available.

    A runtime enabled with no capabilities takes a place in the registry, is
    counted as a live text runtime, and can never be handed a job.
    """
    monkeypatch.setattr(prism, "is_running", lambda *a, **k: True)
    monkeypatch.setattr(prism, "loaded_models", lambda *a, **k: [])

    assert prism.create_prism_runtime().enabled is False


def test_the_runtime_says_it_is_a_chat_runtime(monkeypatch):
    """`category` is what `text_capabilities()` filters on; without it these
    models are published in the same undifferentiated list as `image_segment`
    and a phone picks the first one alphabetically."""
    monkeypatch.setattr(prism, "is_running", lambda *a, **k: True)
    monkeypatch.setattr(prism, "loaded_models", lambda *a, **k: ["Ternary-Bonsai-8B-Q2_0.gguf"])

    info = prism.create_prism_runtime()

    assert info.category == "llm"
    assert info.enabled is True
    assert info.capabilities == ["bonsai-8b"]


def test_the_health_probe_asks_the_same_question_as_enabled(monkeypatch):
    """One predicate, not two spellings of it.

    `worker_agent.liveness` re-asks `health()` on a timer to decide whether to
    keep advertising. A second spelling drifts, and the drift is a worker that
    advertises by one rule and refuses work by another.
    """
    answers = iter([True, False])
    monkeypatch.setattr(prism, "is_running", lambda *a, **k: next(answers))
    monkeypatch.setattr(prism, "loaded_models", lambda *a, **k: ["Ternary-Bonsai-8B-Q2_0.gguf"])

    info = prism.create_prism_runtime()

    assert info.health is not None
    assert info.health() is False


# --- what a turn costs -------------------------------------------------------


def test_the_servers_usage_becomes_the_names_the_hub_bills():
    assert prism.token_metrics({"prompt_tokens": 19, "completion_tokens": 497}) == {
        "token_in": 19,
        "token_out": 497,
    }


def test_the_billed_keys_are_spelled_the_way_the_hub_spells_them():
    keys = set(prism.token_metrics({"prompt_tokens": 1, "completion_tokens": 2}))

    assert keys == {"token_in", "token_out"}


def test_counts_that_are_not_there_are_not_reported_as_zero():
    assert prism.token_metrics({}) == {}
    assert prism.token_metrics(None) == {}


def test_a_boolean_is_not_a_token_count():
    assert prism.token_metrics({"prompt_tokens": True, "completion_tokens": 5}) == {
        "token_out": 5
    }


# --- an empty answer ---------------------------------------------------------


def test_a_real_answer_is_returned():
    choice = {"message": {"content": "TERNARY"}, "finish_reason": "stop"}

    assert prism._answer_or_reason(choice) == "TERNARY"


def test_thinking_that_ran_out_of_budget_is_a_failure_not_a_blank_reply():
    """Measured live at max_tokens=60: reasoning full, content empty.

    The error names the fix, because the person who sees it is the one who set
    the budget.
    """
    choice = {
        "message": {"content": "", "reasoning_content": "Here's a thinking process..."},
        "finish_reason": "length",
    }

    try:
        prism._answer_or_reason(choice)
    except RuntimeError as e:
        assert "max_tokens" in str(e)
    else:
        raise AssertionError("an empty answer was returned as if it were an answer")


def test_an_empty_answer_is_refused_even_when_the_model_says_it_stopped():
    choice = {"message": {"content": "   "}, "finish_reason": "stop"}

    try:
        prism._answer_or_reason(choice)
    except RuntimeError:
        pass
    else:
        raise AssertionError("whitespace was returned as an answer")


# --- the wiring --------------------------------------------------------------


def _run(monkeypatch, payload, params=None):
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
            sent["path"] = path
            sent["body"] = json
            return _Resp()

    sent = {}
    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    a = prism.PrismAdapter()
    a._jobs["j"] = {"state": "running", "progress": 0.0, "result": None,
                    "error": None, "metrics": {}}
    asyncio.run(a._process("j", "bonsai-27b", params or {"prompt": "hi"}))
    return a, sent


def test_a_completed_turn_hands_the_metrics_to_the_completion_path(monkeypatch):
    a, _ = _run(monkeypatch, {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 497},
    })

    assert asyncio.run(a.result_metadata("j")) == {
        "output_metrics": {"token_in": 19, "token_out": 497}
    }
    assert asyncio.run(a.result_text("j")) == "ok"


def test_a_blank_answer_fails_the_job_rather_than_completing_it(monkeypatch):
    a, _ = _run(monkeypatch, {
        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 60},
    })

    assert a._jobs["j"]["state"] == "failed"
    assert "max_tokens" in a._jobs["j"]["error"]


def test_a_reasoning_model_is_given_room_by_default(monkeypatch):
    """Without a budget of its own a turn would be cut off mid-thought, which
    is the failure above arriving by default rather than by request."""
    _, sent = _run(monkeypatch, {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })

    assert sent["body"]["max_tokens"] == prism.DEFAULT_MAX_TOKENS
    assert sent["path"] == "/v1/chat/completions"


def test_the_callers_own_budget_wins(monkeypatch):
    _, sent = _run(monkeypatch, {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }, params={"prompt": "hi", "max_tokens": 64})

    assert sent["body"]["max_tokens"] == 64


def test_an_unmeasured_turn_hands_back_nothing_at_all(monkeypatch):
    """Not `{"output_metrics": {}}`.

    The hub tests that dict for truth, so an empty one and an absent one reach
    the same decision — but only the absent one says out loud that we measured
    nothing, and `worker_agent.agent._adapter_metadata` puts whatever comes
    back into the completion body either way.
    """
    a, _ = _run(monkeypatch, {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
    })

    assert asyncio.run(a.result_metadata("j")) == {}
    assert a._jobs["j"]["state"] == "completed"


def test_an_unknown_job_does_not_raise():
    """`_adapter_metadata` swallows exceptions, so a raise here becomes a
    billing metric that vanishes rather than an error anybody sees."""
    assert asyncio.run(prism.PrismAdapter().result_metadata("never-existed")) == {}


def test_the_adapter_exposes_the_method_the_agent_looks_for():
    """`_adapter_metadata` gates on `hasattr`, and the absence of the method is
    indistinguishable from an adapter with nothing to report — which is exactly
    how the Ollama runtime went two days billing nothing."""
    assert hasattr(prism.PrismAdapter(), "result_metadata")
