"""A reasoning model that never answers fails, and is not an empty success.

Ollama answers `200` with `message.content: ""` when the model spends its whole
budget thinking. The adapter used to store that as a completed job, which is
the worst of the three possible outcomes:

  * the caller is handed nothing, and cannot tell it apart from a model that
    genuinely had nothing to say;
  * the tokens are billed anyway -- `token_out` is real, the catalog prices it
    at $0.000002 each, and a ternary 27B measured 497 completion tokens for a
    one-word answer, so the all-reasoning case is not hypothetical here;
  * and nothing in `failure_taxonomy` ever sees it, because no failure was
    reported. A job that silently returns nothing is invisible to every tool
    built to explain why jobs fail.

This property arrived with `feat/acestep-1.5-xl-recut`, written against the
streaming adapter that branch carried. `main` has since rewritten
`ollama_runtime` to answer in one shot (`"stream": False`), so those tests
asserted the opposite of what ships and were dropped rather than repaired --
but the property they guarded was real and `main` did NOT have it:
`result_text = data["message"].get("content", "")` completed the job with an
empty string. This file is that property, re-stated against the code that
ships.

`prism_runtime` is gated separately by `test_a_ternary_model_can_be_sold_by_the_token`;
this is the Ollama path, which no test reached.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from runtimes.ollama_runtime import OllamaAdapter


def _mocked(monkeypatch, payload: dict) -> OllamaAdapter:
    """An adapter whose Ollama is a fixed answer.

    Patches the class rather than injecting a client, because `_process`
    constructs its own `AsyncClient`: a test that reached past that would not
    be exercising the code that ships.
    """
    real_client = httpx.AsyncClient

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(
        "httpx.AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    return OllamaAdapter("http://ollama")


async def _settle(adapter: OllamaAdapter, job_id: str):
    """Let the task `submit` scheduled reach a terminal state.

    `submit` returns as soon as the task exists -- that is the contract the
    worker loop relies on -- so asserting straight after it would assert on an
    empty job dict.
    """
    for _ in range(200):
        status = await adapter.status(job_id)
        if status.is_done:
            return status
        await asyncio.sleep(0)
    raise AssertionError("the job never finished")


def _answer(content: str, *, thought_tokens: int = 497) -> dict:
    return {
        "message": {"content": content},
        "prompt_eval_count": 19,
        "eval_count": thought_tokens,
    }


@pytest.mark.asyncio
async def test_a_budget_spent_entirely_on_reasoning_fails(monkeypatch):
    """The measured shape: many output tokens, no answer."""
    adapter = _mocked(monkeypatch, _answer(""))
    job_id = await adapter.submit("llm", {"model": "bonsai-27b", "prompt": "12 + 30"})
    status = await _settle(adapter, job_id)

    assert status.state == "failed"
    assert await adapter.result_text(job_id) is None


@pytest.mark.asyncio
async def test_whitespace_is_not_an_answer(monkeypatch):
    """A newline is what a model emits when its answer block opened and closed
    with nothing between. Treating it as text ships a blank chat bubble."""
    adapter = _mocked(monkeypatch, _answer("\n  \n"))
    job_id = await adapter.submit("llm", {"model": "bonsai-27b", "prompt": "12 + 30"})

    assert (await _settle(adapter, job_id)).state == "failed"


@pytest.mark.asyncio
async def test_the_failure_names_the_model_and_the_tokens(monkeypatch):
    """The error is the only artefact anybody sees, so it has to carry the two
    facts that distinguish this failure from a dead engine: WHICH model, and
    that it did produce output -- just not an answer."""
    adapter = _mocked(monkeypatch, _answer("", thought_tokens=497))
    job_id = await adapter.submit("llm", {"model": "bonsai-27b", "prompt": "12 + 30"})
    error = (await _settle(adapter, job_id)).error or ""

    assert "bonsai-27b" in error
    assert "497" in error


@pytest.mark.asyncio
async def test_a_real_answer_is_still_a_success(monkeypatch):
    """Negative control. A guard that fails everything passes every test above,
    and this is the only one that would notice."""
    adapter = _mocked(monkeypatch, _answer("42"))
    job_id = await adapter.submit("llm", {"model": "bonsai-27b", "prompt": "12 + 30"})
    status = await _settle(adapter, job_id)

    assert status.state == "completed"
    assert await adapter.result_text(job_id) == "42"


@pytest.mark.asyncio
async def test_a_one_character_answer_is_an_answer(monkeypatch):
    """Second negative control, against the obvious over-correction: a length
    floor. "5" is the whole answer to an arithmetic question."""
    adapter = _mocked(monkeypatch, _answer("5"))
    job_id = await adapter.submit("llm", {"model": "bonsai-27b", "prompt": "2 + 3"})

    assert (await _settle(adapter, job_id)).state == "completed"
