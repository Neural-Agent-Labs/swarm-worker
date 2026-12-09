"""The local discovery API: what a frontend on this machine can learn."""

from __future__ import annotations

# -- where a local agent should send chat ----------------------------------
#
# `portable-agent/goose/README.md` told users to set
# `OPENAI_HOST=http://127.0.0.1:11435/v1` for "local worker, no account".
# That port answers two GETs and 404s the rest, so goose died on the first
# turn with an error that reads like a goose bug. The address it wanted is
# the LLM runtime's own: Ollama serves an OpenAI-compatible `/v1` itself.


def test_the_llm_runtimes_own_openai_endpoint_is_what_gets_advertised():
    from worker_agent.local_api import openai_base

    assert openai_base(
        [
            {"id": "wan2gp", "category": "inference", "base_url": "http://x:8050"},
            {"id": "ollama", "category": "llm", "base_url": "http://localhost:11434"},
        ]
    ) == "http://localhost:11434/v1"


def test_no_llm_runtime_means_no_address_rather_than_a_plausible_one():
    """A guessed URL is worse than an empty one: the client gets a connection
    refused it cannot explain, on a port that may belong to something else."""
    from worker_agent.local_api import openai_base

    assert openai_base([{"id": "wan2gp", "category": "inference"}]) == ""
    assert openai_base([{"id": "ollama", "category": "llm", "base_url": ""}]) == ""
    assert openai_base([]) == ""


def test_a_trailing_slash_does_not_become_a_double_one():
    from worker_agent.local_api import openai_base

    assert openai_base(
        [{"id": "ollama", "category": "llm", "base_url": "http://localhost:11434/"}]
    ) == "http://localhost:11434/v1"


def test_the_ollama_adapter_reports_where_it_is():
    """The agent reads `adapter.base_url` to fill this in, so a private-only
    attribute would silently make every worker advertise nothing."""
    from runtimes.ollama_runtime import DEFAULT_URL, OllamaAdapter

    assert OllamaAdapter().base_url == DEFAULT_URL
    assert OllamaAdapter("http://box:11434/").base_url == "http://box:11434"
