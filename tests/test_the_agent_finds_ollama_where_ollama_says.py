"""The agent reaches Ollama wherever `OLLAMA_HOST` put it.

The URL was a constant, 11434. An Ollama started with `OLLAMA_HOST` -- a
CPU-only second instance beside a busy GPU, or one moved off the default port
-- answered on its own port and the worker advertised no text model at all.
"""
from runtimes.ollama_runtime import STANDARD_URL, ollama_url


def test_without_the_variable_it_is_the_standard_port():
    assert ollama_url({}) == STANDARD_URL == "http://localhost:11434"
    assert ollama_url({"OLLAMA_HOST": "  "}) == STANDARD_URL


def test_every_form_ollama_accepts_is_read():
    assert ollama_url({"OLLAMA_HOST": "127.0.0.1:11435"}) == "http://127.0.0.1:11435"
    assert ollama_url({"OLLAMA_HOST": "http://box:9000/"}) == "http://box:9000"
    assert ollama_url({"OLLAMA_HOST": "https://ollama.lan:443"}) == "https://ollama.lan:443"
    assert ollama_url({"OLLAMA_HOST": "box"}) == "http://box:11434"


def test_a_bind_all_address_is_reached_on_localhost():
    assert ollama_url({"OLLAMA_HOST": "0.0.0.0:11435"}) == "http://localhost:11435"
    assert ollama_url({"OLLAMA_HOST": "0.0.0.0"}) == "http://localhost:11434"
