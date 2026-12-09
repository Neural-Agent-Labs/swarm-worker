"""One model, two vocabularies, and nothing read both.

`capabilities()` publishes `qwen3:8b` as `qwen3` on purpose. The tag is a local
packaging detail -- which quantisation this operator happened to pull -- the
hub matches capability strings, and a phone asking for a chat model should not
have to name a build. That part is right.

What was missing is the conversion back. `_process` sent the advertised slug
straight to Ollama, which does not know it:

    POST /api/chat {"model": "qwen3"}
    404 {"error": "model 'qwen3' not found"}

Measured on the owner's machine 07.09.2026. Both halves were individually
correct and consistent: the worker advertised `qwen3`, the hub queued
`model=qwen3`, the job reached the right card, and the engine refused a name
the worker had invented one function away. The hub recorded it as a worker
fault with error text naming `localhost:11434`, which reads as a broken Ollama.

Same shape as [[one-name-for-the-image-to-edit]]: the sender's test asserts
what it sent, the receiver's test asserts what it read, both are green, and
the disagreement lives between them. So this file asserts on both -- the name
published and the name transmitted -- because that pairing is the invariant
and neither side alone expresses it.
"""

from __future__ import annotations

import runtimes.ollama_runtime as ollama


class _Tags:
    """A stand-in for /api/tags, recording that it was consulted."""

    def __init__(self, names, fail=False):
        self.names = names
        self.fail = fail
        self.calls = 0

    def install(self, monkeypatch, adapter):
        def tags():
            self.calls += 1
            if self.fail:
                return []
            return list(self.names)

        monkeypatch.setattr(adapter, "installed_tags", tags)


def _adapter(monkeypatch, names, fail=False):
    a = ollama.OllamaAdapter()
    t = _Tags(names, fail=fail)
    t.install(monkeypatch, a)
    return a, t


def test_the_published_slug_resolves_to_the_installed_tag(monkeypatch):
    """The measured case, and the reason this file exists."""
    a, _ = _adapter(monkeypatch, ["orpheus:latest", "qwen3:8b"])

    assert a.resolve_model("qwen3") == "qwen3:8b"
    assert a.resolve_model("orpheus") == "orpheus:latest"


def test_every_name_we_advertise_can_be_resolved(monkeypatch):
    """The pairing itself: publish and transmit, read together.

    A resolver that handles `qwen3` and a capability list that publishes
    something else would leave the defect exactly where it was, so the two
    functions are checked against one another rather than against a literal.
    """
    installed = ["orpheus:latest", "qwen3:8b", "llama3.1:70b-instruct-q4_0"]
    a, _ = _adapter(monkeypatch, installed)
    monkeypatch.setattr(a, "capabilities", lambda: [n.split(":")[0] for n in installed])

    for slug in a.capabilities():
        assert a.resolve_model(slug) in installed, f"{slug} names nothing Ollama has"


def test_a_fully_qualified_name_is_left_alone(monkeypatch):
    """Somebody who wrote out a build meant that build."""
    a, _ = _adapter(monkeypatch, ["qwen3:8b", "qwen3:32b"])

    assert a.resolve_model("qwen3:32b") == "qwen3:32b"


def test_an_exactly_installed_name_beats_a_prefix_match(monkeypatch):
    """Both builds pulled, and the untagged one is not listed first.

    Without the exact-match test the loop answers a request for `qwen3` with
    `qwen3:8b`, because that is the first entry whose stripped name matches.
    The operator pulled two models on purpose and asked for one of them.
    """
    a, _ = _adapter(monkeypatch, ["qwen3:8b", "qwen3"])

    assert a.resolve_model("qwen3") == "qwen3"


def test_an_unknown_name_is_passed_through(monkeypatch):
    """Ollama's 404 names the missing model; a guess here would not.

    The control that kills "always return the first installed tag", which
    would answer a request for a model this machine does not have by quietly
    running a different one -- the confident-wrong-answer failure that cost us
    Orpheus replying to an essay prompt.
    """
    a, _ = _adapter(monkeypatch, ["qwen3:8b"])

    assert a.resolve_model("mistral") == "mistral"


def test_an_unreachable_tag_list_does_not_rewrite_the_name(monkeypatch):
    """A probe that failed is not evidence about anything."""
    a, t = _adapter(monkeypatch, [], fail=True)

    assert a.resolve_model("qwen3") == "qwen3"
    assert t.calls == 1


def test_the_prefix_must_match_whole(monkeypatch):
    """`qwen` is not `qwen3`.

    Substring matching would send a request for one model to another, which is
    the same class of silent wrong answer as picking the first tag.
    """
    a, _ = _adapter(monkeypatch, ["qwen3:8b"])

    assert a.resolve_model("qwen") == "qwen"


def test_the_job_path_resolves_before_it_asks(monkeypatch):
    """The wiring. The resolver is worthless if `_process` does not call it.

    Asserting on the body actually posted, because that is the string Ollama
    reads and the only one whose correctness matters.
    """
    import asyncio

    sent = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "ok"}}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, path, json=None):
            sent["path"] = path
            sent["model"] = json["model"]
            return _Resp()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    a, _ = _adapter(monkeypatch, ["qwen3:8b"])
    a._jobs["j1"] = {"state": "running", "progress": 0.0, "result": None, "error": None}

    asyncio.run(a._process("j1", "qwen3", {"model": "qwen3", "prompt": "hi"}))

    assert sent["path"] == "/api/chat"
    assert sent["model"] == "qwen3:8b", "the advertised slug went out unresolved"
    assert a._jobs["j1"]["state"] == "completed"
