"""A worker serves `decide` jobs by forwarding them to a local /v1/systemone server.

Every test here runs against a REAL HTTP server on localhost that records what
arrived, because the two properties that matter are about the wire:

* the name this worker publishes is ours (`nal-s1-*`), never the name the
  server reports -- kev reports `jev-latest`, which must not reach the network;
* the answer handed to the hub carries only what the hub reads (probabilities
  and a token count), so a server's own `choice` or `confidence` is never
  relayed as if the network had computed it.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import runtimes.system_one_runtime as s1
from runtimes.registry import RuntimeRegistry

QUESTIONS = {
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "dept": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": None, "tech": None}},
    "anger": {"type": "score", "instructions": "How angry?", "criteria": ["calm", "annoyed", "furious"]},
}

# The public response shape, extras included, as kev returns it.
FULL_RESPONSE = {
    "model": "kev-latest",
    "answers": {
        "urgent": {"type": "noul", "noul": 0.93},
        "dept": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.8, "tech": 0.2}, "confidence": 0.6},
        "anger": {
            "type": "score",
            "score": 1.07,
            "legend": {"0": "calm", "1": "annoyed", "2": "furious"},
            "probabilities": {"0": 0.05, "1": 0.83, "2": 0.12},
            "confidence": 0.74,
        },
    },
    "usage": {"input_tokens": 312, "output_tokens": 34},
    "latency_ms": {"total": 88},
}


class FakeServer:
    def __init__(self, names=("kev-latest", "jev-latest"), response=None, status=200):
        self.names = list(names)
        self.response = FULL_RESPONSE if response is None else response
        self.status = status
        self.posts: list[dict] = []
        self.headers: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, {"models": [{"name": n} for n in outer.names]})
                else:
                    self._send(404, {})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                outer.posts.append(json.loads(self.rfile.read(length)))
                outer.headers.append(dict(self.headers))
                self._send(outer.status, outer.response)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(monkeypatch):
    made = []

    def start(**kw):
        srv = FakeServer(**kw)
        made.append(srv)
        monkeypatch.setenv(s1.URL_ENV, srv.url)
        return srv

    monkeypatch.delenv(s1.MODELS_ENV, raising=False)
    monkeypatch.delenv(s1.KEY_ENV, raising=False)
    yield start
    for srv in made:
        srv.stop()


def _run(adapter, params):
    async def go():
        job = await adapter.submit(params.get("model", "nal-s1-2b"), params)
        # No polling in between: submit() finishes the work itself.
        return job, await adapter.status(job)

    return asyncio.run(go())


# ------------------------------------------------------------- the published name


def test_a_server_that_names_a_third_party_model_is_not_advertised(server):
    server()
    info = s1.create_system_one_runtime()
    assert info.installed is True
    assert info.enabled is False
    assert info.capabilities == []


@pytest.mark.parametrize(
    "names, env, expected",
    [
        (["kev-latest", "jev-latest"], "", []),
        (["kev-latest", "jev-latest"], "nal-s1-2b", ["nal-s1-2b"]),
        (["nal-s1-2b", "nal-s1-latest"], "", ["nal-s1-2b"]),
        (["NAL-S1-2B"], "", ["nal-s1-2b"]),
        (["kev-latest"], "jev-latest,nal-s1-2b", ["nal-s1-2b"]),
    ],
)
def test_only_our_family_is_published(monkeypatch, names, env, expected):
    monkeypatch.setenv(s1.MODELS_ENV, env)
    assert s1.published_slugs(names) == expected


def test_no_published_name_is_ever_the_competitors(monkeypatch):
    for env in ("", "jev-latest", "jev-1.13.0,kev-latest"):
        monkeypatch.setenv(s1.MODELS_ENV, env)
        assert not any("jev" in n for n in s1.published_slugs(["jev-latest", "jev-1.13.0"]))


def test_an_operator_names_it_and_it_is_enabled_but_is_not_a_chat_model(server, monkeypatch):
    server()
    monkeypatch.setenv(s1.MODELS_ENV, "nal-s1-2b")
    info = s1.create_system_one_runtime()
    assert info.enabled is True
    assert info.capabilities == ["nal-s1-2b"]
    assert info.category == "decide"

    registry = RuntimeRegistry()
    registry.register(info)
    assert "nal-s1-2b" in registry.all_capabilities()
    # `text_models` is what a phone picks a chat model from.
    assert "nal-s1-2b" not in registry.text_capabilities()
    assert registry.find_runtime_for_model("nal-s1-2b") is info


# ----------------------------------------------------------------- the wire


def test_the_request_goes_out_under_the_servers_own_name(server, monkeypatch):
    srv = server()
    monkeypatch.setenv(s1.MODELS_ENV, "nal-s1-2b")
    adapter = s1.create_system_one_runtime().adapter
    _run(adapter, {"model": "nal-s1-2b", "state": "the ticket", "questions": QUESTIONS})

    assert srv.posts == [{"model": "kev-latest", "state": "the ticket", "questions": QUESTIONS}]


def test_a_server_that_knows_the_slug_is_asked_by_the_slug(server):
    srv = server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    _run(adapter, {"model": "nal-s1-2b", "state": None, "questions": QUESTIONS})
    assert srv.posts[0]["model"] == "nal-s1-2b"


def test_the_bearer_key_is_sent_only_when_set(server, monkeypatch):
    srv = server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    monkeypatch.setenv(s1.KEY_ENV, "k-123")
    _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})

    lowered = [{k.lower(): v for k, v in h.items()} for h in srv.headers]
    assert "authorization" not in lowered[0]
    assert lowered[1]["authorization"] == "Bearer k-123"


def test_the_answer_is_finished_when_submit_returns(server):
    server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    _, status = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    assert status.state == "completed"


def test_the_hub_gets_probabilities_and_nothing_the_server_decided(server):
    server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    job, _ = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    body = json.loads(asyncio.run(adapter.result_text(job)))

    assert body == {
        "answers": {
            "urgent": {"noul": 0.93},
            "dept": {"probabilities": {"billing": 0.8, "tech": 0.2}},
            "anger": {"probabilities": {"0": 0.05, "1": 0.83, "2": 0.12}},
        }
    }


def test_the_token_count_is_reported_as_token_in(server):
    server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    job, _ = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    assert asyncio.run(adapter.result_metadata(job)) == {"output_metrics": {"token_in": 312}}


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": None}, {"input_tokens": "312"}, {"input_tokens": True}, {"input_tokens": -1}])
def test_a_missing_token_count_is_absent_not_zero(server, usage):
    response = dict(FULL_RESPONSE)
    if usage is None:
        response.pop("usage")
    else:
        response["usage"] = usage
    server(names=["nal-s1-2b"], response=response)
    adapter = s1.create_system_one_runtime().adapter
    job, status = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})

    assert status.state == "completed"
    assert asyncio.run(adapter.result_metadata(job)) == {}


# ------------------------------------------------------------------ failures


def test_a_server_error_is_a_failed_job(server):
    server(names=["nal-s1-2b"], status=500, response={"detail": "boom"})
    adapter = s1.create_system_one_runtime().adapter
    job, status = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    assert status.state == "failed"
    assert asyncio.run(adapter.result_text(job)) == ""


def test_an_answer_missing_a_question_is_a_failed_job(server):
    response = json.loads(json.dumps(FULL_RESPONSE))
    del response["answers"]["anger"]
    server(names=["nal-s1-2b"], response=response)
    adapter = s1.create_system_one_runtime().adapter
    _, status = _run(adapter, {"model": "nal-s1-2b", "questions": QUESTIONS})
    assert status.state == "failed"
    assert "anger" in status.error


def test_a_job_without_questions_never_reaches_the_server(server):
    srv = server(names=["nal-s1-2b"])
    adapter = s1.create_system_one_runtime().adapter
    _, status = _run(adapter, {"model": "nal-s1-2b", "state": "x"})
    assert status.state == "failed"
    assert srv.posts == []


# ----------------------------------------------------------- liveness and wiring


def test_health_is_a_live_question_and_goes_false_when_the_server_does(server):
    srv = server(names=["nal-s1-2b"])
    info = s1.create_system_one_runtime()
    assert info.health() is True
    srv.stop()
    assert info.health() is False


def test_nothing_listening_is_not_installed(monkeypatch):
    monkeypatch.setenv(s1.URL_ENV, "http://127.0.0.1:9")
    monkeypatch.delenv(s1.MODELS_ENV, raising=False)
    info = s1.create_system_one_runtime()
    assert (info.installed, info.enabled, info.capabilities) == (False, False, [])


def test_discovery_registers_it(server):
    import runtimes.registry as reg

    server(names=["nal-s1-2b"])
    registry = reg.discover_runtimes()
    info = registry.get("system_one")
    assert info is not None and info.enabled
    assert "nal-s1-2b" in registry.all_capabilities()
