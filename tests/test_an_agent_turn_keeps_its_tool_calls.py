"""An agent (Claude Code, Codex, DSH) works only through tool calls, so a text
runtime must hand the tools to its server and bring the calls back -- against a
real HTTP server here, not a patched client, because the defect this guards was
a field silently left out of the request body."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import launcher
from runtimes import common
from runtimes.ollama_runtime import OllamaAdapter
from runtimes.prism_runtime import PrismAdapter

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
CALL_REPLY = {
    "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}]}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
}


@pytest.fixture
def server():
    seen: list[tuple[str, dict]] = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            out = json.dumps(CALL_REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()


async def _run(adapter, params):
    jid = await adapter.submit("m", params)
    for _ in range(200):
        if (await adapter.status(jid)).state != "running":
            break
        await asyncio.sleep(0.02)
    return jid


def test_prism_sends_the_tools_and_returns_the_call(server, monkeypatch):
    url, seen = server
    monkeypatch.setattr("runtimes.prism_runtime.loaded_models", lambda *a, **k: [])
    a = PrismAdapter(url)
    jid = asyncio.run(_run(a, {"model": "bonsai-8b", "tools": TOOLS, "tool_choice": "auto",
                               "messages": [{"role": "user", "content": "read a.txt"}]}))
    assert (asyncio.run(a.status(jid))).state == "completed"
    assert seen[0][1]["tools"] == TOOLS and seen[0][1]["tool_choice"] == "auto"
    meta = asyncio.run(a.result_metadata(jid))
    # Object arguments from the server become the string OpenAI clients parse.
    assert meta["tool_calls"] == [{"id": "c1", "type": "function",
                                   "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]
    assert meta["output_metrics"] == {"token_in": 10, "token_out": 4}


def test_ollama_takes_an_agent_turn_through_its_openai_door(server):
    url, seen = server
    a = OllamaAdapter(url)
    a.resolve_model = lambda name: name
    jid = asyncio.run(_run(a, {"model": "qwen3", "tools": TOOLS,
                               "messages": [{"role": "user", "content": "read a.txt"}]}))
    assert (asyncio.run(a.status(jid))).state == "completed"
    assert seen[0][0] == "/v1/chat/completions" and seen[0][1]["tools"] == TOOLS
    assert asyncio.run(a.result_metadata(jid))["tool_calls"][0]["function"]["name"] == "read_file"


def test_a_malformed_tools_list_is_not_forwarded():
    assert common.tool_fields({"tools": [{"type": "function", "function": {}}]}) == {}
    assert common.tool_fields({"tools": "read_file"}) == {}
    # tool_choice rides only with tools, and only in a shape OpenAI defines.
    assert common.tool_fields({"tool_choice": "auto"}) == {}
    assert common.tool_fields({"tools": TOOLS, "tool_choice": "sometimes"}) == {"tools": TOOLS}


def test_a_call_without_a_name_is_dropped_and_one_without_an_id_gets_one():
    calls = common.tool_calls_of({"message": {"tool_calls": [
        {"function": {"arguments": "{}"}},
        {"function": {"name": "ls", "arguments": "{}"}}]}})
    assert [c["function"]["name"] for c in calls] == ["ls"]
    assert calls[0]["id"].startswith("call_")


def test_the_light_worker_is_asked_for_never_inferred(monkeypatch):
    monkeypatch.delenv(launcher.LIGHT_ENV, raising=False)
    assert launcher._light_mode() is False
    monkeypatch.setenv(launcher.LIGHT_ENV, "1")
    assert launcher._light_mode() is True
    monkeypatch.setenv(launcher.LIGHT_ENV, "yes")
    assert launcher._light_mode() is False


def test_a_second_panel_on_the_machine_can_be_given_its_own_port(monkeypatch):
    import launcher_gui

    monkeypatch.delenv(launcher_gui.PORT_ENV, raising=False)
    assert launcher_gui._preferred_port() == launcher_gui.PREFERRED_PORT
    monkeypatch.setenv(launcher_gui.PORT_ENV, "47095")
    assert launcher_gui._preferred_port() == 47095
    monkeypatch.setenv(launcher_gui.PORT_ENV, "x")
    assert launcher_gui._preferred_port() == launcher_gui.PREFERRED_PORT


def test_a_light_panel_never_updates_itself():
    """The stick's worker is replaced with its package, after that is tested."""
    import ast
    import inspect

    import launcher_gui

    tree = ast.parse(inspect.getsource(launcher_gui.main))
    guarded = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Try)
        and any(isinstance(x, ast.ImportFrom) and x.module == "worker_agent.self_update"
                for x in ast.walk(n))
    ]
    assert guarded, "the self-update call moved"
    first = guarded[0].body[0]
    assert isinstance(first, ast.If) and ast.unparse(first.test) == "light"
    assert isinstance(first.body[0], ast.Raise)


def test_a_refusal_from_the_model_server_says_why(monkeypatch):
    """Measured 16.10.2026: Claude Code's 16 789-token prompt against a 16 384
    context reached the caller as a bare "400 Bad Request"."""
    said = {"error": {"code": 400, "type": "exceed_context_size_error",
                      "message": "request (16789 tokens) exceeds the available context size (16384 tokens)"}}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            out = json.dumps(said).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr("runtimes.prism_runtime.loaded_models", lambda *a, **k: [])
        a = PrismAdapter(f"http://127.0.0.1:{httpd.server_address[1]}")
        jid = asyncio.run(_run(a, {"model": "bonsai-8b", "messages": [{"role": "user", "content": "x"}]}))
        st = asyncio.run(a.status(jid))
        assert st.state == "failed"
        assert "exceeds the available context size" in st.error and "400" in st.error
    finally:
        httpd.shutdown()


def test_a_light_start_returns_before_any_self_update():
    """Found live 16.10.2026: the stick's worker logged a worker_agent
    self-update although its updates come only with the tested package."""
    import ast
    import inspect

    src = ast.parse(inspect.getsource(launcher.cmd_start_earn))
    light_exit = min(
        n.lineno for n in ast.walk(src)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "light"
        and any(isinstance(c, ast.Call) and ast.unparse(c.func) == "_run_light_agent" for c in ast.walk(n))
    )
    updates = [
        n.lineno for n in ast.walk(src)
        if isinstance(n, ast.Call) and ast.unparse(n.func) in ("check_and_update", "cmd_update")
    ]
    assert updates and all(line > light_exit or _guarded(src, line) for line in updates)


def _guarded(tree, line):
    import ast

    """`cmd_update` sits under `if not no_update and not light:` -- also fine."""
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and "not light" in ast.unparse(n.test):
            if n.lineno < line <= max(getattr(c, "lineno", 0) for c in ast.walk(n)):
                return True
    return False
