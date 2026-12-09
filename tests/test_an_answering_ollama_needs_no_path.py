"""A server that answers is proof; a binary on PATH is only a promise.

`create_ollama_runtime` decided whether this machine can serve chat by asking
`shutil.which("ollama")` first, and asked the port only if that succeeded. Both
questions are truthful and only one of them is the question that matters: the
adapter speaks HTTP and nothing else, so the binary is needed to INSTALL Ollama
and to pull models, neither of which enabling a runtime does.

The two answers come apart on Windows, which is where the fleet lives. The
installer extends the **user** PATH, and a process inherits that only if its
environment was built afterwards — a console left open across the install, a
service, or a panel started from that console sees no `ollama`. Measured on the
owner's machine 07.09.2026, with Ollama listening on 11434 and qwen3 and
orpheus pulled:

    which ollama: None
    is_installed: False   is_running: True
    Enabled runtimes: ['wan2gp', 't2i', 'segment', 'inpaint', 'vision']

The worker registered with the hub advertising no chat model at all and
`text_models: []` — which is precisely how the hub says "no machine here can
hold a conversation". Nothing failed and nothing was logged; the wrong question
was answered correctly. It became visible two services away, as a phone whose
chat waited sixty seconds and then reported that no device had picked up the
turn.

So: probe first, and consult PATH only when nothing is listening — and then
only to decide whether there is something we could start.
"""

from __future__ import annotations

import runtimes.ollama_runtime as ollama


class _Adapter:
    """Stands in for OllamaAdapter, which would otherwise talk to the port."""

    def capabilities(self):
        return ["orpheus", "qwen3"]

    def gpu_info(self):
        from worker_agent.runtime_adapter import GPUInfo

        return GPUInfo(model="Test GPU", vram_mb=8000)


def _machine(monkeypatch, *, on_path: bool, listening: bool, can_start: bool = False):
    """Describe a machine, then let the runtime discover it.

    `started` records whether anything tried to launch a server, because
    "did not need to" and "tried and failed" are different outcomes and only
    one of them is allowed to cost a subprocess.
    """
    state = {"listening": listening, "started": False}

    def start():
        state["started"] = True
        if can_start:
            state["listening"] = True
        return state["listening"]

    monkeypatch.setattr(ollama.shutil, "which", lambda _n: "C:/ollama.exe" if on_path else None)
    monkeypatch.setattr(ollama, "is_running", lambda *a, **k: state["listening"])
    monkeypatch.setattr(ollama, "start_ollama_server", start)
    monkeypatch.setattr(ollama, "OllamaAdapter", lambda *a, **k: _Adapter())
    return state


def test_a_listening_ollama_is_used_even_with_nothing_on_path(monkeypatch):
    """The measured machine. This is the whole point of the change."""
    _machine(monkeypatch, on_path=False, listening=True)

    info = ollama.create_ollama_runtime()

    assert info.enabled is True
    assert info.capabilities == ["orpheus", "qwen3"]


def test_a_listening_ollama_counts_as_installed(monkeypatch):
    """Otherwise the panel offers to install what is already running.

    `installed` is what the front end reads to decide whether to show an
    install button, and downloading a 1.5 GB installer for a server that is
    answering right now is the visible half of the same mistake.
    """
    _machine(monkeypatch, on_path=False, listening=True)

    assert ollama.create_ollama_runtime().installed is True


def test_a_listening_ollama_is_not_started_again(monkeypatch):
    """Nothing should spawn a second server on a port that already answers."""
    state = _machine(monkeypatch, on_path=False, listening=True)

    ollama.create_ollama_runtime()

    assert state["started"] is False


def test_an_installed_but_stopped_ollama_is_started(monkeypatch):
    """The path PATH is still good for: there is a binary, so start it."""
    state = _machine(monkeypatch, on_path=True, listening=False, can_start=True)

    info = ollama.create_ollama_runtime()

    assert state["started"] is True
    assert info.enabled is True


def test_a_start_that_fails_leaves_the_runtime_disabled(monkeypatch):
    """A binary that will not run is not a runtime.

    The control that kills "enable whenever the binary exists": here PATH says
    yes and the machine still cannot serve anything.
    """
    state = _machine(monkeypatch, on_path=True, listening=False, can_start=False)

    info = ollama.create_ollama_runtime()

    assert state["started"] is True
    assert info.enabled is False
    assert info.capabilities == []


def test_a_machine_without_ollama_enables_nothing(monkeypatch):
    """The control that kills "always enabled"."""
    _machine(monkeypatch, on_path=False, listening=False)

    info = ollama.create_ollama_runtime()

    assert info.enabled is False
    assert info.installed is False


def test_the_port_is_asked_even_when_path_is_empty(monkeypatch):
    """The order itself, pinned.

    The old code read `is_running() if installed else False`, so a machine with
    nothing on PATH was never asked whether it was listening. Asserting on the
    outcome alone would not distinguish that from a probe that ran and said no,
    which is why this counts the calls.
    """
    calls = []
    monkeypatch.setattr(ollama.shutil, "which", lambda _n: None)
    monkeypatch.setattr(ollama, "is_running", lambda *a, **k: calls.append(1) or False)
    monkeypatch.setattr(ollama, "start_ollama_server", lambda: False)

    ollama.create_ollama_runtime()

    assert calls, "PATH decided the answer on its own; the port was never asked"


def test_the_adapter_never_needs_the_binary():
    """Why the probe is allowed to be the whole condition.

    If the adapter shelled out to `ollama` for any part of serving a job, then
    enabling a runtime without a binary on PATH would move the failure from
    discovery into the middle of somebody's job. It does not: the source names
    httpx and no subprocess.
    """
    import inspect

    src = inspect.getsource(ollama.OllamaAdapter)

    assert "httpx" in src
    assert "subprocess" not in src
