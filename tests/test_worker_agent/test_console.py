"""A console that cannot spell the dashboard must not stop the worker.

Found live on 26.08.2026: a worker started with a cp1251 stdout registered
with its group, opened its local discovery API, and then never polled. The
`UnicodeEncodeError` came out of `dashboard.print_dashboard()`, two lines
before the poll loop, and there was nothing in the log after "Local discovery
API listening" -- from outside, a machine that was up and idle.

The guard for this existed, in `worker_agent/__main__.py`, and covered the one
entry point nobody had trouble with. Anything importing `run_worker` -- a
harness, an embedder, this repo's own end-to-end proof -- was unprotected.
"""

from __future__ import annotations

import io
import sys

import pytest

from worker_agent.console import safe_print
from worker_agent.dashboard import WorkerDashboard


class _LegacyConsole(io.TextIOBase):
    """stdout on a Russian Windows: cp1251, and it refuses what it cannot map."""

    encoding = "cp1251"

    def __init__(self) -> None:
        self.written: list[str] = []

    def write(self, text: str) -> int:
        text.encode("cp1251")  # raises UnicodeEncodeError, exactly like the real one
        self.written.append(text)
        return len(text)


def test_the_dashboard_does_not_take_the_worker_down_with_it(monkeypatch):
    """`print_dashboard` is called from `run_worker` before the first poll, so
    anything it raises is the difference between a worker and a machine that
    merely looks like one."""
    console = _LegacyConsole()
    monkeypatch.setattr(sys, "stdout", console)

    WorkerDashboard("RTX 5060 Ti", 16311, "nobody@example.com").print_dashboard()

    assert console.written, "the fallback printed nothing at all"


def test_what_cannot_be_spelled_is_replaced_not_dropped(monkeypatch):
    """The fallback is not silence. An operator reading a worker's console
    still needs the words; the box characters are the expendable part."""
    console = _LegacyConsole()
    monkeypatch.setattr(sys, "stdout", console)

    safe_print("polling for jobs — ╔╗ ready")

    printed = "".join(console.written)
    assert "polling for jobs" in printed
    assert "ready" in printed
    assert "╔" not in printed


def test_an_ordinary_console_is_left_alone(capsys):
    safe_print("plain ascii")
    assert capsys.readouterr().out == "plain ascii\n"


def test_a_closed_stdout_is_not_an_error(monkeypatch):
    """A worker started from a launcher that closed its handles keeps working;
    it just has nowhere to draw."""

    class _Closed(io.TextIOBase):
        encoding = "utf-8"

        def write(self, text: str) -> int:
            raise ValueError("I/O operation on closed file")

    monkeypatch.setattr(sys, "stdout", _Closed())
    safe_print("anything")  # must not raise


@pytest.mark.parametrize("name", ["make_console_utf8", "safe_print"])
def test_the_guard_is_one_module_not_a_copy_per_entry_point(name):
    """It was duplicated inline in `__main__` and reached exactly one way in."""
    import worker_agent.console as console

    assert hasattr(console, name)


def test_the_model_download_survives_a_legacy_console(monkeypatch):
    """`model_manager` draws check marks, warning signs and box rules, and the
    panel's "download model" button runs it. Found the hard way: a resume that
    had already fetched 12.3 GiB died on the `✗` in its own failure message,
    which is a bad way to learn what the failure was."""
    import model_manager

    console = _LegacyConsole()
    monkeypatch.setattr(sys, "stdout", console)

    model_manager._print("  ✓ done ✗ failed ⚠ warn " + "─" * 5)

    printed = "".join(console.written)
    assert "done" in printed and "failed" in printed
    assert "✓" not in printed


def test_the_catalog_prints_through_the_shared_guard():
    """One guard, not a second copy that drifts. The fallback in
    `model_manager` exists only for a checkout with no `worker_agent`, and must
    not be what a real install uses."""
    import model_manager
    from worker_agent.console import safe_print

    assert model_manager._print is safe_print


def test_no_bare_print_survives_in_the_catalog():
    """29 call sites went through the guard; a 30th added later would be a
    single unencodable character away from killing a download again.

    The bottom of the stack is spelled `builtins.print`, which this pattern
    already excludes -- so the assertion is on the real source, with nothing
    stripped out of it first. The earlier version of this test stripped the
    fallback's body by an exact string match, that match stopped matching, and
    the test went on passing against text it was no longer checking.
    """
    import re
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "model_manager.py").read_text(encoding="utf-8")
    assert not re.search(r"(?<![\w.])print\(", source), "a bare print() is back in model_manager"


def test_the_standalone_fallback_prints_instead_of_recursing(monkeypatch, capsys):
    """The fallback exists for a checkout with the catalog and no `worker_agent`,
    which is the one configuration no other test exercises -- so when the regex
    sweep rewrote `print(` to `_print(` *inside the fallback's own body*, both
    guard tests stayed green over a function that called itself until the stack
    ran out.

    Import the module with `worker_agent.console` unreachable and call it.
    """
    import builtins
    import importlib

    real_import = builtins.__import__

    def _no_console(name, *args, **kwargs):
        if name == "worker_agent.console" or name.startswith("worker_agent.console."):
            raise ImportError("no worker_agent in a models-only checkout")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "model_manager", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_console)
    standalone = importlib.import_module("model_manager")
    monkeypatch.setattr(builtins, "__import__", real_import)

    from worker_agent.console import safe_print as shared

    assert standalone._print is not shared, "the fallback was not the one under test"

    standalone._print("standalone")  # RecursionError before the fix
    assert capsys.readouterr().out == "standalone\n"

    # Leave the real module behind, not the crippled one.
    monkeypatch.delitem(sys.modules, "model_manager", raising=False)
    importlib.import_module("model_manager")


def test_every_entry_point_installs_the_guard():
    """`__main__` for the packaged product, `run_worker` for anything that
    imports it -- the second is how this was found twice."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "worker_agent"
    for module in ("__main__.py", "agent.py"):
        text = (root / module).read_text(encoding="utf-8")
        assert "make_console_utf8()" in text, f"{module} does not install the console guard"
