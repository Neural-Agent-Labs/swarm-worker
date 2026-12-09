"""An engine that survives its launcher is an outage, not a leak.

The launcher runs the engine inside a daemon thread, through `subprocess.run`.
That call returns an exit code and never a handle, so there was nothing to stop
-- and on Windows a child is not killed when its parent goes away. Every exit of
the launcher that was not a clean one (a `taskkill`, an exception past the
start, a console closing) left a uvicorn holding port 8050 with nobody watching
it.

The next start then did the worst possible thing with that. It began a SECOND
engine, which imported its ~2600 modules, logged `NAL Wan2GP Service ready on
port 8050`, and only then hit

    ERROR: [Errno 10048] error while attempting to bind on address
    ('127.0.0.1', 8050): only one usage of each socket address ... is permitted

and exited 1. `_engine_died` is right that a dead engine means the worker must
stop, so the worker stopped -- and the message named the exit code, the memory
profile, and neither the port nor the process holding it. On 2026-09-07 that
took the owner's whole fleet offline twice inside an hour, and both times the
engine that was already there was healthy and serving.

So: stop the engine we started, and look at the port before starting one.
"""

from __future__ import annotations

import inspect
import subprocess

import launcher

# --------------------------------------------------------------------------
# Is our engine already there?
# --------------------------------------------------------------------------


class _Resp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _urlopen(payload=None, raising=None):
    def opener(url, timeout=None):
        if raising is not None:
            raise raising
        return _Resp(payload)

    return opener


def test_an_answering_wan2gp_engine_is_recognised(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen",
                        _urlopen(b'{"status":"ok","service":"wan2gp","version":"0.3.0"}'))
    assert launcher._engine_on_port(8050) is True


def test_something_else_on_the_port_is_not_our_engine(monkeypatch):
    """The check is "can this worker drive it", not "is the port busy".

    A different service answering 200 on /health is still a port we cannot
    have, and adopting it would mean sending renders to something that has
    never heard of them.
    """
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen",
                        _urlopen(b'{"status":"ok","service":"grafana"}'))
    assert launcher._engine_on_port(8050) is False


def test_a_free_port_is_not_an_engine(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen",
                        _urlopen(raising=OSError("connection refused")))
    assert launcher._engine_on_port(8050) is False


def test_a_port_that_answers_with_junk_is_not_an_engine(monkeypatch):
    # Fails toward "start your own", which is the direction that leaves the
    # owner with a working engine rather than one silently talking to nothing.
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen(b"<html>hello</html>"))
    assert launcher._engine_on_port(8050) is False


# --------------------------------------------------------------------------
# Who is holding it
# --------------------------------------------------------------------------

# The TIME_WAIT row for the same port comes FIRST on purpose. Real netstat
# printed it second on the machine this was found on, and with that order an
# implementation that never looks at the State column still returns the right
# pid -- so the test would have passed on code that reports `pid 0` the moment
# the rows happen to arrive the other way round.
_NETSTAT = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    127.0.0.1:8050         127.0.0.1:53893        TIME_WAIT       0
  TCP    127.0.0.1:8050         0.0.0.0:0              LISTENING       38004
  TCP    127.0.0.1:11435        0.0.0.0:0              LISTENING       12
"""


def test_the_listening_process_is_named(monkeypatch):
    monkeypatch.setattr(launcher, "IS_WIN", True)
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=_NETSTAT, stderr=""),
    )
    assert launcher._port_holder_pid(8050) == 38004


def test_a_time_wait_row_is_not_the_holder(monkeypatch):
    """The real netstat output that produced this bug has a TIME_WAIT row for
    the same port with PID 0. Reporting `pid 0` would send the owner looking
    for a process that does not exist."""
    monkeypatch.setattr(launcher, "IS_WIN", True)
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=_NETSTAT, stderr=""),
    )
    assert launcher._port_holder_pid(8050) != 0


def test_no_listener_is_no_answer(monkeypatch):
    monkeypatch.setattr(launcher, "IS_WIN", True)
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=_NETSTAT, stderr=""),
    )
    assert launcher._port_holder_pid(9999) is None


def test_a_broken_netstat_drops_the_number_rather_than_failing(monkeypatch):
    # This exists only to put a number in a sentence. Nothing may depend on it.
    monkeypatch.setattr(launcher, "IS_WIN", True)

    def boom(*a, **k):
        raise FileNotFoundError("netstat")

    monkeypatch.setattr(launcher.subprocess, "run", boom)
    assert launcher._port_holder_pid(8050) is None


# --------------------------------------------------------------------------
# Stopping the one we started
# --------------------------------------------------------------------------


class _Proc:
    def __init__(self, alive=True, pid=4242):
        self.pid = pid
        self._alive = alive
        self.terminated = False
        self.waited = False

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated = True
        self._alive = False

    def wait(self, timeout=None):
        self.waited = True
        return 0


def test_a_running_engine_is_killed_with_its_tree(monkeypatch):
    """`/T` because the engine is a grandchild through the shell, and `/F`
    because console Python ignores the WM_CLOSE that taskkill posts without
    it -- so a polite kill leaves exactly the process this fix is about."""
    monkeypatch.setattr(launcher, "IS_WIN", True)
    calls = []
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    proc = _Proc()
    launcher._stop_engine(proc)
    assert calls, "nothing was asked to stop"
    assert calls[0][:2] == ["taskkill", "/PID"]
    assert "4242" in calls[0]
    assert "/T" in calls[0] and "/F" in calls[0]


def test_an_engine_that_already_exited_is_left_alone(monkeypatch):
    monkeypatch.setattr(launcher, "IS_WIN", True)
    calls = []
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    launcher._stop_engine(_Proc(alive=False))
    assert calls == []


def test_no_engine_is_not_an_error(monkeypatch):
    monkeypatch.setattr(launcher, "IS_WIN", True)
    launcher._stop_engine(None)


def test_a_kill_that_fails_does_not_take_the_launcher_with_it(monkeypatch):
    # This runs while the launcher is on its way out. Raising here would turn
    # a tidy-up into the last thing the owner sees.
    monkeypatch.setattr(launcher, "IS_WIN", True)

    def boom(*a, **k):
        raise OSError("access denied")

    monkeypatch.setattr(launcher.subprocess, "run", boom)
    launcher._stop_engine(_Proc())


def test_elsewhere_a_polite_terminate_is_enough(monkeypatch):
    monkeypatch.setattr(launcher, "IS_WIN", False)
    proc = _Proc()
    launcher._stop_engine(proc)
    assert proc.terminated


# --------------------------------------------------------------------------
# The wiring, which is the half that actually stops the outage
# --------------------------------------------------------------------------


def _earn_src() -> str:
    return inspect.getsource(launcher.cmd_start_earn)


def test_the_engine_is_started_with_a_handle_we_can_keep():
    """`subprocess.run` is what made this unfixable: it returns an exit code
    and never a process. A regression here reads as a harmless simplification
    and silently restores the orphan."""
    src = _earn_src()
    assert "subprocess.Popen(cmd" in src
    assert "engine_proc[" in src


def test_the_engine_is_stopped_on_every_way_out():
    src = _earn_src()
    assert "finally:" in src
    assert "_stop_engine(engine_proc" in src


def test_the_port_is_examined_before_a_second_engine_is_started():
    src = _earn_src()
    assert "_engine_on_port(port)" in src
    # And the examination has to happen BEFORE the thread starts, or it is a
    # report on a race rather than a decision.
    assert src.index("_engine_on_port(port)") < src.index("service_thread.start()")


def test_an_adopted_engine_is_not_started_over():
    src = _earn_src()
    assert "if not adopted:" in src
    assert src.index("adopted = True") < src.index("service_thread = threading.Thread")


def test_an_engine_we_did_not_start_is_not_killed_on_the_way_out():
    """Two launcher runs on one machine is an ordinary mistake. Killing the
    other one's engine would turn it into somebody's lost render."""
    src = _earn_src()
    tail = src[src.index("finally:"):]
    assert "if not adopted:" in tail


def test_the_owner_is_told_the_adopted_engine_may_be_an_older_build():
    """The whole cost of adopting, in the one place it can be seen. An engine
    updated a minute ago is not in a process that has been up for an hour, and
    that is exactly the shape of defect that hides for weeks."""
    src = _earn_src()
    assert "already answering on port" in src
    assert "build" in src
