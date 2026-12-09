"""The percentage the panel shows is now the number, not a reading of the bar.

`worker_gui/server.py` used to wrap a download in `contextlib.redirect_stdout`,
capture everything `model_manager` printed, and recover the percentage from the
text with a regex for digits before a per-cent sign. It worked. It also meant
the number in the browser was a parse of how the console had chosen to render a
progress bar, so the display depended on the formatting.

The capture is the part worth removing rather than tidying. `redirect_stdout`
replaces `sys.stdout` for the **whole process**, not for the calling thread, and
the panel runs downloads on a `threading.Thread`. Nothing else in the panel
prints today — `_pump` forwards child output through `log()` — so this was not
misbehaving. It was one stray write to stdout anywhere in the process away from
misbehaving, for the length of a multi-gigabyte download.

So downloads now report through `model_manager.progress_to`, and the console
default prints exactly what it always printed: the terminal front-end is
unchanged, which is the other half of what these tests are for.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

import model_manager as mm

ROOT = Path(mm.__file__).resolve().parent


# ------------------------------------------------------------------ the maths


def test_percent_of_reports_a_number_or_nothing():
    assert mm._percent_of(0, 200) == 0.0
    assert mm._percent_of(50, 200) == 25.0
    assert mm._percent_of(200, 200) == 100.0


def test_no_total_means_no_percentage_rather_than_a_guess():
    """A server that sends no `Content-Length` is the ordinary case. Inventing
    a number for it is a worse answer than showing none."""
    assert mm._percent_of(500, 0) is None
    assert mm._percent_of(500, -1) is None


def test_a_body_longer_than_advertised_still_stops_at_100():
    assert mm._percent_of(300, 200) == 100.0


# ------------------------------------------------------------------ the sink


def test_a_sink_receives_what_the_console_would_have_printed(capsys):
    seen: list[tuple[str, float | None, bool]] = []

    def sink(message, *, percent=None, transient=False):
        seen.append((message, percent, transient))

    with mm.progress_to(sink):
        mm._emit("hello", percent=42.0)
        mm._emit("bar", percent=43.0, transient=True)

    assert seen == [("hello", 42.0, False), ("bar", 43.0, True)]
    assert capsys.readouterr().out == "", "a sink means nothing goes to stdout"


def test_without_a_sink_it_still_prints(capsys):
    """The terminal front-end is unchanged, and that is a requirement, not an
    accident: `launcher_ui.py` calls the same functions."""
    mm._emit("plain")
    out = capsys.readouterr().out
    assert "plain" in out


def test_the_transient_line_is_drawn_the_way_a_terminal_needs(capsys):
    """Carriage return, then clear to end of line, and no newline — otherwise
    the bar scrolls instead of redrawing."""
    mm._emit("bar", percent=10.0, transient=True)
    out = capsys.readouterr().out
    assert out.startswith("\r")
    assert out.endswith(mm.C.CLEAR)
    assert "\n" not in out


def test_the_sink_is_put_back_afterwards():
    def sink(message, **_):
        pass

    assert mm._progress_sink.get() is None
    with mm.progress_to(sink):
        assert mm._progress_sink.get() is sink
    assert mm._progress_sink.get() is None


def test_the_sink_is_put_back_even_when_the_download_raises():
    def sink(message, **_):
        pass

    with pytest.raises(RuntimeError), mm.progress_to(sink):
        raise RuntimeError("a download failed")
    assert mm._progress_sink.get() is None


# ------------------------------------------------- driving a real download


class _FakeResponse:
    def __init__(self, payload: bytes, *, content_length: bool = True):
        self._buf = io.BytesIO(payload)
        self.status = 200
        self.headers = {"Content-Length": str(len(payload))} if content_length else {}

    def read(self, n: int) -> bytes:
        return self._buf.read(n)


def _serve(monkeypatch, payload: bytes, *, content_length: bool = True):
    monkeypatch.setattr(
        mm.urllib.request, "urlopen",
        lambda *a, **k: _FakeResponse(payload, content_length=content_length),
    )


def test_a_download_reports_percentages_as_numbers(monkeypatch, tmp_path):
    payload = b"x" * (mm._CHUNK * 4)
    _serve(monkeypatch, payload)
    # The bar is throttled to ten a second; a real download is slower than this
    # test, so let every chunk through.
    monkeypatch.setattr(mm.time, "monotonic", _ticking())

    seen: list[float | None] = []

    def sink(message, *, percent=None, transient=False):
        seen.append(percent)

    with mm.progress_to(sink):
        assert mm._download_one("https://example.test/w.bin", tmp_path / "w.bin") is True

    numbers = [p for p in seen if p is not None]
    assert numbers, "a download with a known size must report a percentage"
    assert numbers == sorted(numbers), "progress must not go backwards"
    assert numbers[-1] == 100.0
    assert all(isinstance(p, float) for p in numbers)


def test_a_download_without_a_content_length_reports_no_percentage(monkeypatch, tmp_path):
    _serve(monkeypatch, b"y" * (mm._CHUNK * 2), content_length=False)
    monkeypatch.setattr(mm.time, "monotonic", _ticking())

    seen: list[float | None] = []

    def sink(message, *, percent=None, transient=False):
        seen.append(percent)

    with mm.progress_to(sink):
        mm._download_one("https://example.test/w.bin", tmp_path / "w.bin")

    assert seen, "it must still report something"
    assert all(p is None for p in seen), "no total means no percentage"


def test_the_bar_is_transient_and_the_messages_are_not(monkeypatch, tmp_path):
    """A log that keeps every redraw fills with ten progress bars a second."""
    _serve(monkeypatch, b"z" * mm._CHUNK)
    monkeypatch.setattr(mm.time, "monotonic", _ticking())

    seen: list[tuple[str, bool]] = []

    def sink(message, *, percent=None, transient=False):
        seen.append((message, transient))

    with mm.progress_to(sink):
        mm._download_one("https://example.test/w.bin", tmp_path / "w.bin")

    assert any(transient for _, transient in seen), "the bar is transient"


def _ticking():
    """A monotonic clock that advances a second per call, so the 0.1s throttle
    on the progress bar never suppresses a redraw in a test."""
    state = {"t": 0.0}

    def _now() -> float:
        state["t"] += 1.0
        return state["t"]

    return _now


# ------------------------------------------------------------- the panel end


def test_the_panel_records_the_number_it_was_given():
    from worker_gui import server

    server._download["percent"] = 0.0
    server._download_progress("bar", percent=37.5, transient=True)
    assert server._download["percent"] == 37.5


def test_the_panel_clamps_a_number_it_does_not_believe():
    from worker_gui import server

    server._download_progress("bar", percent=140.0)
    assert server._download["percent"] == 100.0
    server._download_progress("bar", percent=-5.0)
    assert server._download["percent"] == 0.0


def test_the_panel_keeps_messages_and_drops_redrawn_bars(monkeypatch):
    from worker_gui import server

    lines: list[str] = []
    monkeypatch.setattr(server, "log", lines.append)

    server._download_progress("something happened", percent=None)
    server._download_progress("[====    ] 50%", percent=50.0, transient=True)

    assert lines == ["something happened"]


def test_the_panel_keeps_a_bar_it_has_no_number_for(monkeypatch):
    """`huggingface_hub` draws its own and gives us no percentage. Then the
    text is the only progress there is, so dropping it would leave the page
    with nothing at all for those models."""
    from worker_gui import server

    lines: list[str] = []
    monkeypatch.setattr(server, "log", lines.append)

    server._download_progress("Fetching 3 files: 33%", percent=None, transient=True)
    assert lines == ["Fetching 3 files: 33%"]


def test_the_panel_strips_colour_before_logging(monkeypatch):
    from worker_gui import server

    lines: list[str] = []
    monkeypatch.setattr(server, "log", lines.append)
    server._download_progress(f"{mm.C.BGREEN}done{mm.C.RESET}")
    assert lines == ["done"]


# ------------------------------------------------- the thing not to go back to


def _code_names(path: Path) -> set[str]:
    """Every name and attribute the module's CODE mentions.

    Parsed rather than grepped, deliberately: both docstrings below discuss
    `redirect_stdout` and the percent regex on purpose, and a text search
    cannot tell an explanation of the old approach from the old approach.
    """
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names


def test_the_panel_never_captures_the_process_stdout():
    """The guard. `redirect_stdout` is process-wide and these downloads run on
    a thread, so putting it back around the download would put every other
    thread's output into this one's log again."""
    assert "redirect_stdout" not in _code_names(ROOT / "worker_gui" / "server.py")


def test_the_only_capture_left_is_the_one_huggingface_forces(monkeypatch, tmp_path):
    """The capture was not deleted -- it moved down a layer and got smaller.

    Saying "the redirect is gone" would be false, and the first version of this
    guard said it while only ever looking at `server.py`. What is actually true
    is narrower and worth pinning: exactly one function still redirects, it is
    the one wrapping a library that draws its own bars, and it does not
    redirect at all unless somebody is listening.
    """
    import ast

    tree = ast.parse((ROOT / "model_manager.py").read_text(encoding="utf-8"))
    redirecting = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and "redirect_stdout" in {
            n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
        }
    }
    assert redirecting == {"_download_hf"}, redirecting

    captured = _hf_download(monkeypatch, tmp_path, sink=None)
    assert captured["stdout_was_replaced"] is False, (
        "with nobody listening the console keeps its own stdout"
    )


# ------------------------------------------- the writer that used to eat itself


def test_the_writer_reports_to_its_sink_and_not_back_through_emit():
    """`_emit` prints when no sink is installed. While `_EmitWriter` is
    `sys.stdout`, printing arrives back at `_EmitWriter`. That is not a race or
    a hazard -- it is a cycle with no exit, and `safe_print` swallows the
    `RecursionError` at the end of it, so the output does not double up, it
    disappears. The writer holds its sink directly so the cycle cannot form.
    """
    import ast

    tree = ast.parse((ROOT / "model_manager.py").read_text(encoding="utf-8"))
    writer = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "_EmitWriter"
    )
    called = {
        node.func.id for node in ast.walk(writer)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_emit" not in called, "the writer must not go through the printing path"


def test_writing_to_the_writer_terminates_while_it_is_stdout(capsys):
    """The regression itself, driven rather than inspected: make the writer
    stdout, with no sink installed anywhere, and write to it."""
    import sys

    seen: list[str] = []
    writer = mm._EmitWriter(lambda message, **_: seen.append(message))

    real = sys.stdout
    sys.stdout = writer
    try:
        writer.write("Fetching 3 files:  33%\r")
    finally:
        sys.stdout = real

    assert seen == ["Fetching 3 files:  33%"]


def test_the_writer_still_works_from_a_thread_with_no_context():
    """`snapshot_download` fetches on a `thread_map` pool. Those threads start
    with an empty context, so a ContextVar lookup finds the default there no
    matter what the caller installed -- which is why the sink is a plain
    attribute and not a lookup."""
    import threading

    seen: list[str] = []
    writer = mm._EmitWriter(lambda message, **_: seen.append(message))

    thread = threading.Thread(target=writer.write, args=("from a worker thread\n",))
    thread.start()
    thread.join()

    assert seen == ["from a worker thread"]


# --------------------------------------------- a real number for the hf models


class _FakeTqdm:
    """Enough of `tqdm` to drive the subclass, including the part that bites.

    `tqdm` is not a dependency of this package. It arrives underneath
    `huggingface_hub`, which is itself optional, so it is absent from CI -- and
    a test that skips when it cannot find it would be a guard that never runs
    anywhere it matters. Faked here so the reporting logic is covered
    everywhere; `test_the_counter_works_against_the_real_tqdm` covers the
    subclassing itself wherever the real package exists.

    `update` returning early while disabled is the real behaviour, and it is
    reproduced deliberately: it is the whole reason `disable` gets dropped.
    """

    def __init__(self, iterable=None, *, total=None, desc=None, disable=False,
                 file=None, **_):
        self.iterable, self.total, self.desc = iterable, total, desc
        self.disable, self.file, self.n = disable, file, 0

    def update(self, n=1):
        if self.disable:
            return False
        self.n += n
        return True

    def close(self):
        pass


@pytest.fixture()
def fake_tqdm(monkeypatch):
    import sys
    import types

    module = types.ModuleType("tqdm.auto")
    module.tqdm = _FakeTqdm
    monkeypatch.setitem(sys.modules, "tqdm.auto", module)
    monkeypatch.setitem(sys.modules, "tqdm", types.ModuleType("tqdm"))
    return module


def _hf_download(monkeypatch, tmp_path, *, sink):
    """Drive `_download_hf` against a fake `huggingface_hub` and report what it
    was handed."""
    import sys
    import types

    captured: dict = {}

    def snapshot_download(**kwargs):
        captured.update(kwargs)
        captured["stdout_was_replaced"] = sys.stdout is not captured["real_stdout"]
        bar = kwargs.get("tqdm_class")
        if bar is not None:
            handle = bar(total=4, desc="Fetching 4 files")
            handle.update(1)
            handle.update(3)

    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    captured["real_stdout"] = sys.stdout
    if sink is None:
        mm._download_hf("acme/model", tmp_path / "m")
    else:
        with mm.progress_to(sink):
            mm._download_hf("acme/model", tmp_path / "m")
    return captured


def test_a_listening_panel_gets_a_real_percentage_for_a_hf_model(
    monkeypatch, tmp_path, fake_tqdm
):
    """Not 0% for the whole of an 8.5 GB download.

    The percentage used to be recovered from huggingface's own bar text with a
    regex. Removing the regex without replacing it left the panel's bar pinned
    at zero for every `hf://` model -- the five biggest ones in the catalogue.
    `snapshot_download` will count for us if handed a `tqdm_class`.
    """
    seen: list[float | None] = []

    def sink(message, *, percent=None, transient=False):
        seen.append(percent)

    _hf_download(monkeypatch, tmp_path, sink=sink)

    numbers = [p for p in seen if p is not None]
    assert numbers == [0.0, 25.0, 100.0]


def test_the_counter_is_dropped_when_nobody_is_listening(monkeypatch, tmp_path):
    """The terminal draws its own bar. Counting it into a sink that does not
    exist would be work for nothing, and replacing its stdout would send the
    console back into itself."""
    captured = _hf_download(monkeypatch, tmp_path, sink=None)
    assert "tqdm_class" not in captured


def test_a_disabled_bar_would_have_reported_zero_forever(fake_tqdm):
    """`tqdm.update` returns immediately on a disabled bar, so `n` never moves.

    `huggingface_hub` passes `disable` from `HF_HUB_DISABLE_PROGRESS_BARS`.
    Honouring it here would reinstate exactly the bug this fixes, on the
    machines of operators who asked for a quiet console and never asked for a
    quiet web panel.
    """
    seen: list[float | None] = []
    counter = mm._hf_progress_class(
        lambda message, *, percent=None, transient=False: seen.append(percent)
    )
    bar = counter(total=2, desc="Fetching 2 files", disable=True)
    bar.update(1)
    assert seen == [0.0, 50.0]


def test_the_counter_works_against_the_real_tqdm(capsys):
    """The other half. `_FakeTqdm` proves the reporting logic; only the real
    package proves the subclass is a working `tqdm` -- that the constructor
    signature matches, that `update` still returns what callers expect, and
    that it renders nothing, because rendering is the front-end's job and the
    console front-end is not the one asking here."""
    pytest.importorskip("tqdm")

    seen: list[float | None] = []
    counter = mm._hf_progress_class(
        lambda message, *, percent=None, transient=False: seen.append(percent)
    )
    bar = counter(total=4, desc="Fetching 4 files")
    bar.update(1)
    bar.close()

    assert seen[:2] == [0.0, 25.0]
    out = capsys.readouterr()
    assert out.err == "" and out.out == ""


def test_no_tqdm_at_all_means_no_percentage_rather_than_a_crash(monkeypatch):
    """`tqdm` is optional twice over -- under an optional dependency. Losing the
    percentage is a worse download, not a failed one."""
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("tqdm"):
            raise ImportError("no tqdm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    assert mm._hf_progress_class(lambda *a, **k: None) is None



def test_nothing_parses_a_percentage_out_of_rendered_text_any_more():
    """The regex that read the number back out of the bar. If it returns, the
    displayed percentage is once again a parse of a formatting decision."""
    import ast

    source = (ROOT / "worker_gui" / "server.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "%" not in node.value or r"\d" not in node.value, (
                f"a percentage is being parsed out of text again: {node.value!r}"
            )
