"""Which card the machine reports, when it has more than one.

`nvidia-smi` lists GPUs in driver enumeration order, which is not capability
order. Four separate places took line 0 of that output: the launcher's status
screen, the panel's dashboard, the gate that decides which video models are
worth downloading, and the engine's own quantisation profile. Each had written
its own copy of the query, and `runtimes/common.detect_gpu` -- the one that got
it right -- documented exactly why line 0 was wrong, in a docstring none of the
other four had read.

Nothing here reproduces on a development machine, which is the point: one card
makes line 0 and the largest card the same card. Two-card machines are ordinary
among people who would run a worker in order to earn, and the second card is
usually the reason they are here.

So every test below hands the code a machine with more than one GPU.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from worker_agent import gpu as gpu_mod

ROOT = Path(gpu_mod.__file__).resolve().parent.parent


# --------------------------------------------------------------- the machines

# Driver order puts the small card first, which is the whole problem. Its
# index is 0, so `cuda:0` is the 4 GB card and the engine's old default would
# have loaded onto it while every screen reported 24 GB.
#
# The fifth column is `gpu_uuid`, which rides in the base query because it is
# the only name for a card that survives crossing between nvidia-smi's
# enumeration and CUDA's -- see the note atop `worker_agent/gpu.py`.
UUID_SMALL = "GPU-11111111-2222-3333-4444-555555555555"
UUID_BIG = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
TWO_CARDS = (
    f"0,NVIDIA GeForce GTX 1050,4096,581.15,{UUID_SMALL}\n"
    f"1,NVIDIA GeForce RTX 4090,24564,581.15,{UUID_BIG}"
)
TWO_CARDS_CAP = (
    f"0,NVIDIA GeForce GTX 1050,4096,581.15,{UUID_SMALL},6.1\n"
    f"1,NVIDIA GeForce RTX 4090,24564,581.15,{UUID_BIG},8.9"
)
ONE_CARD = f"0,NVIDIA GeForce RTX 4090,24564,581.15,{UUID_BIG}"
# `nounits` strips the unit, not the sentinel.
UNREADABLE_VRAM = f"0,NVIDIA RTX A4000,[N/A],581.15,{UUID_BIG}"


@pytest.fixture(autouse=True)
def _no_gpu_selection(monkeypatch):
    """No `NAL_NET_GPUS` unless a test sets one.

    Selection reads the real environment, so a developer who has pinned their
    own machine would otherwise run a different suite from CI -- and the tests
    that would change are the ones about which card is chosen, which is the
    entire file.
    """
    monkeypatch.delenv(gpu_mod.GPU_SELECT_ENV, raising=False)


@pytest.fixture(autouse=True)
def _no_cached_cards():
    """The probe caches at module scope, so a fake card left behind is handed
    to whatever runs in the next five seconds -- including tests that never
    patched `subprocess`. Cleared on the way in *and* out."""
    gpu_mod.reset_probe_cache()
    yield
    gpu_mod.reset_probe_cache()


def _smi(monkeypatch, stdout: str = "", *, returncode: int = 0, stderr: str = "",
         reject: str = "", raises: type[BaseException] | None = None):
    """Stand in for `nvidia-smi`.

    `reject` names a `--query-gpu` field this fake driver does not know. Real
    `nvidia-smi` fails the entire query in that case rather than omitting the
    column, which is why asking for `compute_cap` is not free.
    """
    calls: list[list[str]] = []

    def run(cmd, **_):
        calls.append(cmd)
        if raises is not None:
            raise raises()
        if reject and any(reject in part for part in cmd):
            return subprocess.CompletedProcess(
                cmd, 6, "",
                f'Field "{reject}" is not a valid field to query.',
            )
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    gpu_mod.reset_probe_cache()
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    return calls


# ------------------------------------------------------------------ the probe


def test_the_probe_ranks_by_vram_not_by_driver_order(monkeypatch):
    _smi(monkeypatch, TWO_CARDS)
    gpus, reason = gpu_mod.probe_gpu()

    assert [g.vram_mb for g in gpus] == [24564, 4096]
    assert gpus[0].model == "NVIDIA GeForce RTX 4090"
    assert reason == ""


def test_the_probe_keeps_each_card_own_driver_index(monkeypatch):
    """Ranking by VRAM reorders the list, so the index has to travel with the
    card. Pinning `CUDA_VISIBLE_DEVICES` to a position in a sorted list would
    be a new version of the bug being fixed."""
    _smi(monkeypatch, TWO_CARDS)
    gpus, _ = gpu_mod.probe_gpu()
    assert [(g.index, g.vram_mb) for g in gpus] == [(1, 24564), (0, 4096)]


def test_the_probe_returns_every_card_not_just_a_winner(monkeypatch):
    """A scheduler will want all of them, and "best" is a question the caller
    asks, not a property of the hardware."""
    _smi(monkeypatch, TWO_CARDS)
    gpus, _ = gpu_mod.probe_gpu()
    assert len(gpus) == 2


def test_a_missing_nvidia_smi_says_so(monkeypatch):
    """The reason is shown on the dashboard. "nvidia-smi not found" and "no
    NVIDIA GPU detected" send an operator to two different places."""
    _smi(monkeypatch, raises=FileNotFoundError)
    gpus, reason = gpu_mod.probe_gpu()
    assert gpus == []
    assert reason == "nvidia-smi not found"


def test_a_driver_error_is_passed_through_rather_than_replaced(monkeypatch):
    _smi(monkeypatch, returncode=9, stderr="NVIDIA-SMI has failed because it "
         "couldn't communicate with the NVIDIA driver.")
    gpus, reason = gpu_mod.probe_gpu()
    assert gpus == []
    assert "couldn't communicate" in reason


def test_an_empty_but_successful_query_is_still_no_gpu(monkeypatch):
    _smi(monkeypatch, "")
    gpus, reason = gpu_mod.probe_gpu()
    assert gpus == [] and reason


def test_unparseable_lines_are_skipped_not_fatal(monkeypatch):
    _smi(monkeypatch, "some warning line\n" + TWO_CARDS)
    gpus, _ = gpu_mod.probe_gpu()
    assert [g.vram_mb for g in gpus] == [24564, 4096]


# ------------------------------------------------------- the compute_cap field


def test_compute_cap_is_only_asked_for_when_it_is_wanted(monkeypatch):
    """Ask `nvidia-smi` for a field it does not know and it fails the whole
    query. The two callers that only want a name and a size must not inherit
    that risk."""
    calls = _smi(monkeypatch, TWO_CARDS)
    gpu_mod.probe_gpu()
    assert not any("compute_cap" in part for part in calls[0])


def test_an_old_driver_that_refuses_compute_cap_still_reports_the_card(monkeypatch):
    """The degradation that matters. Before the retry, a driver too old to know
    `compute_cap` failed the entire query -- so the model gate saw no GPU at
    all and marked every video model optional on a 24 GB machine."""
    calls = _smi(monkeypatch, TWO_CARDS, reject="compute_cap")
    gpus, reason = gpu_mod.probe_gpu(compute_cap=True)

    assert len(calls) == 2, "it must retry without the field it was refused"
    assert gpus[0].vram_mb == 24564
    assert gpus[0].compute_cap == ""
    assert reason == ""


def test_compute_cap_belongs_to_the_card_it_was_read_from(monkeypatch):
    """Not to whichever card was listed first. The 4090 is second in driver
    order and its capability is 8.9, not the 1050's 6.1."""
    _smi(monkeypatch, TWO_CARDS_CAP)
    gpus, _ = gpu_mod.probe_gpu(compute_cap=True)
    assert (gpus[0].vram_mb, gpus[0].compute_cap) == (24564, "8.9")


# ------------------------------------------------------------- the four screens


def test_the_launcher_status_screen_names_the_bigger_card(monkeypatch):
    _smi(monkeypatch, TWO_CARDS)
    import launcher_ui

    assert launcher_ui._get_gpu_info() == (
        "NVIDIA GeForce RTX 4090", "24564 MiB", "581.15",
    )


def test_the_launcher_status_screen_still_says_not_detected(monkeypatch):
    _smi(monkeypatch, raises=FileNotFoundError)
    import launcher_ui

    assert launcher_ui._get_gpu_info() == ("Not detected", "?", "?")


def test_the_panel_dashboard_shows_the_bigger_card(monkeypatch):
    _smi(monkeypatch, TWO_CARDS)
    from worker_gui import server

    assert server._gpu() == {
        "present": True,
        "name": "NVIDIA GeForce RTX 4090",
        "vram": "24564 MiB",
        "driver": "581.15",
    }


def test_the_panel_keeps_its_present_and_reason_shape(monkeypatch):
    """The page reads these two keys, and it read them before this change."""
    _smi(monkeypatch, raises=FileNotFoundError)
    from worker_gui import server

    assert server._gpu() == {"present": False, "reason": "nvidia-smi not found"}


def test_the_model_gate_fits_against_the_bigger_card(monkeypatch):
    """The consequential one. This decides which video model is worth
    downloading; against the 1050 the answer is none at all, and the operator
    is told a 24 GB machine cannot run video."""
    import model_manager as mm

    _smi(monkeypatch, TWO_CARDS_CAP)
    mm._gpu_profile.cache_clear()
    try:
        vram_gb, blackwell = mm._gpu_profile()
    finally:
        mm._gpu_profile.cache_clear()

    assert vram_gb == 24.0
    assert blackwell is False


def test_the_model_gate_reports_no_gpu_when_there_is_none(monkeypatch):
    """0.0 makes every video model optional, which is the conservative answer
    and the one this has always given for an unreadable nvidia-smi."""
    import model_manager as mm

    _smi(monkeypatch, raises=FileNotFoundError)
    mm._gpu_profile.cache_clear()
    try:
        assert mm._gpu_profile() == (0.0, False)
    finally:
        mm._gpu_profile.cache_clear()


def test_the_engine_profile_is_built_from_the_bigger_card(monkeypatch):
    """The engine picks quantisation, resolution ceiling, frame budget and mmgp
    memory profile from this. Building all four from the wrong card is the
    quietest of the four bugs and the most expensive."""
    detector = pytest.importorskip("app.services.gpu_detector")

    def run(cmd, **_):
        return subprocess.CompletedProcess(
            cmd, 0,
            "NVIDIA GeForce GTX 1050,4096\nNVIDIA GeForce RTX 4090,24564", "",
        )

    monkeypatch.setattr(detector.subprocess, "run", run)
    assert detector._query_nvidia_smi()[0] == ("NVIDIA GeForce RTX 4090", 24564)


def test_the_runtimes_still_get_their_gpuinfo(monkeypatch):
    """Eight runtimes call `detect_gpu`; it kept its name and its return type."""
    _smi(monkeypatch, TWO_CARDS)
    from runtimes.common import detect_gpu

    assert detect_gpu().vram_mb == 24564


def test_no_gpu_at_all_is_a_blank_gpuinfo_not_an_exception(monkeypatch):
    _smi(monkeypatch, raises=FileNotFoundError)
    from runtimes.common import detect_gpu

    assert detect_gpu().vram_mb == 0


def test_the_launcher_vram_reading_uses_the_bigger_card(monkeypatch):
    _smi(monkeypatch, TWO_CARDS)
    import launcher

    assert launcher._total_vram_gb() == pytest.approx(24564 / 1024.0)


# ------------------------------------------------------------------- the units


def test_vram_is_displayed_the_way_it_always_was(monkeypatch):
    """Both screens asked nvidia-smi for CSV *with* units and printed the
    field, so they read `24564 MiB`. The shared probe strips units because
    every other caller does arithmetic on the number."""
    gpu = gpu_mod.GPUInfo(model="x", vram_mb=24564)
    assert gpu_mod.vram_display(gpu) == "24564 MiB"


def test_an_unreadable_size_displays_as_unknown():
    """The screens put this in a labelled row, so a blank reads as a rendering
    fault and `0 MiB` reads as a card with no memory."""
    assert gpu_mod.vram_display(gpu_mod.GPUInfo()) == "unknown"


# ------------------------------------------------------- what the retry costs


def test_a_machine_with_no_driver_is_not_probed_twice(monkeypatch):
    """The retry exists for a driver that ran and refused a field. A machine
    with no `nvidia-smi` must cost one failed spawn, not two: this is reached
    from a loop over every model_type, and spawning is the expensive part."""
    calls = _smi(monkeypatch, raises=FileNotFoundError)
    gpu_mod.probe_gpu(compute_cap=True)
    assert len(calls) == 1


def test_a_working_driver_is_probed_once_too(monkeypatch):
    calls = _smi(monkeypatch, TWO_CARDS_CAP)
    gpu_mod.probe_gpu(compute_cap=True)
    assert len(calls) == 1


# ------------------------------------------------- the rest of the machine


def test_the_status_screen_names_the_bigger_card_and_lists_the_rest(monkeypatch, capsys):
    """`cmd_status` is what an operator runs when the worker is misbehaving.

    It printed the first card nvidia-smi listed, and -- because it split the
    whole output on commas without splitting lines -- its "Driver" row carried
    the next card's name embedded after a newline. Naming the biggest card is
    the fix; listing the others is so an operator with two cards can see the
    worker found both, rather than wondering which one it means.
    """
    _smi(monkeypatch, TWO_CARDS)
    import launcher

    launcher.cmd_status()
    out = capsys.readouterr().out

    assert "  GPU:            NVIDIA GeForce RTX 4090" in out
    assert "  VRAM:           24564 MiB" in out
    assert "  Driver:         581.15" in out
    assert "  Also present:   NVIDIA GeForce GTX 1050 (4096 MiB)" in out
    assert "GTX 1050" not in out.split("Also present")[0], (
        "the smaller card must not be the one named as *the* GPU"
    )


def test_the_status_screen_says_why_when_there_is_no_card(monkeypatch, capsys):
    _smi(monkeypatch, raises=FileNotFoundError)
    import launcher

    launcher.cmd_status()
    assert "Not detected (nvidia-smi not found)" in capsys.readouterr().out


# ------------------------------------------- a card we cannot fully read


def test_a_card_whose_size_is_unreadable_is_still_a_card(monkeypatch):
    """`nvidia-smi` answers `[N/A]`, `[Not Supported]` or
    `[Insufficient Permissions]` for a field it cannot read, and `nounits`
    strips the unit suffix rather than the sentinel.

    Dropping the line would make the panel say `present: false`, which disables
    the Start button and tells the operator to install a driver that is already
    installed.
    """
    _smi(monkeypatch, UNREADABLE_VRAM)
    gpus, reason = gpu_mod.probe_gpu()

    assert len(gpus) == 1
    assert gpus[0].model == "NVIDIA RTX A4000"
    assert gpus[0].vram_mb == 0
    assert reason == ""


def test_the_panel_still_offers_to_start_on_such_a_card(monkeypatch):
    _smi(monkeypatch, UNREADABLE_VRAM)
    from worker_gui import server

    state = server._gpu()
    assert state["present"] is True
    assert state["vram"] == "unknown"


# ------------------------------------------------ what must never crash


def test_undecodable_bytes_reach_the_screens_as_replacements(monkeypatch):
    """`text=True` decodes with the locale encoding and these are frequently
    cp1251 machines, so a byte that does not decode would raise
    `UnicodeDecodeError` -- a `ValueError`, caught by neither `OSError` nor
    `SubprocessError` -- out through two screens that could not crash before
    this module existed.

    Driven the way it actually happens. `errors="replace"` is what prevents
    it, so the fake returns what that produces -- U+FFFD in the text --
    rather than raising an exception the real configuration can no longer
    produce. Injecting the exception only proved that `except Exception`
    catches exceptions.
    """
    _smi(monkeypatch, "0,NVIDIA \ufffd\ufffd 4090,24564,581.15")

    gpus, _ = gpu_mod.probe_gpu()
    assert len(gpus) == 1
    assert gpus[0].vram_mb == 24564

    import launcher_ui

    name, vram, _driver = launcher_ui._get_gpu_info()
    assert vram == "24564 MiB"
    assert "\ufffd" in name, "the unreadable part survives as replacements"


def test_anything_else_the_query_can_raise_is_still_not_fatal(monkeypatch):
    """The broad fallback. `errors="replace"` closes the decode route, but a
    screen that shows the GPU must not be the thing that takes the product
    down, whatever `subprocess` finds to raise."""
    def boom(cmd, **_):
        raise RuntimeError("something nobody predicted")

    monkeypatch.setattr(gpu_mod.subprocess, "run", boom)

    gpus, reason = gpu_mod.probe_gpu()
    assert gpus == [] and reason

    import launcher_ui
    from worker_gui import server

    assert launcher_ui._get_gpu_info() == ("Not detected", "?", "?")
    assert server._gpu()["present"] is False


def test_the_query_asks_for_utf8_rather_than_the_console_codepage(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(cmd, 0, TWO_CARDS, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    gpu_mod.reset_probe_cache()
    gpu_mod.probe_gpu()

    assert calls[0]["encoding"] == "utf-8"
    assert calls[0]["errors"] == "replace"


def test_a_hung_driver_is_not_waited_for_twice(monkeypatch):
    """`TimeoutExpired` is a `SubprocessError`, so the process never produced
    an answer and there is nothing to retry. Without this the ten-second budget
    could become twenty on the machine least able to spare it."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        raise subprocess.TimeoutExpired(cmd, gpu_mod._TIMEOUT)

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    gpu_mod.reset_probe_cache()

    gpus, reason = gpu_mod.probe_gpu(compute_cap=True)
    assert gpus == []
    assert len(calls) == 1


def test_a_driver_that_answers_with_no_cards_is_not_retried(monkeypatch):
    """Retrying is for a refused *field*. A successful query that listed
    nothing will list nothing again."""
    calls = _smi(monkeypatch, "")
    gpu_mod.probe_gpu(compute_cap=True)
    assert len(calls) == 1


def test_when_both_queries_fail_the_second_reason_is_the_one_reported(monkeypatch):
    """The first failure says the driver dislikes `compute_cap`. If the retry
    then finds no driver at all, that is the answer the operator needs."""
    state = {"n": 0}

    def run(cmd, **_):
        state["n"] += 1
        if state["n"] == 1:
            return subprocess.CompletedProcess(
                cmd, 6, "", 'Field "compute_cap" is not a valid field to query.')
        return subprocess.CompletedProcess(
            cmd, 9, "", "NVIDIA-SMI has failed because it couldn't communicate.")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    gpu_mod.reset_probe_cache()

    _, reason = gpu_mod.probe_gpu(compute_cap=True)
    assert "couldn't communicate" in reason
    assert "compute_cap" not in reason


# ------------------------------------------------------------- the cache


def test_the_panel_poll_does_not_spawn_a_process_every_time(monkeypatch):
    """`/api/state` is polled every 2.5s on the event loop and the launcher
    re-probes on every menu redraw. An uncached probe is a subprocess with a
    ten-second timeout, twice a minute, forever."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, TWO_CARDS, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    gpu_mod.reset_probe_cache()

    for _ in range(10):
        gpu_mod.probe_gpu()
    assert len(calls) == 1


def test_the_cache_can_be_dropped_for_a_rescan(monkeypatch):
    """Deliberately not through `_smi`, which sets the TTL to zero: with the
    cache disabled both probes miss anyway, and this passed even when
    `reset_probe_cache` was doing nothing at all."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, TWO_CARDS, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)

    gpu_mod.probe_gpu()
    gpu_mod.probe_gpu()
    assert len(calls) == 1, "the second is served from the cache"

    gpu_mod.reset_probe_cache()
    gpu_mod.probe_gpu()
    assert len(calls) == 2, "and the third is not"


def test_a_caller_cannot_mutate_what_the_next_caller_sees(monkeypatch):
    """The cached list is handed out by value; a caller that sorts or pops its
    result must not reorder the next caller's cards."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, TWO_CARDS, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    gpu_mod.reset_probe_cache()

    first, _ = gpu_mod.probe_gpu()
    first.clear()
    again, _ = gpu_mod.probe_gpu()
    assert len(again) == 2


# ---------------------------------------------------------------- the guard


def _own_gpu_query_strings(source: str) -> list[str]:
    """String constants in `source` that spawn `nvidia-smi` themselves.

    A spawn names the program exactly -- `["nvidia-smi", ...]` -- or carries a
    `--query-gpu` argument. Anything else that merely contains the word is
    prose: a log line, a docstring, an assertion on a reason string.
    """
    import ast

    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef
                      | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value.strip() == "nvidia-smi" or "--query-gpu" in node.value)
        and id(node) not in docstrings
    ]


def test_the_guard_still_catches_a_real_query():
    """The negative control for the tightening above.

    Narrowing a guard is how guards die quietly, so this states what must still
    be caught -- both spellings of a spawn, in both the list form and the shell
    string form -- and what must not.
    """
    assert _own_gpu_query_strings(
        'subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv"])'
    ) == ["nvidia-smi", "--query-gpu=name"]
    assert _own_gpu_query_strings(
        'os.popen("nvidia-smi --query-gpu=memory.total --format=csv")'
    ) == ["nvidia-smi --query-gpu=memory.total --format=csv"]
    assert _own_gpu_query_strings(
        'log("nvidia-smi probe failed; trying torch")\n'
        'assert reason == "nvidia-smi not found"'
    ) == []


def _our_python_files():
    """Every Python file we author, without walking the engine.

    `Wan2GP/` is gitignored and enormous, and `dist/` holds a packaged snapshot
    of an older release; recursing into either is both slow and meaningless.
    """
    for path in ROOT.glob("*.py"):
        if path not in _GUARD_EXEMPT:
            yield path
    for package in ("app", "worker_agent", "worker_gui", "runtimes",
                    "services", "scripts", "tests"):
        for path in (ROOT / package).rglob("*.py"):
            if path not in _GUARD_EXEMPT:
                yield path


_GUARD_EXEMPT = {
    # The one query.
    ROOT / "worker_agent" / "gpu.py",
    # These name the tool in fixtures that stand in for it. A test that fakes
    # `nvidia-smi` is not a test that shells out to it, and `tests/` is walked
    # so that a *new* test file cannot quietly start doing the latter.
    ROOT / "tests" / "test_one_gpu_probe.py",
    ROOT / "tests" / "test_engine_file_enumeration.py",
    # Readiness consumes `probe_gpu`'s RETURN VALUE, and its reason string is
    # the whole point: "nvidia-smi not found" means a CPU machine and must not
    # mark a worker broken, while "no NVIDIA GPU detected" means the card went
    # away and must. The fixtures here reproduce both strings verbatim because
    # reproducing them approximately would test nothing.
    ROOT / "tests" / "test_worker_agent" / "test_readiness.py",
    # Same reason one layer down: this one drives `_run_smi` through a faked
    # `subprocess.run` and asserts the no-driver cause reaches `probe_gpu_detail`
    # unchanged, so it has to name the string the real tool produces. It shells
    # out to nothing -- every `subprocess.run` in it is monkeypatched.
    ROOT / "tests" / "test_a_worker_measures_its_own_card.py",
    # A separate deployable with its own interpreter and its own profile type;
    # it shares the ordering rule, not the code.
    ROOT / "app" / "services" / "gpu_detector.py",
    # Ranks by VRAM already, and pins CUDA_VISIBLE_DEVICES before torch is
    # imported -- it needs the index at a point where importing us would be too
    # late.
    ROOT / "services" / "acestep_service.py",
    # Same exemption, same reason, one module further in. The ACE-Step 1.5-XL
    # migration moved the model -- and therefore the only `import torch` on
    # this path -- out of `acestep_service` and into `pipeline_v15`, so this is
    # now the file that has to pin the device before anything imports torch.
    # It also runs under a DIFFERENT interpreter (the ACE-Step 3.12 venv, see
    # `ACE_STEP_PYTHON`), where `worker_agent.gpu` is not importable at module
    # scope, so deferring to the shared probe is not merely late here -- it is
    # not available.
    ROOT / "services" / "pipeline_v15.py",
}


def test_nobody_grows_their_own_gpu_query():
    """The guard, over every file we author rather than a list of the five that
    were fixed.

    A closed list would have guarded exactly the places that no longer had the
    bug. The failure this exists for is a *new* file doing it again, and a new
    file has to opt out here, with a reason, rather than simply not being
    mentioned.

    Docstrings are excluded because several of these functions now correctly
    explain what they no longer do.

    So is prose. The match used to be the substring "nvidia-smi" anywhere in
    any string, which caught a log line reading "nvidia-smi NVFP4 probe
    failed" and an assertion on the reason string "nvidia-smi not found" --
    neither of which spawns anything. A guard that reddens on files talking
    ABOUT the tool teaches people to exempt whole files, and every exemption is
    a real hole in a real file. What a spawn actually looks like is the bare
    program name or a `--query-gpu` argument, so that is what is matched;
    `test_the_guard_still_catches_a_real_query` is the negative control.
    """
    offenders: list[str] = []
    for path in _our_python_files():
        offenders += [
            f"{path.relative_to(ROOT)}: {found!r}"
            for found in _own_gpu_query_strings(path.read_text(
                encoding="utf-8-sig", errors="replace"))
        ]

    assert not offenders, (
        "these should call worker_agent.gpu.probe_gpu, or be exempted in "
        f"_GUARD_EXEMPT with a reason: {offenders}"
    )


def test_the_exemptions_all_still_exist():
    """An exemption for a file that no longer exists is a hole in the guard
    that looks like a decision."""
    for path in _GUARD_EXEMPT:
        assert path.exists(), path
