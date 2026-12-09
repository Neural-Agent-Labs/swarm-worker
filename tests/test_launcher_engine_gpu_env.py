"""Pinning the engine to a card, and re-numbering it to match.

`CUDA_VISIBLE_DEVICES` does two things at once: it hides cards, and it
RENUMBERS the ones that remain. That makes the device string we hand the engine
part of the pin, and it must carry NO index.

Two ways to get this wrong were measured live on the two-card machine
2026-09-06, and the tests below are named after them.

*Naming no device.* A session had hand-pinned `CUDA_VISIBLE_DEVICES=1` while
`.env` said `NAL_WAN2GP_GPU=cuda:1`. Under that pin `cuda:1` does not exist;
`/health` reported `gpu: "cuda:1"` beside a `gpus:` list containing only
`cuda:0`, and the failure lands at weight load.

*Naming an index.* Worse, and the reason `cuda:0` is not the answer either.
`Wan2GP/shared/default_device.py` (wgp.py line 9) reads `--gpu cuda:N` and,
when N is a digit, OVERWRITES `CUDA_VISIBLE_DEVICES` with that bare N before
torch loads -- discarding our UUID pin and re-reading the index against the
full driver enumeration. Pinning the RTX 5060 Ti and passing `cuda:0` handed
the engine the laptop RTX 3070.

A non-numeric device string makes `_cuda_visible_device()` return "" and the
engine leaves the environment alone. So the invariant is not "the index is in
range" -- it is "there is no index at all".
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

import launcher

BASE = {"NAL_WAN2GP_WAN2GP_PATH": "/engine"}


def _patch(monkeypatch, pinned: str | None) -> None:
    """Stand in for `worker_agent.gpu.cuda_visible_devices`.

    `None` means the import itself fails, which is the third case: a worker
    whose GPU module cannot even load still has to start.
    """
    import worker_agent.gpu as gpu_mod

    if pinned is None:

        def boom() -> str:
            raise RuntimeError("nvidia-smi is not on PATH")

        monkeypatch.setattr(gpu_mod, "cuda_visible_devices", boom)
    else:
        monkeypatch.setattr(gpu_mod, "cuda_visible_devices", lambda: pinned)


def test_a_pinned_engine_is_told_which_device_to_use(monkeypatch):
    _patch(monkeypatch, "GPU-5a5a")
    env = launcher._engine_gpu_env(BASE)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-5a5a"
    assert env["NAL_WAN2GP_GPU"] == "cuda"


def test_the_device_string_carries_no_index(monkeypatch):
    """The load-bearing assertion, and not an obvious one.

    A digit here is not redundant, it is destructive: the engine re-pins itself
    from it against the unpinned enumeration and lands on a different card. The
    test is written as "no digit anywhere" rather than "== 'cuda'" so that a
    future `cuda:0`, `cuda:1` or `cuda:00` all fail it.
    """
    for pinned in ("GPU-a", "GPU-a,GPU-b", "GPU-a,GPU-b,GPU-c"):
        _patch(monkeypatch, pinned)
        device = launcher._engine_gpu_env(BASE)["NAL_WAN2GP_GPU"]
        assert not any(ch.isdigit() for ch in device), device


def test_the_device_string_is_one_the_engine_declines_to_re_pin_from(monkeypatch):
    """Asserted against the engine's OWN parser, not against our idea of it.

    `_cuda_visible_device` is what decides whether the engine overwrites our
    pin. Restating its rule here would pin our belief; calling it pins the
    contract. Skipped where the vendored engine is not checked out, because
    that is a fact about the machine and not a regression.
    """
    engine = Path(launcher.__file__).resolve().parent / "Wan2GP"
    if not (engine / "shared" / "default_device.py").is_file():
        pytest.skip("vendored engine not present")
    sys.path.insert(0, str(engine))
    try:
        from shared.default_device import _cuda_visible_device
    finally:
        sys.path.remove(str(engine))

    _patch(monkeypatch, "GPU-5a5a")
    device = launcher._engine_gpu_env(BASE)["NAL_WAN2GP_GPU"]
    assert _cuda_visible_device(device) == "", (
        f"the engine would re-pin itself to {_cuda_visible_device(device)!r} "
        f"from {device!r}, discarding our UUID pin"
    )


def test_the_guard_would_notice_an_index(monkeypatch):
    """Negative control. Without this, a helper that always returned "" -- or an
    engine parser that stopped parsing -- would pass the test above on nothing.
    """
    engine = Path(launcher.__file__).resolve().parent / "Wan2GP"
    if not (engine / "shared" / "default_device.py").is_file():
        pytest.skip("vendored engine not present")
    sys.path.insert(0, str(engine))
    try:
        from shared.default_device import _cuda_visible_device
    finally:
        sys.path.remove(str(engine))
    assert _cuda_visible_device("cuda:0") == "0"


def test_selecting_everything_changes_nothing(monkeypatch):
    """The control that matters most: with every card selected there is no pin,
    so an operator's own `.env` device choice must still be theirs. Setting
    `cuda:0` here would silently overrule a deliberate `cuda:1` on a machine
    where nothing was hidden."""
    _patch(monkeypatch, "")
    assert launcher._engine_gpu_env(BASE) == BASE


def test_a_broken_gpu_probe_still_starts_the_engine(monkeypatch, capsys):
    _patch(monkeypatch, None)
    assert launcher._engine_gpu_env(BASE) == BASE
    assert "will use all cards" in capsys.readouterr().out


def test_the_agents_own_environment_is_left_alone(monkeypatch):
    """The agent's children (`ollama serve`, `device_map="auto"`) want the whole
    machine. Pinning must return a copy, not edit what the caller passed."""
    _patch(monkeypatch, "GPU-5a5a")
    base = dict(BASE)
    launcher._engine_gpu_env(base)
    assert base == BASE


def _run_service_body() -> ast.FunctionDef:
    """The nested `run_service` that actually launches the engine.

    Read out of the source rather than called, because calling it starts a
    uvicorn. The pin is decided in `_engine_gpu_env` and then has to survive
    one more hop -- into the child -- and that hop is a different file's worth
    of code from the function the tests above cover.
    """
    tree = ast.parse(Path(launcher.__file__).read_text(encoding="utf-8"))
    found = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_service"
    ]
    assert len(found) == 1, f"expected exactly one run_service, found {len(found)}"
    return found[0]


def test_the_engine_child_is_handed_the_pinned_environment():
    """`engine_env`, never `env_vars` -- the whole pin rides on this line.

    `_engine_gpu_env` can be perfect and the engine still land on the wrong
    card: everything above only decides what the environment SHOULD be, and a
    `run_service` that copies `env_vars` instead ships a launcher whose pinning
    tests are all green and whose engine re-pins itself onto card 0.

    That is not hypothetical. It is the state this merge came from: `main`
    learned to hold the engine's process handle (so it can be stopped) and in
    doing so wrote `full.update(env_vars)`, while the branch that taught the
    launcher to pin cards at all was still calling `run(env_vars=engine_env)`.
    Each half was right about its own question and neither test knew about the
    other's, so the merge of the two is the first moment the wrong environment
    could ship, and this is the only assertion that would say so.
    """
    names = {
        n.id
        for n in ast.walk(_run_service_body())
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    assert "engine_env" in names, "the engine child must be built from engine_env"
    assert "env_vars" not in names, (
        "run_service must not read env_vars: that is the unpinned environment "
        "every other child gets"
    )
