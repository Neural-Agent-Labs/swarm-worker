"""A 200 from the engine is not evidence that the engine has a card.

Measured on the owner's machine 09.09.2026, and this file exists because of it.

The engine started 08.09 at 14:11:30 pinned to `--gpu cuda:1`. At 08:56:42 the
next morning the card behind that index left the bus -- the RTX 5060 Ti reads
`Present: False` in Windows Device Manager -- and every CUDA call in that
process has raised since, including for index 0, because a faulted CUDA context
poisons the whole process. For fourteen hours::

    GET http://127.0.0.1:8050/health
    200 {"status":"ok","service":"wan2gp","gpu":"cuda:1","gpus":[], ...}

`status: "ok"` was a literal that depended on nothing. `gpus: []` meant four
different things at once -- no torch, no CUDA, no devices, or every query
raising into a swallowed `except` -- and `check_service_health` never read the
body at all, returning True on the bare 200. So `worker_agent/liveness.py` never
counted a miss, never withdrew anything, and the worker went on advertising
seven GPU-backed capabilities on a machine with no card it could reach. The hub,
seeing a healthy worker, also suppresses the paid cloud fallback (D6), so those
jobs were not merely failing here -- they were forbidden to be served anywhere
else.

Three things are asserted, and the middle one is the one nothing else covers:

1. `_get_gpus_info` names WHICH empty case it is. `no_torch` and `no_cuda` are
   configurations; `query_failed` is a fault, and they were indistinguishable.
2. `/health` says `degraded` and `gpu_ok: false` -- and still answers 200,
   because `launcher.py` waits on this route to decide the engine finished
   importing, and a non-2xx would turn a card fault into "it never started".
3. `check_service_health(require_gpu=True)` withdraws on POSITIVE evidence
   only. A body it could not read, or one from an engine too old to send the
   field, is "we could not ask", which is not "dead" -- the same asymmetry
   `liveness.py` is built on, and the reason it is safe to ship this to a fleet
   that has no agent update channel.
"""

from __future__ import annotations

import ast
import json
import pathlib
import sys
import types

import pytest

from app.api import health as health_mod
from runtimes import common as runtimes_common

RUNTIMES_DIR = pathlib.Path(__file__).resolve().parents[1] / "runtimes"

# The seven runtimes whose work is done by the wan2gp engine on 8050. Every one
# of them needs a card; a healthy HTTP answer from a cardless engine is exactly
# the state that cost fourteen hours of false advertising.
ENGINE_BACKED = (
    "enhance_runtime.py",
    "inpaint_runtime.py",
    "pose_runtime.py",
    "segment_runtime.py",
    "t2i_runtime.py",
    "vision_runtime.py",
    "wan2gp_runtime.py",
)

# Deliberately NOT engine-backed: separate services on their own ports that do
# not publish `gpu_ok`. Passing the flag there would ask a question the service
# cannot answer -- and since an unanswerable question reads as healthy, it would
# be inert code that looks like a guard.
NOT_ENGINE_BACKED = ("ace_step_runtime.py", "comfyui_runtime.py", "ue_worlds_runtime.py")


# ── 1. the empty list says which empty it is ───────────────────────────────


class _FakeProps:
    def __init__(self, name, total):
        self.name = name
        self.total_memory = total


def _torch(monkeypatch, *, available=True, count=1, raises=None, props_raise=False):
    """A stand-in `torch` installed into `sys.modules` for the duration.

    `_get_gpus_info` imports torch inside the function precisely so a worker
    without it still answers, so the seam is the module table.
    """
    module = types.SimpleNamespace()
    cuda = types.SimpleNamespace()

    def is_available():
        if raises == "is_available":
            raise RuntimeError("CUDA error: unknown error")
        return available

    def device_count():
        if raises == "device_count":
            raise RuntimeError("CUDA error: unknown error")
        return count

    def get_device_properties(i):
        if props_raise:
            raise RuntimeError("CUDA error: unknown error")
        return _FakeProps(f"Card {i}", 16311 * 1024 * 1024)

    def mem_get_info(i):
        if props_raise:
            raise RuntimeError("CUDA error: unknown error")
        return (8 * 1024 ** 3, 16 * 1024 ** 3)

    cuda.is_available = is_available
    cuda.device_count = device_count
    cuda.get_device_properties = get_device_properties
    cuda.mem_get_info = mem_get_info
    module.cuda = cuda
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


def test_a_working_card_reports_no_reason(monkeypatch):
    """Control. Every assertion below is about the reason being set, and would
    pass for an implementation that always reports a fault."""
    _torch(monkeypatch)
    gpus, reason = health_mod._get_gpus_info()
    assert reason is None
    assert [g["device"] for g in gpus] == ["cuda:0"]
    assert gpus[0]["vram_total_gb"] == 15.9


def test_no_torch_is_a_configuration_not_a_fault(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    # `import torch` with None in sys.modules raises ImportError, which is the
    # real shape on a CPU-only install.
    gpus, reason = health_mod._get_gpus_info()
    assert (gpus, reason) == ([], health_mod._GPU_NO_TORCH)


def test_no_cuda_is_its_own_answer(monkeypatch):
    _torch(monkeypatch, available=False)
    assert health_mod._get_gpus_info() == ([], health_mod._GPU_NO_CUDA)


def test_zero_devices_is_its_own_answer(monkeypatch):
    _torch(monkeypatch, count=0)
    assert health_mod._get_gpus_info() == ([], health_mod._GPU_NO_DEVICES)


def test_a_poisoned_context_is_a_fault_not_an_absence(monkeypatch):
    """`is_available()` and `device_count()` are themselves CUDA calls.

    This is the measured case: they raise, and reporting that as "no cuda"
    would put the live fault back in the same bucket as a CPU-only box.
    """
    _torch(monkeypatch, raises="is_available")
    assert health_mod._get_gpus_info() == ([], health_mod._GPU_QUERY_FAILED)
    _torch(monkeypatch, raises="device_count")
    assert health_mod._get_gpus_info() == ([], health_mod._GPU_QUERY_FAILED)


def test_every_device_query_raising_is_a_fault(monkeypatch):
    """The original bug, exactly: the driver claims two devices, both queries
    raise, and the swallowed exceptions left a bare `[]` behind."""
    _torch(monkeypatch, count=2, props_raise=True)
    assert health_mod._get_gpus_info() == ([], health_mod._GPU_QUERY_FAILED)


def test_one_good_card_among_broken_ones_is_still_ok(monkeypatch):
    """Not a fault: a machine that can still render is not degraded because a
    second card is unreachable. Withdrawing there would cost earning time for
    nothing."""
    module = _torch(monkeypatch, count=2)

    def half_broken(i):
        if i == 1:
            raise RuntimeError("CUDA error: unknown error")
        return _FakeProps("Card 0", 8192 * 1024 * 1024)

    module.cuda.get_device_properties = half_broken
    gpus, reason = health_mod._get_gpus_info()
    assert reason is None
    assert [g["device"] for g in gpus] == ["cuda:0"]


# ── 2. the route ───────────────────────────────────────────────────────────


class _Request:
    def __init__(self):
        self.app = types.SimpleNamespace(state=types.SimpleNamespace())


async def _health():
    return await health_mod.health_check(_Request())


@pytest.mark.asyncio
async def test_the_route_says_degraded_when_it_cannot_see_a_card(monkeypatch):
    _torch(monkeypatch, raises="is_available")
    body = await _health()
    assert body["status"] == "degraded"
    assert body["gpu_ok"] is False
    assert body["gpu_reason"] == health_mod._GPU_QUERY_FAILED
    assert body["gpus"] == []
    # Still the same service, so the launcher's adopt-check and
    # `check_service_health(expect=...)` keep working.
    assert body["service"] == "wan2gp"


@pytest.mark.asyncio
async def test_the_route_says_ok_when_it_can(monkeypatch):
    _torch(monkeypatch)
    body = await _health()
    assert body["status"] == "ok"
    assert body["gpu_ok"] is True
    assert body["gpu_reason"] is None


@pytest.mark.asyncio
async def test_the_route_is_not_a_status_code(monkeypatch):
    """`launcher.py` waits on this route to decide the engine has finished
    importing (`urlopen(...)` with no status check, and a separate probe that
    reads `service`). Returning a non-2xx for a card fault would make a missing
    card indistinguishable from an engine that never came up -- a thirty-minute
    startup budget spent on the wrong diagnosis.
    """
    _torch(monkeypatch, available=False)
    body = await _health()
    # A dict, not a Response: FastAPI serialises it 200 by default, and the
    # route never constructs a status.
    assert isinstance(body, dict)
    source = pathlib.Path(health_mod.__file__).read_text(encoding="utf-8")
    body_only = source.split('"""', 2)[-1]
    assert "status_code" not in body_only
    assert "HTTPException" not in body_only


# ── 3. the client withdraws on positive evidence only ──────────────────────


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def read(self, n=None):
        return self._payload[:n] if n else self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serving(monkeypatch, payload: bytes):
    import urllib.request

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _Response(payload), raising=True
    )


_HEALTHY = json.dumps({"status": "ok", "service": "wan2gp", "gpu_ok": True}).encode()
_CARDLESS = json.dumps(
    {"status": "degraded", "service": "wan2gp", "gpu_ok": False, "gpus": []}
).encode()
# What the engine sent for fourteen hours, and what every worker in the field
# still sends until it restarts from an updated checkout.
_OLD_ENGINE = json.dumps({"status": "ok", "service": "wan2gp", "gpus": []}).encode()


def test_a_cardless_engine_is_withdrawn(monkeypatch):
    _serving(monkeypatch, _CARDLESS)
    assert runtimes_common.check_service_health(8050, require_gpu=True) is False


def test_the_same_engine_is_still_healthy_without_the_flag(monkeypatch):
    """The flag is opt-in. A runtime that does not need a card -- and every
    caller that predates the argument -- keeps the old meaning exactly."""
    _serving(monkeypatch, _CARDLESS)
    assert runtimes_common.check_service_health(8050) is True


def test_an_engine_too_old_to_answer_is_not_declared_dead(monkeypatch):
    """The asymmetry, and the reason this is shippable at all.

    wan2gp has no agent update channel (`NAL_NET_AGENT_UPDATE_URL` unset), so
    an engine older than this change is the normal case for a while. Reading a
    missing `gpu_ok` as False would withdraw every capability on every worker
    in the fleet the moment an updated agent met an un-updated engine.
    """
    _serving(monkeypatch, _OLD_ENGINE)
    assert runtimes_common.check_service_health(8050, require_gpu=True) is True


def test_an_unreadable_body_is_not_declared_dead(monkeypatch):
    _serving(monkeypatch, b"not json at all")
    assert runtimes_common.check_service_health(8050, require_gpu=True) is True


def test_a_healthy_engine_passes(monkeypatch):
    _serving(monkeypatch, _HEALTHY)
    assert runtimes_common.check_service_health(8050, require_gpu=True) is True


def test_a_dead_port_is_still_dead(monkeypatch):
    import urllib.request

    def refuse(*a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse, raising=True)
    assert runtimes_common.check_service_health(8050, require_gpu=True) is False


def test_expect_and_require_gpu_compose(monkeypatch):
    """Both read the body, and the first version read it only for `expect`.

    A runtime that passes both must get both checks; dropping either while the
    other passes is a guard that silently stopped guarding.
    """
    _serving(monkeypatch, _CARDLESS)
    assert runtimes_common.check_service_health(8050, expect="wan2gp") is True
    assert (
        runtimes_common.check_service_health(8050, expect="wan2gp", require_gpu=True)
        is False
    )
    _serving(monkeypatch, _HEALTHY)
    assert (
        runtimes_common.check_service_health(8050, expect="grafana", require_gpu=True)
        is False
    )


def test_the_body_limit_is_larger_than_a_real_health_body(monkeypatch):
    """A truncated body does not parse, and an unparseable body is treated as
    healthy -- so a read limit below the real body size would make
    `require_gpu` inert without failing anything.

    The live body carries `vision_models` and `gpu_queue` and grows with them.
    """
    padded = json.dumps(
        {
            "status": "degraded",
            "service": "wan2gp",
            "gpu_ok": False,
            "vision_models": [{"model_id": f"m{i}", "loaded": False} for i in range(120)],
        }
    ).encode()
    assert len(padded) > 4096, "this control has to exceed the OLD limit to mean anything"
    assert len(padded) < runtimes_common._HEALTH_BODY_LIMIT
    _serving(monkeypatch, padded)
    assert runtimes_common.check_service_health(8050, require_gpu=True) is False


# ── the wiring: the seven runtimes that need a card ask for one ────────────


def _health_calls(path: pathlib.Path) -> list[ast.Call]:
    """Parsed, not grepped. `check_service_health` is named in the imports and
    in several docstrings that explain it, so a substring search finds text
    rather than calls."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "check_service_health"
    ]


@pytest.mark.parametrize("name", ENGINE_BACKED)
def test_every_engine_backed_runtime_requires_a_card(name):
    calls = _health_calls(RUNTIMES_DIR / name)
    assert calls, f"{name} no longer probes the engine at all"
    for call in calls:
        flags = {kw.arg: kw.value for kw in call.keywords}
        assert "require_gpu" in flags, name
        assert isinstance(flags["require_gpu"], ast.Constant)
        assert flags["require_gpu"].value is True, name


@pytest.mark.parametrize("name", NOT_ENGINE_BACKED)
def test_the_other_runtimes_deliberately_do_not(name):
    """Negative control. Without it, an implementation that hard-codes
    `require_gpu=True` inside `check_service_health` -- i.e. removes the choice
    -- passes the test above."""
    for call in _health_calls(RUNTIMES_DIR / name):
        assert "require_gpu" not in {kw.arg for kw in call.keywords}, name


def test_the_flag_is_not_the_default():
    """The other half of the same control, on the function itself."""
    import inspect

    signature = inspect.signature(runtimes_common.check_service_health)
    assert signature.parameters["require_gpu"].default is False
