"""There is one adapter for the engine, and it is the one that carries auth.

`worker_agent/wan2gp_adapter.py` used to sit beside `runtimes/wan2gp_runtime.py`
as a second, older `Wan2GPAdapter`. Nothing imported it -- `discover_runtimes()`
has always built the `runtimes/` one -- so it drifted quietly, and what it
drifted into was a copy that:

* sent **no** `Authorization` and no `X-User-ID`, so every call to a real engine
  would 401 (`app/middleware/auth.py` refuses a request with neither);
* advertised `["t2v", "i2v", "enhance", "segment", "inpaint", "vision"]` while
  its `submit()` posted every job to `/api/generate` regardless of `job_type`.
  That combination is the billing bug `_NON_MODEL_CAPABILITIES` was emptied to
  stop: an enhance job ran as a video generation with an empty prompt and was
  metered as `gpu.enhance`.

Dead code that merely rots is a nuisance. Dead code that is a *plausible* copy
of a live module is a trap, because the next person to wire up a new job type
reads the name and picks the wrong one. These tests keep it gone.
"""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest
import respx

ROOT = Path(__file__).resolve().parents[1]


# This repo's own Python, as opposed to the vendored engine, the 56 GB of
# checkpoints and the bundled interpreter. Walked explicitly rather than by
# rglob-then-filter: rglob still descends into `ckpts/` first, and the test
# takes minutes before it has excluded a single file.
OURS = ("runtimes", "worker_agent", "worker_gui", "app", "scripts")


def _adapter_definitions() -> list[str]:
    """Every place this repo (not the vendored engine) defines an engine adapter."""
    found = []
    ours = [ROOT / name for name in OURS]
    for root in ours:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            if "__pycache__" in rel:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == "Wan2GPAdapter":
                    found.append(rel)
    return sorted(found)


def test_only_one_module_defines_the_engine_adapter():
    assert _adapter_definitions() == ["runtimes/wan2gp_runtime.py"]


def test_the_second_copy_is_gone():
    """Named separately from the count above: if someone restores this file the
    first test says 'two adapters', which is true but does not say which one or
    why it matters."""
    assert not (ROOT / "worker_agent" / "wan2gp_adapter.py").exists(), (
        "worker_agent/wan2gp_adapter.py is back. It is an unauthenticated copy "
        "that advertises capabilities submit() cannot serve -- use "
        "runtimes/wan2gp_runtime.py"
    )


@respx.mock
@pytest.mark.asyncio
async def test_every_engine_call_carries_auth(monkeypatch):
    """The engine refuses a request with neither a Kong header nor a bearer
    token (app/middleware/auth.py). A caller that sends nothing does not fail
    loudly at startup -- it fails on the first real job, as a 401 the worker
    reports as a runtime error.

    The deleted copy sent nothing on any route. This asserts the surviving one
    signs on *every* route, not just `submit`: `status` is polled for the whole
    length of a render, so a route that forgot the header would strand a job
    that had already started.
    """
    pytest.importorskip("jwt")
    monkeypatch.setenv("NAL_WAN2GP_JWT_SIGN_KEY", "test-key-not-a-real-one")

    from runtimes.wan2gp_runtime import Wan2GPAdapter

    seen: list[httpx.Headers] = []

    def _record(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"id": "job-1"})
        return httpx.Response(200, json={"status": "completed", "progress": 1.0})

    respx.post("http://localhost:8050/api/generate").mock(side_effect=_record)
    respx.get("http://localhost:8050/api/status/job-1").mock(side_effect=_record)
    respx.post("http://localhost:8050/api/cancel/job-1").mock(side_effect=_record)

    adapter = Wan2GPAdapter()
    await adapter.submit("t2v", {"prompt": "x"})
    await adapter.status("job-1")
    await adapter.cancel("job-1")

    assert len(seen) == 3
    for headers in seen:
        assert headers.get("authorization", "").startswith("Bearer "), (
            "an engine call went out with no credential of any kind"
        )


def test_with_no_key_the_worker_sends_nothing_rather_than_a_forgeable_header(monkeypatch):
    """`X-User-ID` is what Kong injects, and `app/middleware/auth.py` trusts it
    with no further check -- so anything that can reach the engine's port can
    set it. The engine binds 0.0.0.0, which is why the worker signs instead,
    and why "no key" must mean "send nothing", never "fall back to the header
    that always works"."""
    from runtimes.common import engine_auth_headers

    monkeypatch.delenv("NAL_WAN2GP_JWT_SIGN_KEY", raising=False)
    assert engine_auth_headers() == {}
