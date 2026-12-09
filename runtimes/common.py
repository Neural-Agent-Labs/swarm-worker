"""Shared utilities for runtime plugins — eliminates duplication."""
from __future__ import annotations

import logging
import os

from worker_agent.config import WORKER_DIR
from worker_agent.gpu import best_gpu
from worker_agent.runtime_adapter import GPUInfo

logger = logging.getLogger("runtime.common")

# Written by `launcher.service_key()` on first use, and the same path it reads
# back. Named here rather than re-derived so the two cannot drift.
SERVICE_KEY_FILE = WORKER_DIR / "service_key"
# `launcher.service_sign_key` accepts a stored key only at this length or more, and
# mints a fresh one otherwise. The reader honours the same floor: a file that
# the writer would reject must not become a token the engine rejects.
_MIN_KEY_LENGTH = 32


def detect_gpu() -> GPUInfo:
    """Detect strongest GPU by VRAM via nvidia-smi. Shared by all runtimes.

    nvidia-smi returns GPUs in driver order, which is not necessarily ranked
    by capability — picking line 0 can surface an iGPU or weaker card in a
    multi-GPU box. We rank by VRAM so the dashboard matches the card the
    inference service will actually use (acestep_service auto-selects same).

    The ranking now lives in `worker_agent.gpu`, because this docstring turned
    out to be the only place in the repo that knew it. Four other callers ran
    the same query and took line 0.
    """
    return best_gpu() or GPUInfo()


_HEALTH_BODY_LIMIT = 65536


def check_service_health(
    port: int,
    path: str = "/health",
    timeout: float = 3.0,
    *,
    expect: str = "",
    require_gpu: bool = False,
) -> bool:
    """Whether an HTTP service is answering on localhost.

    `expect` is worth passing whenever a runtime's port could belong to
    something else. `/health` is the most common route name there is, so a
    bare 200 only proves *a* service is there — and a runtime that concludes
    it is installed on that evidence advertises capabilities it cannot serve.
    The hub uses 8160 and answers `/health`; so did the 3D runtime's default,
    which meant every machine running a local hub offered nine 3D models it
    had no way to render, failed each job, and lost reputation for it —
    failing is the only thing that moves reputation down.

    `require_gpu` is the same argument one layer in. Answering is not the same
    as being able to render: measured 09.09.2026, this engine answered
    `200 {"status":"ok", ..., "gpus":[]}` for fourteen hours while every CUDA
    call inside it raised, because the card it was pinned to had left the bus.
    Nothing counted a miss, so `liveness.py` never withdrew a capability and
    the worker kept winning GPU jobs it could not start. Pass it from any
    runtime whose work needs a card.

    It withdraws on POSITIVE evidence only, exactly like `liveness.py`: the
    body has to parse and to say `gpu_ok: false`. A body we could not read, or
    one from an engine too old to send the field, is "we could not ask", which
    is not "dead" — and treating it as dead would strand every worker whose
    engine predates this argument.
    """
    try:
        import json
        import urllib.request

        with urllib.request.urlopen(f"http://localhost:{port}{path}", timeout=timeout) as r:
            if not expect and not require_gpu:
                return True
            body = r.read(_HEALTH_BODY_LIMIT).decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if require_gpu and isinstance(parsed, dict) and parsed.get("gpu_ok") is False:
            return False
        if not expect:
            return True
        try:
            named = str(parsed.get("service") or "")
        except AttributeError:
            named = ""
        return expect in (named or body)
    except Exception:
        return False


def engine_sign_key() -> str:
    """The key this install signs local-engine calls with, from either source.

    The launcher puts it in the environment of both children it spawns, so for
    a worker started by `launcher.py start-earn` the environment is the whole
    story. It is not the only way an agent gets started: by hand while
    debugging, from a service manager, or a second `python -m worker_agent`
    after the launcher has exited. Such an agent had NO key, so
    `engine_auth_headers` returned an empty dict and every single call into the
    engine came back `401 Unauthorized` — from localhost, about a key that was
    sitting in a file two directories away.

    Measured 07.09.2026: a live `inpaint` job reached the right card in under a
    second and failed on exactly this, with an error that names the engine.

    Reading the file is not a widened trust boundary. It is the same secret the
    launcher would have handed us, it belongs to this install, and anything
    able to read it can already read the config holding the hub API key beside
    it. The length floor mirrors `launcher.service_sign_key`, so a truncated or
    half-written file is treated as no key rather than as a wrong one.
    """
    key = os.environ.get("NAL_WAN2GP_JWT_SIGN_KEY", "").strip()
    if key:
        return key
    try:
        from_disk = SERVICE_KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return from_disk if len(from_disk) >= _MIN_KEY_LENGTH else ""


def engine_auth_headers() -> dict[str, str]:
    """Authorization header for calls into the local wan2gp engine.

    The engine authenticates every non-health route (`app/middleware/auth.py`):
    either a Kong-injected `X-User-ID`, or a Bearer JWT it verifies with
    `jwt_sign_key`. The worker agent sent neither, so with auth on -- which is
    the default, and now always the case since the launcher mints a real
    per-install key -- every job died on `401 Unauthorized` from the engine on
    the same machine. Observed end to end: the hub dispatched a job to this
    worker in under a second and the worker failed it 0.3s later against
    localhost:8050.

    The signing key reaches us in the environment because the launcher spawns
    both the engine and the agent with it. Signing is the right half of the
    contract to use rather than setting `X-User-ID` directly: the engine binds
    0.0.0.0, so a plain header would be forgeable by anything that can reach
    the port, while the key never leaves the install.

    Returns an empty dict when there is no key -- the engine is then either
    running with auth off or is not ours to talk to, and an unsigned request is
    the same request we sent before.
    """
    key = engine_sign_key()
    if not key:
        # Nothing to sign with, from either source. Said out loud because the
        # symptom otherwise arrives as `401 Unauthorized` from localhost on
        # every job, which reads as an engine fault and sends whoever is
        # debugging it to look at the engine's key.
        logger.warning(
            "No local engine signing key (neither NAL_WAN2GP_JWT_SIGN_KEY nor "
            "%s) — calls into the engine will be unsigned, and it rejects those "
            "unless it was started with auth off.",
            SERVICE_KEY_FILE,
        )
        return {}
    try:
        import time

        import jwt as _jwt
    except ImportError:
        logger.warning("PyJWT is missing — cannot authenticate to the local engine")
        return {}

    user_id = os.environ.get("NAL_NET_USER_ID", "0")
    now = int(time.time())
    token = _jwt.encode(
        {"user_id": user_id, "sub": user_id, "iat": now, "exp": now + 3600},
        key,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


# -- tool calling (shared by the text runtimes) --------------------------------

import json as _json  # noqa: E402
import uuid as _uuid  # noqa: E402


def tool_fields(params: dict) -> dict:
    """`tools` / `tool_choice` for the server, only in the shapes OpenAI defines.

    An agent (Claude Code, Codex, DSH) is useless without them: it reads the
    files and runs the commands through tool calls. Malformed values are left
    out rather than forwarded -- llama-server answers a bad `tools` with a 500,
    which would fail the job on the worker's record for the caller's mistake.
    """
    out: dict = {}
    tools = params.get("tools")
    if isinstance(tools, list) and tools and all(
        isinstance(t, dict) and t.get("type") == "function"
        and isinstance(t.get("function"), dict) and t["function"].get("name")
        for t in tools
    ):
        out["tools"] = tools
        choice = params.get("tool_choice")
        if choice in ("auto", "none", "required") or (
            isinstance(choice, dict) and choice.get("type") == "function"
        ):
            out["tool_choice"] = choice
    return out


def tool_calls_of(choice: dict) -> list[dict]:
    """The calls the model made, normalised to the OpenAI shape the hub returns.

    `arguments` is always a string (some servers hand back an object), and a
    call without a name is dropped: the client could not dispatch it anyway.
    """
    calls = []
    for raw in ((choice.get("message") or {}).get("tool_calls") or []):
        fn = (raw or {}).get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = _json.dumps(args if args is not None else {})
        calls.append({
            "id": raw.get("id") or f"call_{_uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return calls


def raise_with_reason(resp) -> None:
    """`raise_for_status`, keeping what the server said.

    A bare "400 Bad Request" reaches the caller as a mystery; llama-server and
    Ollama say why in the body ("request (16789 tokens) exceeds the available
    context size"), and that sentence is the whole diagnosis.
    """
    if resp.status_code < 400:
        return
    reason = ""
    try:
        err = resp.json().get("error")
        reason = err.get("message", "") if isinstance(err, dict) else str(err or "")
    except Exception:  # noqa: BLE001 - not JSON: fall back to the text
        reason = resp.text
    reason = " ".join(str(reason).split())[:300]
    raise RuntimeError(f"the model server answered {resp.status_code}" + (f": {reason}" if reason else ""))
