"""Ternary Bonsai models, served by the prism-llama fork's `llama-server`.

This is the second text runtime and it exists because Ollama cannot serve these
weights at all: the ternary quantisations need the prism fork's kernels, and the
one that actually runs on this hardware is `Q2_0` (see the measurements in
[[ternary-27b-serving-facts]] — TQ1_0 has no CUDA kernel and is ~11x slower).

The server speaks the OpenAI shape on `/v1/chat/completions` and holds exactly
one model, whichever `-m` it was started with. Three consequences shape this
file:

* **The slug is ours, not the filename.** `/v1/models` answers
  `Ternary-Bonsai-27B-Q2_0.gguf`, and putting that on the wire would publish a
  quantisation and a file extension as if they were the product. Worse, it
  would change the model's name on the hub the day somebody re-quantises it.
  See [[one-name-for-a-comic-layer]] for the general form and the wan2gp
  Ollama runtime for the local one.
* **The server ignores the `model` field.** Measured: a request naming
  `totally-made-up` is answered by the loaded model. So there is no round trip
  to get wrong here, but also no protection — advertising a slug this server
  cannot serve would be answered confidently by a different model.
* **These are reasoning models, and that is a billing and correctness trap.**
  The chain of thought goes to `reasoning_content` and `content` stays EMPTY
  until the thinking block closes. A one-word answer measured 214 completion
  tokens, 196 of them thinking. An adapter that reads `content` and stops
  therefore returns `""` for any turn that runs out of budget mid-thought —
  a blank answer, reported as success, and billed for every token it spent
  thinking. `_answer_or_reason` refuses that instead.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from pathlib import Path

from runtimes.common import detect_gpu, raise_with_reason, tool_calls_of, tool_fields
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.prism")

PRISM_URL_ENV = "NAL_NET_PRISM_URL"
DEFAULT_URL = os.environ.get(PRISM_URL_ENV, "http://127.0.0.1:8090")

#: The local agent's chat port (localagent `start.bat`, CHAT_PORT). It fronts a
#: llama-server ROUTER that holds both Bonsais under the very names this runtime
#: publishes (`bonsai-2-27b`, `bonsai-8b`), so a machine running the agent needs
#: no second llama-server, no second copy of the weights in memory, and no
#: second environment for the worker. Asked only when NAL_NET_PRISM_URL is unset
#: and nothing answers on the worker's own port.
LOCAL_AGENT_URL = "http://127.0.0.1:47080"

#: Quantisation and build tags that name a FILE rather than a model. Stripped
#: from the end of the loaded filename to get the slug we publish.
#:
#: `dspark` is in here because the drafter is a separate file that rides along
#: with a model; a server started on it is still serving Bonsai.
_FILE_TAGS = (
    "q2_0", "q4_0", "q4_1", "q8_0", "q1_0", "tq1_0", "tq2_0", "f16", "bf16",
    "hybrid", "dspark", "ru_en_code", "instruct", "gguf",
)

#: Say the slug outright when the filename cannot be trusted to produce it:
#:   NAL_NET_PRISM_MODELS=bonsai-27b
#: One slug, because the server holds one model.
MODELS_ENV = "NAL_NET_PRISM_MODELS"

#: Room for a reasoning model to finish thinking AND answer. The measured
#: one-word reply spent 214 tokens; a budget that only covers the thinking
#: produces an empty `content`, which is the failure this default exists to
#: keep rare. The caller's own `max_tokens` always wins — this is what we use
#: when nobody said.
DEFAULT_MAX_TOKENS = 2048

#: The most a network caller may ask for in one turn. This is the owner's
#: machine: a stranger's `max_tokens: 1000000` would otherwise hold the card
#: (and, behind the local agent, the owner's own chat) for as long as the
#: context allows. `NAL_NET_PRISM_MAX_TOKENS` moves it.
MAX_TOKENS_CAP = int(os.environ.get("NAL_NET_PRISM_MAX_TOKENS", "8192") or 8192)

#: Tags that name a quantisation by pattern rather than by list, so the next
#: format (`PQ2_0` arrived with Bonsai 2 and was published as part of the name)
#: does not need a release to be recognised: Q4_K_M, IQ2_XS, TQ1_0, PQ2_0, ...
_QUANT_TAG = re.compile(r"^(?:[pti]?q\d+(?:_[0-9a-z]+)*|f32|mxfp4)$")


def slug_for(filename: str) -> str:
    """The name we publish for a loaded weights file.

    `Ternary-Bonsai-27B-Q2_0.gguf` -> `bonsai-27b`.

    Deliberately lossy in one direction only: everything stripped here is a
    property of the FILE (how it was quantised, which build, whether a drafter
    rode along), never of the model somebody is talking to. A caller asking for
    `bonsai-27b` gets whichever build the operator is running, which is the
    same promise the Ollama runtime makes when it publishes `qwen3:8b` as
    `qwen3`.
    """
    stem = Path(filename.strip()).stem or filename.strip()
    # Split on hyphens and spaces but NOT underscores: the things being
    # stripped are spelled `Q2_0`, `TQ1_0`, `ru_en_code`, so a split that
    # breaks on `_` shatters the very tokens the table below matches, and
    # `Ternary-Bonsai-27B-Q2_0.gguf` comes out as `bonsai-27b-q2-0`.
    parts = [p for p in re.split(r"[-.\s]+", stem) if p]
    # `Ternary-` is the series, not the model, and every one of these is
    # ternary — keeping it would put the same word on every slug we ever
    # publish from this server.
    if parts and parts[0].lower() == "ternary":
        parts = parts[1:]
    while parts and (parts[-1].lower() in _FILE_TAGS or _QUANT_TAG.match(parts[-1].lower())):
        parts.pop()
    return "-".join(parts).lower()


def _overridden_models() -> list[str]:
    raw = os.environ.get(MODELS_ENV, "")
    return [s.strip().lower() for s in raw.split(",") if s.strip()]


def is_running(base_url: str = DEFAULT_URL) -> bool:
    """Whether a llama-server is answering here.

    `/health` rather than `/v1/models`: it is the route the server keeps cheap,
    and it is the same question `worker_agent.liveness` will re-ask on a timer
    once this runtime is registered.
    """
    try:
        import httpx

        resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=3)
        return resp.status_code == 200 and resp.json().get("status") == "ok"
    except Exception:  # noqa: BLE001 - unreachable is not enabled, and not an error
        return False


def served_models(base_url: str = DEFAULT_URL) -> list[dict] | None:
    """`/v1/models` entries as `{"id", "status"}`, or None if it did not answer.

    `status` is None on a single-model server. A llama-server ROUTER (the local
    agent's) lists every model it can load with `status.value` of `loaded`,
    `loading` or `unloaded`, and that difference is the whole point of reading
    it: naming an unloaded model makes the router unload the one in use.
    """
    try:
        import httpx

        resp = httpx.get(f"{base_url.rstrip('/')}/v1/models", timeout=5)
        if resp.status_code != 200:
            return None
        data = resp.json().get("data") or []
    except Exception:  # noqa: BLE001
        return None
    out = []
    for m in data:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        status = m.get("status")
        value = status.get("value") if isinstance(status, dict) else None
        out.append({"id": m["id"], "status": value if isinstance(value, str) else None})
    return out


def loaded_models(base_url: str = DEFAULT_URL) -> list[str]:
    """The models this server holds in memory right now.

    Behind a router that is only the `loaded` one: advertising the others would
    let the network decide what the owner's machine keeps in memory.
    """
    entries = served_models(base_url) or []
    if any(e["status"] is not None for e in entries):
        return [e["id"] for e in entries if e["status"] == "loaded"]
    return [e["id"] for e in entries]


def find_server() -> tuple[str, bool]:
    """Where this worker's Bonsai server is, and whether it answered.

    The configured one, else the worker's own port, else the local agent's chat
    port -- the first to answer. One probe per candidate, and the answer is
    returned rather than asked again, so `enabled` is decided by the same call
    that found the server.
    """
    configured = os.environ.get(PRISM_URL_ENV, "").strip()
    if configured:
        return configured, is_running(configured)
    for url in (DEFAULT_URL, LOCAL_AGENT_URL):
        if is_running(url):
            return url, True
    return DEFAULT_URL, False


def _thinking_switch(params: dict) -> dict | None:
    """`chat_template_kwargs`, reduced to the one key a caller may set.

    Bonsai 2 thinks aloud unless told `enable_thinking: false`, and a network
    turn pays for that in time on somebody's card. Only that boolean passes:
    the rest of the template's kwargs are the operator's, not the caller's.
    """
    raw = params.get("chat_template_kwargs")
    if isinstance(raw, dict) and isinstance(raw.get("enable_thinking"), bool):
        return {"enable_thinking": raw["enable_thinking"]}
    return None


def token_metrics(usage: dict) -> dict:
    """The two numbers the hub bills a chat turn on.

    Same contract and same reasoning as the Ollama runtime's function of this
    name: nal-net accepts exactly `token_in` and `token_out` for `gpu.llm`, a
    key that is not a catalog unit resolves to no rate, and a count we did not
    get is reported as nothing rather than as zero.
    """
    out = {}
    if not isinstance(usage, dict):
        return out
    for ours, theirs in (("token_in", "prompt_tokens"), ("token_out", "completion_tokens")):
        value = usage.get(theirs)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value < 0:
            continue
        out[ours] = int(value)
    return out


def _answer_or_reason(choice: dict) -> str:
    """The reply text, or a raised error naming why there is none.

    A reasoning model that runs out of budget mid-thought returns
    `finish_reason: "length"` with an empty `content` and a full
    `reasoning_content`. Every layer above reads that as a completed job with a
    blank answer: the hub marks it done, the phone renders an empty bubble, and
    the user is billed for the couple of hundred tokens the model spent
    thinking. Failing is the honest outcome and it names the fix.
    """
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    if content:
        return content
    if choice.get("finish_reason") == "length":
        raise RuntimeError(
            "the model used its whole token budget thinking and never began "
            "its answer — raise max_tokens (this is a reasoning model; a "
            "one-word reply costs a couple of hundred tokens)"
        )
    raise RuntimeError("the model returned an empty answer")


class PrismAdapter:
    """Adapter for a prism-llama `llama-server`."""

    def __init__(self, base_url: str = DEFAULT_URL):
        self._base_url = base_url.rstrip("/")
        self._jobs: dict[str, dict] = {}
        self._gpu_cache: GPUInfo | None = None

    @property
    def base_url(self) -> str:
        return self._base_url

    async def submit(self, job_type: str, params: dict) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = {
            "state": "running",
            "progress": 0.0,
            "result": None,
            "error": None,
            "metrics": {},
        }
        asyncio.create_task(self._process(job_id, job_type, params))
        return job_id

    async def _process(self, job_id: str, job_type: str, params: dict) -> None:
        import httpx

        messages = params.get("messages") or []
        if not messages and "prompt" in params:
            messages = [{"role": "user", "content": params["prompt"]}]

        requested = params.get("max_tokens")
        if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
            requested = DEFAULT_MAX_TOKENS
        body = {
            # A single-model server ignores this. A router loads whatever it
            # names, so it is the server's own id for the slug, never a guess.
            "model": self._server_id(str(params.get("model") or job_type)),
            "messages": messages,
            "stream": False,
            "max_tokens": min(requested, MAX_TOKENS_CAP),
        }
        for key in ("temperature", "top_p", "top_k", "seed", "stop"):
            if params.get(key) is not None:
                body[key] = params[key]
        thinking = _thinking_switch(params)
        if thinking is not None:
            body["chat_template_kwargs"] = thinking
        body.update(tool_fields(params))

        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=900) as client:
                resp = await client.post("/v1/chat/completions", json=body)
                raise_with_reason(resp)
                data = resp.json()

                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError("the server returned no choices")
                calls = tool_calls_of(choices[0])
                # A turn that only calls tools has no text, and that is an
                # answer, not the empty-reply defect `_answer_or_reason` refuses.
                text = (((choices[0].get("message") or {}).get("content") or "").strip()
                        if calls else _answer_or_reason(choices[0]))
                self._jobs[job_id]["tool_calls"] = calls

                metrics = token_metrics(data.get("usage") or {})
                if not metrics:
                    logger.warning(
                        "prism job %s reported no token counts; the hub will "
                        "bill nothing for it", job_id,
                    )

                self._jobs[job_id]["state"] = "completed"
                self._jobs[job_id]["progress"] = 1.0
                self._jobs[job_id]["result"] = text
                self._jobs[job_id]["metrics"] = metrics
        except Exception as e:  # noqa: BLE001 - a failed job is a state, not a crash
            self._jobs[job_id]["state"] = "failed"
            self._jobs[job_id]["error"] = str(e)
            logger.error("prism job %s failed: %s", job_id, e)

    def _server_id(self, slug: str) -> str:
        """The name the server knows `slug` by: the loaded id it came from."""
        for server_id in loaded_models(self._base_url):
            if slug_for(server_id) == slug.lower():
                return server_id
        return slug

    async def decline_reason(self, model: str) -> str | None:
        """Why this worker should hand the job back unrun, or None.

        Only behind a router: a model that is not the loaded one would be
        loaded by naming it -- unloading whatever the owner is working with in
        the local agent. The job goes back to the hub for another worker
        instead. Fails open: a server that does not answer is left to fail the
        job honestly rather than decline it on a guess.
        """
        entries = served_models(self._base_url)
        if not entries or all(e["status"] is None for e in entries):
            return None
        loaded = [e["id"] for e in entries if e["status"] == "loaded"]
        if any(slug_for(i) == str(model).lower() for i in loaded):
            return None
        return (
            f"the local agent has {', '.join(loaded) or 'no model'} loaded; this worker "
            f"does not swap models for the network (asked for {model})"
        )

    async def status(self, job_id: str) -> JobStatus:
        job = self._jobs.get(job_id)
        if not job:
            return JobStatus(state="failed", error="Job not found")
        return JobStatus(state=job["state"], progress=job["progress"], error=job["error"])

    async def cancel(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job:
            job["state"] = "failed"
            job["error"] = "Cancelled"

    async def result_path(self, job_id: str) -> Path:
        import tempfile

        job = self._jobs.get(job_id)
        if not job or job.get("result") is None:
            raise FileNotFoundError(f"No result for job {job_id}")
        tmp = Path(tempfile.gettempdir()) / f"prism_{job_id}.txt"
        tmp.write_text(job["result"], encoding="utf-8")
        return tmp

    async def result_text(self, job_id: str) -> str:
        job = self._jobs.get(job_id)
        return job.get("result", "") if job else ""

    async def result_metadata(self, job_id: str) -> dict:
        """What this turn cost, in the units the hub bills.

        Reasoning tokens are in `completion_tokens` and are therefore billed.
        That is correct — the card computed them — but it is worth saying out
        loud, because a one-word answer from this model costs two hundred
        tokens and somebody reading a bill will otherwise assume a defect.
        """
        job = self._jobs.get(job_id)
        metrics = (job or {}).get("metrics") or {}
        out: dict = {"output_metrics": dict(metrics)} if metrics else {}
        if (job or {}).get("tool_calls"):
            out["tool_calls"] = job["tool_calls"]
        return out

    def capabilities(self) -> list[str]:
        """The slugs this server can answer to right now.

        Empty when nothing is loaded, which is the honest answer and keeps the
        runtime out of `all_capabilities()` rather than advertising a name that
        would be served by whatever happens to be resident.
        """
        override = _overridden_models()
        if override:
            return override
        return sorted({s for s in (slug_for(f) for f in loaded_models(self._base_url)) if s})

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def create_prism_runtime() -> RuntimeInfo:
    """Describe this machine's llama-server, if it has one.

    `enabled` is a live probe and so is `health`, carried as the SAME callable
    rather than a second spelling of the predicate — `worker_agent.liveness`
    re-asks it on a timer, and two spellings of one question is how a worker
    ends up advertising a model it has stopped being able to serve
    ([[a-worker-must-keep-checking-its-own-machine]]).
    """
    url, running = find_server()
    adapter = PrismAdapter(url) if running else None
    caps = adapter.capabilities() if adapter else []

    return RuntimeInfo(
        id="prism",
        name="LLM Chat (Ternary Bonsai, prism-llama)",
        description="Ternary-quantised chat models served by the prism-llama fork",
        category="llm",
        installed=running,
        # No capabilities means nothing to hand it, so it is not enabled even
        # though the server answered: a runtime that is up and serves nothing
        # would take a place in the registry and never take a job.
        enabled=bool(adapter and caps),
        adapter=adapter,
        capabilities=caps,
        gpu_info=adapter.gpu_info() if adapter else GPUInfo(),
        health=lambda: is_running(url),
    )
