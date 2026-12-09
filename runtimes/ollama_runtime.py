"""Ollama runtime plugin — LLM inference via Ollama."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from runtimes.common import detect_gpu, raise_with_reason, tool_calls_of, tool_fields
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.ollama")

STANDARD_URL = "http://localhost:11434"


def ollama_url(env: dict | None = None) -> str:
    """Where Ollama listens, by Ollama's own rule: `OLLAMA_HOST`, else 11434.

    `ollama serve` binds wherever `OLLAMA_HOST` says, so an agent that ignored
    the variable could not reach an Ollama that was started with it -- such as
    a second, CPU-only one beside a GPU that is busy with something else.
    Accepts the forms Ollama accepts: `host`, `host:port`, with or without a
    scheme. A bind-all address is reached on localhost.
    """
    raw = ((env if env is not None else os.environ).get("OLLAMA_HOST") or "").strip().rstrip("/")
    if not raw:
        return STANDARD_URL
    scheme, sep, rest = raw.partition("://")
    if not sep:
        scheme, rest = "http", raw
    host, colon, port = rest.rpartition(":")
    if not colon or not port.isdigit():
        host, port = rest, "11434"
    if host in ("", "0.0.0.0", "[::]", "::"):
        host = "localhost"
    return f"{scheme}://{host}:{port}"


DEFAULT_URL = ollama_url()
OLLAMA_URLS = {
    "win": "https://ollama.com/download/OllamaSetup.exe",
    "linux": "https://ollama.com/install.sh",
    "mac": "https://ollama.com/download/Ollama-darwin.zip",
}


#: What Ollama calls the two token counts, in both of its reply shapes.
#: `/api/chat` and `/api/generate` agree on these names.
_TOKENS_IN = "prompt_eval_count"
_TOKENS_OUT = "eval_count"


def token_metrics(data: dict) -> dict:
    """The billing metrics for one finished chat turn, or nothing.

    nal-net prices `gpu.llm` per token and accepts exactly two keys, spelled
    `token_in` and `token_out` (`api/jobs._ALLOWED_METRIC_KEYS_BY_OPERATION`).
    A key that is not a catalog unit resolves to no rate, so the translation
    from Ollama's names has to happen here rather than anywhere convenient.

    Returns `{}` when the counts are not there. That is not a formality: the
    hub bills nothing at all for a job whose metrics are missing, so the
    tempting alternative -- report zeros and let the $0.01 minimum charge pick
    up the slack -- would be claiming a measurement we did not make in order to
    reach a number we liked. It is also unnecessary; a turn we DID measure
    already floors to the same minimum. Absence is not zero
    ([[telemetry-is-advisory-and-absence-is-never-zero]]), and here the honest
    absence is loud in the caller's log rather than silent in someone's bill.
    """
    out = {}
    for ours, theirs in (("token_in", _TOKENS_IN), ("token_out", _TOKENS_OUT)):
        value = data.get(theirs)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value < 0:
            continue
        out[ours] = int(value)
    return out


class OllamaAdapter:
    """Adapter for Ollama LLM inference."""

    def __init__(self, base_url: str = DEFAULT_URL):
        self._base_url = base_url.rstrip("/")
        self._jobs: dict[str, dict] = {}  # job_id -> state
        self._gpu_cache: GPUInfo | None = None

    @property
    def base_url(self) -> str:
        """Where this Ollama is. Public because the local discovery API
        reports it: Ollama serves an OpenAI-compatible `/v1` itself, and that
        is the address a local, account-less agent should be given rather than
        one it invents."""
        return self._base_url

    async def submit(self, job_type: str, params: dict) -> str:
        """Submit a chat/generate request to Ollama. Runs async in background."""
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
        """Process LLM request via Ollama API."""
        import httpx

        model = self.resolve_model(params.get("model", job_type))
        messages = params.get("messages", [])

        # If simple prompt, wrap in messages format
        if not messages and "prompt" in params:
            messages = [{"role": "user", "content": params["prompt"]}]

        tools = tool_fields(params)
        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=300) as client:
                if messages and tools:
                    await self._process_with_tools(client, job_id, model, messages, params, tools)
                    return
                if messages:
                    # Chat completion
                    resp = await client.post("/api/chat", json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        **{k: v for k, v in params.items()
                           if k not in ("model", "messages", "prompt")},
                    })
                else:
                    # Raw generate
                    resp = await client.post("/api/generate", json={
                        "model": model,
                        "prompt": params.get("prompt", ""),
                        "stream": False,
                        **{k: v for k, v in params.items()
                           if k not in ("model", "prompt")},
                    })

                resp.raise_for_status()
                data = resp.json()

                # Extract response text
                if "message" in data:
                    result_text = data["message"].get("content", "")
                else:
                    result_text = data.get("response", "")

                metrics = token_metrics(data)
                if not metrics:
                    logger.warning(
                        "Ollama job %s reported no token counts; the hub will "
                        "bill nothing for it", job_id,
                    )

                # No answer is a FAILURE, never an empty success. Ollama
                # answers 200 with `content: ""` when a reasoning model spends
                # its whole budget thinking -- measured on the ternary 27B,
                # which produced 497 completion tokens for a one-word answer
                # and reaches the ceiling with none left over.
                #
                # Completing that job is the worst of the three outcomes: the
                # caller is handed nothing, the tokens are billed anyway
                # (`token_out` is real and the catalog prices it), and the hub
                # cannot tell it apart from a model that genuinely had nothing
                # to say. Failing names it, and a named failure is the only
                # kind `failure_taxonomy` can classify.
                if not (result_text or "").strip():
                    raise RuntimeError(
                        f"model {model} returned no answer text "
                        f"(token_out={metrics.get('token_out')}): a reasoning "
                        "model that spends its whole budget thinking fails the "
                        "job instead of completing it empty"
                    )

                self._jobs[job_id]["state"] = "completed"
                self._jobs[job_id]["progress"] = 1.0
                self._jobs[job_id]["result"] = result_text
                self._jobs[job_id]["metrics"] = metrics

        except Exception as e:
            self._jobs[job_id]["state"] = "failed"
            self._jobs[job_id]["error"] = str(e)
            logger.error("Ollama job %s failed: %s", job_id, e)

    async def _process_with_tools(self, client, job_id: str, model: str, messages: list,
                                  params: dict, tools: dict) -> None:
        """An agent's turn: Ollama's OpenAI door, which takes OpenAI tool shapes as is.

        The native `/api/chat` wants a call's `arguments` as an object and gives
        calls no ids, so an agent's own history (string arguments, ids it
        matches results to) would not survive the trip. The OpenAI door does
        the conversion inside Ollama, where it is maintained.
        """
        body = {"model": model, "messages": messages, "stream": False, **tools}
        for key in ("max_tokens", "temperature", "top_p", "seed", "stop"):
            if params.get(key) is not None:
                body[key] = params[key]
        resp = await client.post("/v1/chat/completions", json=body)
        raise_with_reason(resp)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        calls = tool_calls_of(choice)
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text and not calls:
            raise RuntimeError(f"model {model} returned neither text nor a tool call")
        usage = data.get("usage") or {}
        metrics = {ours: int(usage[theirs]) for ours, theirs in
                   (("token_in", "prompt_tokens"), ("token_out", "completion_tokens"))
                   if isinstance(usage.get(theirs), int) and usage[theirs] >= 0}
        self._jobs[job_id].update(state="completed", progress=1.0, result=text,
                                  metrics=metrics, tool_calls=calls)

    async def status(self, job_id: str) -> JobStatus:
        job = self._jobs.get(job_id)
        if not job:
            return JobStatus(state="failed", error="Job not found")
        return JobStatus(
            state=job["state"],
            progress=job["progress"],
            error=job["error"],
        )

    async def cancel(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job:
            job["state"] = "failed"
            job["error"] = "Cancelled"

    async def result_path(self, job_id: str) -> Path:
        """For LLM, write result text to a temp file and return path."""
        job = self._jobs.get(job_id)
        if not job or not job.get("result"):
            return Path()

        # Write text result to temp file
        tmp = Path(tempfile.gettempdir()) / f"ollama_result_{job_id}.txt"
        tmp.write_text(job["result"], encoding="utf-8")
        return tmp

    async def result_text(self, job_id: str) -> str:
        """Get the text result directly (preferred for LLM over result_path)."""
        job = self._jobs.get(job_id)
        return job.get("result", "") if job else ""

    async def result_metadata(self, job_id: str) -> dict:
        """What this turn cost, in the units the hub bills.

        Until this existed the LLM runtime was the only serving adapter with
        no `result_metadata`, and the consequence was not a missing statistic.
        `api/jobs._usage_event_for` starts `if not output_metrics: return None`,
        so every chat turn NAL NET served for somebody else completed, returned
        its answer, and was billed nothing -- while the hub still owed the
        worker 80% of its own quote. nal-users spelled out that exact hazard in
        the comment above the `gpu.llm` rates ("revenue below payout is not a
        cheap price, it is an unfunded obligation") for a path that was, at the
        time, reporting no revenue at all.

        Nothing else had to change to switch it on: the rates, the per-request
        minimum, the metric allowlist and the clamps against what the caller
        authorised were all already in place, waiting for a worker to say how
        many tokens it had written.
        """
        job = self._jobs.get(job_id)
        metrics = (job or {}).get("metrics") or {}
        out: dict = {"output_metrics": dict(metrics)} if metrics else {}
        if (job or {}).get("tool_calls"):
            out["tool_calls"] = job["tool_calls"]
        return out

    def installed_tags(self) -> list[str]:
        """The model names Ollama itself will answer to, tags and all."""
        try:
            import httpx

            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                return [m["name"] for m in resp.json().get("models", [])]
        except Exception:  # noqa: BLE001 - a missing list is not a failed job
            pass
        return []

    def resolve_model(self, name: str) -> str:
        """Turn the slug we advertise back into the tag Ollama knows.

        `capabilities()` publishes `qwen3:8b` as `qwen3`, deliberately: the tag
        is a local packaging detail, the hub matches strings, and a phone
        should not have to know which quantisation somebody pulled. But the
        stripped name is not a name Ollama will answer to --

            POST /api/chat {"model": "qwen3"}
            404 {"error": "model 'qwen3' not found"}

        -- so the vocabulary has to be converted back on the way out, and this
        is the only place that can do it. Undoing it at the hub would mean the
        hub knowing about tags; not undoing it at all is what happened.

        An empty list falls through to the same place as an unrecognised
        name, so a probe that could not reach Ollama rewrites nothing -- no
        separate guard, because a guard that cannot change the answer reads
        like protection and is not.

        An unrecognised name is passed through untouched. Ollama's own 404
        names the model that was missing, which is a better error than any
        guess made here, and a caller who wrote out `qwen3:8b` in full meant
        that exact build and gets it.
        """
        tags = self.installed_tags()
        # An exact hit wins over a prefix match, and it has to be tested
        # first: with both `qwen3` and `qwen3:8b` pulled, a loop that only
        # compares stripped names answers a request for the untagged build
        # with whichever tag it happens to reach first.
        if name in tags:
            return name
        for tag in tags:
            if tag.split(":")[0] == name:
                return tag
        return name

    def capabilities(self) -> list[str]:
        """Return list of installed Ollama models."""
        try:
            import httpx
            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                return [m["name"].split(":")[0] for m in models]
        except Exception:
            pass
        return []

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


def is_installed() -> bool:
    """Check if Ollama binary is available."""
    return shutil.which("ollama") is not None


def is_running(base_url: str = DEFAULT_URL) -> bool:
    """Check if Ollama server is running."""
    try:
        import httpx
        resp = httpx.get(f"{base_url}/api/tags", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def get_installed_models(base_url: str = DEFAULT_URL) -> list[str]:
    """Get list of installed Ollama models."""
    try:
        import httpx
        resp = httpx.get(f"{base_url}/api/tags", timeout=5)
        if resp.status_code == 200:
            return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        pass
    return []


def install_ollama() -> bool:
    """Download and install Ollama. Returns True on success."""
    import subprocess

    is_win = os.name == "nt"
    bundled_dir = Path(__file__).resolve().parent.parent / "bundled" / "ollama"

    if is_win:
        # Check for bundled installer first
        bundled_exe = bundled_dir / "OllamaSetup.exe"
        if bundled_exe.exists():
            logger.info("Installing Ollama from bundled installer...")
            subprocess.run([str(bundled_exe), "/SILENT"], check=False)
            return is_installed()

        # Download
        logger.info("Downloading Ollama installer...")
        try:
            import urllib.request
            bundled_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(OLLAMA_URLS["win"], str(bundled_exe))
            subprocess.run([str(bundled_exe), "/SILENT"], check=False)
            return is_installed()
        except Exception as e:
            logger.error("Failed to install Ollama: %s", e)
            return False
    else:
        # Linux/Mac — use install script
        try:
            subprocess.run("curl -fsSL https://ollama.com/install.sh | sh",
                           shell=True, check=True)
            return is_installed()
        except Exception as e:
            logger.error("Failed to install Ollama: %s", e)
            return False


def pull_model(model_name: str) -> bool:
    """Pull a model via Ollama CLI."""
    import subprocess
    try:
        result = subprocess.run(["ollama", "pull", model_name], check=False)
        return result.returncode == 0
    except Exception:
        return False


def start_ollama_server() -> bool:
    """Start Ollama server if not running."""
    if is_running():
        return True

    import subprocess
    try:
        # Start in background
        if os.name == "nt":
            subprocess.Popen(["ollama", "serve"],
                             creationflags=subprocess.CREATE_NO_WINDOW,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["ollama", "serve"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Wait for it to come up
        import time
        for _ in range(15):
            if is_running():
                return True
            time.sleep(1)
    except Exception as e:
        logger.error("Failed to start Ollama: %s", e)
    return False


def create_ollama_runtime() -> RuntimeInfo:
    """Create Ollama runtime info.

    A server that answers is the authority, not a binary on PATH. The adapter
    speaks HTTP and only HTTP: `ollama.exe` is needed to INSTALL Ollama and to
    pull models, and this function does neither. So the probe comes first and
    PATH is consulted only when nothing is listening -- and then only to decide
    whether there is something we could start.

    The order used to be the other way round, and it cost the whole LLM half of
    this worker. The Windows installer adds Ollama to the *user* PATH, which a
    process only picks up if its environment was created afterwards; a console
    left open across the install, a service, or a panel launched from that
    console sees no `ollama` and never asks the port. On 07.09.2026 this
    machine had Ollama answering on 11434 with qwen3 and orpheus loaded, and
    the worker registered `available_models` without either of them and
    `text_models: []` -- which is exactly how the hub says "no machine here can
    hold a conversation". Nothing logged an error: `is_installed()` returned a
    truthful answer to the wrong question.

    It surfaced two services away, as a phone whose chat sat for sixty seconds
    and then said no device had picked up the turn.
    """
    running = is_running()
    installed = running or is_installed()

    adapter = None
    caps = []
    gpu = GPUInfo()

    if running:
        adapter = OllamaAdapter()
        caps = adapter.capabilities()
        gpu = adapter.gpu_info()
    elif installed:
        # Nothing is listening, but the binary is here, so it can be started.
        if start_ollama_server():
            adapter = OllamaAdapter()
            caps = adapter.capabilities()
            gpu = adapter.gpu_info()

    return RuntimeInfo(
        id="ollama",
        name="LLM Chat (Ollama)",
        description="Large language model inference — chat, code, reasoning",
        category="llm",
        installed=installed,
        # The adapter exists only when something answered, so it is the whole
        # condition. `installed` stays in the payload because the panel offers
        # an install button on the strength of it.
        enabled=adapter is not None,
        adapter=adapter,
        capabilities=caps,
        gpu_info=gpu,
    )
