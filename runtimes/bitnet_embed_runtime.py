"""Text embeddings on the CPU, via BitNet's ternary encoder.

`microsoft/bitnet-embedding-0.6b` is a 1.58-bit ({-1,0,+1}) embedding model:
408 MiB on disk, 1024 dimensions, a 32k context, MIT licence, and 67.60 on
MMTEB eng v2 against 67.95 for its own FP16 teacher -- 0.35 behind at 2.28x the
CPU throughput. Trained at that precision from scratch, not quantised after.

Why it belongs in a GPU worker at all: it runs on the **CPU**. Chunk embedding
for RAG is the one useful job that does not queue behind video generation and
does not take a byte of VRAM from it, so a worker can earn from it in the gaps
without making a single paying job slower. That is also the constraint this
module is built around -- see `_threads()`.

Three things are deliberately not hidden:

* It needs `llama-embedding` from **bitnet.cpp** (Microsoft's llama.cpp fork),
  because the `i2_s` ternary kernels are not in mainline llama.cpp. That is a
  C++ build, not a pip install. This runtime therefore enables itself only when
  it can find both the binary and the weights, exactly as the Ollama runtime
  does with an Ollama the user installed themselves.
* The prefix in `_ROLE_PREFIX` is not cosmetic -- see the comment there.
* nal-net has no billing operation for embeddings. As with `llm`, a job routed
  here today pays the worker and charges the customer nothing. That needs a
  nal-users catalog migration, and it is a pricing decision rather than a bug
  to fix here. Do not put this in a paid pool before that exists.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("worker-agent.bitnet")

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "Wan2GP"

MODEL_ALIAS = "bitnet-embed-0.6b"
DIMENSIONS = 1024

# Where `model_manager.py` puts it, from the `bitnet_embed` manifest group.
DEFAULT_MODEL = ENGINE_DIR / "ckpts" / "bitnet" / "bitnet-embeddings-0.6b-bf16-i2_s.gguf"

# A single embedding is milliseconds; a chunking job is thousands of them.
_TIMEOUT_S = 300

# This is an E5-family model (the card cites the multilingual-E5 report and its
# own inference example embeds `"query: What is BitNet?"`). E5 models are
# trained with an asymmetric prefix: the thing being searched *for* and the
# thing being searched *through* are marked differently, and the two vector
# spaces only line up when both sides are marked correctly.
#
# Getting this wrong is silent. Vectors still come back, still have 1024
# dimensions, still normalise -- retrieval just quietly gets worse, and the
# only symptom is mediocre results nobody can attribute. So the role is part of
# the job, and callers that manage their own prefixes say `none`.
_ROLE_PREFIX = {"query": "query: ", "passage": "passage: ", "none": ""}
# Indexing documents is what this is for, so that is the default.
_DEFAULT_ROLE = "passage"


def binary_path() -> Path | None:
    """`llama-embedding` from bitnet.cpp, or None.

    Looked up in the order an operator would expect to be able to override:
    an explicit path, then one bundled beside the package, then PATH.
    """
    override = os.environ.get("NAL_BITNET_BIN", "").strip()
    if override:
        p = Path(override)
        return p if p.is_file() else None

    name = "llama-embedding.exe" if os.name == "nt" else "llama-embedding"
    bundled = ROOT / "bin" / name
    if bundled.is_file():
        return bundled

    found = shutil.which(name)
    return Path(found) if found else None


def model_path() -> Path | None:
    override = os.environ.get("NAL_BITNET_MODEL", "").strip()
    p = Path(override) if override else DEFAULT_MODEL
    return p if p.is_file() else None


def _threads() -> int:
    """How many cores to give it. Deliberately not all of them.

    The reason this runtime is worth having is that it does not slow down the
    jobs that actually pay. Saturating every core would trade a GPU job's
    dataloader and its encode step for embedding throughput nobody asked to
    prioritise, so the default is half the machine, and an operator who knows
    better can say so with NAL_BITNET_THREADS.
    """
    override = os.environ.get("NAL_BITNET_THREADS", "").strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    return max(1, (os.cpu_count() or 2) // 2)


def _texts(params: dict) -> list[str]:
    """The chunks to embed, from either spelling.

    `input` is what an OpenAI-shaped caller sends and accepts a string or a
    list; `texts` is the plainer name. Both are normalised to a list here so
    nothing downstream has to ask again.
    """
    raw = params.get("input", params.get("texts", params.get("text")))
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    return [str(x) for x in raw]


def _prepare(chunks: list[str], role: str) -> list[str]:
    """One prompt per line, prefixed for its role.

    Newlines are flattened because `llama-embedding -f` splits the file on
    them: a chunk containing one would silently become two embeddings and
    misalign every vector after it.
    """
    prefix = _ROLE_PREFIX[role]
    out = []
    for chunk in chunks:
        flat = " ".join(chunk.split())
        # Don't double-prefix a caller who already did it themselves.
        out.append(flat if flat.startswith(prefix) and prefix else prefix + flat)
    return out


def _parse(stdout: str) -> list[list[float]]:
    """Vectors out of `--embd-output-format array`.

    The binary logs to stderr and prints the array to stdout, but surviving a
    stray line on stdout is cheap: find where the JSON starts rather than
    assuming the whole stream is it.
    """
    text = stdout.strip()
    start = text.find("[")
    if start < 0:
        raise ValueError(f"no embedding array in output: {text[:200]!r}")
    data = json.loads(text[start:])
    if data and isinstance(data[0], (int, float)):
        data = [data]          # a single prompt prints one flat vector
    return [[float(x) for x in row] for row in data]


class BitNetEmbedAdapter:
    """Runs `llama-embedding` once per job and holds the vectors in memory."""

    def __init__(self, binary: Path, model: Path):
        self._binary = binary
        self._model = model
        self._jobs: dict[str, dict] = {}

    async def submit(self, job_type: str, params: dict) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = {"state": "running", "progress": 0.0, "result": None, "error": None}
        asyncio.create_task(self._process(job_id, params))
        return job_id

    async def _process(self, job_id: str, params: dict) -> None:
        job = self._jobs[job_id]
        chunks = _texts(params)
        if not chunks:
            job.update(state="failed", error="no text to embed")
            return
        if any(not c.strip() for c in chunks):
            # llama-embedding refuses an empty prompt line. Saying which chunk
            # beats relaying its complaint about a temp file the caller has
            # never heard of.
            blank = [i for i, c in enumerate(chunks) if not c.strip()]
            job.update(state="failed", error=f"chunks {blank[:5]} are empty")
            return

        role = str(params.get("role") or _DEFAULT_ROLE).lower()
        if role not in _ROLE_PREFIX:
            job.update(state="failed", error=f"role must be one of {sorted(_ROLE_PREFIX)}")
            return

        # Through a file, not `-p`: a chunking job's text is arbitrary and would
        # otherwise have to survive an argv round trip, and the binary reads one
        # prompt per line from `-f` anyway.
        handle, tmp = tempfile.mkstemp(suffix=".txt", prefix="nal-embed-")
        os.close(handle)
        tmp_path = Path(tmp)
        try:
            prompts = _prepare(chunks, role)
            tmp_path.write_text("\n".join(prompts), encoding="utf-8")
            argv = [
                str(self._binary),
                "-m", str(self._model),
                "-f", str(tmp_path),
                "--embd-normalize", "2",          # L2, what the model card specifies
                "--embd-output-format", "array",
                "-t", str(_threads()),
            ]
            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT_S)
            except asyncio.TimeoutError:
                proc.kill()
                job.update(state="failed", error=f"timed out after {_TIMEOUT_S}s")
                return

            if proc.returncode != 0:
                job.update(state="failed", error=(err or b"").decode("utf-8", "replace")[-400:])
                return

            vectors = _parse((out or b"").decode("utf-8", "replace"))
            if len(vectors) != len(prompts):
                # Returning fewer vectors than chunks would misalign every entry
                # after the gap, and a vector index gives no sign of it.
                job.update(
                    state="failed",
                    error=f"asked for {len(prompts)} embeddings, got {len(vectors)}",
                )
                return
            job.update(state="completed", progress=1.0, result=vectors, role=role)
        except Exception as exc:  # noqa: BLE001 - surfaced as a failed job
            job.update(state="failed", error=str(exc)[:400])
        finally:
            tmp_path.unlink(missing_ok=True)

    async def status(self, job_id: str) -> JobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            return JobStatus(state="failed", error="unknown job")
        return JobStatus(state=job["state"], progress=job["progress"], error=job["error"])

    async def cancel(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job and job["state"] == "running":
            job.update(state="failed", error="cancelled")

    async def result_text(self, job_id: str) -> str:
        """The vectors as JSON. `result_text` rather than a file because that is
        the field nal-net already carries for text results -- and, since the
        encryption work, the one it stores encrypted at rest.

        `role` is echoed back because a stored vector is only comparable with
        others embedded the same way, and by retrieval time nobody remembers.
        """
        job = self._jobs.get(job_id) or {}
        return json.dumps({
            "model": MODEL_ALIAS,
            "dimensions": DIMENSIONS,
            "role": job.get("role", _DEFAULT_ROLE),
            "embeddings": job.get("result") or [],
        })

    async def result_path(self, job_id: str) -> Path:
        out = Path(tempfile.gettempdir()) / f"nal-embed-{job_id}.json"
        out.write_text(await self.result_text(job_id), encoding="utf-8")
        return out

    def capabilities(self) -> list[str]:
        return [MODEL_ALIAS]

    def gpu_info(self) -> GPUInfo:
        """Empty on purpose. This runtime touches no GPU, and claiming one would
        let it answer `registry.first_gpu_info()` with a card it never uses."""
        return GPUInfo()


def create_bitnet_embed_runtime() -> RuntimeInfo:
    binary, model = binary_path(), model_path()
    ready = bool(binary and model)
    if binary and not model:
        logger.info(
            "bitnet.cpp is installed but %s is not on disk — not advertising embeddings",
            DEFAULT_MODEL.name,
        )
    return RuntimeInfo(
        id="bitnet_embed",
        name="Text Embeddings (BitNet, CPU)",
        description="1.58-bit multilingual embeddings for chunking and retrieval — CPU only",
        category="embedding",
        installed=bool(binary),
        enabled=ready,
        adapter=BitNetEmbedAdapter(binary, model) if ready else None,
        capabilities=[MODEL_ALIAS] if ready else [],
        gpu_info=GPUInfo(),
    )
