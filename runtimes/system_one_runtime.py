"""Typed decisions (`gpu.decide`), served by a local `/v1/systemone` server.

The hub's `decide` jobs carry `{"model", "state", "questions"}` in the public
System One request shape. Any server that speaks that shape can sit behind this
runtime -- our own head server, or kev (Apache-2.0), which serves one checkpoint
on `POST /v1/systemone` and `GET /v1/models`. The worker adds nothing to the
decision itself; it only forwards the request and hands back what the hub reads.

Four things shape this file:

* **The slug we publish is the operator's, never the server's.** kev answers
  `/v1/models` with `kev-latest` and `jev-latest` -- the second is a
  third-party model name and must never appear on our network. So the name
  this worker advertises comes from `NAL_NET_SYSTEM_ONE_MODELS`, or from a
  server that already calls its model `nal-s1-*`. A server that names only
  something else is running, and serves nothing here. The request forwarded to
  it names whatever IT reported, because kev refuses names it does not know.
* **The worker's word is only probabilities and a token count.** The hub
  derives the chosen option, the expected score, confidence and the legend
  itself (`nal-net services/system_one.py`), and counts the `decision` unit
  from the questions it can see. So `result_text` is reduced to
  `{"answers": {id: {"noul": p} | {"probabilities": {...}}}}` -- a server that
  also sends its own `choice` or `confidence` does not get to have them relayed
  as if they were ours.
* **Compute finishes inside the request, not on a poll.** A decision is tens
  of milliseconds; the agent's progress cycle is two seconds. `submit()`
  therefore awaits the answer before returning, so the first `status()` call
  already sees a terminal state.
* **`token_in` absent is not zero.** A server that did not report
  `usage.input_tokens` gets no `output_metrics` at all, and the hub then bills
  the decisions alone and logs it -- the same rule as every other metric here.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from runtimes.common import detect_gpu
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.system_one")

URL_ENV = "NAL_NET_SYSTEM_ONE_URL"
MODELS_ENV = "NAL_NET_SYSTEM_ONE_MODELS"
KEY_ENV = "NAL_NET_SYSTEM_ONE_KEY"

#: kev's own default port.
DEFAULT_URL = "http://127.0.0.1:8008"

#: The family prefix a server may use to name its model itself.
SLUG_PREFIX = "nal-s1-"

#: A decision is milliseconds of prefill; a long state on a cold card is
#: seconds. Past this the hub's own wait (30 s by default) has already gone.
_TIMEOUT_S = 60.0

_NOUL, _CHOICE, _SCORE = "noul", "choice", "score"


def base_url() -> str:
    return (os.environ.get(URL_ENV, "").strip() or DEFAULT_URL).rstrip("/")


def _headers() -> dict[str, str]:
    key = os.environ.get(KEY_ENV, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _overridden_models() -> list[str]:
    raw = os.environ.get(MODELS_ENV, "")
    return [s.strip().lower() for s in raw.split(",") if s.strip()]


def served_names(url: str | None = None) -> list[str] | None:
    """The model names the local server answers to, or None if it did not answer.

    None and `[]` are different on purpose: None is "could not ask" (the
    liveness probe), `[]` is "asked, and it holds nothing".
    """
    try:
        import httpx

        resp = httpx.get(f"{url or base_url()}/v1/models", headers=_headers(), timeout=3)
        if resp.status_code != 200:
            return None
        models = resp.json().get("models")
        if not isinstance(models, list):
            return None
        return [m["name"] for m in models if isinstance(m, dict) and isinstance(m.get("name"), str)]
    except Exception:  # noqa: BLE001 - unreachable is not enabled, and not an error
        return None


def is_running(url: str | None = None) -> bool:
    """The live probe, and the same callable `liveness` re-asks on a timer."""
    names = served_names(url)
    return bool(names)


def published_slugs(names: list[str]) -> list[str]:
    """What this worker advertises, given what the server said it serves.

    The operator's list wins outright. Otherwise only names already in our
    family are published, and a `-latest` alias never is: the hub resolves its
    own alias, and a worker advertising one would win every job for whatever
    the hub decides "latest" means next month.
    """
    override = _overridden_models()
    if override:
        return [s for s in override if s.startswith(SLUG_PREFIX)]
    return sorted(
        {n.lower() for n in names if n.lower().startswith(SLUG_PREFIX) and not n.lower().endswith("-latest")}
    )


def _local_model(names: list[str], slug: str) -> str:
    """The name to put in the forwarded request: the slug when the server knows
    it, else the first name it reported (a single-checkpoint server)."""
    lowered = {n.lower(): n for n in names}
    return lowered.get(slug, names[0] if names else slug)


def reduce_answers(body: object, questions: dict) -> dict:
    """Keep only what the hub reads, per question type. Raises ValueError.

    Checked for shape only; whether the numbers are probabilities, sum to one
    and name exactly the options asked is the HUB's check, made against the
    questions it stored, and repeating it here would be a second spelling of
    one predicate.
    """
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        raise ValueError("the server's response has no 'answers' object")
    answers = body["answers"]
    out: dict[str, dict] = {}
    for qid, question in questions.items():
        answer = answers.get(qid)
        if not isinstance(answer, dict):
            raise ValueError(f"the server returned no answer for {qid!r}")
        qtype = question.get("type") if isinstance(question, dict) else None
        if qtype == _NOUL:
            out[qid] = {"noul": answer.get("noul")}
        elif qtype in (_CHOICE, _SCORE):
            out[qid] = {"probabilities": answer.get("probabilities")}
        else:
            raise ValueError(f"question {qid!r} has an unknown type {qtype!r}")
    return {"answers": out}


def token_metrics(body: object) -> dict:
    """`token_in` from `usage.input_tokens`, or nothing. Never a zero we made up."""
    usage = body.get("usage") if isinstance(body, dict) else None
    value = usage.get("input_tokens") if isinstance(usage, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return {}
    return {"token_in": value}


class SystemOneAdapter:
    def __init__(self, url: str, names: list[str]):
        self._url = url
        self._names = names
        self._jobs: dict[str, dict] = {}
        self._gpu_cache: GPUInfo | None = None

    async def submit(self, job_type: str, params: dict) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = {"state": "running", "progress": 0.0, "result": None, "error": None, "metrics": {}}
        # Awaited, not a background task: see the module docstring.
        await self._process(job_id, job_type, params)
        return job_id

    async def _process(self, job_id: str, job_type: str, params: dict) -> None:
        import httpx

        job = self._jobs[job_id]
        questions = params.get("questions")
        if not isinstance(questions, dict) or not questions:
            job.update(state="failed", error="a decide job needs a non-empty 'questions' object")
            return
        slug = str(params.get("model") or job_type)
        body = {"model": _local_model(self._names, slug), "state": params.get("state"), "questions": questions}
        try:
            async with httpx.AsyncClient(base_url=self._url, timeout=_TIMEOUT_S) as client:
                resp = await client.post("/v1/systemone", json=body, headers=_headers())
                resp.raise_for_status()
                data = resp.json()
            reduced = reduce_answers(data, questions)
            metrics = token_metrics(data)
            if not metrics:
                logger.warning("decide job %s: the server reported no input_tokens", job_id)
            job.update(state="completed", progress=1.0, result=json.dumps(reduced), metrics=metrics)
        except Exception as exc:  # noqa: BLE001 - a failed job is a state, not a crash
            job.update(state="failed", error=str(exc)[:400])
            logger.error("decide job %s failed: %s", job_id, exc)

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
        job = self._jobs.get(job_id) or {}
        return job.get("result") or ""

    async def result_path(self, job_id: str) -> Path:
        text = await self.result_text(job_id)
        if not text:
            raise FileNotFoundError(f"No result for job {job_id}")
        out = Path(tempfile.gettempdir()) / f"nal-decide-{job_id}.json"
        out.write_text(text, encoding="utf-8")
        return out

    async def result_metadata(self, job_id: str) -> dict:
        metrics = (self._jobs.get(job_id) or {}).get("metrics") or {}
        return {"output_metrics": dict(metrics)} if metrics else {}

    def capabilities(self) -> list[str]:
        return published_slugs(self._names)

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache is None:
            self._gpu_cache = detect_gpu()
        return self._gpu_cache


def create_system_one_runtime() -> RuntimeInfo:
    url = base_url()
    names = served_names(url) or []
    caps = published_slugs(names) if names else []
    if names and not caps:
        logger.info(
            "a /v1/systemone server answers at %s as %s, but none of that is a %s* slug; "
            "set %s to advertise it", url, names, SLUG_PREFIX, MODELS_ENV,
        )
    adapter = SystemOneAdapter(url, names) if caps else None
    return RuntimeInfo(
        id="system_one",
        name="Typed decisions (System One)",
        description="Typed yes/no, choice and score answers from one prefill pass",
        # Not "llm": that category feeds `text_models`, the list a phone picks
        # a chat model from, and a decision head cannot hold a conversation.
        category="decide",
        installed=bool(names),
        enabled=bool(adapter),
        adapter=adapter,
        capabilities=caps,
        gpu_info=adapter.gpu_info() if adapter else GPUInfo(),
        health=lambda: is_running(url),
    )
