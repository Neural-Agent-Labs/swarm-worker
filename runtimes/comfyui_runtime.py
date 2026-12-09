"""ComfyUI runtime plugin — a second engine behind the same adapter.

This is insurance, not a replacement. Everything the worker generates today
goes through Wan2GP, which is one upstream project with one maintainer and a
licence whose commercialisation clause we are already negotiating around. The
rest of the field standardised on ComfyUI. `RuntimeAdapter` is six methods and
the registry is already pluggable, so a second engine costs about one file —
and buys both bus-factor cover and the models Wan2GP has no handler for.

Three things make this adapter different from the others here, and all three
come from the same fact: **ComfyUI is not ours.**

*We never start it.* Every other runtime in this directory either runs inside
our own service or is launched by us (`ace_step_runtime.start_service`). A
ComfyUI install belongs to the person running it, usually with their own
models, extensions and port. We attach to one that is already running and
leave it alone.

*We do not guess their graph.* ComfyUI has no model-name API — a job is a node
graph. So a capability here is a **workflow template**: an API-format graph
plus a small `nal` block saying which capability it serves, which checkpoints
it needs, and where the prompt and seed go. One template ships (the stock
txt2img graph, which has been stable for as long as ComfyUI has existed) and
the rest are dropped into `comfyui-workflows/` by whoever owns the install,
exported straight out of their own UI with "Save (API format)".

*We check before advertising.* A template whose checkpoint is not in that
install's `/object_info` is not advertised, for the reason
`wan2gp_runtime._installed_aliases` spells out at length: winning a job we
cannot serve costs the client a whole timeout, while declining costs us one
job and leaves it for someone else.

Not verified against a live ComfyUI. The HTTP contract below is covered by
`tests/test_comfyui_runtime.py` against recorded shapes, which is a statement
about our side of the wire and not about theirs.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from runtimes.common import check_service_health, detect_gpu
from runtimes.registry import RuntimeInfo
from worker_agent.runtime_adapter import GPUInfo, JobStatus

logger = logging.getLogger("runtime.comfyui")

ROOT = Path(__file__).resolve().parent.parent

# 8188 is ComfyUI's default. It is also just a port, so `is_installed` asks
# what is listening rather than assuming — see `check_service_health(expect=)`.
DEFAULT_PORT = int(os.environ.get("NAL_COMFYUI_PORT", "8188"))
DEFAULT_URL = os.environ.get("NAL_COMFYUI_URL", f"http://127.0.0.1:{DEFAULT_PORT}")

# Templates the operator supplies, exported from their own ComfyUI with
# "Save (API format)". Theirs is the graph that matches their extensions and
# their checkpoint names; ours could only ever be a guess at both.
USER_WORKFLOW_DIR = Path(os.environ.get("NAL_COMFYUI_WORKFLOWS", str(ROOT / "comfyui-workflows")))
BUNDLED_WORKFLOW_DIR = Path(__file__).resolve().parent / "comfyui_workflows"

OUTPUT_DIR = ROOT / "outputs" / "comfyui"


class WorkflowTemplate:
    """An API-format graph plus what we need to know to drive it.

    The `nal` block is ours and is the whole interface:

        "nal": {
          "capability": "comfy-sd15-t2i",
          "requires":   ["v1-5-pruned-emaonly.safetensors"],
          "inputs": {"prompt": "6.text", "negative": "7.text", "seed": "3.seed",
                     "width": "5.width", "height": "5.height", "steps": "3.steps"}
        }

    Each input is `"<node id>.<input name>"`, which is exactly what the API
    format already calls things, so a template can be written by looking at the
    exported JSON rather than by learning a second vocabulary.
    """

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        meta = data.get("nal") or {}
        self.path = path
        self.capability: str = meta.get("capability") or path.stem
        self.requires: list[str] = list(meta.get("requires") or [])
        self.inputs: dict[str, str] = dict(meta.get("inputs") or {})
        # Tolerate both shapes: a template with the graph under `prompt`, and a
        # raw API-format export with the graph at the top level. The second is
        # what the "Save (API format)" button produces, so it is the one an
        # operator is most likely to drop in untouched.
        self.graph: dict[str, Any] = data.get("prompt") or {
            k: v for k, v in data.items() if k != "nal"
        }

    def render(self, params: dict[str, Any]) -> dict[str, Any]:
        """A copy of the graph with `params` substituted in.

        Unknown parameters are ignored rather than rejected: the hub sends one
        parameter set per job type and a given template will only wire up some
        of it. Silently dropping is right here — a template that does not
        expose `negative` is not an error, it is a template without a negative
        prompt.
        """
        graph = json.loads(json.dumps(self.graph))  # deep copy, JSON in and out
        for name, target in self.inputs.items():
            if name not in params or params[name] is None:
                continue
            node_id, _, field = target.partition(".")
            node = graph.get(node_id)
            if not isinstance(node, dict) or not field:
                logger.warning(
                    "%s: input %r points at %r, which is not a node in this graph",
                    self.path.name, name, target,
                )
                continue
            node.setdefault("inputs", {})[field] = params[name]
        return graph


def _load_templates() -> dict[str, WorkflowTemplate]:
    """Every template, the operator's overriding ours on a name collision.

    Theirs wins deliberately. A bundled template is a guess about someone
    else's install; a template in their own directory is a statement about it.
    """
    found: dict[str, WorkflowTemplate] = {}
    for directory in (BUNDLED_WORKFLOW_DIR, USER_WORKFLOW_DIR):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("ignoring unreadable workflow %s: %s", path.name, exc)
                continue
            if not isinstance(data, dict):
                logger.warning("ignoring workflow %s: not a JSON object", path.name)
                continue
            template = WorkflowTemplate(path, data)
            if not template.graph:
                logger.warning("ignoring workflow %s: no graph in it", path.name)
                continue
            found[template.capability] = template
    return found


class ComfyUIAdapter:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 30.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._gpu_cache: GPUInfo | None = None
        self._templates = _load_templates()
        # ComfyUI keys its websocket progress by client_id. We poll instead, but
        # sending a stable one keeps this worker's jobs distinguishable in the
        # queue of an install that is also being used by a human.
        self._client_id = str(uuid.uuid4())

    # ------------------------------------------------------------- submitting

    async def submit(self, job_type: str, params: dict) -> str:
        import httpx

        template = self._templates.get(job_type)
        if template is None:
            raise ValueError(
                f"no ComfyUI workflow for {job_type!r}; "
                f"have {sorted(self._templates) or 'none'}"
            )
        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as client:
            response = await client.post(
                "/prompt",
                json={"prompt": template.render(params), "client_id": self._client_id},
            )
            response.raise_for_status()
            body = response.json()
        prompt_id = body.get("prompt_id")
        if not prompt_id:
            # ComfyUI answers 200 with `node_errors` when a graph is structurally
            # valid JSON but not a runnable graph — a missing checkpoint, an
            # extension that is not installed. Reported as a failure to submit,
            # because that is what it is.
            raise RuntimeError(f"ComfyUI rejected the workflow: {body.get('node_errors') or body}")
        return str(prompt_id)

    # --------------------------------------------------------------- watching

    async def status(self, job_id: str) -> JobStatus:
        """Where a prompt is, from the two places ComfyUI will say.

        History is checked first and the queue second, because the opposite
        order has a race: a prompt that finishes between the two calls is in
        neither, and would read as "vanished".
        """
        import httpx

        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as client:
            history = await client.get(f"/history/{job_id}")
            if history.status_code == 200:
                entry = (history.json() or {}).get(job_id)
                if entry:
                    return self._status_from_history(entry)

            queued = await client.get("/queue")
            if queued.status_code == 200:
                body = queued.json() or {}
                if _in_queue(body.get("queue_running"), job_id):
                    return JobStatus(state="running", progress=0.5)
                if _in_queue(body.get("queue_pending"), job_id):
                    return JobStatus(state="pending")

        # Not finished, not queued. An interrupt takes a prompt out of the queue
        # without writing history, so this is where a cancelled job lands too.
        return JobStatus(
            state="failed",
            error="ComfyUI has no record of this prompt — it was interrupted, or the server restarted",
        )

    @staticmethod
    def _status_from_history(entry: dict[str, Any]) -> JobStatus:
        status = entry.get("status") or {}
        if status.get("status_str") == "error" or status.get("completed") is False:
            return JobStatus(state="failed", error=_first_error(status))
        if entry.get("outputs"):
            return JobStatus(state="completed", progress=1.0)
        # In history with no outputs and no error: it ran and produced nothing.
        # A job that returns no file is a failed job from the hub's side, so
        # saying "completed" here would hand back an empty result.
        return JobStatus(state="failed", error="the workflow finished but produced no output")

    async def cancel(self, job_id: str) -> None:
        """Both halves, because ComfyUI has two.

        `/interrupt` stops whatever is *running* and takes no id — it cannot
        target a queued prompt, and it would happily kill someone else's job if
        ours is not the one running. So the queued case is handled by removing
        it from the queue, and `/interrupt` is used only when ours is the
        prompt actually executing.
        """
        import httpx

        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as client:
            await client.post("/queue", json={"delete": [job_id]})
            queued = await client.get("/queue")
            if queued.status_code == 200 and _in_queue((queued.json() or {}).get("queue_running"), job_id):
                await client.post("/interrupt")

    # ----------------------------------------------------------- the artefact

    async def result_path(self, job_id: str) -> Path:
        """Fetch the output and return a local path.

        Unlike every other runtime here, the file is not already on this disk:
        ComfyUI writes into its own output directory, which may be another
        drive and, for a remote install, another machine. `/view` is the only
        thing guaranteed to reach it.
        """
        import httpx

        async with httpx.AsyncClient(base_url=self._base, timeout=self._timeout) as client:
            history = await client.get(f"/history/{job_id}")
            history.raise_for_status()
            entry = (history.json() or {}).get(job_id) or {}
            reference = _first_output(entry.get("outputs") or {})
            if reference is None:
                raise RuntimeError(f"ComfyUI recorded no output file for prompt {job_id}")

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            target = OUTPUT_DIR / f"{job_id}_{reference['filename']}"
            downloaded = await client.get("/view", params=reference)
            downloaded.raise_for_status()
            target.write_bytes(downloaded.content)
        return target

    # ------------------------------------------------------------ advertising

    def capabilities(self) -> list[str]:
        """Templates this install can actually run.

        Gated on the checkpoints ComfyUI reports, for the reason
        `wan2gp_runtime._installed_aliases` gives: advertising something we
        cannot serve costs the client an entire job timeout, and declining
        costs us one job that another worker picks up.

        When the install cannot be asked at all, nothing is advertised. That is
        the opposite of the choice `_installed_aliases` makes for Wan2GP, and
        deliberately: there, "cannot introspect" means our own engine on our own
        disk and dropping off the network would be worse. Here it means a
        third-party server we do not manage is not answering, and there is no
        reason to believe it will run our graph.
        """
        available = _available_checkpoints(self._base, self._timeout)
        if available is None:
            logger.warning("could not read ComfyUI's model list — advertising nothing")
            return []

        caps: list[str] = []
        for capability, template in sorted(self._templates.items()):
            missing = [name for name in template.requires if name not in available]
            if missing:
                logger.info(
                    "not advertising %s: this ComfyUI has no %s",
                    capability, ", ".join(missing),
                )
                continue
            caps.append(capability)
        return caps

    def gpu_info(self) -> GPUInfo:
        if self._gpu_cache:
            return self._gpu_cache
        self._gpu_cache = detect_gpu()
        return self._gpu_cache


# --------------------------------------------------------------------- helpers


def _in_queue(entries: Any, job_id: str) -> bool:
    """ComfyUI's queue entries are positional arrays: `[number, prompt_id, ...]`."""
    for entry in entries or ():
        if isinstance(entry, (list, tuple)) and len(entry) > 1 and entry[1] == job_id:
            return True
    return False


def _first_error(status: dict[str, Any]) -> str:
    """The first real message out of ComfyUI's `[type, payload]` message list."""
    for message in status.get("messages") or ():
        if isinstance(message, (list, tuple)) and len(message) > 1 and isinstance(message[1], dict):
            detail = message[1]
            text = detail.get("exception_message") or detail.get("error")
            if text:
                return str(text)
    return str(status.get("status_str") or "the workflow failed")


def _first_output(outputs: dict[str, Any]) -> dict[str, str] | None:
    """The first saved file across every output node, as `/view` parameters.

    Node ids are strings and sorting them lexically would put "10" before "2",
    so the order is whatever the graph produced. Templates are expected to save
    once; a graph that saves twice gets its first file and a note in the log.
    """
    found: list[dict[str, str]] = []
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for key in ("images", "gifs", "videos", "audio"):
            for item in node_output.get(key) or ():
                if isinstance(item, dict) and item.get("filename"):
                    found.append(
                        {
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
                    )
    if not found:
        return None
    if len(found) > 1:
        logger.info("workflow saved %d files; returning %s", len(found), found[0]["filename"])
    return found[0]


def _available_checkpoints(base_url: str, timeout: float) -> set[str] | None:
    """Checkpoint filenames this ComfyUI can load, or None if it will not say.

    `/object_info/<node>` describes a node's inputs, and for a loader the first
    element of the checkpoint input is the list of files it found. That is
    ComfyUI's own answer about its own disk, which is the only trustworthy one
    — the models may be anywhere, including on another machine.
    """
    import urllib.request

    try:
        with urllib.request.urlopen(
            f"{base_url}/object_info/CheckpointLoaderSimple", timeout=timeout
        ) as response:
            info = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - any failure here means "cannot say"
        return None

    try:
        options = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
    except (KeyError, IndexError, TypeError):
        return None
    return {str(name) for name in options} if isinstance(options, list) else None


def is_installed(port: int = DEFAULT_PORT) -> bool:
    """Whether a ComfyUI is answering — not whether one is on this disk.

    There is no install to find. ComfyUI may be a directory anywhere, a
    portable build, a container, or another machine entirely, so the only
    honest question is whether one is reachable and identifies itself.
    `check_service_health(expect=)` is what keeps a different service on 8188
    from being mistaken for one, which is the failure mode that cost the 3D
    runtime a fleet's worth of reputation.
    """
    return check_service_health(port, path="/system_stats", expect="devices")


def create_comfyui_runtime() -> RuntimeInfo:
    installed = is_installed()
    adapter = ComfyUIAdapter() if installed else None
    return RuntimeInfo(
        id="comfyui",
        name="ComfyUI (attached)",
        description=(
            "Runs jobs on a ComfyUI you already have. Workflows exported from "
            "your own ComfyUI with 'Save (API format)' go in comfyui-workflows/."
        ),
        category="inference",
        installed=installed,
        # Same thing twice, and not redundantly: for every other runtime
        # `installed` is a disk and `enabled` is a running service. Here they
        # are the same question, because a ComfyUI that is not running is a
        # ComfyUI we cannot see at all.
        enabled=installed,
        adapter=adapter,
        capabilities=adapter.capabilities() if adapter else [],
        gpu_info=adapter.gpu_info() if adapter else GPUInfo(),
    )
