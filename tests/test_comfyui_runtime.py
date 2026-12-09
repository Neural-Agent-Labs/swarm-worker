"""Driving someone else's engine through our own six-method adapter.

The worker has had exactly one way to generate anything: Wan2GP. One upstream
project, one maintainer, and a licence whose commercialisation clause we are
already working around. `RuntimeAdapter` is six methods and the registry is
already pluggable, so a second engine is about one file — and the rest of the
field standardised on ComfyUI.

What is asserted here is **our half of the wire**: that a template renders into
the graph we meant, that the two places ComfyUI reports progress are read in an
order with no race in it, that a cancel reaches the right one of its two
mechanisms, and that nothing is advertised which that install cannot run.

What is *not* asserted is that a real ComfyUI behaves as recorded below. There
is no ComfyUI in this checkout or on CI. These shapes come from its documented
HTTP API; a live install is the only thing that can confirm them, and until one
does, this adapter is unproven in exactly that way and the module says so.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from runtimes import comfyui_runtime as cr

BASE = "http://comfy.test"


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(cr, "OUTPUT_DIR", tmp_path / "out")
    return cr.ComfyUIAdapter(base_url=BASE, timeout=5.0)


# --------------------------------------------------------------- the template


def test_the_bundled_template_is_a_runnable_graph():
    """Every node reference in it has to resolve, or the first real job is the
    thing that finds out."""
    templates = cr._load_templates()
    template = templates["comfy-sd-t2i"]

    node_ids = set(template.graph)
    for node_id, node in template.graph.items():
        assert "class_type" in node, f"node {node_id} has no class_type"
        for name, value in (node.get("inputs") or {}).items():
            # A link is `[node_id, output_index]`; anything else is a literal.
            if isinstance(value, list) and value and isinstance(value[0], str):
                assert value[0] in node_ids, (
                    f"node {node_id}.{name} links to {value[0]}, which is not in the graph"
                )


def test_every_declared_input_points_at_a_real_field():
    """The `nal.inputs` block is the whole interface between the hub's
    parameters and someone's graph. A typo in it fails silently — the job runs,
    and ignores the prompt."""
    template = cr._load_templates()["comfy-sd-t2i"]
    for name, target in template.inputs.items():
        node_id, _, field = target.partition(".")
        assert node_id in template.graph, f"input {name} points at missing node {node_id}"
        assert field in template.graph[node_id]["inputs"], (
            f"input {name} points at {node_id}.{field}, which that node does not take"
        )


def test_rendering_substitutes_only_what_was_given(tmp_path):
    template = cr.WorkflowTemplate(
        tmp_path / "t.json",
        {
            "nal": {"capability": "x", "inputs": {"prompt": "6.text", "seed": "3.seed"}},
            "prompt": {
                "3": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 20}},
                "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "old"}},
            },
        },
    )
    graph = template.render({"prompt": "a cat", "seed": 7})

    assert graph["6"]["inputs"]["text"] == "a cat"
    assert graph["3"]["inputs"]["seed"] == 7
    assert graph["3"]["inputs"]["steps"] == 20, "untouched fields keep the template's value"


def test_rendering_does_not_mutate_the_template():
    """The adapter is long-lived and templates are loaded once. A render that
    wrote through would leak one job's prompt into the next."""
    template = cr._load_templates()["comfy-sd-t2i"]
    before = json.dumps(template.graph, sort_keys=True)
    template.render({"prompt": "something", "seed": 999})
    assert json.dumps(template.graph, sort_keys=True) == before


def test_an_unknown_parameter_is_ignored_not_rejected(tmp_path):
    """The hub sends one parameter set per job type; a template wires up some
    of it. A template with no negative prompt is not an error."""
    template = cr.WorkflowTemplate(
        tmp_path / "t.json",
        {"nal": {"inputs": {"prompt": "1.text"}}, "prompt": {"1": {"class_type": "N", "inputs": {}}}},
    )
    graph = template.render({"prompt": "hi", "negative": "no", "nonsense": 1})
    assert graph["1"]["inputs"] == {"text": "hi"}


def test_a_raw_api_format_export_loads_without_editing(tmp_path):
    """"Save (API format)" produces the bare graph. Requiring an operator to
    wrap it before it works is a step they will get wrong."""
    raw = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}}}
    template = cr.WorkflowTemplate(tmp_path / "raw.json", raw)
    assert template.graph == raw
    assert template.capability == "raw"


def test_an_operator_template_overrides_a_bundled_one(monkeypatch, tmp_path):
    """Ours is a guess about their install; theirs is a statement about it."""
    monkeypatch.setattr(cr, "USER_WORKFLOW_DIR", tmp_path)
    (tmp_path / "mine.json").write_text(
        json.dumps(
            {
                "nal": {"capability": "comfy-sd-t2i", "requires": ["theirs.safetensors"]},
                "prompt": {"1": {"class_type": "X", "inputs": {}}},
            }
        ),
        encoding="utf-8",
    )
    templates = cr._load_templates()
    assert templates["comfy-sd-t2i"].requires == ["theirs.safetensors"]


def test_an_unreadable_template_does_not_take_the_others_down(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(cr, "USER_WORKFLOW_DIR", tmp_path)
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert "comfy-sd-t2i" in cr._load_templates()


# ------------------------------------------------------------------ submitting


@respx.mock
def test_submit_sends_the_rendered_graph_and_returns_the_prompt_id(adapter):
    route = respx.post(f"{BASE}/prompt").mock(
        return_value=httpx.Response(200, json={"prompt_id": "abc-123"})
    )
    import asyncio

    got = asyncio.run(adapter.submit("comfy-sd-t2i", {"prompt": "a fox", "seed": 5}))

    assert got == "abc-123"
    sent = json.loads(route.calls[0].request.content)
    assert sent["prompt"]["6"]["inputs"]["text"] == "a fox"
    assert sent["prompt"]["3"]["inputs"]["seed"] == 5
    assert sent["client_id"], "ComfyUI keys progress by client_id"


@respx.mock
def test_a_graph_comfyui_will_not_run_is_a_failure_to_submit(adapter):
    """ComfyUI answers 200 with `node_errors` for a graph that is valid JSON
    and not runnable — a missing checkpoint, an extension that is not there.
    Reading that as success would hand back a prompt id that never existed."""
    respx.post(f"{BASE}/prompt").mock(
        return_value=httpx.Response(200, json={"node_errors": {"4": "no such checkpoint"}})
    )
    import asyncio

    with pytest.raises(RuntimeError, match="no such checkpoint"):
        asyncio.run(adapter.submit("comfy-sd-t2i", {"prompt": "x"}))


def test_submitting_an_unknown_capability_says_what_it_has(adapter):
    import asyncio

    with pytest.raises(ValueError, match="comfy-sd-t2i"):
        asyncio.run(adapter.submit("not-a-workflow", {}))


# -------------------------------------------------------------------- status


def _status(adapter, *, history=None, queue=None):
    import asyncio

    respx.get(f"{BASE}/history/p1").mock(
        return_value=httpx.Response(200, json=history if history is not None else {})
    )
    respx.get(f"{BASE}/queue").mock(
        return_value=httpx.Response(200, json=queue if queue is not None else {})
    )
    return asyncio.run(adapter.status("p1"))


@respx.mock
def test_a_finished_prompt_reads_completed(adapter):
    state = _status(adapter, history={"p1": {"outputs": {"9": {"images": [{"filename": "a.png"}]}}}})
    assert state.state == "completed" and state.is_done


@respx.mock
def test_a_queued_prompt_reads_pending_and_a_running_one_running(adapter):
    assert _status(adapter, queue={"queue_pending": [[1, "p1"]]}).state == "pending"
    assert _status(adapter, queue={"queue_running": [[1, "p1"]]}).state == "running"


@respx.mock
def test_history_is_consulted_before_the_queue(adapter):
    """The opposite order has a race: a prompt that finishes between the two
    calls is in neither, and would read as vanished."""
    state = _status(
        adapter,
        history={"p1": {"outputs": {"9": {"images": [{"filename": "a.png"}]}}}},
        queue={"queue_running": [[1, "p1"]]},
    )
    assert state.state == "completed"


@respx.mock
def test_an_errored_prompt_carries_comfyuis_own_message(adapter):
    state = _status(
        adapter,
        history={
            "p1": {
                "status": {
                    "status_str": "error",
                    "messages": [["execution_error", {"exception_message": "OOM on node 3"}]],
                },
                "outputs": {},
            }
        },
    )
    assert state.state == "failed"
    assert "OOM on node 3" in state.error


@respx.mock
def test_a_prompt_that_produced_nothing_is_a_failure(adapter):
    """A job that returns no file is a failed job from the hub's side. Calling
    it completed hands back an empty result."""
    state = _status(adapter, history={"p1": {"outputs": {}}})
    assert state.state == "failed"


@respx.mock
def test_a_prompt_in_neither_place_is_a_failure_not_a_hang(adapter):
    """An interrupt removes a prompt without writing history. Reporting
    "pending" forever would hold the job until its timeout."""
    state = _status(adapter)
    assert state.state == "failed" and state.is_done


# -------------------------------------------------------------------- cancel


@respx.mock
def test_cancelling_a_queued_prompt_does_not_interrupt_someone_elses(adapter):
    """`/interrupt` takes no id — it stops whatever is running. If ours is
    merely queued, calling it would kill a stranger's job."""
    import asyncio

    delete = respx.post(f"{BASE}/queue").mock(return_value=httpx.Response(200))
    respx.get(f"{BASE}/queue").mock(
        return_value=httpx.Response(200, json={"queue_running": [[1, "someone-else"]]})
    )
    interrupt = respx.post(f"{BASE}/interrupt").mock(return_value=httpx.Response(200))

    asyncio.run(adapter.cancel("p1"))

    assert delete.called, "a queued prompt is removed from the queue"
    assert not interrupt.called, "and nothing running is touched"


@respx.mock
def test_cancelling_the_running_prompt_does_interrupt(adapter):
    import asyncio

    respx.post(f"{BASE}/queue").mock(return_value=httpx.Response(200))
    respx.get(f"{BASE}/queue").mock(
        return_value=httpx.Response(200, json={"queue_running": [[1, "p1"]]})
    )
    interrupt = respx.post(f"{BASE}/interrupt").mock(return_value=httpx.Response(200))

    asyncio.run(adapter.cancel("p1"))
    assert interrupt.called


# -------------------------------------------------------------------- results


@respx.mock
def test_the_output_is_fetched_over_http_and_landed_locally(adapter, tmp_path):
    """Unlike every other runtime here, the file is not already on this disk —
    ComfyUI may be on another drive or another machine."""
    import asyncio

    respx.get(f"{BASE}/history/p1").mock(
        return_value=httpx.Response(
            200,
            json={
                "p1": {
                    "outputs": {
                        "9": {"images": [{"filename": "a.png", "subfolder": "s", "type": "output"}]}
                    }
                }
            },
        )
    )
    view = respx.get(f"{BASE}/view").mock(return_value=httpx.Response(200, content=b"PNGDATA"))

    path = asyncio.run(adapter.result_path("p1"))

    assert path.read_bytes() == b"PNGDATA"
    assert "p1" in path.name, "the prompt id keeps two jobs' outputs apart"
    params = dict(view.calls[0].request.url.params)
    assert params == {"filename": "a.png", "subfolder": "s", "type": "output"}


@respx.mock
def test_a_history_entry_with_no_file_raises_rather_than_returning_a_path(adapter):
    import asyncio

    respx.get(f"{BASE}/history/p1").mock(return_value=httpx.Response(200, json={"p1": {"outputs": {}}}))
    with pytest.raises(RuntimeError, match="no output file"):
        asyncio.run(adapter.result_path("p1"))


def test_video_and_audio_outputs_are_found_too():
    """Not every workflow saves an image, and `outputs` keys them by kind."""
    assert cr._first_output({"9": {"gifs": [{"filename": "a.webp"}]}})["filename"] == "a.webp"
    assert cr._first_output({"9": {"audio": [{"filename": "a.flac"}]}})["filename"] == "a.flac"
    assert cr._first_output({"9": {}}) is None


# ---------------------------------------------------------------- advertising


def test_a_template_whose_checkpoint_is_absent_is_not_advertised(adapter, monkeypatch):
    """Winning a job we cannot serve costs the client a whole timeout;
    declining costs us one job another worker picks up."""
    monkeypatch.setattr(cr, "_available_checkpoints", lambda *a: {"something-else.safetensors"})
    assert adapter.capabilities() == []


def test_a_template_whose_checkpoint_is_present_is_advertised(adapter, monkeypatch):
    monkeypatch.setattr(cr, "_available_checkpoints", lambda *a: {"v1-5-pruned-emaonly.safetensors"})
    assert adapter.capabilities() == ["comfy-sd-t2i"]


def test_an_install_that_will_not_answer_advertises_nothing(adapter, monkeypatch):
    """The opposite of the choice `wan2gp_runtime` makes, on purpose: there,
    "cannot introspect" is our own engine on our own disk and dropping off the
    network would be worse. Here it is a third-party server that is not
    answering, and there is no reason to think it will run our graph."""
    monkeypatch.setattr(cr, "_available_checkpoints", lambda *a: None)
    assert adapter.capabilities() == []


# ------------------------------------------------------------------ discovery


def test_a_stranger_on_8188_is_not_mistaken_for_comfyui(monkeypatch):
    """8188 is a default, not a reservation. The 3D runtime advertised nine
    models it could not render because a bare 200 on `/health` looked like
    proof, and failing jobs is the only thing that moves reputation down."""
    seen = {}

    def _health(port, path="/health", timeout=3.0, *, expect=""):
        seen.update(port=port, path=path, expect=expect)
        return False

    monkeypatch.setattr(cr, "check_service_health", _health)
    assert cr.is_installed() is False
    assert seen["path"] == "/system_stats"
    assert seen["expect"], "a bare 200 proves only that something is listening"


def test_the_runtime_registers_without_a_comfyui_present(monkeypatch):
    """The common case, and it must be quiet rather than an error."""
    monkeypatch.setattr(cr, "is_installed", lambda *a, **k: False)
    info = cr.create_comfyui_runtime()
    assert info.id == "comfyui"
    assert info.installed is False and info.enabled is False
    assert info.adapter is None and info.capabilities == []


def test_discovery_includes_it():
    from runtimes.registry import discover_runtimes

    assert any(r.id == "comfyui" for r in discover_runtimes().all())
