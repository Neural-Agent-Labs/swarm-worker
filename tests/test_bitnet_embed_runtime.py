"""The BitNet embedding runtime.

There is no `llama-embedding` on this machine and building bitnet.cpp needs
clang, so these drive a stub that speaks the contract from the model card:
prompts arrive one per line via `-f`, vectors leave as a JSON array on stdout.
That is enough to pin everything this module is actually responsible for --
discovery, the E5 role prefix, alignment, and how failures surface -- and not
enough to claim the real binary has been exercised. It has not.

The one that matters most is `test_a_short_result_fails_the_job`: if the
subprocess ever returns fewer vectors than we asked for, every vector after the
gap belongs to the wrong chunk, and a vector index has no way to show it.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from runtimes import bitnet_embed_runtime as bn
from runtimes.bitnet_embed_runtime import BitNetEmbedAdapter, create_bitnet_embed_runtime

# The stub: reads the prompt file, emits one distinct vector per line. Its
# behaviour is switchable through the environment so a single script can play
# the failure cases too.
STUB = '''import json, os, sys
argv = sys.argv[1:]
prompts = open(argv[argv.index("-f") + 1], encoding="utf-8").read().split("\\n")
mode = os.environ.get("STUB_MODE", "ok")
if mode == "rc":
    sys.stderr.write("could not load model: bad magic")
    raise SystemExit(3)
if mode == "short":
    prompts = prompts[:-1]
if mode == "garbage":
    sys.stdout.write("failed to open file")
    raise SystemExit(0)
open(os.environ["STUB_SEEN"], "w", encoding="utf-8").write(json.dumps({"argv": argv, "prompts": prompts}))
out = [[float(len(p)), 0.5, -0.25] for p in prompts]
if mode == "flat":
    out = out[0]
sys.stdout.write("load time = 12.3 ms\\n" + json.dumps(out))
'''


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A fake `llama-embedding` on disk, plus the weights it pretends to load."""
    script = tmp_path / "stub.py"
    script.write_text(STUB, encoding="utf-8")

    binary = tmp_path / ("llama-embedding.cmd" if os.name == "nt" else "llama-embedding")
    if os.name == "nt":
        binary.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        binary.chmod(binary.stat().st_mode | stat.S_IEXEC)

    model = tmp_path / "bitnet.gguf"
    model.write_bytes(b"GGUF")

    seen = tmp_path / "seen.json"
    monkeypatch.setenv("NAL_BITNET_BIN", str(binary))
    monkeypatch.setenv("NAL_BITNET_MODEL", str(model))
    monkeypatch.setenv("STUB_SEEN", str(seen))
    monkeypatch.delenv("STUB_MODE", raising=False)
    return type("Stub", (), {"binary": binary, "model": model, "seen": seen})


async def _run(adapter: BitNetEmbedAdapter, params: dict) -> tuple[dict, dict]:
    job_id = await adapter.submit("embed", params)
    for _ in range(600):
        status = await adapter.status(job_id)
        if status.is_done:
            break
        await __import__("asyncio").sleep(0.02)
    else:
        pytest.fail("stub never finished")
    return adapter._jobs[job_id], json.loads(await adapter.result_text(job_id))


@pytest.fixture
def adapter(stub):
    return BitNetEmbedAdapter(stub.binary, stub.model)


# ------------------------------------------------------------------ discovery


def test_it_stays_dark_without_the_binary(monkeypatch, tmp_path):
    """Same bargain as the Ollama runtime: advertise nothing we cannot serve.

    A worker that claims `bitnet-embed-0.6b` without the binary takes the job,
    fails it, and loses reputation for a capability it never had."""
    monkeypatch.setenv("NAL_BITNET_BIN", str(tmp_path / "nope"))
    monkeypatch.setenv("NAL_BITNET_MODEL", str(tmp_path / "nope.gguf"))
    info = create_bitnet_embed_runtime()
    assert info.enabled is False
    assert info.capabilities == []
    assert info.adapter is None


def test_the_binary_without_the_weights_is_still_dark(stub, monkeypatch, tmp_path):
    """The likelier half-installed state: bitnet.cpp built, model not fetched."""
    monkeypatch.setenv("NAL_BITNET_MODEL", str(tmp_path / "absent.gguf"))
    info = create_bitnet_embed_runtime()
    assert info.installed is True     # honest: the runtime is there
    assert info.enabled is False      # but it cannot serve a job


def test_it_advertises_when_both_are_present(stub):
    info = create_bitnet_embed_runtime()
    assert info.enabled is True
    assert info.capabilities == ["bitnet-embed-0.6b"]
    assert info.category == "embedding"


def test_it_claims_no_gpu(stub):
    """`registry.first_gpu_info()` reports the worker's card from whichever
    runtime answers. This one must never be that runtime."""
    info = create_bitnet_embed_runtime()
    assert info.gpu_info.model == "Unknown"
    assert info.adapter.gpu_info().vram_mb == 0


def test_an_explicit_binary_path_that_does_not_exist_is_not_searched_around(monkeypatch):
    """If an operator names a path, honour it or fail — silently falling back to
    a different binary on PATH is how you end up debugging the wrong build."""
    monkeypatch.setenv("NAL_BITNET_BIN", "/definitely/not/here")
    assert bn.binary_path() is None


# ------------------------------------------------------------------ the E5 prefix


@pytest.mark.asyncio
async def test_chunks_are_prefixed_as_passages_by_default(adapter, stub):
    """Indexing documents is the use case, so `passage:` is the default."""
    await _run(adapter, {"input": ["the first chunk", "the second chunk"]})
    seen = json.loads(stub.seen.read_text(encoding="utf-8"))
    assert seen["prompts"] == ["passage: the first chunk", "passage: the second chunk"]


@pytest.mark.asyncio
async def test_a_query_is_prefixed_as_a_query(adapter, stub):
    """The asymmetry is the whole point of an E5 model. Embedding a search
    query as a passage returns a perfectly normal vector that simply retrieves
    worse, with nothing anywhere to indicate why."""
    await _run(adapter, {"input": "what is bitnet", "role": "query"})
    seen = json.loads(stub.seen.read_text(encoding="utf-8"))
    assert seen["prompts"] == ["query: what is bitnet"]


@pytest.mark.asyncio
async def test_a_caller_managing_its_own_prefixes_can_opt_out(adapter, stub):
    await _run(adapter, {"input": ["Instruct: cluster these\nQuery: x"], "role": "none"})
    seen = json.loads(stub.seen.read_text(encoding="utf-8"))
    assert seen["prompts"] == ["Instruct: cluster these Query: x"]


@pytest.mark.asyncio
async def test_an_already_prefixed_chunk_is_not_prefixed_twice(adapter, stub):
    """`passage: passage: ...` is a different string and therefore a different
    vector, incomparable with the rest of the index."""
    await _run(adapter, {"input": ["passage: already done"]})
    seen = json.loads(stub.seen.read_text(encoding="utf-8"))
    assert seen["prompts"] == ["passage: already done"]


@pytest.mark.asyncio
async def test_the_role_is_echoed_back_with_the_vectors(adapter):
    """By retrieval time nobody remembers how a stored vector was embedded, and
    comparing across roles is exactly the mistake this prevents."""
    _, payload = await _run(adapter, {"input": "x", "role": "query"})
    assert payload["role"] == "query"
    assert payload["model"] == "bitnet-embed-0.6b"
    assert payload["dimensions"] == 1024


@pytest.mark.asyncio
async def test_an_unknown_role_is_refused_rather_than_guessed(adapter):
    job, _ = await _run(adapter, {"input": "x", "role": "document"})
    assert job["state"] == "failed"
    assert "role must be one of" in job["error"]


# ------------------------------------------------------------------ alignment


@pytest.mark.asyncio
async def test_a_newline_inside_a_chunk_does_not_split_it(adapter, stub):
    """`-f` splits on newlines. A chunk containing one would become two
    embeddings and shift every vector after it by one position."""
    await _run(adapter, {"input": ["first line\nsecond line", "next chunk"]})
    seen = json.loads(stub.seen.read_text(encoding="utf-8"))
    assert len(seen["prompts"]) == 2
    assert seen["prompts"][0] == "passage: first line second line"


@pytest.mark.asyncio
async def test_a_short_result_fails_the_job(adapter, monkeypatch):
    """The defect this exists to catch: fewer vectors than chunks means every
    vector after the gap is attributed to the wrong text, and a vector index
    cannot show that. Failing is the only safe answer."""
    monkeypatch.setenv("STUB_MODE", "short")
    job, _ = await _run(adapter, {"input": ["a", "b", "c"]})
    assert job["state"] == "failed"
    assert "asked for 3 embeddings, got 2" in job["error"]


@pytest.mark.asyncio
async def test_one_chunk_gives_one_vector(adapter):
    _, payload = await _run(adapter, {"input": "just one"})
    assert len(payload["embeddings"]) == 1


@pytest.mark.asyncio
async def test_a_flat_vector_for_a_single_prompt_is_accepted(adapter, monkeypatch):
    """The card shows `[[...]]`, but a bare `[...]` for one prompt is the same
    answer in a different shape and is not worth failing over."""
    monkeypatch.setenv("STUB_MODE", "flat")
    _, payload = await _run(adapter, {"input": "just one"})
    assert payload["embeddings"] == [[17.0, 0.5, -0.25]]   # len("passage: just one")


@pytest.mark.asyncio
async def test_vectors_come_back_in_order(adapter):
    """The stub encodes each prompt's length, so order is checkable."""
    _, payload = await _run(adapter, {"input": ["a", "bb", "ccc"]})
    lengths = [v[0] for v in payload["embeddings"]]
    assert lengths == [10.0, 11.0, 12.0]        # len("passage: ") + 1, 2, 3


# ------------------------------------------------------------------ failures


@pytest.mark.asyncio
async def test_empty_input_fails_instead_of_running_the_model(adapter, stub):
    job, _ = await _run(adapter, {"input": []})
    assert job["state"] == "failed"
    assert not stub.seen.exists()


@pytest.mark.asyncio
async def test_a_blank_chunk_names_itself(adapter):
    """llama-embedding rejects an empty prompt line. Its complaint is about a
    temp file the caller has never heard of, so say which chunk instead."""
    job, _ = await _run(adapter, {"input": ["fine", "   ", "also fine"]})
    assert job["state"] == "failed"
    assert "chunks [1] are empty" in job["error"]


@pytest.mark.asyncio
async def test_a_nonzero_exit_surfaces_the_stderr(adapter, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "rc")
    job, _ = await _run(adapter, {"input": "x"})
    assert job["state"] == "failed"
    assert "bad magic" in job["error"]


@pytest.mark.asyncio
async def test_unparseable_output_fails_the_job_rather_than_the_worker(adapter, monkeypatch):
    """A zero exit code with no array is still a failed job, not a crash that
    takes the whole agent loop down."""
    monkeypatch.setenv("STUB_MODE", "garbage")
    job, _ = await _run(adapter, {"input": "x"})
    assert job["state"] == "failed"
    assert "no embedding array" in job["error"]


@pytest.mark.asyncio
async def test_an_unknown_job_id_does_not_raise(adapter):
    assert (await adapter.status("nope")).state == "failed"


@pytest.mark.asyncio
async def test_the_temp_prompt_file_is_cleaned_up(adapter, tmp_path):
    """A chunking job writes every chunk to disk in clear. Leaving those behind
    would undo the encryption-at-rest work one temp file at a time."""
    before = set(Path(__import__("tempfile").gettempdir()).glob("nal-embed-*"))
    await _run(adapter, {"input": ["a", "b"]})
    after = set(Path(__import__("tempfile").gettempdir()).glob("nal-embed-*"))
    assert not [p for p in after - before if p.suffix == ".txt"]


# ------------------------------------------------------------------ threads


def test_it_does_not_take_the_whole_machine_by_default(monkeypatch):
    """Half the cores. This runtime's entire value is that it fills the gaps
    around GPU work without slowing it down; taking every core would trade a
    paying job's throughput for embeddings nobody prioritised."""
    monkeypatch.delenv("NAL_BITNET_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert bn._threads() == 8


def test_a_single_core_machine_still_gets_one(monkeypatch):
    monkeypatch.delenv("NAL_BITNET_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert bn._threads() == 1


def test_an_operator_can_override_the_thread_count(monkeypatch):
    monkeypatch.setenv("NAL_BITNET_THREADS", "3")
    assert bn._threads() == 3


def test_a_nonsense_thread_count_falls_back(monkeypatch):
    monkeypatch.setenv("NAL_BITNET_THREADS", "all of them")
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert bn._threads() == 2


@pytest.mark.asyncio
async def test_the_documented_flags_are_actually_passed(adapter, stub):
    """`--embd-normalize 2` is L2, which is what the model was trained to
    produce. Without it the vectors are not unit length and cosine similarity
    against anything else in the index is meaningless."""
    await _run(adapter, {"input": "x"})
    argv = json.loads(stub.seen.read_text(encoding="utf-8"))["argv"]
    assert argv[argv.index("--embd-normalize") + 1] == "2"
    assert argv[argv.index("--embd-output-format") + 1] == "array"
    assert argv[argv.index("-m") + 1] == str(stub.model)
