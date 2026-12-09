"""Shared fixtures for wan2gp tests.

## `needs_engine_tree`

`Wan2GP/` is gitignored -- it is a vendored engine, not our source, and it is
tens of gigabytes. So it exists on a developer's machine and on a worker, and
it does **not** exist in a CI checkout.

A dozen tests read it: the file-enumeration snapshot hashes `Wan2GP/wgp.py` and
the handler modules, the catalog tests resolve `defaults/*.json`, the t2i gate
asks whether a checkpoint is on disk. In CI every one of them failed on a
missing path -- and had done for twenty consecutive pipelines, none of which
ever went green. A suite that is green on one machine and red on the build
server is not a gate; it is a habit of ignoring the build server.

`needs_engine_tree` makes that honest. Where the engine is present the test runs
and asserts exactly what it always did; where it is absent the test *skips*, and
the skip says which machine is expected to run it. The revendor guard is the one
that matters here: it fires on the machine doing the revendor, which is the only
machine that can have caused the drift.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest

from app.services.model_registry import ModelRegistry

ENGINE_DIR = Path(__file__).resolve().parents[1] / "Wan2GP"

# The env var is the only way to see what the pipeline sees without deleting a
# 56 GB tree. `NAL_TEST_NO_ENGINE=1 pytest -q` reproduces a CI checkout exactly,
# and it is worth doing before claiming a branch is green: this repository went
# twenty consecutive pipelines red while every local run passed.
ENGINE_PRESENT = (
    os.environ.get("NAL_TEST_NO_ENGINE", "") not in ("1", "true", "yes")
    and (ENGINE_DIR / "wgp.py").is_file()
)

_NO_ENGINE = pytest.mark.skip(
    reason=(
        "the vendored Wan2GP/ engine tree is absent -- it is gitignored, so a "
        "CI checkout never has it. This test asks the engine a question, and "
        "runs on a developer machine or a worker."
    )
)


def pytest_collection_modifyitems(items):
    """Skip the engine-dependent tests where there is no engine.

    A marker rather than an importable `skipif`, because `tests/` is a package
    and `from conftest import ...` is not a thing pytest supports.
    """
    if ENGINE_PRESENT:
        return
    for item in items:
        if item.get_closest_marker("needs_engine_tree"):
            item.add_marker(_NO_ENGINE)


@pytest.fixture
def sample_defaults_dir() -> Generator[Path, None, None]:
    """Create a temporary directory with sample Wan2GP defaults JSON files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        defaults = Path(tmpdir)

        # T2V model (minimal)
        (defaults / "t2v.json").write_text(json.dumps({
            "model": {
                "name": "Wan2.1 Text2video 14B",
                "architecture": "t2v",
                "description": "The original Wan Text 2 Video model.",
                "URLs": [
                    "https://example.com/model_bf16.safetensors",
                    "https://example.com/model_int8.safetensors",
                ],
            },
        }), encoding="utf-8")

        # I2V model (with resolution + video_length)
        (defaults / "i2v.json").write_text(json.dumps({
            "model": {
                "name": "Wan2.1 Image2video 480p 14B",
                "architecture": "i2v",
                "description": "Image 2 Video model.",
                "URLs": ["https://example.com/i2v.safetensors"],
            },
        }), encoding="utf-8")

        # I2V 720p model
        (defaults / "i2v_720p.json").write_text(json.dumps({
            "model": {
                "name": "Wan2.1 Image2video 720p 14B",
                "architecture": "i2v",
                "description": "720p I2V model.",
                "URLs": ["https://example.com/i2v_720p.safetensors"],
            },
            "resolution": "1280x720",
        }), encoding="utf-8")

        # Flux image model
        (defaults / "flux.json").write_text(json.dumps({
            "model": {
                "name": "Flux 1 Dev 12B",
                "architecture": "flux",
                "description": "Image generation model.",
                "URLs": ["https://example.com/flux.safetensors"],
                "image_outputs": True,
                "resolutions": [
                    ["1024x1024 (1:1)", "1024x1024"],
                    ["768x1024 (3:4)", "768x1024"],
                ],
            },
            "resolution": "1280x720",
            "batch_size": 1,
        }), encoding="utf-8")

        # Hunyuan T2V with all params
        (defaults / "hunyuan_1_5_480_t2v.json").write_text(json.dumps({
            "model": {
                "name": "Hunyuan Video 1.5 Text2video 480p 8B",
                "architecture": "hunyuan_1_5_t2v",
                "description": "HunyuanVideo-1.5 480p.",
                "URLs": ["https://example.com/hunyuan.safetensors"],
            },
            "resolution": "832x480",
            "video_length": 97,
            "num_inference_steps": 30,
            "guidance_scale": 6.0,
            "flow_shift": 5.0,
        }), encoding="utf-8")

        # TTS / audio model
        (defaults / "chatterbox.json").write_text(json.dumps({
            "model": {
                "name": "TTS Chatterbox Multilingual",
                "architecture": "chatterbox",
                "description": "Multilingual TTS.",
                "URLs": [],
            },
            "video_length": 0,
            "num_inference_steps": 0,
        }), encoding="utf-8")

        # Wan2.2 model with group
        (defaults / "t2v_2_2.json").write_text(json.dumps({
            "model": {
                "name": "Wan2.2 Text2video 14B",
                "architecture": "t2v_2_2",
                "description": "Wan 2.2 T2V.",
                "URLs": ["https://example.com/wan22.safetensors"],
                "group": "wan2_2",
            },
            "guidance_scale": 4,
            "flow_shift": 12,
        }), encoding="utf-8")

        # Malformed JSON (should be skipped)
        (defaults / "broken.json").write_text("{ invalid json !!!", encoding="utf-8")

        # JSON without model section (should be skipped)
        (defaults / "no_model.json").write_text(json.dumps({
            "resolution": "1280x720",
        }), encoding="utf-8")

        yield defaults


@pytest.fixture
def loaded_registry(sample_defaults_dir: Path) -> ModelRegistry:
    """Return a ModelRegistry pre-loaded with sample data."""
    registry = ModelRegistry()
    registry.load(sample_defaults_dir)
    return registry


@pytest.fixture(autouse=True)
def _pool_status_file_in_tmp(tmp_path):
    """Every test that drives `run_worker` writes `pool-status.json`.

    Into a temporary directory, never the checkout's `.worker/`: a panel on the
    developer's machine reads that file, and a test's "working" must not be
    shown there as a real worker's.

    Restored by hand, NOT through `monkeypatch`: an autouse fixture here that
    requests `monkeypatch` makes it set up before every module's own autouse
    fixtures, so it tears down after them -- and their teardown
    `_gpu_profile.cache_clear()` then meets the test's lambda still in place.
    """
    from worker_agent import pool_status

    saved = pool_status.STATUS_FILE
    pool_status.STATUS_FILE = tmp_path / ".worker" / "pool-status.json"
    yield
    pool_status.STATUS_FILE = saved
