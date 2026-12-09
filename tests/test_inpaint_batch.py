"""Tests for batch inpainting -- pipeline manager batch method + API endpoint."""
from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from app.inpaint.pipeline import InpaintPipelineManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_b64_image(width: int = 64, height: int = 64, color: tuple = (255, 0, 0)) -> str:
    """Create a base64-encoded PNG of a solid-color image."""
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_b64_mask(width: int = 64, height: int = 64, value: int = 255) -> str:
    """Create a base64-encoded PNG of a solid grayscale mask."""
    img = Image.new("L", (width, height), value)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_image(b64: str) -> Image.Image:
    """Decode a base64 string back to a PIL Image."""
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))


def _make_pipeline_items(count: int, width: int = 64, height: int = 64) -> list[dict]:
    """Create a list of pipeline-level item dicts with PIL Images."""
    items = []
    for i in range(count):
        items.append({
            "image": Image.new("RGB", (width, height), (255, i * 10 % 256, 0)),
            "mask": Image.new("L", (width, height), 255),
            "prompt": f"test prompt {i}",
            "negative_prompt": "",
        })
    return items


# ---------------------------------------------------------------------------
# InpaintPipelineManager.inpaint_batch -- stub mode tests
# ---------------------------------------------------------------------------


class TestBatchInpaintPipeline:
    """Test InpaintPipelineManager.inpaint_batch in stub mode."""

    def test_batch_stub_mode(self):
        """Batch inpaint in stub mode returns correct number of results."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = _make_pipeline_items(5)

        results = mgr.inpaint_batch(items, seed=100)

        assert len(results) == 5
        for img, _seed in results:
            assert isinstance(img, Image.Image)
            assert img.size == (64, 64)
            assert img.getpixel((0, 0)) == (128, 128, 128)

    def test_batch_empty_items(self):
        """Empty items list returns empty results without loading model."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)

        results = mgr.inpaint_batch([])

        assert results == []
        # Model should not have been loaded
        assert not mgr.is_available

    def test_batch_sequential_seeds(self):
        """Results have sequential seeds from base seed."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = _make_pipeline_items(4)

        results = mgr.inpaint_batch(items, seed=1000)

        seeds = [seed for _, seed in results]
        assert seeds == [1000, 1001, 1002, 1003]

    def test_batch_default_seed_stub(self):
        """Default seed=-1 in stub mode uses 42 as base seed."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = _make_pipeline_items(3)

        results = mgr.inpaint_batch(items, seed=-1)

        seeds = [seed for _, seed in results]
        assert seeds == [42, 43, 44]

    def test_batch_single_item(self):
        """Batch with one item works correctly."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = _make_pipeline_items(1)

        results = mgr.inpaint_batch(items, seed=7)

        assert len(results) == 1
        assert results[0][1] == 7

    def test_batch_with_explicit_dimensions(self):
        """Batch with width/height applies to all items."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = _make_pipeline_items(3, width=100, height=80)

        results = mgr.inpaint_batch(items, width=256, height=128, seed=10)

        assert len(results) == 3
        for img, _ in results:
            assert img.size == (256, 128)

    def test_batch_loads_model_once(self):
        """Batch ensures model is loaded before processing."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        assert not mgr.is_available

        items = _make_pipeline_items(2)
        mgr.inpaint_batch(items, seed=1)

        assert mgr.is_available

    def test_batch_with_prompts(self):
        """Batch items with different prompts all succeed."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        items = [
            {
                "image": Image.new("RGB", (64, 64), (255, 0, 0)),
                "mask": Image.new("L", (64, 64), 255),
                "prompt": "a blue sky",
                "negative_prompt": "blurry",
            },
            {
                "image": Image.new("RGB", (64, 64), (0, 255, 0)),
                "mask": Image.new("L", (64, 64), 255),
                "prompt": "a green field",
                "negative_prompt": "ugly",
            },
        ]

        results = mgr.inpaint_batch(items, seed=50)

        assert len(results) == 2
        assert results[0][1] == 50
        assert results[1][1] == 51


# ---------------------------------------------------------------------------
# API endpoint tests (using FastAPI test client with stub mode)
# ---------------------------------------------------------------------------


class _MockSmartQueue:
    """Passthrough mock — executes task immediately without queuing."""

    async def submit(self, func, *args, category=None, model_key="", **kwargs):
        return await func(*args, **kwargs)


@pytest.fixture
def batch_client():
    """Create a FastAPI test client with inpaint manager in stub mode."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.inpaint import router

    app = FastAPI()
    app.include_router(router, prefix="/api/inpaint")

    mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
    app.state.inpaint_manager = mgr
    app.state.smart_queue = _MockSmartQueue()

    return TestClient(app)


@pytest.fixture
def batch_client_no_manager():
    """Create a FastAPI test client with NO inpaint manager."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.inpaint import router

    app = FastAPI()
    app.include_router(router, prefix="/api/inpaint")

    return TestClient(app)


class TestBatchInpaintEndpoint:
    """Test the POST /api/inpaint/batch endpoint."""

    def test_batch_endpoint_basic(self, batch_client):
        """POST /batch returns correct structure with valid items."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": _make_b64_image(64, 64),
                    "mask": _make_b64_mask(64, 64),
                    "prompt": "a blue sky",
                },
                {
                    "image": _make_b64_image(64, 64, (0, 255, 0)),
                    "mask": _make_b64_mask(64, 64),
                    "prompt": "a green field",
                },
            ],
            "seed": 100,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data
        assert len(data["results"]) == 2
        assert data["total_processing_time"] >= 0
        assert data["model"] == InpaintPipelineManager.DEFAULT_MODEL

        # Verify seeds are sequential
        assert data["results"][0]["seed"] == 100
        assert data["results"][1]["seed"] == 101

        # Verify images are valid base64
        for item in data["results"]:
            img = _decode_b64_image(item["image"])
            assert img.size == (64, 64)

    def test_batch_endpoint_single_item(self, batch_client):
        """POST /batch with a single item works."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": _make_b64_image(64, 64),
                    "mask": _make_b64_mask(64, 64),
                },
            ],
            "seed": 42,
        })
        assert resp.status_code == 200
        assert len(resp.json()["results"]) == 1

    def test_batch_endpoint_empty_items(self, batch_client):
        """POST /batch with empty items list returns empty results."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["results"] == []

    def test_batch_endpoint_max_items_exceeded(self, batch_client):
        """Rejects more than 30 items with 422."""
        items = [
            {
                "image": _make_b64_image(32, 32),
                "mask": _make_b64_mask(32, 32),
            }
            for _ in range(31)
        ]
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": items,
        })
        assert resp.status_code == 422

    def test_batch_endpoint_exactly_30_items(self, batch_client):
        """Exactly 30 items is accepted."""
        items = [
            {
                "image": _make_b64_image(32, 32),
                "mask": _make_b64_mask(32, 32),
            }
            for _ in range(30)
        ]
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": items,
            "seed": 0,
        })
        assert resp.status_code == 200
        assert len(resp.json()["results"]) == 30

    def test_batch_endpoint_validation_steps(self, batch_client):
        """Validates steps range (1-100)."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [{"image": _make_b64_image(), "mask": _make_b64_mask()}],
            "steps": 0,
        })
        assert resp.status_code == 422

        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [{"image": _make_b64_image(), "mask": _make_b64_mask()}],
            "steps": 101,
        })
        assert resp.status_code == 422

    def test_batch_endpoint_validation_guidance(self, batch_client):
        """Validates guidance range (1.0-20.0)."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [{"image": _make_b64_image(), "mask": _make_b64_mask()}],
            "guidance": 0.5,
        })
        assert resp.status_code == 422

        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [{"image": _make_b64_image(), "mask": _make_b64_mask()}],
            "guidance": 25.0,
        })
        assert resp.status_code == 422

    def test_batch_endpoint_validation_dimensions(self, batch_client):
        """Validates width/height range (64-2048)."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [{"image": _make_b64_image(), "mask": _make_b64_mask()}],
            "width": 32,
            "height": 64,
        })
        assert resp.status_code == 422

    def test_batch_endpoint_no_pipeline(self, batch_client_no_manager):
        """Returns 503 when pipeline not configured."""
        resp = batch_client_no_manager.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": _make_b64_image(64, 64),
                    "mask": _make_b64_mask(64, 64),
                },
            ],
        })
        assert resp.status_code == 503

    def test_batch_endpoint_invalid_image(self, batch_client):
        """Returns 400 for invalid base64 image in batch."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": "not-valid-base64!!!",
                    "mask": _make_b64_mask(64, 64),
                },
            ],
        })
        assert resp.status_code == 400

    def test_batch_endpoint_invalid_mask(self, batch_client):
        """Returns 400 for invalid base64 mask in batch."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": _make_b64_image(64, 64),
                    "mask": "not-valid-base64!!!",
                },
            ],
        })
        assert resp.status_code == 400

    def test_batch_endpoint_with_all_params(self, batch_client):
        """POST /batch with all parameters set works."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {
                    "image": _make_b64_image(64, 64),
                    "mask": _make_b64_mask(64, 64),
                    "prompt": "a dog",
                    "negative_prompt": "blurry",
                },
            ],
            "steps": 50,
            "guidance": 10.0,
            "width": 128,
            "height": 128,
            "seed": 999,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["results"][0]["seed"] == 999
        img = _decode_b64_image(data["results"][0]["image"])
        assert img.size == (128, 128)

    def test_batch_endpoint_default_seed(self, batch_client):
        """POST /batch with default seed=-1 returns sequential seeds from 42."""
        resp = batch_client.post("/api/inpaint/batch", json={
            "items": [
                {"image": _make_b64_image(), "mask": _make_b64_mask()},
                {"image": _make_b64_image(), "mask": _make_b64_mask()},
                {"image": _make_b64_image(), "mask": _make_b64_mask()},
            ],
        })
        assert resp.status_code == 200
        seeds = [r["seed"] for r in resp.json()["results"]]
        assert seeds == [42, 43, 44]
