"""Tests for the segmentation module — SegmentManager + API endpoints."""
from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from app.segment.manager import SegmentManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_b64_image(width: int = 64, height: int = 64, color: tuple = (255, 0, 0)) -> str:
    """Create a base64-encoded PNG of a solid-color image."""
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_image(b64: str) -> Image.Image:
    """Decode a base64 string back to a PIL Image."""
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))


# ---------------------------------------------------------------------------
# SegmentManager — stub mode tests
# ---------------------------------------------------------------------------


class TestSegmentManagerStub:
    """Test SegmentManager in stub mode (no GPU / no SAM 2 needed)."""

    def test_init_defaults(self):
        """Manager initializes with defaults and stub mode."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        assert not mgr.is_loaded
        assert mgr._stub_mode is True

    @pytest.mark.asyncio
    async def test_ensure_loaded_stub(self):
        """ensure_loaded in stub mode sets is_loaded without real model."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        await mgr.ensure_loaded()
        assert mgr.is_loaded
        # No real model should be loaded
        assert mgr._model is None

    @pytest.mark.asyncio
    async def test_ensure_loaded_idempotent(self):
        """Calling ensure_loaded twice is safe."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        await mgr.ensure_loaded()
        await mgr.ensure_loaded()
        assert mgr.is_loaded

    @pytest.mark.asyncio
    async def test_segment_image_stub(self):
        """Stub segment_image returns masks and scores."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        image_b64 = _make_b64_image(100, 100)
        prompts = [{"type": "point", "coords": [50, 50], "label": 1}]

        result = await mgr.segment_image(image_b64, prompts)

        assert "masks" in result
        assert len(result["masks"]) == 1
        assert "scores" in result
        assert len(result["scores"]) == 1
        assert result["scores"][0] == pytest.approx(0.95)
        assert result["processing_time"] >= 0

        # Verify stub mask is valid base64 PNG
        mask_img = _decode_b64_image(result["masks"][0])
        assert mask_img is not None

    @pytest.mark.asyncio
    async def test_segment_image_stub_with_box_prompt(self):
        """Stub segment_image works with box prompts."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        image_b64 = _make_b64_image(100, 100)
        prompts = [{"type": "box", "coords": [10, 10, 90, 90]}]

        result = await mgr.segment_image(image_b64, prompts)
        assert len(result["masks"]) == 1
        assert len(result["scores"]) == 1

    @pytest.mark.asyncio
    async def test_segment_video_stub(self):
        """Stub segment_video returns result structure."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        prompts = [{"type": "point", "coords": [50, 50], "label": 1}]

        result = await mgr.segment_video("/tmp/test.mp4", prompts)

        assert "mask_dir" in result
        assert result["mask_dir"] == ""
        assert result["num_frames"] == 0
        assert result["processing_time"] >= 0

    @pytest.mark.asyncio
    async def test_segment_video_stub_with_output_dir(self):
        """Stub segment_video accepts output_dir parameter."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        prompts = [{"type": "point", "coords": [50, 50], "label": 1}]

        result = await mgr.segment_video(
            "/tmp/test.mp4", prompts, output_dir="/tmp/masks"
        )
        assert result["mask_dir"] == ""
        assert result["num_frames"] == 0

    @pytest.mark.asyncio
    async def test_unload_clears_state(self):
        """Unloading resets is_loaded."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        await mgr.ensure_loaded()
        assert mgr.is_loaded

        await mgr.unload_all()
        assert not mgr.is_loaded

    @pytest.mark.asyncio
    async def test_unload_when_not_loaded(self):
        """Unloading when not loaded is a safe no-op."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        await mgr.unload_all()  # should not raise
        assert not mgr.is_loaded

    def test_get_status(self):
        """get_status returns correct structure."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        status = mgr.get_status()

        assert status["available"] is True
        assert status["loaded"] is False
        assert status["stub_mode"] is True
        assert status["model"] == "facebook/sam2.1-hiera-tiny"

    @pytest.mark.asyncio
    async def test_get_status_after_load(self):
        """get_status reflects loaded state after ensure_loaded."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        await mgr.ensure_loaded()
        status = mgr.get_status()

        assert status["loaded"] is True

    @pytest.mark.asyncio
    async def test_segment_image_multiple_prompts(self):
        """Stub handles multiple prompts without error."""
        mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
        image_b64 = _make_b64_image(200, 200)
        prompts = [
            {"type": "point", "coords": [50, 50], "label": 1},
            {"type": "point", "coords": [150, 150], "label": 0},
            {"type": "box", "coords": [10, 10, 190, 190]},
        ]

        result = await mgr.segment_image(image_b64, prompts)
        assert len(result["masks"]) >= 1
        assert len(result["scores"]) >= 1


# ---------------------------------------------------------------------------
# API endpoint tests (using FastAPI test client with stub mode)
# ---------------------------------------------------------------------------


class _MockSmartQueue:
    """Passthrough mock — executes task immediately without queuing."""

    async def submit(self, func, *args, category=None, model_key="", **kwargs):
        return await func(*args, **kwargs)


@pytest.fixture
def test_client():
    """Create a FastAPI test client with segment manager in stub mode."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.segment import router

    app = FastAPI()
    app.include_router(router, prefix="/api/segment")

    # Set up stub segment manager in app state
    mgr = SegmentManager(device="cpu", cache_dir=".hf_cache", stub_mode=True)
    app.state.segment_manager = mgr
    app.state.smart_queue = _MockSmartQueue()

    return TestClient(app)


@pytest.fixture
def test_client_no_manager():
    """Create a FastAPI test client with NO segment manager."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.segment import router

    app = FastAPI()
    app.include_router(router, prefix="/api/segment")

    # Deliberately do NOT set app.state.segment_manager

    return TestClient(app)


class TestSegmentAPI:
    """Test the segment API endpoints."""

    def test_image_basic_point(self, test_client):
        """POST /api/segment/image with a point prompt."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "point", "coords": [32, 32], "label": 1}],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "masks" in data
        assert len(data["masks"]) >= 1
        assert "scores" in data
        assert len(data["scores"]) >= 1
        assert data["processing_time"] >= 0

    def test_image_basic_box(self, test_client):
        """POST /api/segment/image with a box prompt."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "box", "coords": [10, 10, 50, 50]}],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["masks"]) >= 1

    def test_image_multiple_prompts(self, test_client):
        """POST /api/segment/image with multiple prompts."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(100, 100),
            "prompts": [
                {"type": "point", "coords": [25, 25], "label": 1},
                {"type": "point", "coords": [75, 75], "label": 0},
                {"type": "box", "coords": [10, 10, 90, 90]},
            ],
        })
        assert resp.status_code == 200

    def test_image_empty_prompts(self, test_client):
        """POST /api/segment/image with empty prompts list."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [],
        })
        assert resp.status_code == 200

    def test_image_default_label(self, test_client):
        """POST /api/segment/image — label defaults to 1."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "point", "coords": [32, 32]}],
        })
        assert resp.status_code == 200

    def test_video_basic(self, test_client):
        """POST /api/segment/video with basic prompts."""
        resp = test_client.post("/api/segment/video", json={
            "video_path": "/tmp/test_video.mp4",
            "prompts": [{"type": "point", "coords": [50, 50], "label": 1}],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "mask_dir" in data
        assert "num_frames" in data
        assert data["processing_time"] >= 0

    def test_video_with_output_dir(self, test_client):
        """POST /api/segment/video with custom output_dir."""
        resp = test_client.post("/api/segment/video", json={
            "video_path": "/tmp/test_video.mp4",
            "prompts": [{"type": "point", "coords": [50, 50], "label": 1}],
            "output_dir": "/tmp/custom_masks",
        })
        assert resp.status_code == 200

    def test_status_not_loaded(self, test_client):
        """GET /api/segment/status returns not loaded initially."""
        resp = test_client.get("/api/segment/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["loaded"] is False
        assert data["stub_mode"] is True
        assert data["model"] == "facebook/sam2.1-hiera-tiny"

    def test_status_after_segmentation(self, test_client):
        """After a successful segmentation, status becomes loaded."""
        # Trigger a segmentation to load the stub model
        test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "point", "coords": [32, 32], "label": 1}],
        })
        resp = test_client.get("/api/segment/status")
        assert resp.status_code == 200
        assert resp.json()["loaded"] is True

    def test_image_no_manager_returns_503(self, test_client_no_manager):
        """POST /api/segment/image returns 503 when no manager is configured."""
        resp = test_client_no_manager.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "point", "coords": [32, 32], "label": 1}],
        })
        assert resp.status_code == 503

    def test_video_no_manager_returns_503(self, test_client_no_manager):
        """POST /api/segment/video returns 503 when no manager is configured."""
        resp = test_client_no_manager.post("/api/segment/video", json={
            "video_path": "/tmp/test.mp4",
            "prompts": [{"type": "point", "coords": [50, 50], "label": 1}],
        })
        assert resp.status_code == 503

    def test_status_no_manager(self, test_client_no_manager):
        """GET /api/segment/status returns not_configured when no manager."""
        resp = test_client_no_manager.get("/api/segment/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "not_configured"

    def test_image_mask_is_valid_png(self, test_client):
        """Returned mask is a valid base64-encoded PNG."""
        resp = test_client.post("/api/segment/image", json={
            "image": _make_b64_image(64, 64),
            "prompts": [{"type": "point", "coords": [32, 32], "label": 1}],
        })
        assert resp.status_code == 200
        data = resp.json()
        for mask_b64 in data["masks"]:
            mask_bytes = base64.b64decode(mask_b64)
            # Check PNG magic bytes
            assert mask_bytes[:4] == b"\x89PNG"
            # Verify it opens as an image
            img = Image.open(io.BytesIO(mask_bytes))
            assert img is not None
