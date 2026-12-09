"""Tests for the inpainting module — pipeline manager + API endpoint."""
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


# ---------------------------------------------------------------------------
# InpaintPipelineManager — stub mode tests
# ---------------------------------------------------------------------------


class TestInpaintPipelineManagerStub:
    """Test InpaintPipelineManager in stub mode (no GPU / no model needed)."""

    def test_init_defaults(self):
        """Manager initializes with defaults and stub mode."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        assert not mgr.is_available
        assert mgr.model_id == InpaintPipelineManager.DEFAULT_MODEL

    def test_custom_model_id(self):
        """Custom model_id is stored."""
        mgr = InpaintPipelineManager(device="cpu", model_id="my/model", stub_mode=True)
        assert mgr.model_id == "my/model"

    def test_ensure_loaded_stub(self):
        """ensure_loaded in stub mode returns True and sets is_available."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        assert mgr.ensure_loaded() is True
        assert mgr.is_available

    def test_ensure_loaded_idempotent(self):
        """Calling ensure_loaded twice is safe."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        assert mgr.ensure_loaded() is True
        assert mgr.ensure_loaded() is True

    def test_inpaint_stub_returns_gray_image(self):
        """Stub inpaint returns a gray image of the correct size."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.ensure_loaded()

        src = Image.new("RGB", (100, 80), (255, 0, 0))
        mask = Image.new("L", (100, 80), 255)

        result, seed = mgr.inpaint(src, mask, prompt="test")
        assert result.size == (100, 80)
        assert result.getpixel((0, 0)) == (128, 128, 128)
        assert seed == 42

    def test_inpaint_stub_with_explicit_size(self):
        """Stub respects width/height override."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.ensure_loaded()

        src = Image.new("RGB", (100, 80))
        mask = Image.new("L", (100, 80), 255)

        result, seed = mgr.inpaint(src, mask, width=256, height=128)
        assert result.size == (256, 128)

    def test_inpaint_stub_with_seed(self):
        """Stub returns the provided seed."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.ensure_loaded()

        src = Image.new("RGB", (64, 64))
        mask = Image.new("L", (64, 64), 255)

        _, seed = mgr.inpaint(src, mask, seed=12345)
        assert seed == 12345

    def test_inpaint_stub_no_seed_returns_42(self):
        """Stub returns 42 as default seed when none provided."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.ensure_loaded()

        src = Image.new("RGB", (64, 64))
        mask = Image.new("L", (64, 64), 255)

        _, seed = mgr.inpaint(src, mask)
        assert seed == 42

    def test_unload_stub(self):
        """Unloading in stub mode resets is_available."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.ensure_loaded()
        assert mgr.is_available

        mgr.unload()
        assert not mgr.is_available

    def test_unload_when_not_loaded(self):
        """Unloading when not loaded is a safe no-op."""
        mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
        mgr.unload()  # should not raise
        assert not mgr.is_available


# ---------------------------------------------------------------------------
# API endpoint tests (using FastAPI test client with stub mode)
# ---------------------------------------------------------------------------


class _MockSmartQueue:
    """Passthrough mock — executes task immediately without queuing."""

    async def submit(self, func, *args, category=None, model_key="", **kwargs):
        return await func(*args, **kwargs)


@pytest.fixture
def test_client():
    """Create a FastAPI test client with inpaint manager in stub mode."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.inpaint import router

    app = FastAPI()
    app.include_router(router, prefix="/api/inpaint")

    # Set up stub inpaint manager in app state
    mgr = InpaintPipelineManager(device="cpu", stub_mode=True)
    app.state.inpaint_manager = mgr
    app.state.smart_queue = _MockSmartQueue()

    return TestClient(app)


@pytest.fixture
def test_client_no_manager():
    """Create a FastAPI test client with NO inpaint manager."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.inpaint import router

    app = FastAPI()
    app.include_router(router, prefix="/api/inpaint")

    # Deliberately do NOT set app.state.inpaint_manager

    return TestClient(app)


class TestInpaintAPI:
    """Test the inpaint API endpoints."""

    def test_fill_basic(self, test_client):
        """POST /api/inpaint/fill with valid base64 image + mask."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "prompt": "a blue sky",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "image" in data
        assert data["seed"] == 42
        assert data["processing_time"] >= 0
        assert data["model"] == InpaintPipelineManager.DEFAULT_MODEL

        # Verify the returned image is valid
        result_img = _decode_b64_image(data["image"])
        assert result_img.size == (64, 64)

    def test_fill_with_dimensions(self, test_client):
        """POST /fill with explicit width/height resizes output."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "width": 128,
            "height": 96,
        })
        assert resp.status_code == 200
        result_img = _decode_b64_image(resp.json()["image"])
        assert result_img.size == (128, 96)

    def test_fill_with_seed(self, test_client):
        """POST /fill with explicit seed returns that seed."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "seed": 9999,
        })
        assert resp.status_code == 200
        assert resp.json()["seed"] == 9999

    def test_fill_with_all_params(self, test_client):
        """POST /fill with all parameters set."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "prompt": "a dog",
            "negative_prompt": "blurry",
            "num_inference_steps": 50,
            "guidance_scale": 10.0,
            "width": 256,
            "height": 256,
            "seed": 42,
        })
        assert resp.status_code == 200

    def test_fill_invalid_base64_image(self, test_client):
        """POST /fill with invalid base64 for image returns 400."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": "not-valid-base64!!!",
            "mask": _make_b64_mask(64, 64),
        })
        assert resp.status_code == 400

    def test_fill_invalid_base64_mask(self, test_client):
        """POST /fill with invalid base64 for mask returns 400."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": "not-valid-base64!!!",
        })
        assert resp.status_code == 400

    def test_fill_validation_steps_too_high(self, test_client):
        """num_inference_steps > 100 fails validation."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "num_inference_steps": 200,
        })
        assert resp.status_code == 422

    def test_fill_validation_steps_zero(self, test_client):
        """num_inference_steps < 1 fails validation."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "num_inference_steps": 0,
        })
        assert resp.status_code == 422

    def test_fill_validation_guidance_too_low(self, test_client):
        """guidance_scale < 1.0 fails validation."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "guidance_scale": 0.5,
        })
        assert resp.status_code == 422

    def test_fill_validation_width_too_small(self, test_client):
        """width < 64 fails validation."""
        resp = test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
            "width": 32,
            "height": 64,
        })
        assert resp.status_code == 422

    def test_fill_no_manager_returns_503(self, test_client_no_manager):
        """POST /fill returns 503 when no inpaint manager is configured."""
        resp = test_client_no_manager.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
        })
        assert resp.status_code == 503

    def test_status_loaded(self, test_client):
        """GET /status returns not_loaded initially (stub lazy-loads on fill)."""
        resp = test_client.get("/api/inpaint/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "not_loaded"
        assert data["model"] == InpaintPipelineManager.DEFAULT_MODEL

    def test_status_after_fill(self, test_client):
        """After a successful fill, status becomes loaded."""
        # Trigger a fill to load the stub model
        test_client.post("/api/inpaint/fill", json={
            "image": _make_b64_image(64, 64),
            "mask": _make_b64_mask(64, 64),
        })
        resp = test_client.get("/api/inpaint/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "loaded"

    def test_status_no_manager(self, test_client_no_manager):
        """GET /status returns not_configured when no manager."""
        resp = test_client_no_manager.get("/api/inpaint/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "not_configured"


# ---------------------------------------------------------------------------
# Base64 encoding/decoding round-trip tests
# ---------------------------------------------------------------------------


class TestBase64RoundTrip:
    """Test that images survive the base64 encode/decode cycle."""

    def test_rgb_roundtrip(self):
        """An RGB image encodes and decodes correctly."""
        from app.api.inpaint import _decode_image, _encode_image

        original = Image.new("RGB", (50, 30), (10, 20, 30))
        encoded = _encode_image(original)
        decoded = _decode_image(encoded)

        assert decoded.mode == "RGB"
        assert decoded.size == (50, 30)
        assert decoded.getpixel((0, 0)) == (10, 20, 30)

    def test_mask_roundtrip(self):
        """A grayscale mask encodes and decodes correctly."""
        from app.api.inpaint import _decode_mask

        original = Image.new("L", (40, 40), 200)
        # Encode as PNG (via RGB conversion in _encode_image)
        buf = io.BytesIO()
        original.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        decoded = _decode_mask(b64)
        assert decoded.mode == "L"
        assert decoded.size == (40, 40)
        assert decoded.getpixel((0, 0)) == 200

    def test_rgba_image_converts_to_rgb(self):
        """An RGBA image is converted to RGB on decode."""
        from app.api.inpaint import _decode_image

        original = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
        buf = io.BytesIO()
        original.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        decoded = _decode_image(b64)
        assert decoded.mode == "RGB"
