"""Tests for the enhancement module — RIFE + Real-ESRGAN manager + API."""
from __future__ import annotations

import base64
import io
import os
import tempfile

import pytest
from PIL import Image

from app.enhance.esrgan_model import ESRGANModel
from app.enhance.esrgan_model import packages_installed as _esrgan_packages_installed
from app.enhance.manager import EnhanceManager
from app.enhance.rife_model import RIFEModel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_test_video(
    output_path: str,
    num_frames: int = 5,
    width: int = 64,
    height: int = 48,
    fps: int = 16,
) -> str:
    """Create a minimal test video using imageio or ffmpeg.

    Returns the path to the created video file.
    """
    try:
        import imageio.v3 as iio
        import numpy as np

        frames = []
        for i in range(num_frames):
            # Create a frame with varying color for visual distinctness
            r = int(255 * i / max(num_frames - 1, 1))
            g = 128
            b = int(255 * (1 - i / max(num_frames - 1, 1)))
            frame = np.full((height, width, 3), [r, g, b], dtype=np.uint8)
            frames.append(frame)

        iio.imwrite(
            output_path,
            np.stack(frames),
            fps=fps,
            codec="libx264",
            plugin="pyav",
        )
        return output_path
    except ImportError:
        pass

    # Fallback: try ffmpeg
    import subprocess

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(num_frames):
            r = int(255 * i / max(num_frames - 1, 1))
            g = 128
            b = int(255 * (1 - i / max(num_frames - 1, 1)))
            img = Image.new("RGB", (width, height), (r, g, b))
            img.save(os.path.join(tmpdir, f"{i + 1:06d}.png"))

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-i", os.path.join(tmpdir, "%06d.png"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "23",
                output_path,
            ],
            capture_output=True,
            check=True,
        )

    return output_path


def _video_available() -> bool:
    """Check if we can create test videos (imageio or ffmpeg)."""
    try:
        import imageio.v3  # noqa: F401
        return True
    except ImportError:
        pass
    import shutil
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# RIFEModel — stub mode tests
# ---------------------------------------------------------------------------


class TestRIFEModelStub:
    """Test RIFEModel stub (PIL blend) behavior."""

    def test_init_defaults(self):
        model = RIFEModel(device="cpu")
        assert not model.is_loaded

    def test_stub_interpolate_single_mid(self):
        """Generate one intermediate frame via PIL blend."""
        model = RIFEModel(device="cpu")
        model._loaded = True  # simulate stub load

        frame1 = Image.new("RGB", (32, 32), (0, 0, 0))
        frame2 = Image.new("RGB", (32, 32), (255, 255, 255))

        mid_frames = model.interpolate_frames(frame1, frame2, num_mid=1)
        assert len(mid_frames) == 1
        assert mid_frames[0].size == (32, 32)
        # Check approximate mid-blend color
        r, g, b = mid_frames[0].getpixel((0, 0))
        assert 120 <= r <= 135  # ~127-128 from blend

    def test_stub_interpolate_multiple_mid(self):
        """Generate multiple intermediate frames."""
        model = RIFEModel(device="cpu")
        model._loaded = True

        frame1 = Image.new("RGB", (16, 16), (0, 0, 0))
        frame2 = Image.new("RGB", (16, 16), (255, 255, 255))

        mid_frames = model.interpolate_frames(frame1, frame2, num_mid=3)
        assert len(mid_frames) == 3

        # Verify monotonic brightness increase
        brightness = []
        for f in mid_frames:
            r, _, _ = f.getpixel((0, 0))
            brightness.append(r)
        assert brightness == sorted(brightness)

    def test_unload_when_not_loaded(self):
        """Unloading when not loaded is safe."""
        model = RIFEModel(device="cpu")
        model.unload()
        assert not model.is_loaded


# ---------------------------------------------------------------------------
# ESRGANModel — stub mode tests
# ---------------------------------------------------------------------------


class TestESRGANModelStub:
    """Test ESRGANModel stub (LANCZOS resize) behavior."""

    def test_init_defaults(self):
        model = ESRGANModel(device="cpu")
        assert not model.is_loaded

    def test_stub_upscale_2x(self):
        """Stub upscale doubles image dimensions."""
        model = ESRGANModel(device="cpu")
        model._loaded = True

        img = Image.new("RGB", (32, 24), (100, 150, 200))
        result = model.upscale_image(img, scale=2)
        assert result.size == (64, 48)

    def test_stub_upscale_4x(self):
        """Stub upscale 4x quadruples dimensions."""
        model = ESRGANModel(device="cpu")
        model._loaded = True

        img = Image.new("RGB", (16, 16), (50, 100, 150))
        result = model.upscale_image(img, scale=4)
        assert result.size == (64, 64)

    def test_unload_when_not_loaded(self):
        model = ESRGANModel(device="cpu")
        model.unload()
        assert not model.is_loaded


class TestPackagesInstalled:
    """packages_installed() — the side-effect-free pre-flight signal the
    Important 1/2 fix added so create_enhance_runtime() can detect "would
    silently fall back to LANCZOS" WITHOUT forcing a model load first."""

    def test_true_when_both_packages_importable(self, monkeypatch):
        from app.enhance import esrgan_model

        monkeypatch.setattr(
            esrgan_model.importlib.util, "find_spec", lambda name: object()
        )
        assert esrgan_model.packages_installed() is True

    def test_false_when_realesrgan_missing(self, monkeypatch):
        from app.enhance import esrgan_model

        def fake_find_spec(name):
            return None if name == "realesrgan" else object()

        monkeypatch.setattr(esrgan_model.importlib.util, "find_spec", fake_find_spec)
        assert esrgan_model.packages_installed() is False

    def test_false_when_basicsr_missing(self, monkeypatch):
        from app.enhance import esrgan_model

        def fake_find_spec(name):
            return None if name == "basicsr" else object()

        monkeypatch.setattr(esrgan_model.importlib.util, "find_spec", fake_find_spec)
        assert esrgan_model.packages_installed() is False

    def test_reflects_actual_dev_environment(self):
        """Sanity check against reality (no mocking): this dev environment
        does NOT have realesrgan/basicsr installed (absent from
        pyproject.toml/poetry.lock/Dockerfile.worker — the whole reason
        Important 1 exists), so this must return False here."""
        from app.enhance.esrgan_model import packages_installed

        assert packages_installed() is False


# ---------------------------------------------------------------------------
# EnhanceManager — stub mode tests
# ---------------------------------------------------------------------------


class TestEnhanceManagerStub:
    """Test EnhanceManager lifecycle in stub mode."""

    def test_init(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        assert not mgr.rife_loaded
        assert not mgr.esrgan_loaded

    @pytest.mark.asyncio
    async def test_ensure_rife_loaded(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.ensure_rife_loaded()
        assert mgr.rife_loaded

    @pytest.mark.asyncio
    async def test_ensure_esrgan_loaded(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.ensure_esrgan_loaded()
        assert mgr.esrgan_loaded

    @pytest.mark.asyncio
    async def test_ensure_loaded_idempotent(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.ensure_rife_loaded()
        await mgr.ensure_rife_loaded()
        assert mgr.rife_loaded

    @pytest.mark.asyncio
    async def test_unload_all(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.ensure_rife_loaded()
        await mgr.ensure_esrgan_loaded()
        assert mgr.rife_loaded
        assert mgr.esrgan_loaded

        await mgr.unload_all()
        assert not mgr.rife_loaded
        assert not mgr.esrgan_loaded

    @pytest.mark.asyncio
    async def test_unload_when_not_loaded(self):
        """Unloading when nothing is loaded is safe."""
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.unload_all()
        assert not mgr.rife_loaded
        assert not mgr.esrgan_loaded

    def test_list_capabilities(self):
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        caps = mgr.list_capabilities()
        assert len(caps) == 2
        assert caps[0]["name"] == "rife"
        assert caps[1]["name"] == "realesrgan"
        assert caps[0]["stub_mode"] is True

    def test_list_capabilities_exposes_real_model_available(self, monkeypatch):
        """Important 1/2 fix: the realesrgan capability entry must expose
        real_model_available (package-presence, independent of stub_mode) so
        runtimes/enhance_runtime.py's _should_enable() can gate on it."""
        from app.enhance import manager as manager_module

        monkeypatch.setattr(
            manager_module, "_esrgan_packages_installed", lambda: True
        )
        mgr = EnhanceManager(device="cpu", stub_mode=False)
        caps = mgr.list_capabilities()
        esrgan_cap = next(c for c in caps if c["name"] == "realesrgan")
        assert esrgan_cap["real_model_available"] is True

        monkeypatch.setattr(
            manager_module, "_esrgan_packages_installed", lambda: False
        )
        caps = mgr.list_capabilities()
        esrgan_cap = next(c for c in caps if c["name"] == "realesrgan")
        assert esrgan_cap["real_model_available"] is False

    @pytest.mark.asyncio
    async def test_upscale_image_reports_lanczos_stub_label(self):
        """stub_mode=True never sets self._esrgan._model -> upscale_image()
        must report the honest 'lanczos-stub' label, not claim 'realesrgan'
        for a resize the real model never touched (Important 1 fix)."""
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        img = Image.new("RGB", (10, 10), (1, 2, 3))
        result = await mgr.upscale_image(image=img, scale_factor=2)
        assert result["model"] == "lanczos-stub"

    @pytest.mark.skipif(
        not _esrgan_packages_installed(),
        reason=(
            "_upscale_real() converts through cv2 even for this fake "
            "RealESRGANer stand-in, and cv2 is not a declared dependency — "
            "it only rides along with a real realesrgan/basicsr install, "
            "which packages_installed() is the production signal for. "
            "Workers do not have these packages yet; the always-on "
            "coverage for that is test_upscale_image_reports_lanczos_stub_label."
        ),
    )
    @pytest.mark.asyncio
    async def test_upscale_image_reports_realesrgan_label_when_model_loaded(self):
        """When self._esrgan._model IS set (a real model loaded), the label
        must say so."""
        import numpy as np

        class _FakeRealESRGANer:
            """Minimal stand-in for realesrgan.RealESRGANer.enhance()."""

            def enhance(self, img_bgr, outscale=2):
                h, w = img_bgr.shape[:2]
                return np.zeros((h * outscale, w * outscale, 3), dtype=img_bgr.dtype), None

        mgr = EnhanceManager(device="cpu", stub_mode=True)
        await mgr.ensure_esrgan_loaded()
        mgr._esrgan._model = _FakeRealESRGANer()  # simulate a loaded RealESRGANer
        img = Image.new("RGB", (10, 10), (1, 2, 3))
        result = await mgr.upscale_image(image=img, scale_factor=2)
        assert result["model"] == "realesrgan"
        assert result["width"] == 20
        assert result["height"] == 20


# ---------------------------------------------------------------------------
# EnhanceManager — video processing (requires imageio or ffmpeg)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _video_available(), reason="No imageio or ffmpeg available")
class TestEnhanceManagerVideo:
    """Test actual video interpolation and upscaling in stub mode."""

    @pytest.mark.asyncio
    async def test_interpolate_video_stub(self):
        """Interpolate a video in stub mode and verify output exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "test_input.mp4")
            _create_test_video(input_path, num_frames=5, fps=16)

            output_path = os.path.join(tmpdir, "test_output.mp4")

            mgr = EnhanceManager(device="cpu", stub_mode=True)
            result = await mgr.interpolate_video(
                input_path=input_path,
                target_fps=32,
                output_path=output_path,
            )

            assert result["output_path"] == output_path
            assert os.path.exists(output_path)
            assert result["original_frames"] == 5
            assert result["output_frames"] > 5
            assert result["target_fps"] == 32
            assert result["processing_time"] >= 0

    @pytest.mark.asyncio
    async def test_upscale_video_stub(self):
        """Upscale a video in stub mode and verify output exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "test_input.mp4")
            _create_test_video(input_path, num_frames=3, width=32, height=24, fps=16)

            output_path = os.path.join(tmpdir, "test_output.mp4")

            mgr = EnhanceManager(device="cpu", stub_mode=True)
            result = await mgr.upscale_video(
                input_path=input_path,
                scale_factor=2,
                output_path=output_path,
            )

            assert result["output_path"] == output_path
            assert os.path.exists(output_path)
            assert result["scale_factor"] == 2
            assert result["original_resolution"] == "32x24"
            assert result["output_resolution"] == "64x48"
            assert result["processing_time"] >= 0

    @pytest.mark.asyncio
    async def test_interpolate_auto_output_path(self):
        """Interpolation generates output path when none provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "test_input.mp4")
            _create_test_video(input_path, num_frames=4, fps=16)

            mgr = EnhanceManager(device="cpu", stub_mode=True)
            result = await mgr.interpolate_video(
                input_path=input_path,
                target_fps=32,
            )

            assert result["output_path"]
            assert os.path.exists(result["output_path"])

    @pytest.mark.asyncio
    async def test_interpolate_too_few_frames(self):
        """Interpolating a 1-frame video raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "single.mp4")
            _create_test_video(input_path, num_frames=1, fps=16)

            mgr = EnhanceManager(device="cpu", stub_mode=True)
            with pytest.raises(ValueError, match="fewer than 2 frames"):
                await mgr.interpolate_video(input_path=input_path, target_fps=30)


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------


class _MockSmartQueue:
    """Passthrough mock — executes task immediately without queuing."""

    async def submit(self, func, *args, category=None, model_key="", **kwargs):
        return await func(*args, **kwargs)


@pytest.fixture
def enhance_client():
    """Create a FastAPI test client with enhance manager in stub mode."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.enhance import router

    app = FastAPI()
    app.include_router(router, prefix="/api")

    mgr = EnhanceManager(device="cpu", stub_mode=True)
    app.state.enhance_manager = mgr
    app.state.smart_queue = _MockSmartQueue()

    return TestClient(app)


@pytest.fixture
def enhance_client_no_manager():
    """Create a FastAPI test client with NO enhance manager."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.enhance import router

    app = FastAPI()
    app.include_router(router, prefix="/api")

    return TestClient(app)


class TestEnhanceAPI:
    """Test the enhance API endpoints."""

    def test_status_ready(self, enhance_client):
        """GET /api/enhance/status returns capabilities list."""
        resp = enhance_client.get("/api/enhance/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert len(data["capabilities"]) == 2
        assert data["capabilities"][0]["name"] == "rife"
        assert data["capabilities"][1]["name"] == "realesrgan"

    def test_status_no_manager(self, enhance_client_no_manager):
        """GET /api/enhance/status returns not_configured when no manager."""
        resp = enhance_client_no_manager.get("/api/enhance/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "not_configured"

    def test_interpolate_no_manager(self, enhance_client_no_manager):
        """POST /api/enhance/interpolate returns 503 when no manager."""
        resp = enhance_client_no_manager.post(
            "/api/enhance/interpolate",
            json={"video_path": "/tmp/test.mp4"},
        )
        assert resp.status_code == 503

    def test_upscale_no_manager(self, enhance_client_no_manager):
        """POST /api/enhance/upscale returns 503 when no manager."""
        resp = enhance_client_no_manager.post(
            "/api/enhance/upscale",
            json={"video_path": "/tmp/test.mp4"},
        )
        assert resp.status_code == 503

    @pytest.mark.skipif(
        not _video_available(), reason="No imageio or ffmpeg available"
    )
    def test_interpolate_endpoint(self, enhance_client):
        """POST /api/enhance/interpolate with valid video returns 200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "test.mp4")
            output_path = os.path.join(tmpdir, "output.mp4")
            _create_test_video(input_path, num_frames=4, fps=16)

            resp = enhance_client.post(
                "/api/enhance/interpolate",
                json={
                    "video_path": input_path,
                    "target_fps": 32,
                    "output_filename": output_path,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "completed"
            assert data["processing_time"] >= 0
            assert data["details"]["original_frames"] == 4
            assert data["details"]["target_fps"] == 32

    @pytest.mark.skipif(
        not _video_available(), reason="No imageio or ffmpeg available"
    )
    def test_upscale_endpoint(self, enhance_client):
        """POST /api/enhance/upscale with valid video returns 200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "test.mp4")
            output_path = os.path.join(tmpdir, "output.mp4")
            _create_test_video(
                input_path, num_frames=3, width=32, height=24, fps=16,
            )

            resp = enhance_client.post(
                "/api/enhance/upscale",
                json={
                    "video_path": input_path,
                    "scale_factor": 2,
                    "output_filename": output_path,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "completed"
            assert data["details"]["scale_factor"] == 2
            assert data["details"]["original_resolution"] == "32x24"
            assert data["details"]["output_resolution"] == "64x48"

    def test_interpolate_validation_fps_too_high(self, enhance_client):
        """target_fps > 120 fails validation."""
        resp = enhance_client.post(
            "/api/enhance/interpolate",
            json={"video_path": "/tmp/test.mp4", "target_fps": 200},
        )
        assert resp.status_code == 422

    def test_upscale_validation_scale_too_high(self, enhance_client):
        """scale_factor > 4 fails validation."""
        resp = enhance_client.post(
            "/api/enhance/upscale",
            json={"video_path": "/tmp/test.mp4", "scale_factor": 8},
        )
        assert resp.status_code == 422

    def test_interpolate_validation_missing_path(self, enhance_client):
        """Missing video_path fails validation."""
        resp = enhance_client.post(
            "/api/enhance/interpolate",
            json={"target_fps": 30},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/enhance/image -- single-image upscale (base64-in/base64-out,
# same shape as /api/inpaint/fill and /api/segment/image)
# ---------------------------------------------------------------------------


def _b64_png(width: int, height: int, color=(100, 150, 200)) -> str:
    """Base64-encode a solid-color PNG of the given size (test fixture)."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestImageUpscaleAPI:
    """Test POST /api/enhance/image."""

    def test_upscale_image_endpoint_2x(self, enhance_client):
        """2x upscale of a 100x80 image returns a 200x160 result plus both
        resolutions (needed by the caller to bill by output megapixels)."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": _b64_png(100, 80), "scale_factor": 2},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["original_width"] == 100
        assert data["original_height"] == 80
        assert data["width"] == 200
        assert data["height"] == 160
        assert data["scale_factor"] == 2
        # enhance_client's manager is stub_mode=True, so self._esrgan._model
        # never gets set to a real RealESRGANer -> upscale_image() must
        # report the honest "lanczos-stub" label, not claim "realesrgan" for
        # a resize the real model never touched (see Important 1 fix).
        assert data["model"] == "lanczos-stub"
        assert data["processing_time"] >= 0

        # The returned image really is 200x160 (decode and check, don't just
        # trust the reported fields).
        result_bytes = base64.b64decode(data["image"])
        result_img = Image.open(io.BytesIO(result_bytes))
        assert result_img.size == (200, 160)

    def test_upscale_image_endpoint_4x(self, enhance_client):
        """4x upscale of a 50x50 image returns a 200x200 result."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": _b64_png(50, 50), "scale_factor": 4},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["width"] == 200
        assert data["height"] == 200

    def test_upscale_image_default_scale_factor(self, enhance_client):
        """scale_factor defaults to 2 when omitted."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": _b64_png(10, 10)},
        )
        assert resp.status_code == 200
        assert resp.json()["scale_factor"] == 2

    def test_upscale_image_validation_scale_too_high(self, enhance_client):
        """scale_factor > 4 fails validation, same bound as video upscale."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": _b64_png(10, 10), "scale_factor": 8},
        )
        assert resp.status_code == 422

    def test_upscale_image_invalid_base64(self, enhance_client):
        """Malformed image data returns 400, not a 500."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": "not-valid-base64!!!", "scale_factor": 2},
        )
        assert resp.status_code == 400

    def test_upscale_image_source_too_large_is_rejected(self, enhance_client):
        """Minor 6: a 4000x3000 (12 MP) source — the reviewer's own example
        of the blow-up scenario (16000x12000 at scale_factor=4) — must be
        rejected with 413, before it ever reaches the queue/model."""
        resp = enhance_client.post(
            "/api/enhance/image",
            json={"image": _b64_png(4000, 3000), "scale_factor": 4},
        )
        assert resp.status_code == 413
        assert "MP" in resp.json()["detail"]

    def test_upscale_image_source_at_cap_is_allowed(self, enhance_client):
        """A source right at (not over) the 8 MP cap must still work."""
        resp = enhance_client.post(
            # 2828x2828 ≈ 8.0 MP, just under the cap.
            "/api/enhance/image",
            json={"image": _b64_png(2828, 2828), "scale_factor": 2},
        )
        assert resp.status_code == 200

    def test_upscale_image_no_manager(self, enhance_client_no_manager):
        """POST /api/enhance/image returns 503 when no manager."""
        resp = enhance_client_no_manager.post(
            "/api/enhance/image",
            json={"image": _b64_png(10, 10), "scale_factor": 2},
        )
        assert resp.status_code == 503

    def test_upscale_image_no_smart_queue(self):
        """POST /api/enhance/image returns 503 when no SmartQueue."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.enhance import router

        app = FastAPI()
        app.include_router(router, prefix="/api")
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        app.state.enhance_manager = mgr
        # No smart_queue in app.state

        client = TestClient(app)
        resp = client.post(
            "/api/enhance/image",
            json={"image": _b64_png(10, 10), "scale_factor": 2},
        )
        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_manager_reuses_same_esrgan_instance_as_video_path(self):
        """upscale_image() and upscale_video() must share one ESRGANModel —
        no second model load, no double VRAM cost."""
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        esrgan_before = mgr._esrgan  # the instance upscale_video() also uses
        img = Image.new("RGB", (32, 24), (10, 20, 30))

        result = await mgr.upscale_image(image=img, scale_factor=2)

        assert result["original_width"] == 32
        assert result["original_height"] == 24
        assert result["width"] == 64
        assert result["height"] == 48
        assert mgr.esrgan_loaded
        # upscale_image() loaded (or reused) the SAME object identity that
        # __init__ wired up for upscale_video() — no second instance created.
        assert mgr._esrgan is esrgan_before

        # Calling it again does not reload the model (idempotent, cached).
        result2 = await mgr.upscale_image(image=img, scale_factor=2)
        assert mgr._esrgan is esrgan_before
        assert result2["width"] == 64


# ---------------------------------------------------------------------------
# GPU lock conflict test
# ---------------------------------------------------------------------------


class TestEnhanceSmartQueue:
    """Test that SmartQueue absence returns 503."""

    def test_interpolate_no_smart_queue(self):
        """POST /api/enhance/interpolate returns 503 when no SmartQueue."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.enhance import router

        app = FastAPI()
        app.include_router(router, prefix="/api")
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        app.state.enhance_manager = mgr
        # No smart_queue in app.state

        client = TestClient(app)
        resp = client.post(
            "/api/enhance/interpolate",
            json={"video_path": "/tmp/test.mp4", "target_fps": 30},
        )
        assert resp.status_code == 503

    def test_upscale_no_smart_queue(self):
        """POST /api/enhance/upscale returns 503 when no SmartQueue."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.enhance import router

        app = FastAPI()
        app.include_router(router, prefix="/api")
        mgr = EnhanceManager(device="cpu", stub_mode=True)
        app.state.enhance_manager = mgr
        # No smart_queue in app.state

        client = TestClient(app)
        resp = client.post(
            "/api/enhance/upscale",
            json={"video_path": "/tmp/test.mp4", "scale_factor": 2},
        )
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# JobManager integration — SmartQueue wiring
# ---------------------------------------------------------------------------


class TestJobManagerSmartQueueWiring:
    """Test that JobManager accepts SmartQueue reference."""

    def test_constructor_accepts_smart_queue(self):
        """JobManager stores SmartQueue reference from constructor."""
        from unittest.mock import MagicMock

        from app.services.job_manager import JobManager

        queue = _MockSmartQueue()
        jm = JobManager(
            output_manager=MagicMock(),
            smart_queue=queue,
            wan2gp_path="/tmp/fake",
        )
        assert jm._smart_queue is queue
