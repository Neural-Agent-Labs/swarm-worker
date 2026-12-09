"""Tests for wangp_session — adapter between our API and WanGP's shared/api.py."""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.schemas import GenerateRequest

# ---------------------------------------------------------------------------
# TestBuildSettings
# ---------------------------------------------------------------------------

class TestBuildSettings:
    """Verify GenerateRequest → flat settings dict conversion."""

    def test_minimal_request(self):
        """Minimal request maps required fields correctly."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(prompt="a cat walking")
        settings = build_generation_settings(req)

        assert settings["prompt"] == "a cat walking"
        assert settings["negative_prompt"] == ""
        assert settings["model_type"] == "ltx2_distilled_gguf_q4_k_m"
        assert settings["resolution"] == "832x480"
        assert settings["video_length"] == 81
        assert settings["force_fps"] == "16"  # String, not int
        assert settings["seed"] == -1
        assert settings["num_inference_steps"] == 8
        assert settings["guidance_scale"] == 1.0
        assert "image_start" not in settings
        assert "output_filename" not in settings
        assert "scene_id" not in settings

    def test_all_fields_mapped(self):
        """All GenerateRequest fields are present in settings."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(
            prompt="sunset over ocean",
            negative_prompt="blurry, low quality",
            model_type="wan2.2_i2v",
            scene_id="scene_001",
            resolution="1280x720",
            video_length=120,
            fps=24,
            seed=42,
            num_inference_steps=20,
            guidance_scale=7.5,
            output_filename="sunset.mp4",
        )
        settings = build_generation_settings(req)

        assert settings["prompt"] == "sunset over ocean"
        assert settings["negative_prompt"] == "blurry, low quality"
        assert settings["model_type"] == "wan2.2_i2v"
        assert settings["scene_id"] == "scene_001"
        assert settings["resolution"] == "1280x720"
        assert settings["video_length"] == 120
        assert settings["force_fps"] == "24"
        assert settings["seed"] == 42
        assert settings["num_inference_steps"] == 20
        assert settings["guidance_scale"] == 7.5
        assert settings["output_filename"] == "sunset.mp4"

    def test_extra_params_merged(self):
        """extra_params dict is merged into settings, overriding defaults."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(
            prompt="test",
            extra_params={
                "custom_key": "custom_value",
                "seed": 999,  # Override
            },
        )
        settings = build_generation_settings(req)

        assert settings["custom_key"] == "custom_value"
        assert settings["seed"] == 999  # extra_params overrides

    def test_image_start_as_path(self):
        """Existing file path is passed through directly."""
        from app.services.wangp_session import build_generation_settings

        # Create a real temp file to pass the exists() check
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"fake png")
            tmp_path = f.name

        try:
            req = GenerateRequest(prompt="test", image_start=tmp_path)
            settings = build_generation_settings(req)

            assert "image_start" in settings
            assert Path(settings["image_start"]).exists()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_image_start_as_base64(self):
        """Base64-encoded image is decoded and saved to temp file."""
        from app.services.wangp_session import build_generation_settings

        # Create a fake PNG with valid magic bytes
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        b64_data = f"data:image/png;base64,{base64.b64encode(fake_png).decode()}"

        req = GenerateRequest(prompt="test", image_start=b64_data)
        settings = build_generation_settings(req)

        assert "image_start" in settings
        saved_path = Path(settings["image_start"])
        assert saved_path.exists()
        assert saved_path.suffix == ".png"

        # Clean up
        saved_path.unlink(missing_ok=True)

    def test_image_start_none_excluded(self):
        """When image_start is None, it's not in settings."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(prompt="test", image_start=None)
        settings = build_generation_settings(req)
        assert "image_start" not in settings

    def test_image_end_as_path(self):
        """Existing file path for image_end is passed through directly."""
        from app.services.wangp_session import build_generation_settings

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"fake png")
            tmp_path = f.name

        try:
            req = GenerateRequest(prompt="test", image_end=tmp_path)
            settings = build_generation_settings(req)

            assert "image_end" in settings
            assert Path(settings["image_end"]).exists()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_image_end_as_base64(self):
        """Base64-encoded image_end is decoded and saved to temp file."""
        from app.services.wangp_session import build_generation_settings

        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        b64_data = f"data:image/png;base64,{base64.b64encode(fake_png).decode()}"

        req = GenerateRequest(prompt="test", image_end=b64_data)
        settings = build_generation_settings(req)

        assert "image_end" in settings
        saved_path = Path(settings["image_end"])
        assert saved_path.exists()
        assert saved_path.suffix == ".png"
        saved_path.unlink(missing_ok=True)

    def test_image_end_none_excluded(self):
        """When image_end is None, it's not in settings."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(prompt="test", image_end=None)
        settings = build_generation_settings(req)
        assert "image_end" not in settings

    def test_both_images_set(self):
        """Both image_start and image_end can be set simultaneously."""
        from app.services.wangp_session import build_generation_settings

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f1:
            f1.write(b"fake start")
            start_path = f1.name
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f2:
            f2.write(b"fake end")
            end_path = f2.name

        try:
            req = GenerateRequest(prompt="test", image_start=start_path, image_end=end_path)
            settings = build_generation_settings(req)

            assert "image_start" in settings
            assert "image_end" in settings
            assert settings["image_start"] != settings["image_end"]
        finally:
            Path(start_path).unlink(missing_ok=True)
            Path(end_path).unlink(missing_ok=True)

    def test_fps_is_string(self):
        """force_fps must be a string, not an int."""
        from app.services.wangp_session import build_generation_settings

        req = GenerateRequest(prompt="test", fps=30)
        settings = build_generation_settings(req)
        assert isinstance(settings["force_fps"], str)
        assert settings["force_fps"] == "30"


# ---------------------------------------------------------------------------
# TestMapProgress
# ---------------------------------------------------------------------------

class TestMapProgress:
    """Verify ProgressUpdate → normalized dict mapping."""

    def test_basic_progress(self):
        """Standard progress event maps correctly."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "sampling"
        event.status = "running"
        event.progress = 50
        event.current_step = 10
        event.total_steps = 20

        result = map_progress_event(event)

        assert result["progress"] == 0.5
        assert result["phase"] == "sampling"
        assert "10/20" in result["progress_text"]

    def test_zero_progress(self):
        """Zero progress maps to 0.0."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "loading"
        event.status = "initializing"
        event.progress = 0
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress"] == 0.0
        assert result["phase"] == "loading"

    def test_full_progress(self):
        """100% progress maps to 1.0."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "complete"
        event.status = "done"
        event.progress = 100
        event.current_step = 20
        event.total_steps = 20

        result = map_progress_event(event)

        assert result["progress"] == 1.0

    def test_over_100_clamped(self):
        """Progress > 100 is clamped to 1.0."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "post"
        event.status = ""
        event.progress = 150
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress"] == 1.0

    def test_negative_clamped(self):
        """Negative progress is clamped to 0.0."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "init"
        event.status = ""
        event.progress = -10
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress"] == 0.0

    def test_none_progress_treated_as_zero(self):
        """None progress is treated as 0."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "init"
        event.status = "starting"
        event.progress = None
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress"] == 0.0

    def test_progress_text_without_steps(self):
        """Without step info, progress_text uses phase and status."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "encoding"
        event.status = "processing frames"
        event.progress = 75
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress_text"] == "encoding: processing frames"

    def test_progress_text_phase_only(self):
        """With only phase (no status, no steps), text is just the phase."""
        from app.services.wangp_session import map_progress_event

        event = MagicMock()
        event.phase = "vae_decode"
        event.status = ""
        event.progress = 90
        event.current_step = None
        event.total_steps = None

        result = map_progress_event(event)

        assert result["progress_text"] == "vae_decode"


# ---------------------------------------------------------------------------
# TestCollectOutputFiles
# ---------------------------------------------------------------------------

class TestCollectOutputFiles:
    """Verify output file collection from GenerationResult."""

    def test_basic_collection(self):
        """Generated file paths are collected with path and filename."""
        from app.services.wangp_session import collect_output_files

        result = MagicMock()
        result.generated_files = ["/output/scene_001/take_1.mp4", "/output/scene_001/take_2.mp4"]

        files = collect_output_files(result)

        assert len(files) == 2
        assert files[0]["filename"] == "take_1.mp4"
        assert files[1]["filename"] == "take_2.mp4"
        assert "path" in files[0]

    def test_empty_result(self):
        """Empty generated_files returns empty list."""
        from app.services.wangp_session import collect_output_files

        result = MagicMock()
        result.generated_files = []

        files = collect_output_files(result)
        assert files == []

    def test_none_generated_files(self):
        """None generated_files returns empty list."""
        from app.services.wangp_session import collect_output_files

        result = MagicMock()
        result.generated_files = None

        files = collect_output_files(result)
        assert files == []


# ---------------------------------------------------------------------------
# TestResolveImageStart
# ---------------------------------------------------------------------------

class TestResolveImage:
    """Verify image resolution logic (_resolve_image)."""

    def test_none_returns_none(self):
        from app.services.wangp_session import _resolve_image

        assert _resolve_image(None) is None

    def test_existing_file_path(self):
        from app.services.wangp_session import _resolve_image

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"fake jpg")
            tmp_path = f.name

        try:
            result = _resolve_image(tmp_path)
            assert Path(result).exists()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_base64_data_uri(self):
        from app.services.wangp_session import _resolve_image

        fake_jpg = b"\xff\xd8\xff\xe0" + b"\x00" * 100
        data_uri = f"data:image/jpeg;base64,{base64.b64encode(fake_jpg).decode()}"

        result = _resolve_image(data_uri)
        assert result is not None
        p = Path(result)
        assert p.exists()
        assert p.suffix == ".jpg"
        p.unlink(missing_ok=True)

    def test_url_passthrough(self):
        """URLs that don't exist as files are passed through as-is."""
        from app.services.wangp_session import _resolve_image

        url = "https://example.com/image.png"
        result = _resolve_image(url)
        assert result == url


# ---------------------------------------------------------------------------
# TestRunGenerationAsync
# ---------------------------------------------------------------------------

class TestRunGenerationAsync:
    """Verify async generation wrapper."""

    @pytest.mark.asyncio
    async def test_calls_run_task_in_executor(self):
        """run_generation_async should call session.run_task via executor."""
        from app.services import wangp_session

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.generated_files = ["/out/video.mp4"]

        mock_session = MagicMock()
        mock_session.run_task = MagicMock(return_value=mock_result)

        # Patch init to return our mock session
        with patch.object(wangp_session, "init_wangp_session", new_callable=AsyncMock, return_value=mock_session):
            result = await wangp_session.run_generation_async({"prompt": "test"})

        assert result.success is True
        mock_session.run_task.assert_called_once_with({"prompt": "test"})


# ---------------------------------------------------------------------------
# TestInitSession
# ---------------------------------------------------------------------------

class TestInitSession:
    """Verify session initialization."""

    @pytest.mark.asyncio
    async def test_singleton_pattern(self):
        """init_wangp_session returns the same instance on repeated calls."""
        from app.services import wangp_session

        mock_session_cls = MagicMock(return_value=MagicMock())

        # Reset singleton
        wangp_session._session = None

        with (
            patch.object(wangp_session, "_ensure_wgp_path"),
            patch.dict("sys.modules", {"shared.api": MagicMock(WanGPSession=mock_session_cls)}),
        ):
            s1 = await wangp_session.init_wangp_session()
            s2 = await wangp_session.init_wangp_session()

        assert s1 is s2
        # Constructor called only once
        mock_session_cls.assert_called_once()

        # Clean up singleton
        wangp_session._session = None

    @pytest.mark.asyncio
    async def test_close_session_clears_singleton(self):
        """close_session should clear the cached session."""
        from app.services import wangp_session

        mock_session = MagicMock()
        mock_session.close = MagicMock()
        wangp_session._session = mock_session

        await wangp_session.close_session()

        assert wangp_session._session is None
        mock_session.close.assert_called_once()
