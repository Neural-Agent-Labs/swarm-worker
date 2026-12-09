"""Tests for the Wan2GP model registry and model API endpoints.

All tests work WITHOUT the actual Wan2GP submodule — they use
temporary directories with sample JSON config files.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.generate import router
from app.models.schemas import ModelsResponse
from app.services.model_registry import ModelRegistry, _parse_config

# ---------------------------------------------------------------------------
# ModelRegistry unit tests
# ---------------------------------------------------------------------------


class TestModelRegistryLoad:
    """Tests for ModelRegistry.load()."""

    def test_load_finds_json_files(self, loaded_registry: ModelRegistry) -> None:
        """Registry loads valid JSON configs and ignores malformed ones."""
        # 7 valid configs (broken.json and no_model.json are skipped)
        assert loaded_registry.total == 7

    def test_load_nonexistent_dir(self) -> None:
        """Registry returns 0 and stays empty for a missing directory."""
        registry = ModelRegistry()
        count = registry.load("/nonexistent/path/to/defaults")
        assert count == 0
        assert registry.total == 0
        assert registry.get_all_models() == []

    def test_load_empty_dir(self) -> None:
        """Registry returns 0 for an empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = ModelRegistry()
            count = registry.load(tmpdir)
            assert count == 0

    def test_load_skips_malformed_json(self, sample_defaults_dir: Path) -> None:
        """Malformed JSON files are skipped without crashing."""
        registry = ModelRegistry()
        count = registry.load(sample_defaults_dir)
        # broken.json and no_model.json should be skipped
        assert count == 7

    def test_load_skips_no_model_section(self, sample_defaults_dir: Path) -> None:
        """JSON without a 'model' section is skipped."""
        registry = ModelRegistry()
        registry.load(sample_defaults_dir)
        assert registry.get_model("no_model") is None


class TestModelRegistryQueries:
    """Tests for ModelRegistry query methods."""

    def test_get_all_models_returns_sorted(self, loaded_registry: ModelRegistry) -> None:
        """get_all_models() returns models sorted by name."""
        models = loaded_registry.get_all_models()
        names = [m.name for m in models]
        assert names == sorted(names, key=str.lower)

    def test_get_model_by_type(self, loaded_registry: ModelRegistry) -> None:
        """get_model() returns correct model for known type."""
        t2v = loaded_registry.get_model("t2v")
        assert t2v is not None
        assert t2v.model_type == "t2v"
        assert t2v.name == "Wan2.1 Text2video 14B"
        assert t2v.architecture == "t2v"

    def test_get_model_unknown_returns_none(self, loaded_registry: ModelRegistry) -> None:
        """get_model() returns None for unknown model_type."""
        assert loaded_registry.get_model("nonexistent_model") is None

    def test_get_families(self, loaded_registry: ModelRegistry) -> None:
        """get_families() returns a sorted deduplicated list."""
        families = loaded_registry.get_families()
        assert isinstance(families, list)
        assert len(families) > 0
        # Should be sorted
        assert families == sorted(families)
        # wan and hunyuan should be present
        assert "wan" in families
        assert "hunyuan" in families

    def test_get_models_by_family(self, loaded_registry: ModelRegistry) -> None:
        """get_models_by_family() filters correctly."""
        wan_models = loaded_registry.get_models_by_family("wan")
        assert len(wan_models) >= 3  # t2v, i2v, i2v_720p, t2v_2_2
        for m in wan_models:
            assert m.family == "wan"

    def test_get_models_by_category(self, loaded_registry: ModelRegistry) -> None:
        """get_models_by_category() filters correctly."""
        video_models = loaded_registry.get_models_by_category("video")
        image_models = loaded_registry.get_models_by_category("image")
        audio_models = loaded_registry.get_models_by_category("audio")

        assert len(video_models) >= 1
        assert len(image_models) >= 1
        assert len(audio_models) >= 1

        for m in video_models:
            assert m.category == "video"
        for m in image_models:
            assert m.category == "image"
        for m in audio_models:
            assert m.category == "audio"


class TestModelConstraintsParsing:
    """Tests for constraint extraction from JSON configs."""

    def test_t2v_constraints(self, loaded_registry: ModelRegistry) -> None:
        """T2V model should not support image input."""
        t2v = loaded_registry.get_model("t2v")
        assert t2v is not None
        assert t2v.constraints.supports_image_input is False
        assert t2v.constraints.image_only is False

    def test_i2v_constraints(self, loaded_registry: ModelRegistry) -> None:
        """I2V model should support image input."""
        i2v = loaded_registry.get_model("i2v")
        assert i2v is not None
        assert i2v.constraints.supports_image_input is True
        assert i2v.constraints.image_only is False

    def test_i2v_720p_resolution(self, loaded_registry: ModelRegistry) -> None:
        """I2V 720p model should have 1280x720 default resolution."""
        i2v_720p = loaded_registry.get_model("i2v_720p")
        assert i2v_720p is not None
        assert i2v_720p.constraints.default_resolution == "1280x720"

    def test_flux_image_only(self, loaded_registry: ModelRegistry) -> None:
        """Flux model should be marked as image_only."""
        flux = loaded_registry.get_model("flux")
        assert flux is not None
        assert flux.constraints.image_only is True
        assert flux.category == "image"

    def test_flux_available_resolutions(self, loaded_registry: ModelRegistry) -> None:
        """Flux model should have parsed available resolutions."""
        flux = loaded_registry.get_model("flux")
        assert flux is not None
        assert flux.constraints.available_resolutions is not None
        assert "1024x1024" in flux.constraints.available_resolutions
        assert "768x1024" in flux.constraints.available_resolutions

    def test_hunyuan_all_params(self, loaded_registry: ModelRegistry) -> None:
        """Hunyuan model should have all generation params extracted."""
        hy = loaded_registry.get_model("hunyuan_1_5_480_t2v")
        assert hy is not None
        assert hy.constraints.default_resolution == "832x480"
        assert hy.constraints.default_video_length == 97
        assert hy.constraints.default_num_inference_steps == 30
        assert hy.constraints.default_guidance_scale == 6.0
        assert hy.constraints.default_flow_shift == 5.0

    def test_chatterbox_audio_category(self, loaded_registry: ModelRegistry) -> None:
        """Chatterbox should be categorized as audio."""
        cb = loaded_registry.get_model("chatterbox")
        assert cb is not None
        assert cb.category == "audio"
        assert cb.family == "chatterbox"

    def test_t2v_2_2_group(self, loaded_registry: ModelRegistry) -> None:
        """Wan2.2 T2V should have group field set."""
        t2v22 = loaded_registry.get_model("t2v_2_2")
        assert t2v22 is not None
        assert t2v22.group == "wan2_2"
        assert t2v22.family == "wan"


class TestModelClassification:
    """Category and family classification, as reworked in the 12.3456 re-vendor.

    Uses synthetic configs so these run without the Wan2GP tree, like the rest
    of this module. The invariants guarded here are the ones that silently rot
    on a re-vendor: audio and image models falling through to "video", and
    family being guessed from the model's *name* instead of the upstream handler
    that actually owns the architecture.
    """

    @staticmethod
    def _parse(architecture: str, **extra):
        """Build a minimal config and run it through the real parser."""
        model_section = {"name": f"test {architecture}", "architecture": architecture}
        model_section.update(extra.pop("model", {}))
        data = {"model": model_section, **extra}
        info = _parse_config(data, f"{architecture}.json")
        assert info is not None
        return info

    # -- data-driven signals: these must work for an unseen architecture ------

    def test_duration_seconds_implies_audio(self) -> None:
        """duration_seconds is set by every audio handler and by no other.

        This is the signal that survives a re-vendor: a brand-new TTS/music
        family is classified correctly before anyone updates the tables.
        """
        info = self._parse("some_future_tts_model_v9", duration_seconds=30)
        assert info.category == "audio"

    def test_image_outputs_flag_implies_image(self) -> None:
        """model.image_outputs is the same flag the engine uses for image mode."""
        info = self._parse("some_future_image_model_v9", model={"image_outputs": True})
        assert info.category == "image"
        assert info.constraints.image_only is True

    def test_unknown_architecture_falls_back_to_video(self) -> None:
        """Documents the current _fallback_category() policy.

        Change this test when that policy changes — see the TODO(policy) note in
        model_registry._fallback_category.
        """
        info = self._parse("totally_unknown_architecture")
        assert info.category == "video"
        assert info.family == "other"

    # -- image families that only declare image_outputs in Python -------------

    @pytest.mark.parametrize(
        ("architecture", "family"),
        [
            ("krea2_turbo", "krea2"),
            ("krea2_raw_edit", "krea2"),
            ("z_image", "z_image"),
            ("z_image_control2_1", "z_image"),
            ("hidream_o1", "hidream"),
            ("ideogram4", "ideogram4"),
            ("qwen_image_20B", "qwen"),
            ("qwen_image_edit_plus_20B", "qwen"),
            ("chrono_edit", "wan"),
        ],
    )
    def test_image_families(self, architecture: str, family: str) -> None:
        info = self._parse(architecture)
        assert info.category == "image", architecture
        assert info.family == family, architecture

    # -- audio families ------------------------------------------------------

    @pytest.mark.parametrize(
        ("architecture", "family"),
        [
            ("stable_audio3_small", "stable_audio3"),
            ("qwen3_tts_base", "qwen3_tts"),
            ("index_tts2", "index_tts2"),
            ("kugelaudio_0_open", "kugelaudio"),
            ("omnivoice", "omnivoice"),
            # No duration_seconds in its config — table entry is what saves it.
            ("heartmula_oss_3b", "heartmula"),
            # Owned by models/ltx2/ltx_audio_tts_handler.py, so family is ltx.
            ("dramabox_audio", "ltx"),
            ("scenema_audio", "ltx"),
        ],
    )
    def test_audio_families(self, architecture: str, family: str) -> None:
        info = self._parse(architecture)
        assert info.category == "audio", architecture
        assert info.family == family, architecture

    # -- families whose names actively mislead --------------------------------

    @pytest.mark.parametrize(
        ("architecture", "family"),
        [
            # models/ltx2/ltx2_handler.py owns it, despite the unrelated name.
            ("joyai_echo", "ltx"),
            # All Wan, via wan_handler.py / df_handler.py.
            ("kiwi_edit", "wan"),
            ("scail", "wan"),
            ("scail2_14B", "wan"),
            ("recam_1.3B", "wan"),
            ("vace_14B", "wan"),
            ("sky_df_14B", "wan"),
            ("magi_human", "magi_human"),
        ],
    )
    def test_handler_owned_families(self, architecture: str, family: str) -> None:
        """Family must follow the owning upstream handler, not the name."""
        assert self._parse(architecture).family == family, architecture

    def test_image_only_always_agrees_with_category(self) -> None:
        """constraints.image_only and category must never disagree.

        Before the re-vendor they could: a config carrying image_outputs=True
        whose architecture was absent from _IMAGE_ONLY_ARCHITECTURES got
        image_only=True while category stayed "video".
        """
        cases = [
            self._parse("ideogram4"),
            self._parse("qwen_image_20B", model={"image_outputs": True}),
            self._parse("t2v"),
            self._parse("stable_audio3_small"),
            self._parse("brand_new_thing", model={"image_outputs": True}),
        ]
        for info in cases:
            assert info.constraints.image_only == (info.category == "image"), info.model_type


class TestModelInfoSchema:
    """Tests for ModelInfo model_type correctness."""

    def test_model_type_matches_filename(self, loaded_registry: ModelRegistry) -> None:
        """model_type should match the JSON filename stem."""
        for model in loaded_registry.get_all_models():
            stem = Path(model.config_filename).stem
            assert model.model_type == stem, (
                f"model_type '{model.model_type}' does not match "
                f"filename stem '{stem}'"
            )


# ---------------------------------------------------------------------------
# API endpoint tests (using TestClient, no Wan2GP engine needed)
# ---------------------------------------------------------------------------


def _create_test_app(registry: ModelRegistry) -> FastAPI:
    """Create a minimal FastAPI app with model registry in state."""
    app = FastAPI()
    app.include_router(router, prefix="/api")

    # Mock the job_manager and output_manager since we only test model endpoints
    app.state.model_registry = registry
    app.state.job_manager = MagicMock()
    app.state.output_manager = MagicMock()

    return app


class TestModelsEndpoint:
    """Tests for GET /api/models."""

    def test_list_models_returns_200(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models")
        assert resp.status_code == 200

        data = resp.json()
        assert "models" in data
        assert "families" in data
        assert "total" in data
        assert data["total"] == 7

    def test_list_models_response_structure(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models")
        data = resp.json()

        # Validate we can parse the response as ModelsResponse
        parsed = ModelsResponse(**data)
        assert len(parsed.models) == parsed.total
        assert len(parsed.families) > 0

    def test_list_models_contains_expected(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models")
        data = resp.json()

        model_types = [m["model_type"] for m in data["models"]]
        assert "t2v" in model_types
        assert "i2v" in model_types
        assert "flux" in model_types


class TestModelDetailEndpoint:
    """Tests for GET /api/models/{model_type}."""

    def test_get_existing_model(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models/t2v")
        assert resp.status_code == 200

        data = resp.json()
        assert data["model_type"] == "t2v"
        assert data["name"] == "Wan2.1 Text2video 14B"
        assert "constraints" in data

    def test_get_nonexistent_model_returns_404(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models/nonexistent_model_xyz")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_model_detail_has_constraints(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models/hunyuan_1_5_480_t2v")
        assert resp.status_code == 200

        data = resp.json()
        constraints = data["constraints"]
        assert constraints["default_resolution"] == "832x480"
        assert constraints["default_video_length"] == 97
        assert constraints["default_num_inference_steps"] == 30
        assert constraints["default_guidance_scale"] == 6.0
        assert constraints["supports_image_input"] is False

    def test_i2v_model_supports_image(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models/i2v")
        assert resp.status_code == 200

        data = resp.json()
        assert data["constraints"]["supports_image_input"] is True

    def test_flux_model_image_only(self, loaded_registry: ModelRegistry) -> None:
        app = _create_test_app(loaded_registry)
        client = TestClient(app)

        resp = client.get("/api/models/flux")
        assert resp.status_code == 200

        data = resp.json()
        assert data["constraints"]["image_only"] is True
        assert data["category"] == "image"
        assert data["constraints"]["available_resolutions"] is not None
        assert len(data["constraints"]["available_resolutions"]) == 2


# ---------------------------------------------------------------------------
# Integration: loading real defaults (if available)
# ---------------------------------------------------------------------------


class TestRealDefaults:
    """Integration tests that use the actual Wan2GP defaults directory.

    These tests are skipped if the defaults directory does not exist
    (e.g. in CI without the Wan2GP submodule).
    """

    DEFAULTS_DIR = Path(__file__).resolve().parent.parent / "Wan2GP" / "defaults"

    @pytest.fixture
    def real_registry(self) -> ModelRegistry | None:
        if not self.DEFAULTS_DIR.is_dir():
            pytest.skip("Wan2GP defaults directory not available")
        registry = ModelRegistry()
        registry.load(self.DEFAULTS_DIR)
        return registry

    def test_loads_many_models(self, real_registry: ModelRegistry) -> None:
        """Real defaults should contain many models."""
        assert real_registry.total >= 100

    def test_has_key_families(self, real_registry: ModelRegistry) -> None:
        """Real defaults should include major families."""
        families = real_registry.get_families()
        assert "wan" in families
        assert "hunyuan" in families
        assert "flux" in families

    def test_all_models_have_name(self, real_registry: ModelRegistry) -> None:
        """Every loaded model should have a non-empty name."""
        for model in real_registry.get_all_models():
            assert model.name, f"Model {model.model_type} has empty name"

    def test_all_models_have_architecture(self, real_registry: ModelRegistry) -> None:
        """Every loaded model should have a non-empty architecture."""
        for model in real_registry.get_all_models():
            assert model.architecture, f"Model {model.model_type} has empty architecture"
