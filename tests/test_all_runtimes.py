"""Comprehensive tests for all 3 runtime adapters + registry + NAL NET integration."""
import asyncio
from unittest.mock import MagicMock

import httpx
import pytest
import respx

from worker_agent.runtime_adapter import GPUInfo

# ============================================================
# Registry tests
# ============================================================

class TestRuntimeRegistry:
    def test_discover_returns_registry(self):
        from runtimes.registry import RuntimeRegistry, discover_runtimes
        reg = discover_runtimes()
        assert isinstance(reg, RuntimeRegistry)

    def test_register_and_find(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        info = RuntimeInfo(
            id="test", name="Test", installed=True, enabled=True,
            capabilities=["cap_a", "cap_b"],
        )
        info.adapter = MagicMock()
        reg.register(info)
        assert reg.find_runtime_for_model("cap_a") is info
        assert reg.find_runtime_for_model("cap_b") is info
        assert reg.find_runtime_for_model("unknown") is None

    def test_all_capabilities_merged(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        for rid, caps in [("r1", ["a", "b"]), ("r2", ["c"]), ("r3", ["d", "e"])]:
            info = RuntimeInfo(id=rid, name=rid, installed=True, enabled=True, capabilities=caps)
            info.adapter = MagicMock()
            reg.register(info)
        assert set(reg.all_capabilities()) == {"a", "b", "c", "d", "e"}

    def test_disabled_runtime_excluded(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        info = RuntimeInfo(id="off", name="Off", installed=True, enabled=False, capabilities=["x"])
        reg.register(info)
        assert len(reg.enabled()) == 0
        assert reg.find_runtime_for_model("x") is None

    def test_first_gpu_info(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        info = RuntimeInfo(
            id="gpu_rt", name="GPU", installed=True, enabled=True,
            capabilities=["x"], gpu_info=GPUInfo(model="RTX 4090", vram_mb=24576),
        )
        info.adapter = MagicMock()
        reg.register(info)
        gpu = reg.first_gpu_info()
        assert gpu.model == "RTX 4090"
        assert gpu.vram_mb == 24576


# ============================================================
# Wan2GP runtime tests
# ============================================================

class TestWan2GPRuntime:
    def test_create_runtime_info(self):
        from runtimes.wan2gp_runtime import create_wan2gp_runtime
        info = create_wan2gp_runtime()
        assert info.id == "wan2gp"
        assert info.category == "inference"
        # `t2v` is advertised only when `t2v`'s weights are complete, and that
        # is now a real question rather than a formality: the alias needs a
        # 13.2 GB text encoder that `defaults/*.json` never mentions, so a tree
        # with the transformer and nothing else correctly advertises nothing.
        # This used to gate on `enabled` alone, which read an empty capability
        # list as "the engine is not serving" — the one case it must not.
        from app.services import video_models
        from runtimes.wan2gp_runtime import _installed_aliases

        installed = _installed_aliases()
        if info.enabled and (installed is None or "t2v" in installed):
            assert "t2v" in info.capabilities
        assert set(info.capabilities) <= {s.alias for s in video_models.all_specs()}

    def test_adapter_capabilities(self):
        """Only aliases whose weights are here, and nothing `submit()` can't serve.

        This used to assert `enhance` was advertised. It was — and that was the
        bug: `submit()` posts every job to /api/generate, so an enhance job came
        back as a video, billed as `gpu.enhance`. See
        tests/test_model_catalog.py for the rest of the advertisement rules.
        """
        from runtimes.wan2gp_runtime import Wan2GPAdapter, _installed_aliases

        adapter = Wan2GPAdapter()
        caps = adapter.capabilities()
        installed = _installed_aliases()
        if installed is None or "t2v" in installed:
            assert "t2v" in caps
            assert "i2v" in caps
        else:
            assert "t2v" not in caps
        assert "enhance" not in caps

    @respx.mock
    @pytest.mark.asyncio
    async def test_adapter_submit(self):
        from runtimes.wan2gp_runtime import Wan2GPAdapter
        respx.post("http://localhost:8050/api/generate").mock(
            return_value=httpx.Response(200, json={"id": "job-123"})
        )
        adapter = Wan2GPAdapter()
        job_id = await adapter.submit("t2v", {"prompt": "test"})
        assert job_id == "job-123"

    @respx.mock
    @pytest.mark.asyncio
    async def test_adapter_status(self):
        from runtimes.wan2gp_runtime import Wan2GPAdapter
        respx.get("http://localhost:8050/api/status/job-123").mock(
            return_value=httpx.Response(200, json={
                "status": "completed", "progress": 1.0,
            })
        )
        adapter = Wan2GPAdapter()
        status = await adapter.status("job-123")
        assert status.state == "completed"
        assert status.is_done


# ============================================================
# Ollama runtime tests
# ============================================================

class TestOllamaRuntime:
    def test_adapter_init(self):
        from runtimes.ollama_runtime import OllamaAdapter
        adapter = OllamaAdapter("http://localhost:11434")
        assert adapter._base_url == "http://localhost:11434"

    def test_is_installed_runs(self):
        from runtimes.ollama_runtime import is_installed
        result = is_installed()
        assert isinstance(result, bool)

    @pytest.mark.asyncio
    async def test_adapter_submit_and_status(self):
        from runtimes.ollama_runtime import OllamaAdapter
        adapter = OllamaAdapter()

        # Mock the _process method to avoid real Ollama call
        async def fake_process(job_id, job_type, params):
            adapter._jobs[job_id]["state"] = "completed"
            adapter._jobs[job_id]["progress"] = 1.0
            adapter._jobs[job_id]["result"] = "Hello, world!"

        adapter._process = fake_process
        job_id = await adapter.submit("llama3", {"prompt": "hi"})
        assert job_id in adapter._jobs

        # Wait for fake_process to complete
        await asyncio.sleep(0.1)
        status = await adapter.status(job_id)
        assert status.state == "completed"

    @pytest.mark.asyncio
    async def test_adapter_result_text(self):
        from runtimes.ollama_runtime import OllamaAdapter
        adapter = OllamaAdapter()
        adapter._jobs["test-job"] = {
            "state": "completed", "result": "test answer", "error": None, "progress": 1.0,
        }
        text = await adapter.result_text("test-job")
        assert text == "test answer"

    def test_ollama_has_result_text(self):
        """Ollama adapter must have result_text for LLM path in agent."""
        from runtimes.ollama_runtime import OllamaAdapter
        adapter = OllamaAdapter()
        assert hasattr(adapter, "result_text")


# ============================================================
# UE Worlds runtime tests
# ============================================================

class TestUEWorldsRuntime:
    def test_create_runtime_info(self):
        from runtimes.ue_worlds_runtime import create_ue_worlds_runtime
        info = create_ue_worlds_runtime()
        assert info.id == "ue_worlds"
        assert info.category == "3d"

    def test_static_capabilities(self):
        from runtimes.ue_worlds_runtime import CAPABILITIES
        assert "hunyuan3d_mini" in CAPABILITIES
        assert "trellis2" in CAPABILITIES
        assert "partcrafter" in CAPABILITIES
        assert "text-to-3d" in CAPABILITIES

    def test_adapter_init(self):
        # 8062, not 8160. The old default was NAL NET's own port, which
        # answers /health -- so on any machine running a local hub this
        # runtime reported itself installed and advertised nine 3D models
        # it could not serve. `test_the_3d_runtime_does_not_squat_on_the_hubs_port`
        # is the one that pins it; these only have to agree.
        from runtimes.ue_worlds_runtime import DEFAULT_PORT, UEWorldsAdapter

        assert DEFAULT_PORT == 8062
        adapter = UEWorldsAdapter("http://localhost:8062")
        assert adapter._base_url == "http://localhost:8062"

    @respx.mock
    @pytest.mark.asyncio
    async def test_adapter_submit_text_to_3d(self):
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        respx.post("http://localhost:8062/api/v1/generate/text-to-3d").mock(
            return_value=httpx.Response(202, json={"job_id": "3d-job-1", "status": "pending"})
        )
        adapter = UEWorldsAdapter()
        job_id = await adapter.submit("text-to-3d", {"prompt": "a wooden chair"})
        assert job_id == "3d-job-1"

    @respx.mock
    @pytest.mark.asyncio
    async def test_adapter_status(self):
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        respx.get("http://localhost:8062/api/v1/generate/status/3d-job-1").mock(
            return_value=httpx.Response(200, json={
                "job_id": "3d-job-1",
                "status": "completed",
                "progress": 1.0,
                "result_url": "https://s3.example.com/result.glb",
            })
        )
        adapter = UEWorldsAdapter()
        status = await adapter.status("3d-job-1")
        assert status.state == "completed"
        assert status.is_done

    @respx.mock
    @pytest.mark.asyncio
    async def test_adapter_result_url(self):
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        respx.get("http://localhost:8062/api/v1/generate/result/3d-job-1").mock(
            return_value=httpx.Response(200, json={
                "result_url": "https://s3.example.com/result.glb",
            })
        )
        adapter = UEWorldsAdapter()
        url = await adapter.result_url("3d-job-1")
        assert url == "https://s3.example.com/result.glb"

    def test_ue_worlds_has_result_url(self):
        """UE Worlds adapter must have result_url for direct URL path in agent."""
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        adapter = UEWorldsAdapter()
        assert hasattr(adapter, "result_url")


# ============================================================
# Cross-runtime consistency tests
# ============================================================

class TestRuntimeConsistency:
    """Verify all 3 runtimes follow the same contract."""

    def _get_all_adapters(self):
        from runtimes.ollama_runtime import OllamaAdapter
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        from runtimes.wan2gp_runtime import Wan2GPAdapter
        return [
            ("wan2gp", Wan2GPAdapter()),
            ("ollama", OllamaAdapter()),
            ("ue_worlds", UEWorldsAdapter()),
        ]

    def test_all_have_submit(self):
        for name, adapter in self._get_all_adapters():
            assert hasattr(adapter, "submit"), f"{name} missing submit()"

    def test_all_have_status(self):
        for name, adapter in self._get_all_adapters():
            assert hasattr(adapter, "status"), f"{name} missing status()"

    def test_all_have_cancel(self):
        for name, adapter in self._get_all_adapters():
            assert hasattr(adapter, "cancel"), f"{name} missing cancel()"

    def test_all_have_result_path(self):
        for name, adapter in self._get_all_adapters():
            assert hasattr(adapter, "result_path"), f"{name} missing result_path()"

    def test_all_have_capabilities(self):
        for name, adapter in self._get_all_adapters():
            caps = adapter.capabilities()
            assert isinstance(caps, list), f"{name} capabilities() should return list"

    def test_all_have_gpu_info(self):
        for name, adapter in self._get_all_adapters():
            gpu = adapter.gpu_info()
            assert isinstance(gpu, GPUInfo), f"{name} gpu_info() should return GPUInfo"

    def test_runtime_categories(self):
        """Each runtime has a distinct category."""
        from runtimes.ollama_runtime import create_ollama_runtime
        from runtimes.ue_worlds_runtime import create_ue_worlds_runtime
        from runtimes.wan2gp_runtime import create_wan2gp_runtime

        categories = {
            create_wan2gp_runtime().category,
            create_ollama_runtime().category,
            create_ue_worlds_runtime().category,
        }
        # Should have 3 distinct categories
        assert len(categories) == 3
        assert categories == {"inference", "llm", "3d"}


# ============================================================
# Agent routing tests (mock)
# ============================================================

class TestAgentRouting:
    """Test that the agent routes jobs to the correct runtime."""

    def test_video_routes_to_wan2gp(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        wan2gp = RuntimeInfo(
            id="wan2gp", name="Wan2GP", installed=True, enabled=True,
            capabilities=["t2v", "i2v", "enhance"],
        )
        wan2gp.adapter = MagicMock()
        reg.register(wan2gp)

        found = reg.find_runtime_for_model("t2v")
        assert found is not None
        assert found.id == "wan2gp"

    def test_llm_routes_to_ollama(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        ollama = RuntimeInfo(
            id="ollama", name="Ollama", installed=True, enabled=True,
            capabilities=["llama3", "mistral", "codellama"],
        )
        ollama.adapter = MagicMock()
        reg.register(ollama)

        found = reg.find_runtime_for_model("llama3")
        assert found is not None
        assert found.id == "ollama"

    def test_3d_routes_to_ue_worlds(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        ue = RuntimeInfo(
            id="ue_worlds", name="UE Worlds", installed=True, enabled=True,
            capabilities=["hunyuan3d_mini", "trellis2", "text-to-3d"],
        )
        ue.adapter = MagicMock()
        reg.register(ue)

        found = reg.find_runtime_for_model("hunyuan3d_mini")
        assert found is not None
        assert found.id == "ue_worlds"

    def test_all_three_coexist(self):
        """All 3 runtimes registered, correct routing for each."""
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()

        for rid, caps in [
            ("wan2gp", ["t2v", "i2v"]),
            ("ollama", ["llama3", "mistral"]),
            ("ue_worlds", ["hunyuan3d_mini", "trellis2"]),
        ]:
            info = RuntimeInfo(id=rid, name=rid, installed=True, enabled=True, capabilities=caps)
            info.adapter = MagicMock()
            reg.register(info)

        assert reg.find_runtime_for_model("t2v").id == "wan2gp"
        assert reg.find_runtime_for_model("llama3").id == "ollama"
        assert reg.find_runtime_for_model("hunyuan3d_mini").id == "ue_worlds"
        assert reg.find_runtime_for_model("nonexistent") is None

    def test_combined_capabilities(self):
        from runtimes.registry import RuntimeInfo, RuntimeRegistry
        reg = RuntimeRegistry()
        for rid, caps in [
            ("wan2gp", ["t2v", "i2v"]),
            ("ollama", ["llama3"]),
            ("ue_worlds", ["hunyuan3d_mini"]),
        ]:
            info = RuntimeInfo(id=rid, name=rid, installed=True, enabled=True, capabilities=caps)
            info.adapter = MagicMock()
            reg.register(info)

        all_caps = reg.all_capabilities()
        assert set(all_caps) == {"t2v", "i2v", "llama3", "hunyuan3d_mini"}


# ============================================================
# Hub integration contract tests
# ============================================================

class TestHubIntegration:
    """Test that job completion sends correct data format for each runtime type."""

    def test_video_result_is_file_based(self):
        """Video jobs produce file uploads -> result_url via R2."""
        from runtimes.wan2gp_runtime import Wan2GPAdapter
        adapter = Wan2GPAdapter()
        # Video adapter does NOT have result_text or result_url
        assert not hasattr(adapter, "result_text")
        assert not hasattr(adapter, "result_url")
        # It has result_path (file-based)
        assert hasattr(adapter, "result_path")

    def test_llm_result_is_text(self):
        """LLM jobs produce text -> result_text."""
        from runtimes.ollama_runtime import OllamaAdapter
        adapter = OllamaAdapter()
        assert hasattr(adapter, "result_text")

    def test_3d_result_is_url(self):
        """3D jobs produce S3 URL -> result_url (no re-upload)."""
        from runtimes.ue_worlds_runtime import UEWorldsAdapter
        adapter = UEWorldsAdapter()
        assert hasattr(adapter, "result_url")
