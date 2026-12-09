"""End-to-end pipeline verification for NAL NET unified worker.

Tests the COMPLETE flow:
  Consumer → Hub API → Redis Queue → Worker Poll → Runtime Dispatch → Result → Hub Complete

Uses mock HTTP servers (respx) to simulate Hub and runtime services.
Verifies all 3 runtime paths: video (file upload), LLM (text), 3D (URL passthrough).
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
import respx

from worker_agent.config import WorkerConfig

# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def worker_config():
    return WorkerConfig(
        api_key="test-api-key-123",
        user_id=42,
        email="test@nal.digital",
        hub_url="http://hub.test:8160",
        worker_name="test-worker-42",
        pricing_class="video_gen",
    )


# ============================================================
# Test 1: Full Video Pipeline (wan2gp path)
# ============================================================

class TestVideoJobPipeline:
    """Consumer submits video job → worker processes → uploads to R2 → Hub gets result_url."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_video_job_full_cycle(self, worker_config, tmp_path):
        """Simulate: submit to wan2gp -> poll -> fetch the rendered file.

        The engine hands back a SERVE url, not a filesystem path -- this test
        used to feed it `str(tmp_path / "result.mp4")` and had been failing
        since the adapter started downloading rather than opening. Mocking it
        as a path also skipped past the two things worth asserting here, both
        of which fail AFTER a render has already been paid for:

          - the download must carry `job_id`, or the engine answers 400 and
            the job dies at the most expensive possible moment;
          - the local file must have a safe basename, because the hub's
            upload-url validator rejects the engine's own (spaces, prompt text).
        """
        from runtimes.wan2gp_runtime import Wan2GPAdapter

        respx.post("http://hub.test:8160/api/workers/register").mock(
            return_value=httpx.Response(200, json={"workspace_labels": {"ws_public": True}, "reputation_score": 0.5})
        )
        respx.post("http://localhost:8050/api/generate").mock(
            return_value=httpx.Response(200, json={"id": "wan2gp-job-001"})
        )
        # A filename shaped like the engine's real ones: spaces and prompt text.
        serve_url = "/api/videos/a cat riding a bike 001.mp4"
        respx.get("http://localhost:8050/api/status/wan2gp-job-001").mock(
            return_value=httpx.Response(200, json={
                "status": "completed", "progress": 1.0,
                "videos": [{"url": serve_url}],
            })
        )
        download = respx.get("http://localhost:8050" + serve_url).mock(
            return_value=httpx.Response(200, content=b"fake-video-data")
        )

        adapter = Wan2GPAdapter()
        job_id = await adapter.submit("t2v", {"prompt": "test video"})
        assert job_id == "wan2gp-job-001"

        status = await adapter.status(job_id)
        assert status.state == "completed"
        assert status.is_done

        result = await adapter.result_path(job_id)
        assert result.read_bytes() == b"fake-video-data"
        assert download.calls.last.request.url.params["job_id"] == job_id
        assert re.fullmatch(r"[A-Za-z0-9._-]+", result.name), result.name
        result.unlink()

        # File-based path: the text/url result hooks belong to other runtimes.
        assert not hasattr(adapter, "result_text")
        assert not hasattr(adapter, "result_url")


# ============================================================
# Test 2: Full LLM Pipeline (ollama path)
# ============================================================

class TestLLMJobPipeline:
    """Consumer submits LLM job → worker routes to Ollama → text result → Hub."""

    @pytest.mark.asyncio
    async def test_llm_job_full_cycle(self, worker_config):
        """Simulate: submit to Ollama → get text → send directly to Hub."""
        from runtimes.ollama_runtime import OllamaAdapter

        adapter = OllamaAdapter()

        # Mock the _process method
        async def fake_process(job_id, job_type, params):
            adapter._jobs[job_id]["state"] = "completed"
            adapter._jobs[job_id]["progress"] = 1.0
            adapter._jobs[job_id]["result"] = "The answer is 42."

        adapter._process = fake_process

        job_id = await adapter.submit("llama3", {"messages": [{"role": "user", "content": "What is 6*7?"}]})
        await asyncio.sleep(0.1)

        status = await adapter.status(job_id)
        assert status.state == "completed"

        text = await adapter.result_text(job_id)
        assert text == "The answer is 42."
        assert len(text) > 0

        # Verify this IS a text-based adapter
        assert hasattr(adapter, "result_text")


# ============================================================
# Test 3: Full 3D Pipeline (ue_worlds path)
# ============================================================

class TestThreeDJobPipeline:
    """Consumer submits 3D job → worker routes to worlds-gen → S3 URL → Hub."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_3d_job_full_cycle(self, worker_config):
        """Simulate: submit text-to-3d → poll → get S3 URL → pass to Hub."""
        from runtimes.ue_worlds_runtime import UEWorldsAdapter

        # Mock worlds-gen-service
        respx.post("http://localhost:8062/api/v1/generate/text-to-3d").mock(
            return_value=httpx.Response(202, json={"job_id": "3d-job-001", "status": "pending"})
        )
        respx.get("http://localhost:8062/api/v1/generate/status/3d-job-001").mock(
            return_value=httpx.Response(200, json={
                "job_id": "3d-job-001",
                "status": "completed",
                "progress": 1.0,
                "result_url": "https://s3.nal.digital/results/3d-job-001/mesh.glb",
            })
        )
        respx.get("http://localhost:8062/api/v1/generate/result/3d-job-001").mock(
            return_value=httpx.Response(200, json={
                "result_url": "https://s3.nal.digital/results/3d-job-001/mesh.glb",
            })
        )

        adapter = UEWorldsAdapter()
        job_id = await adapter.submit("text-to-3d", {"prompt": "a wooden chair", "model": "hunyuan3d_mini"})
        assert job_id == "3d-job-001"

        status = await adapter.status(job_id)
        assert status.state == "completed"

        url = await adapter.result_url(job_id)
        assert url == "https://s3.nal.digital/results/3d-job-001/mesh.glb"
        assert url.startswith("https://")

        # Verify this IS a URL-based adapter (no re-upload needed)
        assert hasattr(adapter, "result_url")


# ============================================================
# Test 4: Registry discovers all 3 + routing works
# ============================================================

class TestRegistryAndRouting:
    """Verify registry discovers runtimes and routes correctly."""

    def test_discover_registers_known_runtimes(self):
        from runtimes.registry import discover_runtimes
        reg = discover_runtimes()
        ids = [r.id for r in reg.all()]
        # At minimum wan2gp should be in the list (it checks for Wan2GP dir)
        # ollama/ue_worlds only if services are running
        assert "wan2gp" in ids or "ollama" in ids or "ue_worlds" in ids

    def test_routing_no_overlap(self):
        """No two runtimes should claim the same capability."""
        from runtimes.registry import RuntimeInfo, RuntimeRegistry

        reg = RuntimeRegistry()
        wan2gp = RuntimeInfo(id="wan2gp", name="W", installed=True, enabled=True,
                              capabilities=["t2v", "i2v", "enhance"])
        wan2gp.adapter = MagicMock()
        ollama = RuntimeInfo(id="ollama", name="O", installed=True, enabled=True,
                              capabilities=["llama3", "mistral"])
        ollama.adapter = MagicMock()
        ue = RuntimeInfo(id="ue_worlds", name="U", installed=True, enabled=True,
                          capabilities=["hunyuan3d_mini", "text-to-3d"])
        ue.adapter = MagicMock()

        reg.register(wan2gp)
        reg.register(ollama)
        reg.register(ue)

        # Each model routes to exactly one runtime
        assert reg.find_runtime_for_model("t2v").id == "wan2gp"
        assert reg.find_runtime_for_model("llama3").id == "ollama"
        assert reg.find_runtime_for_model("hunyuan3d_mini").id == "ue_worlds"

        # No capability claimed by multiple runtimes
        all_caps = []
        for r in reg.enabled():
            for cap in r.capabilities:
                assert cap not in all_caps, f"Duplicate capability: {cap}"
                all_caps.append(cap)


# ============================================================
# Test 5: Hub API contract verification
# ============================================================

class TestHubAPIContract:
    """Verify worker → Hub communication matches expected API contract."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_register_sends_correct_payload(self, worker_config):
        """Worker register call includes all required fields."""
        register_route = respx.post("http://hub.test:8160/api/workers/register").mock(
            return_value=httpx.Response(200, json={"workspace_labels": {}, "reputation_score": 0.1})
        )

        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            await client.post("/api/workers/register", json={
                "worker_name": "test-worker",
                "gpu_model": "RTX 4090",
                "vram_mb": 24576,
                "available_models": ["t2v", "llama3", "hunyuan3d_mini"],
                "loaded_model": "wan2gp",
                "pricing_class": "video_gen",
            })

        assert register_route.called
        body = json.loads(register_route.calls.last.request.content)
        assert "worker_name" in body
        assert "gpu_model" in body
        assert "available_models" in body
        assert isinstance(body["available_models"], list)

    @respx.mock
    @pytest.mark.asyncio
    async def test_poll_returns_job_or_204(self, worker_config):
        """Poll returns job dict or 204 No Content."""
        # Test 204
        respx.get("http://hub.test:8160/api/workers/poll").mock(
            return_value=httpx.Response(204)
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            resp = await client.get("/api/workers/poll", params={"capabilities": "t2v"})
            assert resp.status_code == 204

    @respx.mock
    @pytest.mark.asyncio
    async def test_poll_returns_job(self, worker_config):
        """Poll returns job with required fields."""
        respx.get("http://hub.test:8160/api/workers/poll").mock(
            return_value=httpx.Response(200, json={
                "job_id": "test-job-1",
                "job_type": "video_gen",
                "model": "t2v",
                "params": {"prompt": "test"},
            })
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            resp = await client.get("/api/workers/poll", params={"capabilities": "t2v"})
            assert resp.status_code == 200
            job = resp.json()
            assert "job_id" in job
            assert "model" in job
            assert "params" in job

    @respx.mock
    @pytest.mark.asyncio
    async def test_progress_report(self, worker_config):
        """Progress report sends correct format."""
        progress_route = respx.post("http://hub.test:8160/api/jobs/job-1/progress").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            await client.post("/api/jobs/job-1/progress", json={
                "job_id": "job-1", "progress": 0.5, "step": 5, "total_steps": 10,
            })
        assert progress_route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_complete_with_result_url(self, worker_config):
        """Complete with result_url (video/3D path)."""
        complete_route = respx.post("http://hub.test:8160/api/jobs/job-1/complete").mock(
            return_value=httpx.Response(200, json={"ok": True, "earned": 1.5})
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            resp = await client.post("/api/jobs/job-1/complete", json={
                "result_url": "https://r2.example.com/results/job-1/video.mp4",
            })
        assert resp.json()["earned"] == 1.5
        # The route object was captured and then never looked at, which made
        # the mock a stub rather than an assertion. Check the body that reached
        # it: "the worker sent a result_url" is the thing this test is named for.
        assert complete_route.called
        assert complete_route.calls.last.request.read().decode().find("result_url") != -1

    @respx.mock
    @pytest.mark.asyncio
    async def test_complete_with_result_text(self, worker_config):
        """Complete with result_text (LLM path)."""
        complete_route = respx.post("http://hub.test:8160/api/jobs/job-1/complete").mock(
            return_value=httpx.Response(200, json={"ok": True, "earned": 0.3})
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            resp = await client.post("/api/jobs/job-1/complete", json={
                "result_text": "The answer is 42.",
            })
        assert resp.json()["earned"] == 0.3
        assert complete_route.called
        assert complete_route.calls.last.request.read().decode().find("result_text") != -1

    @respx.mock
    @pytest.mark.asyncio
    async def test_upload_url_returns_presigned(self, worker_config):
        """Upload URL endpoint returns presigned URL + public URL."""
        respx.get("http://hub.test:8160/api/jobs/job-1/upload-url").mock(
            return_value=httpx.Response(200, json={
                "upload_url": "https://r2.example.com/presigned?token=abc",
                "result_url": "https://models.nal.digital/results/job-1/result.mp4",
                "method": "PUT",
            })
        )
        async with httpx.AsyncClient(base_url=worker_config.hub_url, timeout=5) as client:
            resp = await client.get("/api/jobs/job-1/upload-url", params={"filename": "result.mp4"})
            data = resp.json()
            assert "upload_url" in data
            assert "result_url" in data
            assert data["method"] == "PUT"


# ============================================================
# Test 6: Local discovery API
# ============================================================

class TestLocalDiscoveryAPI:
    """Verify the local discovery API that frontends use to detect workers."""

    @pytest.mark.asyncio
    async def test_local_api_health(self):
        """Local API responds to /health."""
        import socket

        from worker_agent.local_api import LOCAL_API_PORT, start_local_api

        # Check if port is available
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        port_available = sock.connect_ex(("127.0.0.1", LOCAL_API_PORT)) != 0
        sock.close()

        if not port_available:
            pytest.skip("Port 11435 already in use")

        # Start server
        task = asyncio.create_task(start_local_api(["t2v", "llama3"], [
            {"id": "wan2gp", "name": "Video", "category": "inference", "capabilities": ["t2v"]},
        ]))

        await asyncio.sleep(0.3)  # Let server start

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"http://127.0.0.1:{LOCAL_API_PORT}/health")
                assert resp.status_code == 200
                data = resp.json()
                assert data["status"] == "ok"
                assert data["service"] == "nal-worker"

                resp = await client.get(f"http://127.0.0.1:{LOCAL_API_PORT}/capabilities")
                assert resp.status_code == 200
                data = resp.json()
                assert "t2v" in data["capabilities"]
                assert "llama3" in data["capabilities"]
                assert len(data["runtimes"]) == 1
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


# ============================================================
# Test 7: Config persistence round-trip
# ============================================================

class TestConfigPersistence:
    """Verify config saves and loads correctly across worker restarts."""

    def test_full_config_roundtrip(self, tmp_path):
        from worker_agent.config import WorkerConfig, load_config, save_config

        cfg = WorkerConfig(
            api_key="key-abc-123",
            user_id=99,
            email="worker@nal.digital",
            hub_url="https://hub.nal.digital",
            worker_name="nal-worker-99-rtx-4090",
            pricing_class="video_gen",
        )

        path = tmp_path / "config.json"
        save_config(cfg, path)
        loaded = load_config(path)

        assert loaded is not None
        assert loaded.api_key == "key-abc-123"
        assert loaded.user_id == 99
        assert loaded.email == "worker@nal.digital"
        assert loaded.hub_url == "https://hub.nal.digital"
        assert loaded.is_authenticated
        assert loaded.is_provisioned

    def test_config_survives_new_fields(self, tmp_path):
        """Config with unknown fields (from future version) loads fine."""
        path = tmp_path / "config.json"
        path.write_text(json.dumps({
            "api_key": "k", "user_id": 1, "email": "a@b.com",
            "hub_url": "http://hub", "worker_name": "w",
            "future_field": "should be ignored",
            "another_new_thing": 42,
        }))
        from worker_agent.config import load_config
        cfg = load_config(path)
        assert cfg is not None
        assert cfg.api_key == "k"


# ============================================================
# Test 8: Model manager multi-runtime
# ============================================================

class TestModelManagerMultiRuntime:
    """Verify model manager handles multiple runtimes."""

    def test_manifest_has_both_runtimes(self):
        from model_manager import load_manifest
        models = load_manifest()
        runtimes = {m.runtime for m in models}
        assert "wan2gp" in runtimes
        assert "ue_worlds" in runtimes

    @pytest.mark.needs_engine_tree
    def test_wan2gp_models_present(self):
        """That the engine has models, not which ones.

        This used to name `ltx2-distilled-q4`, which the catalog renamed to
        `ltx2.5` -- so the test failed for a year over a rename and told
        nobody anything about the manifest. A named id is a fine assertion for
        a model with a contract behind it; for "the catalog is not empty" it is
        a maintenance tax with no payer.
        """
        from model_manager import load_manifest
        models = load_manifest()
        wan2gp_ids = [m.id for m in models if m.runtime == "wan2gp"]
        assert wan2gp_ids
        assert any(m.startswith("ltx2") for m in wan2gp_ids), wan2gp_ids

    def test_ue_worlds_models_present(self):
        from model_manager import load_manifest
        models = load_manifest()
        ue_ids = [m.id for m in models if m.runtime == "ue_worlds"]
        assert "hunyuan3d-dit-v2-mini" in ue_ids
        assert "partcrafter" in ue_ids
        assert "rmbg-1.4" in ue_ids

    def test_model_has_runtime_field(self):
        from model_manager import load_manifest
        from runtimes.registry import discover_runtimes
        known = {r.id for r in discover_runtimes().all()}
        for m in load_manifest():
            assert hasattr(m, "runtime"), f"Model {m.id} missing runtime field"
            # Checked against the runtimes that actually exist rather than a
            # literal tuple. The tuple went stale the moment ace_step shipped,
            # and a hardcoded list here can only ever be behind the registry.
            assert m.runtime in known, f"Unknown runtime: {m.runtime}"


# ============================================================
# Test 9: Dashboard rendering for all runtime types
# ============================================================

class TestDashboardMultiRuntime:
    """Dashboard correctly shows jobs from different runtimes."""

    def test_dashboard_shows_mixed_jobs(self):
        from worker_agent.dashboard import WorkerDashboard

        d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@nal.digital")
        d.record_job("vid-001", "wan2gp:t2v", 1.5)
        d.record_job("llm-001", "ollama:llama3", 0.3)
        d.record_job("3d-001", "ue_worlds:hunyuan3d_mini", 2.0)

        output = d.render()
        assert d.jobs_completed == 3
        assert d.earned_session == 3.8
        assert "wan2gp" in output
        assert "ollama" in output
        assert "ue_worlds" in output


# ============================================================
# Test 10: Auth flow contract
# ============================================================

class TestAuthContract:
    """What provisioning must NOT hand back.

    The login half of this class used to re-mock the whole nal-users flow, and
    it had been failing since that flow moved to SRP -- against endpoints that
    no longer exist, with a default URL that now points at production. It was
    also a straight duplicate of `tests/test_auth.py`, which mocks SRP properly
    and covers login, provisioning and both failure paths.

    So this keeps only the assertion that lives nowhere else: the hub's
    provision response must not carry infrastructure credentials. That was the
    point of removing Hatchet and R2 from the worker, and a response that
    quietly reintroduced them would undo it without any other test noticing.
    """

    @respx.mock
    def test_provision_returns_no_infrastructure_secrets(self):
        from worker_agent.auth import provision_worker

        respx.post("http://localhost:8062/api/workers/provision").mock(
            return_value=httpx.Response(200, json={
                "owner_id": 42, "workspace_labels": {"ws_free": True}, "reputation_score": 0.1,
            })
        )
        prov = provision_worker(
            api_key="long-lived-key", gpu_model="RTX 4090",
            vram_mb=24576, available_models=["t2v", "llama3"],
            hub_url="http://localhost:8062",
        )
        assert prov["owner_id"] == 42
        assert "workspace_labels" in prov
        for secret in ("hatchet_token", "r2_secret_key", "r2_access_key", "r2_endpoint"):
            assert secret not in prov


# ============================================================
# Test 11: Deployment readiness checks
# ============================================================

class TestDeploymentReadiness:
    """Verify the system is ready for deployment."""

    def test_no_hatchet_imports_in_worker(self):
        """Worker agent must NOT import hatchet_sdk."""
        import worker_agent.agent as agent_module
        source = Path(agent_module.__file__).read_text()
        assert "hatchet_sdk" not in source
        assert "from hatchet" not in source
        assert "import hatchet" not in source

    def test_no_r2_secrets_in_config(self):
        """WorkerConfig must NOT have R2 credential fields."""
        from worker_agent.config import WorkerConfig
        fields = {f.name for f in WorkerConfig.__dataclass_fields__.values()}
        assert "r2_access_key" not in fields
        assert "r2_secret_key" not in fields
        assert "r2_endpoint" not in fields
        assert "hatchet_token" not in fields

    def test_config_minimal_fields(self):
        """The worker config is an allow-list on purpose.

        Not because extra fields are bad, but because this is the struct a
        cloud credential would land in if anyone ever took the short path
        again -- the reason the two tests above exist. So adding a field here
        is meant to be a deliberate act with a name attached, not something
        that happens on the way to something else.
        """
        from worker_agent.config import WorkerConfig
        fields = {f.name for f in WorkerConfig.__dataclass_fields__.values()}
        expected = {
            "api_key", "refresh_token", "user_id", "email", "hub_url",
            "worker_name", "worker_type", "pricing_class",
            "advertise_underpowered",
            # Added for the panel's memory-profile control. Holds "" or "1".."5"
            # and never a credential; its env twin is NAL_WAN2GP_PROFILE, not
            # NAL_NET_MEMORY_PROFILE, because it configures the engine rather
            # than the worker's account -- and it is deliberately absent from
            # `_ENV_OVERRIDABLE`, since `worker_agent/__main__.py` persists env
            # overrides on login and would make a transient pin permanent.
            "memory_profile",
            # Added for the free pool (free.nal.digital). `free_pool_key` IS a
            # credential, deliberately: a pool key (`nfp_...`) from the pool's
            # admin, NOT a cloud key. It lands in the same file as `api_key`,
            # written by `save_config` with the same owner-only protection,
            # and is useless to anyone but the free pool.
            "free_pool_url", "free_pool_key",
            # Added for the panel's "Where my card works": which pools the
            # owner chose ({"own", "public", "free_pool": bool, "groups": null
            # or ids}). Booleans and group ids, never a credential; not in
            # `_ENV_OVERRIDABLE`, because it is the owner's click, not an
            # operator's deployment setting.
            "serve",
        }
        assert fields == expected, f"Unexpected fields: {fields - expected}"

    def test_all_runtime_files_exist(self):
        """All runtime plugin files must exist."""
        # Derived from this file, not absolute. The hardcoded absolute
        # path this replaces stopped existing at the 2026-07-18 repo move, and
        # the test has been failing ever since without anyone reading it.
        base = Path(__file__).resolve().parent.parent / "runtimes"
        assert (base / "__init__.py").exists()
        assert (base / "common.py").exists()
        assert (base / "registry.py").exists()
        assert (base / "wan2gp_runtime.py").exists()
        assert (base / "ollama_runtime.py").exists()
        assert (base / "ue_worlds_runtime.py").exists()

    def test_local_api_module_exists(self):
        from worker_agent.local_api import LOCAL_API_PORT
        assert LOCAL_API_PORT == 11435

    def test_hub_job_queue_module_exists(self):
        """The hub half of the contract, when it is checked out next door.

        nal-net is a separate repository, so this is a cross-repo sanity check
        and not something CI can rely on -- skipped rather than failed when the
        sibling is absent, which is the normal case in a runner that cloned one
        repo.
        """
        hub_path = (
            Path(__file__).resolve().parent.parent.parent
            / "nal-net" / "src" / "services" / "job_queue.py"
        )
        if not hub_path.parent.parent.exists():
            pytest.skip("nal-net is not checked out next to this repository")
        assert hub_path.exists(), "nal-net is present but its job_queue.py is not"
