"""Tests for the dwpose-extract worker runtime (pose-extract Hub jobs).

Everything here runs WITHOUT a GPU: the wan2gp service's /api/pose/extract
endpoint is mocked with respx, and rendering/normalization are pure PIL.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from PIL import Image

from app.pose.render import NUM_COCO_KEYPOINTS, normalize_keypoints, render_skeleton
from runtimes.pose_runtime import (
    MODEL_ALIAS,
    PoseExtractAdapter,
    _pick_image_b64,
    _should_enable,
)
from worker_agent.agent import _upload_extra_result_files
from worker_agent.runtime_adapter import RuntimeAdapter
from worker_agent.transport import HubTransport

BASE = "http://localhost:8050"

# A realistic /api/pose/extract response (stub-shaped keypoints, pixel coords).
_EXTRACT_RESPONSE = {
    "keypoints": [
        {"name": "nose", "x": 320.0, "y": 76.8, "confidence": 0.95},
        {"name": "left_eye", "x": 307.2, "y": 64.0, "confidence": 0.92},
        {"name": "right_eye", "x": 332.8, "y": 64.0, "confidence": 0.92},
        {"name": "left_ear", "x": 281.6, "y": 76.8, "confidence": 0.85},
        {"name": "right_ear", "x": 358.4, "y": 76.8, "confidence": 0.85},
        {"name": "left_shoulder", "x": 243.2, "y": 160.0, "confidence": 0.93},
        {"name": "right_shoulder", "x": 396.8, "y": 160.0, "confidence": 0.93},
        {"name": "left_elbow", "x": 204.8, "y": 243.2, "confidence": 0.90},
        {"name": "right_elbow", "x": 435.2, "y": 243.2, "confidence": 0.90},
        {"name": "left_wrist", "x": 179.2, "y": 320.0, "confidence": 0.88},
        {"name": "right_wrist", "x": 460.8, "y": 320.0, "confidence": 0.88},
        {"name": "left_hip", "x": 268.8, "y": 352.0, "confidence": 0.94},
        {"name": "right_hip", "x": 371.2, "y": 352.0, "confidence": 0.94},
        {"name": "left_knee", "x": 256.0, "y": 460.8, "confidence": 0.91},
        {"name": "right_knee", "x": 384.0, "y": 460.8, "confidence": 0.91},
        {"name": "left_ankle", "x": 243.2, "y": 576.0, "confidence": 0.87},
        {"name": "right_ankle", "x": 396.8, "y": 576.0, "confidence": 0.87},
    ],
    "width": 640,
    "height": 640,
    "processing_time": 0.042,
    "model": "dwpose",
}


# ============================================================
# render / normalize helpers (app/pose/render.py)
# ============================================================


class TestRenderHelpers:
    def test_render_skeleton_draws_on_black_canvas(self):
        img = render_skeleton(_EXTRACT_RESPONSE["keypoints"], 640, 640)
        assert img.size == (640, 640)
        # Bones/dots must have been drawn — canvas is not all-black.
        assert img.getbbox() is not None

    def test_render_skeleton_skips_low_confidence(self):
        kps = [dict(kp, confidence=0.0) for kp in _EXTRACT_RESPONSE["keypoints"]]
        img = render_skeleton(kps, 64, 64)
        assert img.getbbox() is None  # nothing drawn

    def test_normalize_keypoints_shape_and_range(self):
        norm = normalize_keypoints(_EXTRACT_RESPONSE["keypoints"], 640, 640)
        assert len(norm) == NUM_COCO_KEYPOINTS
        for entry in norm:
            assert len(entry) == 3
            x, y, conf = entry
            assert 0.0 <= x <= 1.0
            assert 0.0 <= y <= 1.0
            assert 0.0 <= conf <= 1.0
        # Spot check: nose at (320, 76.8) in a 640x640 image.
        assert norm[0] == [0.5, 0.12, 0.95]

    def test_normalize_keypoints_pads_missing_joints(self):
        norm = normalize_keypoints(_EXTRACT_RESPONSE["keypoints"][:5], 640, 640)
        assert len(norm) == NUM_COCO_KEYPOINTS
        assert norm[16] == [0.0, 0.0, 0.0]

    def test_normalize_keypoints_clamps_out_of_bounds(self):
        norm = normalize_keypoints(
            [{"name": "nose", "x": -10.0, "y": 9999.0, "confidence": 1.5}], 100, 100
        )
        assert norm[0] == [0.0, 1.0, 1.0]


# ============================================================
# PoseExtractAdapter
# ============================================================


class TestPoseExtractAdapter:
    def test_implements_runtime_protocol(self):
        adapter = PoseExtractAdapter(base_url=BASE)
        assert isinstance(adapter, RuntimeAdapter)

    def test_capabilities_advertise_alias(self):
        adapter = PoseExtractAdapter(base_url=BASE)
        assert MODEL_ALIAS in adapter.capabilities()
        assert "pose_extract" in adapter.capabilities()

    def test_pick_image_b64_field_variants(self):
        for key in ("image_b64", "image", "reference_image_b64", "reference_image"):
            assert _pick_image_b64({key: "AAAA"}) == "AAAA"
        with pytest.raises(ValueError):
            _pick_image_b64({"task": "pose_extract"})

    @pytest.mark.asyncio
    @respx.mock
    async def test_submit_posts_image_and_completes(self):
        route = respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(200, json=_EXTRACT_RESPONSE)
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        job_id = await adapter.submit(
            "pose_extract", {"task": "pose_extract", "image_b64": "aW1n", "model": MODEL_ALIAS}
        )

        assert route.called
        sent = json.loads(route.calls.last.request.content)
        assert sent == {"image": "aW1n"}

        status = await adapter.status(job_id)
        assert status.state == "completed"
        assert status.is_done

    @pytest.mark.asyncio
    @respx.mock
    async def test_submit_service_error_propagates(self):
        respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(503, json={"detail": "not configured"})
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        with pytest.raises(httpx.HTTPStatusError):
            await adapter.submit("pose_extract", {"image_b64": "aW1n"})

    @pytest.mark.asyncio
    async def test_status_unknown_job_is_failed(self):
        adapter = PoseExtractAdapter(base_url=BASE)
        status = await adapter.status("nope")
        assert status.state == "failed"

    @pytest.mark.asyncio
    @respx.mock
    async def test_result_path_renders_png(self, tmp_path):
        respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(200, json=_EXTRACT_RESPONSE)
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        job_id = await adapter.submit("pose_extract", {"image_b64": "aW1n"})

        path = await adapter.result_path(job_id)
        try:
            assert path.suffix == ".png"
            with Image.open(path) as img:
                assert img.size == (640, 640)
                assert img.getbbox() is not None  # skeleton actually drawn
        finally:
            path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    @respx.mock
    async def test_result_metadata_contract(self):
        respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(200, json=_EXTRACT_RESPONSE)
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        job_id = await adapter.submit("pose_extract", {"image_b64": "aW1n"})

        meta = await adapter.result_metadata(job_id)
        assert meta["keypoints_format"] == "coco17-xyc-normalized"
        assert len(meta["keypoints"]) == 17
        assert all(len(kp) == 3 for kp in meta["keypoints"])
        assert meta["keypoint_names"][0] == "nose"
        assert meta["width"] == 640 and meta["height"] == 640
        assert meta["model"] == "dwpose"

    @pytest.mark.asyncio
    @respx.mock
    async def test_extra_result_files_sidecar_json(self):
        respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(200, json=_EXTRACT_RESPONSE)
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        job_id = await adapter.submit("pose_extract", {"image_b64": "aW1n"})

        extras = await adapter.extra_result_files(job_id)
        assert len(extras) == 1
        filename, path, ctype = extras[0]
        try:
            assert filename == "keypoints.json"
            assert ctype == "application/json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert payload == await adapter.result_metadata(job_id)
        finally:
            path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    @respx.mock
    async def test_cancel_forgets_job(self):
        respx.post(f"{BASE}/api/pose/extract").mock(
            return_value=httpx.Response(200, json=_EXTRACT_RESPONSE)
        )
        adapter = PoseExtractAdapter(base_url=BASE)
        job_id = await adapter.submit("pose_extract", {"image_b64": "aW1n"})
        await adapter.cancel(job_id)
        assert (await adapter.status(job_id)).state == "failed"


# ============================================================
# Enablement gating (config-driven advertising)
# ============================================================


class TestEnablement:
    def test_enabled_when_real_pose_available(self, monkeypatch):
        monkeypatch.delenv("NAL_NET_POSE_EXTRACT", raising=False)
        monkeypatch.delenv("NAL_NET_POSE_ALLOW_STUB", raising=False)
        assert _should_enable({"available": True, "stub_mode": False}) is True

    def test_disabled_when_service_unreachable(self, monkeypatch):
        monkeypatch.delenv("NAL_NET_POSE_EXTRACT", raising=False)
        assert _should_enable(None) is False
        assert _should_enable({"available": False, "status": "not_configured"}) is False

    def test_stub_mode_not_advertised_by_default(self, monkeypatch):
        monkeypatch.delenv("NAL_NET_POSE_EXTRACT", raising=False)
        monkeypatch.delenv("NAL_NET_POSE_ALLOW_STUB", raising=False)
        assert _should_enable({"available": True, "stub_mode": True}) is False

    def test_stub_mode_advertised_with_override(self, monkeypatch):
        monkeypatch.delenv("NAL_NET_POSE_EXTRACT", raising=False)
        monkeypatch.setenv("NAL_NET_POSE_ALLOW_STUB", "1")
        assert _should_enable({"available": True, "stub_mode": True}) is True

    def test_env_kill_switch(self, monkeypatch):
        monkeypatch.setenv("NAL_NET_POSE_EXTRACT", "0")
        assert _should_enable({"available": True, "stub_mode": False}) is False

    def test_registry_discovers_pose_runtime(self):
        # discover_runtimes must not blow up with the new plugin registered;
        # the pose runtime registers whenever the app module is present.
        from runtimes.registry import discover_runtimes

        reg = discover_runtimes()
        ids = [r.id for r in reg.all()]
        assert "pose" in ids


# ============================================================
# Worker agent sidecar upload (generic extra_result_files path)
# ============================================================

HUB = "http://hub.test"


class _SidecarAdapter:
    """Minimal adapter exposing one sidecar file."""

    def __init__(self, path: Path):
        self._path = path

    async def extra_result_files(self, runtime_job_id: str):
        return [("keypoints.json", self._path, "application/json")]


class TestSidecarUpload:
    @pytest.mark.asyncio
    @respx.mock
    async def test_uploads_and_records_url(self, tmp_path):
        sidecar = tmp_path / "kp.json"
        sidecar.write_text('{"keypoints": []}', encoding="utf-8")

        respx.get(f"{HUB}/api/jobs/job-1/upload-url").mock(
            return_value=httpx.Response(
                200,
                json={
                    "upload_url": "https://r2.test/put/keypoints.json",
                    "result_url": "https://models.nal.digital/results/job-1/keypoints.json",
                    "method": "PUT",
                },
            )
        )
        put_route = respx.put("https://r2.test/put/keypoints.json").mock(
            return_value=httpx.Response(200)
        )

        metadata: dict = {"keypoints": []}
        await _upload_extra_result_files(
            HubTransport(HUB, "k"), "worker-1", "job-1",
            _SidecarAdapter(sidecar), "rt-1", metadata,
        )

        assert put_route.called
        assert metadata["extra_files"]["keypoints.json"] == (
            "https://models.nal.digital/results/job-1/keypoints.json"
        )

    @pytest.mark.asyncio
    async def test_noop_for_adapters_without_hook(self):
        metadata: dict = {}
        adapter = AsyncMock(spec=[])  # no extra_result_files attribute
        await _upload_extra_result_files(
            HubTransport(HUB, "k"), "worker-1", "job-1", adapter, "rt-1", metadata
        )
        assert metadata == {}

    @pytest.mark.asyncio
    @respx.mock
    async def test_upload_failure_is_non_fatal(self, tmp_path):
        sidecar = tmp_path / "kp.json"
        sidecar.write_text("{}", encoding="utf-8")
        respx.get(f"{HUB}/api/jobs/job-1/upload-url").mock(
            return_value=httpx.Response(403, json={"detail": "no claim"})
        )
        metadata: dict = {"keypoints": []}
        # Must not raise — main result already uploaded.
        await _upload_extra_result_files(
            HubTransport(HUB, "k"), "worker-1", "job-1", _SidecarAdapter(sidecar), "rt-1", metadata
        )
        assert "extra_files" not in metadata
