"""Tests for the photo runtime adapters (segment/inpaint/vision/enhance).

Companion to tests/test_all_runtimes.py — these adapters hit the REAL wan2gp
REST endpoints verified in app/api/{segment,inpaint,vision,enhance}.py:
  * SegmentAdapter -> POST /api/segment/image
  * InpaintAdapter -> POST /api/inpaint/fill
  * VisionAdapter  -> POST /api/vision/faces
  * EnhanceAdapter -> POST /api/enhance/image

Each test asserts: the right endpoint is hit, the request body has the shape
the real FastAPI route expects, and result_metadata()/output_metrics on
completion carry the correct billing unit.
"""
from __future__ import annotations

import base64
import json

import httpx
import pytest
import respx

from worker_agent.output_metrics import measure_output_metrics
from worker_agent.runtime_adapter import RuntimeAdapter

PORT = 8050
BASE = f"http://localhost:{PORT}"

# A tiny valid PNG (1x1 black pixel) so tests exercise real base64 round-trips.
_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x00\x00\x00\x00:~\x9bU\x00\x00"
    b"\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
).decode()


def _enhance_status(
    *, ready: bool = True, stub_mode: bool = False, real_model_available: bool = True
) -> dict:
    """The body ``GET /api/enhance/status`` returns — i.e. what
    ``EnhanceManager.list_capabilities()`` produces, mirrored here so a change
    to that shape breaks these tests instead of silently passing them."""
    return {
        "status": "ready" if ready else "not_configured",
        "capabilities": [
            {"name": "rife", "loaded": False, "stub_mode": stub_mode, "device": "cuda"},
            {
                "name": "realesrgan",
                "loaded": False,
                "stub_mode": stub_mode,
                "device": "cuda",
                "real_model_available": real_model_available,
            },
        ],
    }


def _mock_enhance_ready(**kwargs):
    """Register the pre-flight route ``EnhanceAdapter.submit()`` consults.

    Every enhance submit asks the engine whether a REAL Real-ESRGAN is on
    offer before spending a GPU-minute on the upscale. Tests that exercise the
    happy path have to answer it; tests of the refusal path answer it
    differently (or not at all, to exercise the unreachable case)."""
    return respx.get(f"{BASE}/api/enhance/status").mock(
        return_value=httpx.Response(200, json=_enhance_status(**kwargs))
    )


# ============================================================
# Segment adapter
# ============================================================


class TestSegmentAdapter:
    def test_implements_protocol(self):
        from runtimes.segment_runtime import SegmentAdapter

        adapter = SegmentAdapter()
        assert isinstance(adapter, RuntimeAdapter)

    def test_capabilities(self):
        from runtimes.segment_runtime import SegmentAdapter

        adapter = SegmentAdapter()
        assert adapter.capabilities() == ["image_segment"]

    def test_submit_requires_prompts(self):
        from runtimes.segment_runtime import SegmentAdapter

        adapter = SegmentAdapter()
        with pytest.raises(ValueError, match="prompts"):
            import asyncio

            asyncio.run(adapter.submit("image_segment", {"image": _PNG_B64}))

    @respx.mock
    @pytest.mark.asyncio
    async def test_submit_hits_segment_image_endpoint(self):
        """submit() must POST /api/segment/image with {image, prompts} — the
        real shape SegmentImageRequest expects (app/models/schemas.py)."""
        from runtimes.segment_runtime import SegmentAdapter

        route = respx.post(f"{BASE}/api/segment/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "masks": [_PNG_B64],
                    "scores": [0.92],
                    "processing_time": 0.4,
                },
            )
        )
        adapter = SegmentAdapter()
        prompts = [{"type": "point", "coords": [10, 10], "label": 1}]
        job_id = await adapter.submit(
            "image_segment", {"image": _PNG_B64, "prompts": prompts}
        )

        assert route.called
        sent_body = json.loads(route.calls[0].request.content)
        assert sent_body["image"] == _PNG_B64
        assert sent_body["prompts"] == prompts

        status = await adapter.status(job_id)
        assert status.is_done
        assert status.state == "completed"

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_decodes_best_mask(self):
        from runtimes.segment_runtime import SegmentAdapter

        respx.post(f"{BASE}/api/segment/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "masks": ["not-the-best", _PNG_B64],
                    "scores": [0.1, 0.99],
                    "processing_time": 0.2,
                },
            )
        )
        adapter = SegmentAdapter()
        job_id = await adapter.submit(
            "image_segment",
            {"image": _PNG_B64, "prompts": [{"type": "point", "coords": [1, 1], "label": 1}]},
        )
        path = await adapter.result_path(job_id)
        assert path.exists()
        assert path.read_bytes() == base64.b64decode(_PNG_B64)

    @respx.mock
    @pytest.mark.asyncio
    async def test_output_metrics_is_image_one(self):
        """gpu.segment only accepts the 'image' unit — content-type inference
        (image/png) must yield {"image": 1} with no override needed."""
        from runtimes.segment_runtime import SegmentAdapter

        respx.post(f"{BASE}/api/segment/image").mock(
            return_value=httpx.Response(
                200, json={"masks": [_PNG_B64], "scores": [0.9], "processing_time": 0.1}
            )
        )
        adapter = SegmentAdapter()
        job_id = await adapter.submit(
            "image_segment",
            {"image": _PNG_B64, "prompts": [{"type": "point", "coords": [1, 1], "label": 1}]},
        )
        result_path = await adapter.result_path(job_id)
        metadata = await adapter.result_metadata(job_id)
        metrics = measure_output_metrics(result_path, "image/png", metadata)
        assert metrics == {"image": 1}

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_raises_when_no_masks(self):
        """No silent Path() — a missing artifact must fail loudly here, not
        turn into a confusing filename="" -> content_type=video/mp4 error
        deep inside worker_agent/agent.py's upload path."""
        from runtimes.segment_runtime import SegmentAdapter

        respx.post(f"{BASE}/api/segment/image").mock(
            return_value=httpx.Response(
                200, json={"masks": [], "scores": [], "processing_time": 0.1}
            )
        )
        adapter = SegmentAdapter()
        job_id = await adapter.submit(
            "image_segment",
            {"image": _PNG_B64, "prompts": [{"type": "point", "coords": [1, 1], "label": 1}]},
        )
        with pytest.raises(RuntimeError, match="no masks"):
            await adapter.result_path(job_id)


# ============================================================
# Inpaint adapter
# ============================================================


class TestInpaintAdapter:
    def test_implements_protocol(self):
        from runtimes.inpaint_runtime import InpaintAdapter

        adapter = InpaintAdapter()
        assert isinstance(adapter, RuntimeAdapter)

    def test_capabilities(self):
        from runtimes.inpaint_runtime import InpaintAdapter

        adapter = InpaintAdapter()
        assert adapter.capabilities() == ["inpaint"]

    @respx.mock
    @pytest.mark.asyncio
    async def test_submit_hits_inpaint_fill_endpoint(self):
        """submit() must POST /api/inpaint/fill with {image, mask, prompt, ...}
        — the real InpaintRequest shape (app/api/inpaint.py)."""
        from runtimes.inpaint_runtime import InpaintAdapter

        route = respx.post(f"{BASE}/api/inpaint/fill").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "processing_time": 1.1,
                    "model": "sdxl-inpaint",
                    "seed": 42,
                },
            )
        )
        adapter = InpaintAdapter()
        job_id = await adapter.submit(
            "inpaint",
            {
                "image": _PNG_B64,
                "mask": _PNG_B64,
                "prompt": "remove the object",
                "seed": 7,
            },
        )

        assert route.called
        sent_body = json.loads(route.calls[0].request.content)
        assert sent_body["image"] == _PNG_B64
        assert sent_body["mask"] == _PNG_B64
        assert sent_body["prompt"] == "remove the object"
        assert sent_body["seed"] == 7

        status = await adapter.status(job_id)
        assert status.is_done

    def test_submit_requires_mask(self):
        from runtimes.inpaint_runtime import InpaintAdapter

        adapter = InpaintAdapter()
        with pytest.raises(ValueError, match="mask"):
            import asyncio

            asyncio.run(adapter.submit("inpaint", {"image": _PNG_B64}))

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_and_metadata(self):
        from runtimes.inpaint_runtime import InpaintAdapter

        respx.post(f"{BASE}/api/inpaint/fill").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "processing_time": 0.3,
                    "model": "sdxl-inpaint",
                    "seed": 99,
                },
            )
        )
        adapter = InpaintAdapter()
        job_id = await adapter.submit(
            "inpaint", {"image": _PNG_B64, "mask": _PNG_B64}
        )
        path = await adapter.result_path(job_id)
        assert path.exists()
        assert path.read_bytes() == base64.b64decode(_PNG_B64)

        metadata = await adapter.result_metadata(job_id)
        assert metadata["model"] == "sdxl-inpaint"
        assert metadata["seed_used"] == 99

        metrics = measure_output_metrics(path, "image/png", metadata)
        assert metrics == {"image": 1}

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_raises_when_no_image(self):
        """No silent Path() — mirrors the segment_runtime.py fix."""
        from runtimes.inpaint_runtime import InpaintAdapter

        respx.post(f"{BASE}/api/inpaint/fill").mock(
            return_value=httpx.Response(
                200, json={"processing_time": 0.1, "model": "sdxl-inpaint", "seed": 1}
            )
        )
        adapter = InpaintAdapter()
        job_id = await adapter.submit("inpaint", {"image": _PNG_B64, "mask": _PNG_B64})
        with pytest.raises(RuntimeError, match="no 'image'"):
            await adapter.result_path(job_id)


# ============================================================
# Vision adapter (faces only)
# ============================================================


class TestVisionAdapter:
    def test_implements_protocol(self):
        from runtimes.vision_runtime import VisionAdapter

        adapter = VisionAdapter()
        assert isinstance(adapter, RuntimeAdapter)

    def test_capabilities(self):
        from runtimes.vision_runtime import VisionAdapter

        adapter = VisionAdapter()
        assert adapter.capabilities() == ["vlm"]

    @respx.mock
    @pytest.mark.asyncio
    async def test_submit_hits_vision_faces_endpoint(self):
        """submit() must POST /api/vision/faces with {image, ...} — the real
        FaceDetectionRequest shape (app/api/vision.py)."""
        from runtimes.vision_runtime import VisionAdapter

        route = respx.post(f"{BASE}/api/vision/faces").mock(
            return_value=httpx.Response(
                200,
                json={
                    "faces": [{"x": 1, "y": 2, "w": 10, "h": 10, "confidence": 1.0, "label": ""}],
                    "image_width": 100,
                    "image_height": 100,
                    "processing_time": 0.5,
                },
            )
        )
        adapter = VisionAdapter()
        job_id = await adapter.submit(
            "vlm", {"image": _PNG_B64, "operation": "faces", "max_faces": 5}
        )

        assert route.called
        sent_body = json.loads(route.calls[0].request.content)
        assert sent_body["image"] == _PNG_B64
        assert sent_body["max_faces"] == 5

        status = await adapter.status(job_id)
        assert status.is_done

    @pytest.mark.asyncio
    async def test_submit_rejects_critique_operation(self):
        """No /api/vision/critique endpoint exists — must fail loudly, not
        silently misroute to /api/vision/faces or anywhere else."""
        from runtimes.vision_runtime import VisionAdapter

        adapter = VisionAdapter()
        with pytest.raises(ValueError, match="critique"):
            await adapter.submit("vlm", {"image": _PNG_B64, "operation": "critique"})

    @pytest.mark.asyncio
    async def test_submit_rejects_label_masks_operation(self):
        """No /api/vision/label-masks endpoint exists either."""
        from runtimes.vision_runtime import VisionAdapter

        adapter = VisionAdapter()
        with pytest.raises(ValueError, match="label-masks|label_masks"):
            await adapter.submit("vlm", {"image": _PNG_B64, "operation": "label-masks"})

    @respx.mock
    @pytest.mark.asyncio
    async def test_output_metrics_is_call_one_not_image(self):
        """gpu.vlm only whitelists call|input_tokens|output_tokens — the
        adapter must override output_metrics to {"call": 1}, NOT let the
        default image/png content-type inference produce {"image": 1}
        (which the Hub would silently drop for this meter)."""
        from runtimes.vision_runtime import VisionAdapter

        respx.post(f"{BASE}/api/vision/faces").mock(
            return_value=httpx.Response(
                200,
                json={"faces": [], "image_width": 10, "image_height": 10, "processing_time": 0.1},
            )
        )
        adapter = VisionAdapter()
        job_id = await adapter.submit("vlm", {"image": _PNG_B64})

        result_path = await adapter.result_path(job_id)
        metadata = await adapter.result_metadata(job_id)
        assert metadata["output_metrics"] == {"call": 1}

        # The uploaded artifact is a .json file -> agent.py would resolve
        # content_type via extension, likely application/octet-stream, but
        # measure_output_metrics must honor the override regardless.
        metrics = measure_output_metrics(result_path, "application/octet-stream", metadata)
        assert metrics == {"call": 1}

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_is_json_with_faces(self):
        from runtimes.vision_runtime import VisionAdapter

        respx.post(f"{BASE}/api/vision/faces").mock(
            return_value=httpx.Response(
                200,
                json={
                    "faces": [{"x": 0, "y": 0, "w": 5, "h": 5, "confidence": 0.8, "label": "face"}],
                    "image_width": 50,
                    "image_height": 50,
                    "processing_time": 0.2,
                },
            )
        )
        adapter = VisionAdapter()
        job_id = await adapter.submit("vlm", {"image": _PNG_B64})
        path = await adapter.result_path(job_id)
        assert path.suffix == ".json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["faces"][0]["label"] == "face"


# ============================================================
# Enhance adapter (single-image Real-ESRGAN upscale)
# ============================================================


class TestEnhanceAdapter:
    def test_implements_protocol(self):
        from runtimes.enhance_runtime import EnhanceAdapter

        adapter = EnhanceAdapter()
        assert isinstance(adapter, RuntimeAdapter)

    def test_capabilities(self):
        from runtimes.enhance_runtime import EnhanceAdapter

        adapter = EnhanceAdapter()
        assert adapter.capabilities() == ["enhance"]

    @respx.mock
    @pytest.mark.asyncio
    async def test_submit_hits_enhance_image_endpoint(self):
        """submit() must POST /api/enhance/image with {image, scale_factor}
        — the real ImageUpscaleRequest shape (app/models/schemas.py)."""
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        route = respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 1000,
                    "original_height": 1000,
                    "width": 2000,
                    "height": 2000,
                    "scale_factor": 2,
                    "processing_time": 0.7,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit(
            "enhance", {"image": _PNG_B64, "scale_factor": 2}
        )

        assert route.called
        sent_body = json.loads(route.calls[0].request.content)
        assert sent_body["image"] == _PNG_B64
        assert sent_body["scale_factor"] == 2

        status = await adapter.status(job_id)
        assert status.is_done

    def test_submit_defaults_scale_factor_to_2(self):
        """scale (or scale_factor) missing from params -> defaults to 2x."""
        from runtimes.enhance_runtime import _pick_scale_factor

        assert _pick_scale_factor({}) == 2
        assert _pick_scale_factor({"scale": 4}) == 4
        assert _pick_scale_factor({"scale_factor": 3}) == 3

    def test_submit_requires_image(self):
        from runtimes.enhance_runtime import EnhanceAdapter

        adapter = EnhanceAdapter()
        with pytest.raises(ValueError, match="image"):
            import asyncio

            asyncio.run(adapter.submit("enhance", {"scale_factor": 2}))

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_decodes_upscaled_image(self):
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 10,
                    "original_height": 10,
                    "width": 20,
                    "height": 20,
                    "scale_factor": 2,
                    "processing_time": 0.1,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        path = await adapter.result_path(job_id)
        assert path.exists()
        assert path.read_bytes() == base64.b64decode(_PNG_B64)

    @respx.mock
    @pytest.mark.asyncio
    async def test_megapixel_billing_uses_result_resolution_not_source(self):
        """THE key billing check: upscaling a 1000x1000 image 2x must bill
        4 megapixels (the 2000x2000 RESULT), never 1 megapixel (the 1000x1000
        SOURCE) — gpu.enhance prices the output the user actually receives."""
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 1000,
                    "original_height": 1000,
                    "width": 2000,
                    "height": 2000,
                    "scale_factor": 2,
                    "processing_time": 1.2,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})

        metadata = await adapter.result_metadata(job_id)
        assert metadata["output_metrics"] == {"megapixel": 4.0}
        assert metadata["output_metrics"]["megapixel"] != 1.0

        # And it survives measure_output_metrics unchanged (content-type
        # inference for image/png would otherwise wrongly yield {"image": 1}).
        result_path = await adapter.result_path(job_id)
        metrics = measure_output_metrics(result_path, "image/png", metadata)
        assert metrics == {"megapixel": 4.0}

    @respx.mock
    @pytest.mark.asyncio
    async def test_megapixel_billing_4x_scale(self):
        """500x500 source upscaled 4x -> 2000x2000 result -> 4 megapixels."""
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 500,
                    "original_height": 500,
                    "width": 2000,
                    "height": 2000,
                    "scale_factor": 4,
                    "processing_time": 2.0,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 4})
        metadata = await adapter.result_metadata(job_id)
        assert metadata["output_metrics"] == {"megapixel": 4.0}

    def test_default_timeout_covers_the_blocking_submit(self):
        """status() reports completed immediately (see class docstring), so
        worker_agent.agent's JOB_TIMEOUT/progress loop never applies to this
        adapter — the httpx timeout is the only ceiling on a slow/queued
        upscale. Must be comparable to pose_runtime's 300s, not segment's/
        inpaint's 120s default (both have the same "no progress loop" shape,
        but this fix only bumped enhance per the review)."""
        from runtimes.enhance_runtime import EnhanceAdapter

        adapter = EnhanceAdapter()
        assert adapter._timeout == 300.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_result_path_raises_when_no_image(self):
        """No silent Path() — mirrors the segment_runtime.py/inpaint_runtime.py fix."""
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "original_width": 10,
                    "original_height": 10,
                    "width": 20,
                    "height": 20,
                    "scale_factor": 2,
                    "processing_time": 0.1,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        with pytest.raises(RuntimeError, match="no 'image'"):
            await adapter.result_path(job_id)

    @respx.mock
    @pytest.mark.asyncio
    async def test_missing_dimensions_omit_output_metrics_instead_of_zero(self):
        """A response with no width/height must NOT bill {"megapixel": 0.0}
        (a truthy dict that measure_output_metrics would pass straight
        through, silently zero-metering the job). It must omit the
        output_metrics key entirely so nal-net falls back to the
        content-type heuristic instead."""
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 10,
                    "original_height": 10,
                    "width": 0,
                    "height": 0,
                    "scale_factor": 2,
                    "processing_time": 0.1,
                    "model": "realesrgan",
                },
            )
        )
        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        metadata = await adapter.result_metadata(job_id)

        assert "output_metrics" not in metadata
        result_path = await adapter.result_path(job_id)
        metrics = measure_output_metrics(result_path, "image/png", metadata)
        # Falls through to the content-type heuristic instead of a fake 0.0.
        assert metrics == {"image": 1}


class TestEnhanceRefusesInsteadOfHanging:
    """The whole point of #photo-enhance: when this worker cannot really
    upscale, the caller must learn that in seconds, with a reason.

    Real-ESRGAN weights are not in ``worker-models.curated.json`` and
    ``realesrgan``/``basicsr`` are in neither pyproject.toml nor
    Dockerfile.worker, so "the engine cannot do this" is the DEFAULT state of a
    stock worker, not a rare fault. The failure mode being fixed is a job that
    waits out a timeout: a hang and a refusal are indistinguishable to the user
    for as long as the wait lasts, and 100 seconds of that is what sent this
    ticket in. Every assertion below is about producing an ERROR instead of a
    WAIT — and about never returning a LANCZOS resize under an ESRGAN bill.
    """

    @pytest.fixture(autouse=True)
    def _no_stub_override(self, monkeypatch):
        monkeypatch.delenv("NAL_NET_ENHANCE_ALLOW_STUB", raising=False)
        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)

    @respx.mock
    @pytest.mark.asyncio
    async def test_refuses_before_posting_when_packages_are_missing(self):
        """The stock-deploy case. The upscale endpoint is mocked and MUST NOT
        be called: refusing after doing the work is not refusing."""
        from runtimes.enhance_runtime import EnhanceAdapter, EnhanceUnavailable

        _mock_enhance_ready(real_model_available=False)
        upscale = respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(200, json={})
        )

        adapter = EnhanceAdapter()
        with pytest.raises(EnhanceUnavailable, match="realesrgan/basicsr"):
            await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        assert not upscale.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_refuses_before_posting_when_engine_is_in_stub_mode(self):
        from runtimes.enhance_runtime import EnhanceAdapter, EnhanceUnavailable

        _mock_enhance_ready(stub_mode=True)
        upscale = respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(200, json={})
        )

        adapter = EnhanceAdapter()
        with pytest.raises(EnhanceUnavailable, match="stub mode"):
            await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        assert not upscale.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_refuses_when_the_engine_is_not_running(self):
        """No engine on the port at all — a ConnectError, surfaced as a named
        refusal naming the address, not as a bare httpx traceback."""
        from runtimes.enhance_runtime import EnhanceAdapter, EnhanceUnavailable

        respx.get(f"{BASE}/api/enhance/status").mock(
            side_effect=httpx.ConnectError("connection refused")
        )

        adapter = EnhanceAdapter()
        with pytest.raises(EnhanceUnavailable, match="cannot reach"):
            await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})

    @respx.mock
    @pytest.mark.asyncio
    async def test_refuses_when_the_engine_answers_but_is_not_ready(self):
        from runtimes.enhance_runtime import EnhanceAdapter, EnhanceUnavailable

        respx.get(f"{BASE}/api/enhance/status").mock(
            return_value=httpx.Response(200, json={"capabilities": [], "status": "not_configured"})
        )

        adapter = EnhanceAdapter()
        with pytest.raises(EnhanceUnavailable, match="not 'ready'"):
            await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})

    @respx.mock
    @pytest.mark.asyncio
    async def test_refuses_a_result_the_real_model_did_not_produce(self):
        """The pre-flight said yes and the answer came back a resize anyway —
        packages importable, load still failed. The megapixel meter cannot
        tell the two apart, so the job fails rather than billing ESRGAN price
        for LANCZOS output."""
        from runtimes.enhance_runtime import EnhanceAdapter, EnhanceUnavailable

        _mock_enhance_ready()
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 1000,
                    "original_height": 1000,
                    "width": 2000,
                    "height": 2000,
                    "scale_factor": 2,
                    "processing_time": 0.1,
                    "model": "lanczos-stub",
                },
            )
        )

        adapter = EnhanceAdapter()
        with pytest.raises(EnhanceUnavailable, match="lanczos-stub"):
            await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})

    @respx.mock
    @pytest.mark.asyncio
    async def test_allow_stub_lets_a_dev_box_through_both_gates(self, monkeypatch):
        """Negative control. Without this, a guard that refused unconditionally
        would pass every test above while making the feature unusable."""
        monkeypatch.setenv("NAL_NET_ENHANCE_ALLOW_STUB", "1")
        from runtimes.enhance_runtime import EnhanceAdapter

        _mock_enhance_ready(stub_mode=True, real_model_available=False)
        respx.post(f"{BASE}/api/enhance/image").mock(
            return_value=httpx.Response(
                200,
                json={
                    "image": _PNG_B64,
                    "original_width": 100,
                    "original_height": 100,
                    "width": 200,
                    "height": 200,
                    "scale_factor": 2,
                    "processing_time": 0.1,
                    "model": "lanczos-stub",
                },
            )
        )

        adapter = EnhanceAdapter()
        job_id = await adapter.submit("enhance", {"image": _PNG_B64, "scale_factor": 2})
        assert (await adapter.status(job_id)).is_done

    def test_connect_budget_is_small_even_though_the_read_budget_is_not(self):
        """A missing engine must not be discovered at read-timeout speed.

        ``status()`` reports completed immediately for this adapter, so
        ``worker_agent.agent``'s JOB_TIMEOUT never runs and the httpx timeout is
        the only ceiling there is. That ceiling has to be generous for a queued
        upscale — and that is exactly why the CONNECT phase needs its own,
        small one: otherwise "nothing is listening" costs five minutes to
        establish."""
        from runtimes.enhance_runtime import EnhanceAdapter

        timeouts = EnhanceAdapter()._timeouts()
        assert timeouts.read == 300.0
        assert timeouts.connect == 5.0
        assert timeouts.connect < timeouts.read


class TestEnhanceEnablement:
    """Gating logic for create_enhance_runtime() — mirrors
    tests/test_worker_agent/test_pose_extract.py::TestEnablement and
    segment_runtime.py's _should_enable, extended with the
    real_model_available signal (Important 1/2 fix: a missing
    realesrgan/basicsr install must not silently advertise 'enhance' and
    bill LANCZOS resizes at full ESRGAN megapixel price)."""

    _READY_REAL = {
        "status": "ready",
        "capabilities": [
            {"name": "rife", "loaded": False, "stub_mode": False},
            {
                "name": "realesrgan",
                "loaded": False,
                "stub_mode": False,
                "real_model_available": True,
            },
        ],
    }

    def test_enabled_when_real_model_available(self, monkeypatch):
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        monkeypatch.delenv("NAL_NET_ENHANCE_ALLOW_STUB", raising=False)
        assert _should_enable(self._READY_REAL) is True

    def test_disabled_when_service_unreachable_or_not_ready(self, monkeypatch):
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        assert _should_enable(None) is False
        assert _should_enable({"status": "not_configured", "capabilities": []}) is False

    def test_disabled_when_realesrgan_capability_missing(self, monkeypatch):
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        status = {"status": "ready", "capabilities": [{"name": "rife", "stub_mode": False}]}
        assert _should_enable(status) is False

    def test_disabled_when_stub_mode(self, monkeypatch):
        """Explicit constructor stub_mode."""
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        monkeypatch.delenv("NAL_NET_ENHANCE_ALLOW_STUB", raising=False)
        status = {
            "status": "ready",
            "capabilities": [
                {"name": "realesrgan", "stub_mode": True, "real_model_available": True}
            ],
        }
        assert _should_enable(status) is False

    def test_disabled_when_packages_not_installed(self, monkeypatch):
        """THE Important 1/2 case: stub_mode=False (no explicit dev flag) but
        realesrgan/basicsr are simply not importable — the stock-deploy path
        this fix targets. Must NOT enable."""
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        monkeypatch.delenv("NAL_NET_ENHANCE_ALLOW_STUB", raising=False)
        status = {
            "status": "ready",
            "capabilities": [
                {"name": "realesrgan", "stub_mode": False, "real_model_available": False}
            ],
        }
        assert _should_enable(status) is False

    def test_allow_stub_override_covers_both_signals(self, monkeypatch):
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.delenv("NAL_NET_ENHANCE_ENABLE", raising=False)
        monkeypatch.setenv("NAL_NET_ENHANCE_ALLOW_STUB", "1")
        stub_status = {
            "status": "ready",
            "capabilities": [
                {"name": "realesrgan", "stub_mode": True, "real_model_available": True}
            ],
        }
        no_package_status = {
            "status": "ready",
            "capabilities": [
                {"name": "realesrgan", "stub_mode": False, "real_model_available": False}
            ],
        }
        assert _should_enable(stub_status) is True
        assert _should_enable(no_package_status) is True

    def test_env_kill_switch(self, monkeypatch):
        from runtimes.enhance_runtime import _should_enable

        monkeypatch.setenv("NAL_NET_ENHANCE_ENABLE", "0")
        assert _should_enable(self._READY_REAL) is False

    def test_registry_discovers_enhance_runtime(self):
        from runtimes.registry import discover_runtimes

        reg = discover_runtimes()
        ids = [r.id for r in reg.all()]
        assert "enhance" in ids


# ============================================================
# output_metrics override mechanism (worker_agent/output_metrics.py)
# ============================================================


class TestOutputMetricsOverride:
    def test_adapter_supplied_output_metrics_takes_priority(self):
        """When metadata already carries output_metrics, it must win over
        the content-type heuristic (this is what makes the vision adapter's
        {"call": 1} survive instead of being replaced by {"image": 1})."""
        from pathlib import Path

        metrics = measure_output_metrics(
            Path("whatever.png"), "image/png", {"output_metrics": {"call": 3}}
        )
        assert metrics == {"call": 3}

    def test_empty_override_dict_falls_back_to_heuristic(self):
        from pathlib import Path

        metrics = measure_output_metrics(
            Path("whatever.png"), "image/png", {"output_metrics": {}}
        )
        assert metrics == {"image": 1}

    def test_no_override_behaves_as_before(self):
        from pathlib import Path

        metrics = measure_output_metrics(Path("whatever.png"), "image/png", {"model": "x"})
        assert metrics == {"image": 1}


# ============================================================
# Deliberately NOT here: a guard on Wan2GPAdapter.capabilities().
#
# The branch this file came from trimmed that list to ["t2v", "i2v"] and
# asserted it. main has since fixed the same bug on its own and more
# thoroughly: capabilities() is now derived from the aliases whose weights are
# actually on disk, with `_NON_MODEL_CAPABILITIES = ()` and a comment naming
# the same misrouting. Re-asserting `== {"t2v", "i2v"}` here would fail against
# that, and "fixing" it would be reverting the newer answer to the older one.
# tests/test_all_runtimes.py::TestWan2GPRuntime::test_adapter_capabilities is
# where that invariant lives now.
# ============================================================
