"""Tests for /v1/label/part-seg -- Florence-2 detection-backed pipeline.

Mounts the label_part_seg router on a minimal FastAPI app with a stub
vision_manager so tests run without GPU.
"""
from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_classify_response() -> dict[str, Any]:
    """Fake Florence-2 response with detections that match Affordance leaves."""
    return {
        "model_id": "florence2",
        "matched_categories": [],
        "matched_materials": [],
        "matched_functions": [],
        "confidence": 0.78,
        "caption": "a chair with a flat seat and grip-able armrests",
        "raw_output": "",
        # Florence-2 OPEN_VOCAB_DETECTION returns bbox + label per detection.
        # Labels here match the leaves of the allowed Affordance tags below.
        "detections": [
            {"label": "Sittable", "bbox": [10, 10, 110, 90]},
            {"label": "Grabbable", "bbox": [80, 20, 130, 60]},
        ],
        "processing_time": 0.01,
    }


def _build_client(classify_response: dict[str, Any] | None = None) -> TestClient:
    from app.api.label_part_seg import router

    app = FastAPI()
    app.include_router(router)

    mgr = MagicMock()
    mgr.classify_image = AsyncMock(
        return_value=classify_response if classify_response is not None else {}
    )
    app.state.vision_manager = mgr
    return TestClient(app)


def _jpeg_b64() -> str:
    """Generate a real, PIL-decodable 16x16 JPEG."""
    import io

    from PIL import Image

    img = Image.new("RGB", (16, 16), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def test_part_seg_returns_sockets():
    client = _build_client(_make_classify_response())
    body = {
        "image_b64": _jpeg_b64(),
        "asset_hash": "sha:chair",
        "allowed_tags": {
            "Affordance": [
                "UW.Affordance.Sittable",
                "UW.Affordance.Grabbable",
            ],
        },
        "min_confidence": 0.5,
    }
    r = client.post("/v1/label/part-seg", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert "axes" in data and "Affordance" in data["axes"]
    assert "provenance" in data
    assert "model" in data["provenance"]
    assert "latency_ms" in data["provenance"]
    assert "sockets" in data
    assert len(data["sockets"]) >= 1
    for s in data["sockets"]:
        assert "name" in s and "transform" in s and "affordance_tag" in s


def test_part_seg_rejects_no_allowed_tags():
    client = _build_client(_make_classify_response())
    body = {"image_b64": _jpeg_b64(), "asset_hash": "x", "allowed_tags": {}}
    r = client.post("/v1/label/part-seg", json=body)
    assert r.status_code == 400


def test_part_seg_rejects_empty_image():
    client = _build_client(_make_classify_response())
    body = {"image_b64": "", "asset_hash": "x", "allowed_tags": {"X": ["Y"]}}
    r = client.post("/v1/label/part-seg", json=body)
    assert r.status_code == 422
