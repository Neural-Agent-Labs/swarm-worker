"""Tests for /v1/label/scene-graph -- Florence-2 caption-backed pipeline.

Mounts the label_scene_graph router on a minimal FastAPI app with a stub
vision_manager so tests run without GPU.
"""
from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_classify_response(caption: str) -> dict[str, Any]:
    return {
        "model_id": "florence2",
        "matched_categories": [],
        "matched_materials": [],
        "matched_functions": [],
        "confidence": 0.65,
        "caption": caption,
        "raw_output": caption,
        "detections": [],
        "processing_time": 0.01,
    }


def _build_client(classify_response: dict[str, Any] | None = None) -> TestClient:
    from app.api.label_scene_graph import router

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


def test_scene_graph_returns_caption_and_tags():
    # Caption contains the leaf "room" so the Spatial axis populates.
    client = _build_client(
        _make_classify_response("a brightly lit kitchen room with marble counters")
    )
    body = {
        "image_b64": _jpeg_b64(),
        "asset_hash": "scene:test",
        "allowed_tags": {
            "Spatial": ["UW.Spatial.Region.Room", "UW.Spatial.Region.Outdoor"]
        },
        "min_confidence": 0.5,
        "max_tags_per_axis": 1,
    }
    r = client.post("/v1/label/scene-graph", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert "room_caption" in data
    assert "axes" in data and "Spatial" in data["axes"]
    assert "provenance" in data
    assert "model" in data["provenance"]


def test_scene_graph_rejects_no_allowed_tags():
    client = _build_client(_make_classify_response("anything"))
    body = {"image_b64": "", "asset_hash": "y", "allowed_tags": {}}
    r = client.post("/v1/label/scene-graph", json=body)
    assert r.status_code == 400
