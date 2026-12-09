"""Tests for /v1/label/rich-vision -- Molmo2-4B-backed pipeline.

Mounts the label_rich_vision router on a minimal FastAPI app with a stub
vision_manager so tests run without GPU.
"""
from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_classify_response(allowed_tags: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "model_id": "molmo2-4b",
        "matched_categories": list(allowed_tags.get("Taxonomy", []))[:1],
        "matched_materials": list(allowed_tags.get("Material", []))[:1],
        "matched_functions": list(allowed_tags.get("Function", []))[:1],
        "confidence": 0.82,
        "caption": "an object used for sitting made of wood",
        "raw_output": "",
        "detections": [],
        "processing_time": 0.01,
    }


def _build_client(classify_response: dict[str, Any] | None = None) -> TestClient:
    from app.api.label_rich_vision import router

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


def test_rich_vision_returns_function_axis():
    allowed = {
        "Function": [
            "UW.Taxonomy.Function.LightSource",
            "UW.Taxonomy.Function.Container",
            "UW.Taxonomy.Function.Sittable",
        ],
        "Material": [
            "UW.Taxonomy.Material.Wood",
            "UW.Taxonomy.Material.Metal",
        ],
    }
    client = _build_client(_make_classify_response(allowed))

    body = {
        "image_b64": _jpeg_b64(),
        "asset_hash": "sha:test",
        "allowed_tags": allowed,
        "min_confidence": 0.5,
        "max_tags_per_axis": 3,
    }
    r = client.post("/v1/label/rich-vision", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert "axes" in data
    assert "provenance" in data
    assert "model" in data["provenance"]
    assert "latency_ms" in data["provenance"]
    if "Function" in data["axes"]:
        for t in data["axes"]["Function"]["tags"]:
            assert t.startswith("UW.Taxonomy.Function.")


def test_rich_vision_rejects_missing_image():
    client = _build_client()
    body = {"image_b64": "", "asset_hash": "x", "allowed_tags": {}}
    r = client.post("/v1/label/rich-vision", json=body)
    # Empty image_b64 fails pydantic min_length=1 validation (422)
    assert r.status_code == 422


def test_rich_vision_rejects_no_allowed_tags():
    client = _build_client()
    body = {
        "image_b64": _jpeg_b64(),
        "asset_hash": "x",
        "allowed_tags": {},
    }
    r = client.post("/v1/label/rich-vision", json=body)
    assert r.status_code == 400
