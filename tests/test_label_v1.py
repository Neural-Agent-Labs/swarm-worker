"""Tests for /v1/label/whole-mesh -- Florence-2-backed pipeline.

We mount the label_v1 router on a minimal FastAPI app and stub
`app.state.vision_manager` with a Mock so tests run without GPU.
"""
from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_classify_response(
    allowed_tags: dict[str, list[str]],
) -> dict[str, Any]:
    """Return a fake Florence-2 result that satisfies the allowed-tags filter."""
    return {
        "model_id": "florence2",
        "matched_categories": list(allowed_tags.get("Taxonomy", []))[:1],
        "matched_materials": list(allowed_tags.get("Material", []))[:1],
        "matched_functions": list(allowed_tags.get("Function", []))[:1],
        "confidence": 0.87,
        "caption": "a wooden chair",
        "raw_output": "a wooden chair",
        "detections": [],
        "processing_time": 0.01,
    }


def _build_client(classify_response: dict[str, Any] | None = None) -> TestClient:
    from app.api.label_v1 import router

    app = FastAPI()
    app.include_router(router)

    mgr = MagicMock()
    mgr.classify_image = AsyncMock(
        return_value=classify_response if classify_response is not None else {}
    )
    app.state.vision_manager = mgr
    return TestClient(app)


def _png_1x1_b64() -> str:
    raw = bytes.fromhex(
        "89504E470D0A1A0A0000000D49484452000000010000000108060000001F15C4"
        "890000000A49444154789C6300010000000500010D0A2DB40000000049454E44AE426082"
    )
    return base64.b64encode(raw).decode()


def test_whole_mesh_returns_axes_within_allowed_tags():
    allowed = {
        "Taxonomy": ["UW.Taxonomy.Category.Furniture.Chair"],
        "Material": ["UW.Taxonomy.Material.Wood"],
    }
    client = _build_client(_make_classify_response(allowed))

    payload = {
        "image_b64": _png_1x1_b64(),
        "views": ["front"],
        "asset_hash": "sha256:test",
        "allowed_tags": allowed,
        "stage_config": {
            "min_confidence": 0.5,
            "max_tags_per_axis": 3,
            "timeout_ms": 5000,
        },
    }
    r = client.post("/v1/label/whole-mesh", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "axes" in body
    for axis_name, axis in body["axes"].items():
        for tag in axis["tags"]:
            assert tag in payload["allowed_tags"][axis_name], (
                f"backend returned out-of-schema tag {tag} for axis {axis_name}"
            )
    assert body["provenance"]["model"]
    assert isinstance(body["provenance"]["latency_ms"], (int, float))


def test_whole_mesh_rejects_missing_image():
    client = _build_client()
    payload = {
        "views": ["front"],
        "asset_hash": "sha256:test",
        "allowed_tags": {},
        "stage_config": {"min_confidence": 0.5, "max_tags_per_axis": 3, "timeout_ms": 5000},
    }
    r = client.post("/v1/label/whole-mesh", json=payload)
    assert r.status_code == 422
