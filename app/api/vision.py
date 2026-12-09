"""Vision analysis API endpoints.

POST /api/vision/inference -- single model inference on a video
POST /api/vision/batch    -- batch inference across multiple models
POST /api/vision/faces    -- detect faces/characters in a single image
POST /api/vision/classify -- taxonomy-constrained image classification
POST /api/vision/benchmark -- compare models on same image
GET  /api/vision/models   -- list available vision models
GET  /api/vision/presets  -- prompt presets for analysis tasks

All GPU operations go through the SmartQueue for unified model-affinity
scheduling (replaces the old standalone _vision_gpu_lock).
"""
from __future__ import annotations

import base64
import io
import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.models.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    ImageClassifyRequest,
    ImageClassifyResponse,
    ImageClassifyResult,
    VisionBatchRequest,
    VisionRequest,
    VisionResponse,
)
from app.services.path_validator import validate_video_path
from app.services.smart_queue import SmartQueue, TaskCategory

if TYPE_CHECKING:
    from app.vision.manager import VisionModelManager

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Face detection schemas
# ---------------------------------------------------------------------------


class DetectedFace(BaseModel):
    """A single detected face / character bounding box."""

    x: int  # top-left X
    y: int  # top-left Y
    w: int  # width
    h: int  # height
    confidence: float = 1.0
    label: str = ""


class FaceDetectionRequest(BaseModel):
    """Request payload for face detection."""

    image: str  # base64-encoded PNG/JPEG (raw, no data: URI prefix)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    max_faces: int = Field(default=10, ge=1, le=50)


class FaceDetectionResponse(BaseModel):
    """Response with detected faces and bounding boxes."""

    faces: list[DetectedFace]
    image_width: int
    image_height: int
    processing_time: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_vision_manager(request: Request) -> VisionModelManager:
    """Extract the VisionModelManager from app state or raise 503."""
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        raise HTTPException(503, "Vision module not initialized")
    return mgr


def _get_smart_queue(request: Request) -> SmartQueue:
    """Extract SmartQueue from app state or raise 503."""
    q = getattr(request.app.state, "smart_queue", None)
    if q is None:
        raise HTTPException(503, "GPU task queue not initialized")
    return q


# ---------------------------------------------------------------------------
# Face box parsing
# ---------------------------------------------------------------------------

# Minimum bounding-box dimension (px) -- filter out noise
_MIN_BOX_SIZE = 10


def _parse_face_boxes(
    text: str,
    image_width: int,
    image_height: int,
) -> list[DetectedFace]:
    """Parse Molmo2 output text into a list of DetectedFace bounding boxes.

    Handles several output formats:
    1. FACE: x1,y1,x2,y2 label
    2. face at (x1, y1) to (x2, y2)
    3. Fallback: any line with 4+ numbers that look like coordinates

    Coordinates are clamped to image bounds.  Boxes smaller than
    _MIN_BOX_SIZE in either dimension are discarded.
    """
    faces: list[DetectedFace] = []

    # --- Pattern 1: "FACE: x1,y1,x2,y2 label" ---
    pat_face = re.compile(
        r"FACE:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*(.*)",
        re.IGNORECASE,
    )
    for m in pat_face.finditer(text):
        x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        label = m.group(5).strip()
        face = _make_face(x1, y1, x2, y2, image_width, image_height, label)
        if face is not None:
            faces.append(face)

    if faces:
        return faces

    # --- Pattern 2: "face at (x1, y1) to (x2, y2)" ---
    pat_at = re.compile(
        r"face\s+at\s+\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*to\s+\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
        re.IGNORECASE,
    )
    for m in pat_at.finditer(text):
        x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        face = _make_face(x1, y1, x2, y2, image_width, image_height, "")
        if face is not None:
            faces.append(face)

    if faces:
        return faces

    # --- Pattern 3: fallback -- lines with 4+ comma-separated numbers ---
    pat_nums = re.compile(r"(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)")
    for m in pat_nums.finditer(text):
        x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        face = _make_face(x1, y1, x2, y2, image_width, image_height, "")
        if face is not None:
            faces.append(face)

    return faces


def _make_face(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_width: int,
    image_height: int,
    label: str,
) -> DetectedFace | None:
    """Clamp coordinates to image bounds and build a DetectedFace.

    Returns None if the resulting box is smaller than _MIN_BOX_SIZE
    in either dimension.
    """
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))

    w = x2 - x1
    h = y2 - y1

    if w < _MIN_BOX_SIZE or h < _MIN_BOX_SIZE:
        return None

    return DetectedFace(x=x1, y=y1, w=w, h=h, label=label)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/vision/inference", response_model=VisionResponse)
async def vision_inference(request: Request, body: VisionRequest):
    """Run vision analysis on a video file.

    Submits to SmartQueue for unified GPU scheduling.
    """
    vision_mgr = _get_vision_manager(request)
    queue = _get_smart_queue(request)
    validated_path = validate_video_path(body.video_path)

    async def _execute() -> VisionResponse:
        await vision_mgr.ensure_loaded()

        start = time.time()
        result = await vision_mgr.inference(
            model_id=body.model_id,
            video_path=str(validated_path),
            query=body.query,
            **(body.params or {}),
        )
        processing_time = time.time() - start

        return VisionResponse(
            model_id=body.model_id,
            result=result,
            processing_time=processing_time,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key=f"vision:{body.model_id}",
    )


@router.post("/vision/batch")
async def vision_batch(request: Request, body: VisionBatchRequest):
    """Run batch vision analysis. Acquires GPU via SmartQueue for the entire batch."""
    vision_mgr = _get_vision_manager(request)
    queue = _get_smart_queue(request)
    validated_paths = [validate_video_path(task.video_path) for task in body.tasks]

    async def _execute() -> dict[str, Any]:
        await vision_mgr.ensure_loaded()

        start = time.time()
        results = []
        # strict: validated_paths is built one-per-task directly above, so a
        # length mismatch would be a bug in this function, not bad input.
        for task, vpath in zip(body.tasks, validated_paths, strict=True):
            result = await vision_mgr.inference(
                model_id=task.model_id,
                video_path=str(vpath),
                query=task.query,
                **(task.params or {}),
            )
            results.append(VisionResponse(
                model_id=task.model_id,
                result=result,
                processing_time=result.get("processing_time", 0),
            ))

        return {
            "results": [r.model_dump() for r in results],
            "total_processing_time": round(time.time() - start, 2),
        }

    # Use first task's model_id for affinity key
    model_key = f"vision:{body.tasks[0].model_id}" if body.tasks else "vision:default"
    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key=model_key,
    )


@router.post("/vision/faces", response_model=FaceDetectionResponse)
async def vision_faces(request: Request, body: FaceDetectionRequest):
    """Detect faces and characters in a single image using Molmo2.

    Submits to SmartQueue for unified GPU scheduling.
    """
    vision_mgr = _get_vision_manager(request)
    queue = _get_smart_queue(request)

    # Decode image to get dimensions
    try:
        from PIL import Image as PILImage

        image_data = base64.b64decode(body.image)
        pil_image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
        img_w, img_h = pil_image.size
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e

    # Stub mode -- return empty faces list without GPU
    if vision_mgr._stub_mode:
        return FaceDetectionResponse(
            faces=[],
            image_width=img_w,
            image_height=img_h,
            processing_time=0.0,
        )

    async def _execute() -> FaceDetectionResponse:
        await vision_mgr.ensure_loaded()

        model = vision_mgr.get_model("molmo2-4b")
        if model is None or model._model is None:
            return FaceDetectionResponse(
                faces=[],
                image_width=img_w,
                image_height=img_h,
                processing_time=0.0,
            )

        start = time.time()

        prompt = (
            "Locate all human faces and characters in this image. "
            "For each face, describe its position as a bounding box with "
            "coordinates (left, top, right, bottom) in pixels. "
            "Format each face on a separate line as: "
            "FACE: left,top,right,bottom label"
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": pil_image},
                ],
            }
        ]

        try:
            import torch

            raw_text = model._generate(messages, max_tokens=1024, torch_mod=torch)
        except Exception:
            logger.exception("Molmo2 face detection inference failed")
            raw_text = None

        processing_time = round(time.time() - start, 2)

        if not raw_text:
            return FaceDetectionResponse(
                faces=[],
                image_width=img_w,
                image_height=img_h,
                processing_time=processing_time,
            )

        logger.info("Face detection raw output: %s", raw_text[:500])

        all_faces = _parse_face_boxes(raw_text, img_w, img_h)
        filtered = [f for f in all_faces if f.confidence >= body.min_confidence]
        filtered = filtered[: body.max_faces]

        return FaceDetectionResponse(
            faces=filtered,
            image_width=img_w,
            image_height=img_h,
            processing_time=processing_time,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key="vision:molmo2-4b",
    )


@router.post("/vision/classify", response_model=ImageClassifyResponse)
async def vision_classify(request: Request, body: ImageClassifyRequest):
    """Classify a single image using taxonomy-constrained vision models.

    Submits to SmartQueue for unified GPU scheduling.
    """
    vision_mgr = _get_vision_manager(request)
    queue = _get_smart_queue(request)

    # Decode image
    try:
        from PIL import Image as PILImage

        image_data = base64.b64decode(body.image)
        pil_image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e

    async def _execute() -> ImageClassifyResponse:
        await vision_mgr.ensure_loaded()

        start = time.time()
        result = await vision_mgr.classify_image(
            model_id=body.model_id,
            image=pil_image,
            taxonomy_tags=body.taxonomy_tags or None,
            taxonomy_materials=body.taxonomy_materials or None,
            taxonomy_functions=body.taxonomy_functions or None,
            query=body.query,
            max_tokens=body.max_tokens,
        )
        total_time = round(time.time() - start, 2)

        classify_result = ImageClassifyResult(
            model_id=result.get("model_id", body.model_id),
            matched_categories=result.get("matched_categories", []),
            matched_materials=result.get("matched_materials", []),
            matched_functions=result.get("matched_functions", []),
            confidence=result.get("confidence", 0.0),
            caption=result.get("caption", ""),
            raw_output=result.get("raw_output", ""),
            detections=result.get("detections", []),
            processing_time=result.get("processing_time", total_time),
        )

        return ImageClassifyResponse(
            results=[classify_result],
            total_processing_time=total_time,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key=f"vision:{body.model_id}",
    )


@router.post("/vision/benchmark", response_model=BenchmarkResponse)
async def vision_benchmark(request: Request, body: BenchmarkRequest):
    """Run all (or specified) models on the same image for comparison.

    Submits to SmartQueue for unified GPU scheduling.
    """
    vision_mgr = _get_vision_manager(request)
    queue = _get_smart_queue(request)

    # Decode image
    try:
        from PIL import Image as PILImage

        image_data = base64.b64decode(body.image)
        pil_image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
        img_w, img_h = pil_image.size
    except Exception as e:
        raise HTTPException(400, f"Invalid image data: {e}") from e

    async def _execute() -> BenchmarkResponse:
        await vision_mgr.ensure_loaded()

        start = time.time()
        raw_results = await vision_mgr.benchmark_image(
            image=pil_image,
            taxonomy_tags=body.taxonomy_tags or None,
            taxonomy_materials=body.taxonomy_materials or None,
            taxonomy_functions=body.taxonomy_functions or None,
            query=body.query,
            model_ids=body.model_ids or None,
        )
        total_time = round(time.time() - start, 2)

        results = []
        for r in raw_results:
            results.append(ImageClassifyResult(
                model_id=r.get("model_id", "unknown"),
                matched_categories=r.get("matched_categories", []),
                matched_materials=r.get("matched_materials", []),
                matched_functions=r.get("matched_functions", []),
                confidence=r.get("confidence", 0.0),
                caption=r.get("caption", ""),
                raw_output=r.get("raw_output", ""),
                detections=r.get("detections", []),
                processing_time=r.get("processing_time", 0.0),
            ))

        return BenchmarkResponse(
            results=results,
            total_processing_time=total_time,
            image_width=img_w,
            image_height=img_h,
        )

    return await queue.submit(
        _execute,
        category=TaskCategory.VISION,
        model_key="vision:benchmark",
    )


@router.get("/vision/models")
async def vision_models(request: Request):
    """List available vision analysis models."""
    mgr = getattr(request.app.state, "vision_manager", None)
    if mgr is None:
        return {"models": [], "status": "not_initialized"}

    return {
        "models": mgr.list_models(),
        "status": "loaded" if mgr.is_loaded else "not_loaded",
    }


@router.get("/vision/presets")
async def vision_presets(category: str | None = None):
    """Return prompt presets for video analysis."""
    presets_path = Path(__file__).parent.parent / "vision" / "config" / "prompt_presets.yaml"
    if not presets_path.exists():
        return {"presets": {}, "count": 0}

    with open(presets_path) as f:
        data = yaml.safe_load(f) or {}

    presets = data.get("presets", {})
    if category:
        presets = {k: v for k, v in presets.items() if v.get("category") == category}

    return {"presets": presets, "count": len(presets)}
