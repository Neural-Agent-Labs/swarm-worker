"""Tests for the face detection endpoint schemas and coordinate parser."""
from __future__ import annotations

import pytest
from pydantic import ValidationError


class TestFaceDetectionSchemas:
    """Tests for DetectedFace, FaceDetectionRequest, FaceDetectionResponse."""

    def test_detected_face_default_values(self):
        from app.api.vision import DetectedFace

        face = DetectedFace(x=10, y=20, w=100, h=120)
        assert face.confidence == 1.0
        assert face.label == ""

    def test_detected_face_with_label(self):
        from app.api.vision import DetectedFace

        face = DetectedFace(x=10, y=20, w=100, h=120, confidence=0.9, label="person")
        assert face.confidence == 0.9
        assert face.label == "person"

    def test_face_detection_request_defaults(self):
        from app.api.vision import FaceDetectionRequest

        req = FaceDetectionRequest(image="base64data")
        assert req.min_confidence == 0.3
        assert req.max_faces == 10

    def test_face_detection_request_custom_values(self):
        from app.api.vision import FaceDetectionRequest

        req = FaceDetectionRequest(image="data", min_confidence=0.8, max_faces=5)
        assert req.min_confidence == 0.8
        assert req.max_faces == 5

    def test_face_detection_request_validation_confidence_too_high(self):
        from app.api.vision import FaceDetectionRequest

        with pytest.raises(ValidationError):
            FaceDetectionRequest(image="data", min_confidence=1.5)

    def test_face_detection_request_validation_confidence_too_low(self):
        from app.api.vision import FaceDetectionRequest

        with pytest.raises(ValidationError):
            FaceDetectionRequest(image="data", min_confidence=-0.1)

    def test_face_detection_request_validation_max_faces_too_low(self):
        from app.api.vision import FaceDetectionRequest

        with pytest.raises(ValidationError):
            FaceDetectionRequest(image="data", max_faces=0)

    def test_face_detection_request_validation_max_faces_too_high(self):
        from app.api.vision import FaceDetectionRequest

        with pytest.raises(ValidationError):
            FaceDetectionRequest(image="data", max_faces=51)

    def test_face_detection_response(self):
        from app.api.vision import DetectedFace, FaceDetectionResponse

        resp = FaceDetectionResponse(
            faces=[DetectedFace(x=0, y=0, w=50, h=50, label="person")],
            image_width=640,
            image_height=480,
            processing_time=1.5,
        )
        assert len(resp.faces) == 1
        assert resp.faces[0].label == "person"
        assert resp.image_width == 640
        assert resp.image_height == 480

    def test_face_detection_response_empty(self):
        from app.api.vision import FaceDetectionResponse

        resp = FaceDetectionResponse(
            faces=[],
            image_width=640,
            image_height=480,
            processing_time=0.0,
        )
        assert len(resp.faces) == 0


class TestParseFaceBoxes:
    """Tests for _parse_face_boxes coordinate parser."""

    def test_parse_face_colon_format(self):
        from app.api.vision import _parse_face_boxes

        text = "FACE: 100,50,300,250 person\nFACE: 400,100,500,200 cat"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 2
        assert faces[0].x == 100
        assert faces[0].y == 50
        assert faces[0].w == 200  # 300 - 100
        assert faces[0].h == 200  # 250 - 50
        assert faces[0].label == "person"
        assert faces[1].label == "cat"

    def test_parse_face_colon_case_insensitive(self):
        from app.api.vision import _parse_face_boxes

        text = "face: 100,50,300,250 human"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 1
        assert faces[0].label == "human"

    def test_parse_empty_input(self):
        from app.api.vision import _parse_face_boxes

        faces = _parse_face_boxes("", 640, 480)
        assert len(faces) == 0

    def test_parse_no_valid_coordinates(self):
        from app.api.vision import _parse_face_boxes

        faces = _parse_face_boxes("I see a landscape with trees", 640, 480)
        assert len(faces) == 0

    def test_parse_clamps_to_bounds(self):
        from app.api.vision import _parse_face_boxes

        text = "FACE: -10,50,700,500 person"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 1
        f = faces[0]
        assert f.x >= 0
        assert f.x + f.w <= 640
        assert f.y + f.h <= 480

    def test_parse_parentheses_format(self):
        from app.api.vision import _parse_face_boxes

        text = "face at (100, 50) to (300, 250)"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 1
        assert faces[0].x == 100
        assert faces[0].y == 50
        assert faces[0].w == 200
        assert faces[0].h == 200

    def test_parse_filters_small_boxes(self):
        from app.api.vision import _parse_face_boxes

        text = "FACE: 100,100,105,105 tiny"  # 5x5 pixel box
        faces = _parse_face_boxes(text, 640, 480)
        # Should filter out very small boxes (< 10x10)
        assert len(faces) == 0

    def test_parse_fallback_comma_numbers(self):
        from app.api.vision import _parse_face_boxes

        # No "FACE:" prefix, no "face at" -- falls through to fallback
        text = "bounding box is 100, 50, 300, 250"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 1
        assert faces[0].x == 100
        assert faces[0].y == 50

    def test_parse_swapped_coordinates(self):
        from app.api.vision import _parse_face_boxes

        # x2 < x1 and y2 < y1 -- should be swapped by _make_face
        text = "FACE: 300,250,100,50 reversed"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 1
        assert faces[0].x == 100
        assert faces[0].y == 50
        assert faces[0].w == 200
        assert faces[0].h == 200

    def test_parse_multiple_parentheses_format(self):
        from app.api.vision import _parse_face_boxes

        text = "face at (10, 20) to (110, 120)\nface at (200, 300) to (400, 450)"
        faces = _parse_face_boxes(text, 640, 480)
        assert len(faces) == 2


class TestMakeFace:
    """Tests for the _make_face helper."""

    def test_make_face_basic(self):
        from app.api.vision import _make_face

        face = _make_face(10, 20, 110, 120, 640, 480, "test")
        assert face is not None
        assert face.x == 10
        assert face.y == 20
        assert face.w == 100
        assert face.h == 100
        assert face.label == "test"

    def test_make_face_too_small(self):
        from app.api.vision import _make_face

        face = _make_face(10, 20, 15, 25, 640, 480, "tiny")
        assert face is None  # 5x5 is below _MIN_BOX_SIZE

    def test_make_face_clamps_negative(self):
        from app.api.vision import _make_face

        face = _make_face(-50, -50, 100, 100, 640, 480, "neg")
        assert face is not None
        assert face.x == 0
        assert face.y == 0
        assert face.w == 100
        assert face.h == 100

    def test_make_face_clamps_over_bounds(self):
        from app.api.vision import _make_face

        face = _make_face(600, 440, 700, 500, 640, 480, "over")
        assert face is not None
        assert face.x + face.w <= 640
        assert face.y + face.h <= 480

    def test_make_face_swaps_inverted_coords(self):
        from app.api.vision import _make_face

        face = _make_face(200, 300, 100, 200, 640, 480, "swap")
        assert face is not None
        assert face.x == 100
        assert face.y == 200
        assert face.w == 100
        assert face.h == 100
