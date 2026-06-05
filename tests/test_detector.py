"""Tests for FaceDetector (Haar backend; backend-selection error paths)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.detector import FaceDetector, FaceDetectorError


def test_detects_face_returns_bbox(face_image):
    detector = FaceDetector()
    boxes = detector.detect(face_image)
    assert len(boxes) >= 1
    x, y, w, h = boxes[0]
    assert w > 0 and h > 0


def test_no_false_positive_on_blank(no_face_image):
    detector = FaceDetector()
    assert detector.detect(no_face_image) == []


def test_detect_largest(face_image, no_face_image):
    detector = FaceDetector()
    assert detector.detect_largest(face_image) is not None
    assert detector.detect_largest(no_face_image) is None


def test_empty_image_raises():
    detector = FaceDetector()
    with pytest.raises(FaceDetectorError):
        detector.detect(np.zeros((0, 0), np.uint8))


def test_none_image_raises():
    detector = FaceDetector()
    with pytest.raises(FaceDetectorError):
        detector.detect(None)


def test_unknown_backend_raises(config_override):
    cfg = config_override(**{"detection.backend": "bogus"})
    with pytest.raises(FaceDetectorError):
        FaceDetector(cfg)


def test_missing_cascade_file_raises(config_override):
    cfg = config_override(**{"paths.haarcascade": "/nonexistent/cascade.xml"})
    with pytest.raises(FaceDetectorError):
        FaceDetector(cfg)


def test_dlib_backend_without_package_raises(config_override):
    # face_recognition is not installed in the default environment.
    pytest.importorskip  # keep import side effects out
    try:
        import face_recognition  # noqa: F401
        pytest.skip("face_recognition is installed; dlib error path not exercised")
    except ImportError:
        cfg = config_override(**{"detection.backend": "dlib"})
        with pytest.raises(FaceDetectorError):
            FaceDetector(cfg)
