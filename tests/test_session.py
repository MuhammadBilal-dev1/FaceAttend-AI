"""Tests for SessionManager — lifecycle and the real-time pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from src.attendance.session import SessionError, SessionManager, _slugify


class _StubDetector:
    """Detector that reports a single full-frame face."""

    def detect(self, image):
        h, w = image.shape[:2]
        return [(0, 0, w, h)]

    def detect_largest(self, image):
        return self.detect(image)[0]


def test_start_and_end_session(temp_config, sample_students):
    mgr = SessionManager(temp_config, students=sample_students)
    assert mgr.is_active is False
    session = mgr.start_session("CS-401", now=datetime(2026, 1, 1, 9, 0))
    assert mgr.is_active is True
    assert session.session_id.endswith("_cs-401")
    ended = mgr.end_session(now=datetime(2026, 1, 1, 10, 0))
    assert ended.is_active is False
    assert mgr.is_active is False


def test_double_start_raises(temp_config, sample_students):
    mgr = SessionManager(temp_config, students=sample_students)
    mgr.start_session("A")
    with pytest.raises(SessionError):
        mgr.start_session("B")


def test_end_without_session_raises(temp_config):
    mgr = SessionManager(temp_config)
    with pytest.raises(SessionError):
        mgr.end_session()


def test_mark_without_session_raises(temp_config, sample_students):
    mgr = SessionManager(temp_config, students=sample_students)
    with pytest.raises(SessionError):
        mgr.mark("alice")


def test_set_roster(temp_config, sample_students):
    mgr = SessionManager(temp_config)
    mgr.set_roster(sample_students)
    assert len(mgr.roster) == 3


def test_set_roster_while_active_raises(temp_config, sample_students):
    mgr = SessionManager(temp_config, students=sample_students)
    mgr.start_session("A")
    with pytest.raises(SessionError):
        mgr.set_roster([])


def test_process_frame_without_session_raises(temp_config, trained_recogniser):
    mgr = SessionManager(temp_config, recogniser=trained_recogniser)
    with pytest.raises(SessionError):
        mgr.process_frame(np.zeros((100, 100, 3), np.uint8))


def test_process_frame_without_model_raises(temp_config, sample_students):
    mgr = SessionManager(temp_config, students=sample_students, detector=_StubDetector())
    mgr.start_session("A")
    with pytest.raises(SessionError):
        mgr.process_frame(np.zeros((100, 100, 3), np.uint8))


def test_process_frame_recognises_and_marks(temp_config, sample_students, trained_recogniser, probe_images):
    import cv2
    mgr = SessionManager(temp_config, students=sample_students,
                         detector=_StubDetector(), recogniser=trained_recogniser)
    mgr.start_session("A", now=datetime(2026, 1, 1, 9, 0))
    frame = cv2.cvtColor(probe_images["alice"], cv2.COLOR_GRAY2BGR)
    detections = mgr.process_frame(frame, now=datetime(2026, 1, 1, 9, 0))
    assert len(detections) == 1
    det = detections[0]
    assert det.is_unknown is False
    assert det.student_id == "alice"
    assert det.accepted is True
    annotated = mgr.annotate(frame, detections)
    assert annotated.shape == frame.shape


def test_process_frame_logs_unknown(temp_config, sample_students, trained_recogniser, face_image):
    mgr = SessionManager(temp_config, students=sample_students,
                         detector=_StubDetector(), recogniser=trained_recogniser)
    mgr.start_session("A")
    detections = mgr.process_frame(face_image)
    assert detections[0].is_unknown is True
    mgr.annotate(face_image, detections)  # exercises the unknown annotation path
    assert temp_config.get_path("paths.unknowns_csv").exists()


@pytest.mark.parametrize("text,expected", [
    ("CS 401 Algorithms", "cs-401-algorithms"),
    ("  ", "session"),
    ("Lab#1!", "lab-1"),
])
def test_slugify(text, expected):
    assert _slugify(text) == expected


def test_lazy_detector_property(temp_config):
    mgr = SessionManager(temp_config)
    assert mgr.detector is not None  # constructed on demand
