"""Tests for DatasetCapture — per-frame processing and the (faked) camera loop."""

from __future__ import annotations

import pytest

from src.dataset.capture import CaptureError, CaptureResult, DatasetCapture


def test_process_frame_yields_normalised_face(temp_config, face_image):
    capture = DatasetCapture(temp_config)
    face = capture.process_frame(face_image)
    assert face is not None
    assert face.shape == (capture.face_size, capture.face_size)
    assert face.ndim == 2


def test_process_frame_rejects_no_face(temp_config, no_face_image):
    capture = DatasetCapture(temp_config)
    assert capture.process_frame(no_face_image) is None


def test_save_face_writes_file(temp_config, face_image):
    capture = DatasetCapture(temp_config)
    face = capture.process_frame(face_image)
    path = capture.save_face("S-1", face, 0)
    assert path.exists()
    assert path.name == "S-1_000.png"
    assert path.parent.name == "S-1"


def test_student_dir_created(temp_config):
    capture = DatasetCapture(temp_config)
    directory = capture.student_dir("S-9")
    assert directory.is_dir()


def test_capture_from_camera_with_fake(temp_config, fake_camera_factory, monkeypatch):
    fake_camera_factory(monkeypatch, max_reads=500)
    capture = DatasetCapture(temp_config)
    result = capture.capture_from_camera("S-CAM", count=3)
    assert isinstance(result, CaptureResult)
    assert result.saved_count == 3
    assert result.complete is True
    assert all(p.exists() for p in result.saved)


def test_capture_progress_callback(temp_config, fake_camera_factory, monkeypatch):
    fake_camera_factory(monkeypatch)
    capture = DatasetCapture(temp_config)
    seen = []
    capture.capture_from_camera("S-CB", count=2, on_progress=lambda s, t: seen.append((s, t)))
    assert seen and seen[-1][1] == 2


def test_capture_camera_not_opened_raises(temp_config, fake_camera_factory, monkeypatch):
    fake_camera_factory(monkeypatch, opened=False)
    capture = DatasetCapture(temp_config)
    with pytest.raises(CaptureError):
        capture.capture_from_camera("S-X", count=1)


def test_capture_stops_on_stream_end(temp_config, fake_camera_factory, monkeypatch):
    camera = fake_camera_factory(monkeypatch, max_reads=12)  # fewer reads than needed
    capture = DatasetCapture(temp_config)
    result = capture.capture_from_camera("S-END", count=99)
    assert camera.released is True
    assert result.complete is False
