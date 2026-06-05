"""Tests for FaceRecogniser (LBPH train/predict/persist; error paths)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.recogniser import FaceRecogniser, FaceRecogniserError


def test_predict_identity_correct(trained_recogniser, probe_images):
    for kind, probe in probe_images.items():
        student_id, confidence = trained_recogniser.predict_identity(probe)
        assert student_id == kind
        assert confidence >= trained_recogniser.confidence_threshold


def test_predict_raw_returns_label_and_confidence(trained_recogniser, probe_images):
    label, confidence = trained_recogniser.predict(probe_images["alice"])
    assert isinstance(label, int)
    assert 0.0 <= confidence <= 1.0


def test_untrained_predict_raises():
    recogniser = FaceRecogniser()
    with pytest.raises(FaceRecogniserError):
        recogniser.predict(np.zeros((200, 200), np.uint8))


def test_train_empty_raises():
    recogniser = FaceRecogniser()
    with pytest.raises(FaceRecogniserError):
        recogniser.train([], [])


def test_train_length_mismatch_raises():
    recogniser = FaceRecogniser()
    with pytest.raises(FaceRecogniserError):
        recogniser.train([np.zeros((200, 200), np.uint8)], [0, 1])


def test_save_and_load_round_trip(trained_recogniser, probe_images, tmp_path):
    model_path = tmp_path / "model.yml"
    trained_recogniser.save(model_path)
    assert model_path.exists()
    assert model_path.with_suffix(".labels.json").exists()

    reloaded = FaceRecogniser()
    reloaded.load(model_path)
    assert reloaded.is_trained
    assert reloaded.label_names == trained_recogniser.label_names
    assert reloaded.num_subjects == 2
    assert reloaded.predict_identity(probe_images["bob"])[0] == "bob"


def test_save_untrained_raises(tmp_path):
    recogniser = FaceRecogniser()
    with pytest.raises(FaceRecogniserError):
        recogniser.save(tmp_path / "x.yml")


def test_load_missing_file_raises(tmp_path):
    recogniser = FaceRecogniser()
    with pytest.raises(FaceRecogniserError):
        recogniser.load(tmp_path / "missing.yml")


def test_below_threshold_returns_none(trained_recogniser, face_image):
    # The 300x300 generic face is not one of the enrolled subjects -> UNKNOWN.
    from src.utils.image_utils import normalise_face
    face = normalise_face(face_image, (0, 0, face_image.shape[1], face_image.shape[0]), 200)
    student_id, _confidence = trained_recogniser.predict_identity(face)
    assert student_id is None


def test_unknown_backend_raises(config_override):
    cfg = config_override(**{"recognition.backend": "bogus"})
    with pytest.raises(FaceRecogniserError):
        FaceRecogniser(cfg)


def test_dlib_backend_without_package_raises(config_override):
    try:
        import face_recognition  # noqa: F401
        pytest.skip("face_recognition is installed; dlib error path not exercised")
    except ImportError:
        cfg = config_override(**{"recognition.backend": "dlib"})
        with pytest.raises(FaceRecogniserError):
            FaceRecogniser(cfg)
