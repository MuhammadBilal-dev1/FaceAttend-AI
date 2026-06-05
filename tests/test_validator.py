"""Tests for DatasetValidator — blur detection and face presence."""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset.validator import (
    DatasetValidator,
    REASON_BLURRY,
    REASON_EMPTY,
    REASON_NO_FACE,
    REASON_OK,
)


@pytest.fixture
def validator() -> DatasetValidator:
    return DatasetValidator()


def test_is_blurry_true_on_blurry(validator, blurry_image):
    assert validator.is_blurry(blurry_image) is True


def test_is_blurry_false_on_sharp(validator, sharp_image):
    assert validator.is_blurry(sharp_image) is False


def test_has_face_true(validator, face_image):
    assert validator.has_face(face_image) is True


def test_has_face_false(validator, no_face_image):
    assert validator.has_face(no_face_image) is False


def test_validate_ok(validator, face_image):
    result = validator.validate(face_image)
    assert result.ok is True
    assert result.reason == REASON_OK
    assert result.bbox is not None
    assert result.focus > 0


def test_validate_no_face(validator, no_face_image):
    result = validator.validate(no_face_image)
    assert result.ok is False
    assert result.reason == REASON_NO_FACE


def test_validate_blurry(validator, blurry_face_image):
    result = validator.validate(blurry_face_image)
    assert result.ok is False
    assert result.reason == REASON_BLURRY
    assert result.bbox is not None  # a face was found, it was just blurry


def test_validate_empty(validator):
    result = validator.validate(np.zeros((0, 0), np.uint8))
    assert result.ok is False
    assert result.reason == REASON_EMPTY


def test_validate_none(validator):
    assert validator.validate(None).reason == REASON_EMPTY
