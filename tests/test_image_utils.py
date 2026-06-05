"""Tests for the pure image-processing helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils import image_utils as iu


def test_to_grayscale_from_bgr(face_image):
    gray = iu.to_grayscale(face_image)
    assert gray.ndim == 2


def test_to_grayscale_passthrough():
    gray = np.zeros((10, 10), np.uint8)
    assert iu.to_grayscale(gray) is gray


def test_to_grayscale_bad_shape_raises():
    with pytest.raises(ValueError):
        iu.to_grayscale(np.zeros((4, 4, 2), np.uint8))


def test_laplacian_variance_sharp_gt_blurry(sharp_image, blurry_image):
    assert iu.laplacian_variance(sharp_image) > iu.laplacian_variance(blurry_image)


def test_is_blurry(sharp_image, blurry_image):
    assert iu.is_blurry(blurry_image, threshold=100.0) is True
    assert iu.is_blurry(sharp_image, threshold=100.0) is False


def test_largest_bbox():
    assert iu.largest_bbox([]) is None
    assert iu.largest_bbox([(0, 0, 10, 10), (0, 0, 30, 30), (0, 0, 5, 5)]) == (0, 0, 30, 30)


def test_crop_to_bbox_basic():
    image = np.arange(100 * 100, dtype=np.uint8).reshape(100, 100)
    cropped = iu.crop_to_bbox(image, (10, 20, 30, 40))
    assert cropped.shape == (40, 30)


def test_crop_to_bbox_clamps_out_of_bounds():
    image = np.zeros((50, 50), np.uint8)
    cropped = iu.crop_to_bbox(image, (40, 40, 100, 100))
    assert cropped.shape == (10, 10)


def test_crop_to_bbox_no_overlap_raises():
    image = np.zeros((50, 50), np.uint8)
    with pytest.raises(ValueError):
        iu.crop_to_bbox(image, (200, 200, 10, 10))


def test_resize_square_shapes():
    assert iu.resize_square(np.zeros((100, 50), np.uint8), 200).shape == (200, 200)
    assert iu.resize_square(np.zeros((400, 400), np.uint8), 200).shape == (200, 200)


def test_resize_square_invalid_size_raises():
    with pytest.raises(ValueError):
        iu.resize_square(np.zeros((10, 10), np.uint8), 0)


def test_normalise_face(face_image):
    face = iu.normalise_face(face_image, (10, 10, 80, 80), 200)
    assert face.shape == (200, 200)
    assert face.ndim == 2


def test_draw_label_box_returns_same_array(face_image):
    annotated = iu.draw_label_box(face_image, (10, 10, 50, 50), "Test", (0, 255, 0))
    assert annotated is face_image


def test_list_images(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "b.JPG").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    found = iu.list_images(tmp_path)
    assert [p.name for p in found] == ["a.png", "b.JPG"]


def test_list_images_missing_dir(tmp_path):
    assert iu.list_images(tmp_path / "nope") == []


def test_ensure_dir(tmp_path):
    target = tmp_path / "x" / "y"
    assert iu.ensure_dir(target).is_dir()
