"""Tests for ModelStore — manifest read/write and model-path resolution."""

from __future__ import annotations

import pytest

from src.core.model_store import ModelStore, ModelStoreError


def test_no_model_initially(temp_config):
    store = ModelStore(temp_config)
    assert store.read_manifest() is None
    assert store.has_model() is False
    assert store.latest_model_path() is None


def test_new_model_path(temp_config):
    store = ModelStore(temp_config)
    path = store.new_model_path("20260101_090000")
    assert path.name == "face_model_20260101_090000.yml"
    assert path.parent.is_dir()  # directory created


def test_dlib_backend_uses_npz_extension(config_override):
    # The dlib backend stores NumPy embeddings; the manifest path must match.
    store = ModelStore(config_override(**{"recognition.backend": "dlib"}))
    assert store.new_model_path("v1").name.endswith(".npz")


def test_manifest_round_trip(temp_config):
    store = ModelStore(temp_config)
    manifest = {"model_file": "face_model_v1.yml", "num_subjects": 2}
    store.write_manifest(manifest)
    assert store.read_manifest() == manifest


def test_latest_model_path_requires_file(temp_config):
    store = ModelStore(temp_config)
    store.write_manifest({"model_file": "face_model_v1.yml"})
    # Manifest points to a file that does not exist yet.
    assert store.latest_model_path() is None
    # Create it -> now resolvable.
    (store.directory / "face_model_v1.yml").write_text("model", encoding="utf-8")
    assert store.latest_model_path() is not None
    assert store.has_model() is True


def test_latest_model_path_absolute(temp_config, tmp_path):
    store = ModelStore(temp_config)
    model = tmp_path / "abs_model.yml"
    model.write_text("m", encoding="utf-8")
    store.write_manifest({"model_file": str(model)})
    assert store.latest_model_path() == model


def test_manifest_without_model_file(temp_config):
    store = ModelStore(temp_config)
    store.write_manifest({"num_subjects": 0})
    assert store.latest_model_path() is None


def test_corrupt_manifest_raises(temp_config):
    store = ModelStore(temp_config)
    store.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    store.manifest_path.write_text("{ broken json", encoding="utf-8")
    with pytest.raises(ModelStoreError):
        store.read_manifest()
