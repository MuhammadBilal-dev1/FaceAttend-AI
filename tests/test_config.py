"""Tests for the configuration loader: missing keys and type coercion."""

from __future__ import annotations

import pytest

from src.utils.config import (
    Config,
    ConfigError,
    ConfigKeyError,
    ConfigTypeError,
    get_config,
)


def test_missing_key_raises_without_default(base_config):
    with pytest.raises(ConfigKeyError):
        base_config.get("does.not.exist")


def test_missing_key_returns_default(base_config):
    assert base_config.get("does.not.exist", "fallback") == "fallback"


def test_dotted_access(base_config):
    assert base_config.get("app.name") == "FaceAttend"


def test_get_int_coercion(config_override):
    cfg = config_override(**{"dataset.images_per_student": "42"})
    assert cfg.get_int("dataset.images_per_student") == 42


def test_get_float_coercion(config_override):
    cfg = config_override(**{"recognition.confidence_threshold": "0.5"})
    assert cfg.get_float("recognition.confidence_threshold") == pytest.approx(0.5)


def test_get_int_from_bool(config_override):
    cfg = config_override(**{"attendance.duplicate_guard": True})
    assert cfg.get_int("attendance.duplicate_guard") == 1


@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), (1, True), (0, False),
    ("true", True), ("Yes", True), ("on", True), ("t", True),
    ("false", False), ("no", False), ("off", False), ("", False),
])
def test_get_bool_spellings(config_override, value, expected):
    cfg = config_override(**{"attendance.duplicate_guard": value})
    assert cfg.get_bool("attendance.duplicate_guard") is expected


def test_get_bool_invalid_raises(config_override):
    cfg = config_override(**{"attendance.duplicate_guard": "maybe"})
    with pytest.raises(ConfigTypeError):
        cfg.get_bool("attendance.duplicate_guard")


def test_get_int_invalid_raises(config_override):
    cfg = config_override(**{"dataset.images_per_student": "not-a-number"})
    with pytest.raises(ConfigTypeError):
        cfg.get_int("dataset.images_per_student")


def test_get_float_invalid_raises(config_override):
    cfg = config_override(**{"recognition.confidence_threshold": "abc"})
    with pytest.raises(ConfigTypeError):
        cfg.get_float("recognition.confidence_threshold")


def test_get_str_coerces_non_string(config_override):
    cfg = config_override(**{"app.port": 5000})
    assert cfg.get_str("app.port") == "5000"


def test_get_list_variants(config_override):
    cfg = config_override(**{"reports.session_columns": ["A", "B"]})
    assert cfg.get_list("reports.session_columns") == ["A", "B"]
    # scalar wrapped, missing default, and explicit None handling
    assert cfg.get_list("app.port") == [cfg.get("app.port")]
    assert cfg.get_list("missing.key", None) == []


def test_get_list_mapping_raises(base_config):
    with pytest.raises(ConfigTypeError):
        base_config.get_list("paths")  # 'paths' is a mapping


def test_get_path_absolute_and_relative(base_config, tmp_path):
    relative = base_config.get_path("paths.raw_faces_dir")
    assert relative.is_absolute()
    assert relative.name == "raw_faces"


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        Config(tmp_path / "nope.yaml")


def test_non_mapping_root_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        Config(bad)


def test_empty_file_is_empty_mapping(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    cfg = Config(empty)
    assert cfg.as_dict() == {}


def test_as_dict_is_copy(base_config):
    snapshot = base_config.as_dict()
    snapshot["app"]["name"] = "MUTATED"
    assert base_config.get("app.name") == "FaceAttend"


def test_get_config_caches_and_reloads():
    first = get_config()
    assert get_config() is first
    reloaded = get_config(reload=True)
    assert reloaded is not first
