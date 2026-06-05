"""Configuration loader for FaceAttend.

``config.yaml`` at the project root is the single source of truth for every
runtime constant (see ``CLAUDE.md``). This module loads that file once and
exposes typed, dotted-key access with explicit missing-key handling so that no
magic numbers ever need to live in the source code.

Example:
    >>> from src.utils.config import get_config
    >>> cfg = get_config()
    >>> cfg.get_float("recognition.confidence_threshold")
    0.75
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

# Project root is two levels up from this file: src/utils/config.py -> root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"

# Sentinel distinguishing "no default supplied" from an explicit ``None`` default.
_UNSET = object()

# Truthy/falsey string spellings accepted by :meth:`Config.get_bool`.
_TRUE_STRINGS = frozenset({"true", "1", "yes", "on", "y", "t"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off", "n", "f", ""})


class ConfigError(Exception):
    """Base class for configuration errors."""


class ConfigKeyError(ConfigError, KeyError):
    """Raised when a required configuration key is missing."""


class ConfigTypeError(ConfigError, TypeError):
    """Raised when a configuration value cannot be coerced to the requested type."""


class Config:
    """Typed, read-only view over a parsed ``config.yaml`` document.

    Args:
        path: Path to the YAML configuration file. Defaults to the project-root
            ``config.yaml``.

    Raises:
        ConfigError: If the file cannot be read or does not parse to a mapping.
    """

    def __init__(self, path: Union[str, Path, None] = None) -> None:
        self._path: Path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        self._data: Dict[str, Any] = self._load(self._path)

    @staticmethod
    def _load(path: Path) -> Dict[str, Any]:
        """Read and parse a YAML config file into a dictionary.

        Args:
            path: Filesystem path to the YAML file.

        Returns:
            The parsed mapping.

        Raises:
            ConfigError: If the file is missing, unreadable, or not a mapping.
        """
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except FileNotFoundError as exc:
            raise ConfigError(f"Config file not found: {path}") from exc
        except OSError as exc:
            raise ConfigError(f"Could not read config file {path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in config file {path}: {exc}") from exc

        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ConfigError(
                f"Config root must be a mapping, got {type(data).__name__} in {path}"
            )
        return data

    @property
    def path(self) -> Path:
        """Path to the loaded configuration file."""
        return self._path

    def get(self, key: str, default: Any = _UNSET) -> Any:
        """Return a value by dotted key (e.g. ``"recognition.lbph_radius"``).

        Args:
            key: Dotted path into the config tree.
            default: Value to return when the key is absent. If omitted, a
                missing key raises :class:`ConfigKeyError`.

        Returns:
            The resolved value, or ``default`` when the key is missing.

        Raises:
            ConfigKeyError: If the key is missing and no default is supplied.
        """
        node: Any = self._data
        for part in key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                if default is _UNSET:
                    raise ConfigKeyError(f"Missing required config key: '{key}'")
                return default
        return node

    def get_str(self, key: str, default: Any = _UNSET) -> str:
        """Return a config value coerced to ``str``."""
        value = self.get(key, default)
        return value if isinstance(value, str) else str(value)

    def get_int(self, key: str, default: Any = _UNSET) -> int:
        """Return a config value coerced to ``int``.

        Raises:
            ConfigTypeError: If the value cannot be interpreted as an integer.
        """
        value = self.get(key, default)
        if isinstance(value, bool):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigTypeError(f"Config key '{key}'={value!r} is not an int") from exc

    def get_float(self, key: str, default: Any = _UNSET) -> float:
        """Return a config value coerced to ``float``.

        Raises:
            ConfigTypeError: If the value cannot be interpreted as a float.
        """
        value = self.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigTypeError(f"Config key '{key}'={value!r} is not a float") from exc

    def get_bool(self, key: str, default: Any = _UNSET) -> bool:
        """Return a config value coerced to ``bool``.

        Accepts native booleans, ``0``/``1``, and common string spellings such
        as ``"true"``/``"no"``/``"on"``.

        Raises:
            ConfigTypeError: If the value cannot be interpreted as a boolean.
        """
        value = self.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            normalised = value.strip().lower()
            if normalised in _TRUE_STRINGS:
                return True
            if normalised in _FALSE_STRINGS:
                return False
        raise ConfigTypeError(f"Config key '{key}'={value!r} is not a bool")

    def get_list(self, key: str, default: Any = _UNSET) -> List[Any]:
        """Return a config value as a ``list``.

        A scalar value is wrapped in a single-element list; ``None`` becomes an
        empty list.

        Raises:
            ConfigTypeError: If the value is a mapping (ambiguous as a list).
        """
        value = self.get(key, default)
        if value is None:
            return []
        if isinstance(value, list):
            return list(value)
        if isinstance(value, (tuple, set)):
            return list(value)
        if isinstance(value, dict):
            raise ConfigTypeError(f"Config key '{key}' is a mapping, not a list")
        return [value]

    def get_path(self, key: str, default: Any = _UNSET) -> Path:
        """Return a config value as an absolute :class:`~pathlib.Path`.

        Relative paths are resolved against the project root so behaviour does
        not depend on the current working directory.
        """
        raw = self.get_str(key, default)
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)

    def as_dict(self) -> Dict[str, Any]:
        """Return a deep-ish copy of the raw configuration mapping."""
        import copy

        return copy.deepcopy(self._data)


_CACHED_CONFIG: Optional[Config] = None


def get_config(path: Union[str, Path, None] = None, *, reload: bool = False) -> Config:
    """Return a process-wide cached :class:`Config` instance.

    Args:
        path: Optional path to a config file. Only honoured when constructing
            the cached instance (or when ``reload`` is ``True``).
        reload: Force re-reading the file even if a cached instance exists.

    Returns:
        The shared :class:`Config` instance.
    """
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None or reload:
        _CACHED_CONFIG = Config(path)
    return _CACHED_CONFIG
