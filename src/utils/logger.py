"""Centralised logging configuration for FaceAttend.

All modules obtain loggers via :func:`get_logger` so that formatting, level, and
handlers are governed entirely by ``config.yaml`` (the ``logging`` section).
Per ``CLAUDE.md``, library code logs through the :mod:`logging` module rather
than using ``print``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from src.utils.config import Config, get_config

_CONFIGURED: bool = False


def configure_logging(config: Optional[Config] = None, *, force: bool = False) -> None:
    """Configure the root logger from the ``logging`` section of the config.

    Idempotent: repeated calls are no-ops unless ``force`` is set, so importing
    multiple modules never attaches duplicate handlers.

    Args:
        config: Configuration source. Defaults to the shared instance.
        force: Re-apply configuration even if it was already applied.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    cfg = config or get_config()
    level_name = cfg.get_str("logging.level", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = cfg.get_str("logging.format", "%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    datefmt = cfg.get_str("logging.date_format", "%Y-%m-%d %H:%M:%S")
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    root = logging.getLogger()
    root.setLevel(level)

    # Replace any handlers we previously installed to avoid duplicates.
    for handler in list(root.handlers):
        if getattr(handler, "_faceattend", False):
            root.removeHandler(handler)

    if cfg.get_bool("logging.to_console", True):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        console.setLevel(level)
        console._faceattend = True  # type: ignore[attr-defined]
        root.addHandler(console)

    if cfg.get_bool("logging.to_file", True):
        log_path = cfg.get_path("paths.log_file", "data/faceattend.log")
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
            file_handler._faceattend = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)
        except OSError as exc:
            # File logging is best-effort; never crash an app because the log
            # directory is read-only. Surface the problem on the console only.
            root.addHandler(logging.StreamHandler())
            root.warning("Could not open log file %s: %s", log_path, exc)

    _CONFIGURED = True


def get_logger(name: str, config: Optional[Config] = None) -> logging.Logger:
    """Return a configured logger for ``name``.

    Ensures :func:`configure_logging` has run so callers can simply request a
    logger without bootstrapping handlers themselves.

    Args:
        name: Logger name, conventionally the module ``__name__``.
        config: Optional configuration source for first-time setup.

    Returns:
        A :class:`logging.Logger` ready for use.
    """
    if not _CONFIGURED:
        configure_logging(config)
    return logging.getLogger(name)
