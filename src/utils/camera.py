"""Shared OpenCV camera ownership helpers.

The browser UI can keep an MJPEG stream open for a long time. OpenCV camera
drivers generally allow only one active handle per device, so API routes must
coordinate before opening camera 0. This module provides that small critical
section in one place.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Any, Generator, Optional

import cv2

from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WINDOWS_OS_NAME = "nt"
_CAMERA_LOCK = threading.Lock()
_CAPTURE_PRIORITY = threading.Event()


class CameraBusyError(RuntimeError):
    """Raised when another request already owns the camera."""


class CameraOpenError(RuntimeError):
    """Raised when OpenCV cannot open the configured camera."""


def request_capture_priority() -> None:
    """Signal registration preview streams to release the camera immediately."""
    _CAPTURE_PRIORITY.set()
    logger.debug("Capture priority requested")


def clear_capture_priority() -> None:
    """Clear the capture-priority signal after capture completes."""
    _CAPTURE_PRIORITY.clear()
    logger.debug("Capture priority cleared")


def capture_priority_active() -> bool:
    """Return whether a high-priority dataset capture is in progress."""
    return _CAPTURE_PRIORITY.is_set()


@contextmanager
def camera_handle(
    config: Config,
    timeout_seconds: Optional[float] = None,
) -> Generator[Any, None, None]:
    """Open the configured camera under a process-wide ownership lock.

    Args:
        config: Runtime configuration source.
        timeout_seconds: Optional time to wait for the camera lock. ``None``
            performs a non-blocking acquire.

    Yields:
        An opened OpenCV ``VideoCapture`` object.

    Raises:
        CameraBusyError: If another request is already streaming/capturing.
        CameraOpenError: If OpenCV cannot open the configured device.
    """
    acquired = (
        _CAMERA_LOCK.acquire(timeout=timeout_seconds)
        if timeout_seconds is not None
        else _CAMERA_LOCK.acquire(blocking=False)
    )
    if not acquired:
        raise CameraBusyError("Camera is already in use by another stream or capture request")

    camera = None
    try:
        camera = _open_camera(config)
        if not _camera_is_open(camera):
            raise CameraOpenError("Could not open the configured camera")
        yield camera
    finally:
        if camera is not None:
            _release_camera(camera)
        _CAMERA_LOCK.release()


def _open_camera(config: Config) -> Any:
    """Open a ``VideoCapture`` using the configured backend preferences."""
    index = config.get_int("ui.video_feed.camera_index")
    prefer_directshow = config.get_bool("ui.video_feed.prefer_directshow")
    if os.name == _WINDOWS_OS_NAME and prefer_directshow:
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(index)

    _set_capture_property(
        camera, cv2.CAP_PROP_FRAME_WIDTH, config.get_int("ui.video_feed.frame_width")
    )
    _set_capture_property(
        camera, cv2.CAP_PROP_FRAME_HEIGHT, config.get_int("ui.video_feed.frame_height")
    )
    _set_capture_property(camera, cv2.CAP_PROP_FPS, config.get_int("ui.video_feed.target_fps"))
    return camera


def _set_capture_property(camera: Any, prop: int, value: int) -> None:
    """Best-effort OpenCV camera-property setter."""
    if value <= 0 or not hasattr(camera, "set"):
        return
    try:
        camera.set(prop, value)
    except (AttributeError, cv2.error) as exc:
        logger.debug("Could not set camera property %s=%s: %s", prop, value, exc)


def _camera_is_open(camera: Any) -> bool:
    """Return whether an OpenCV camera object reports as opened."""
    try:
        return bool(camera.isOpened())
    except (AttributeError, cv2.error) as exc:
        logger.error("Could not query camera state: %s", exc)
        return False


def _release_camera(camera: Any) -> None:
    """Release an OpenCV camera object if it exposes ``release``."""
    if not hasattr(camera, "release"):
        return
    try:
        camera.release()
    except (AttributeError, cv2.error) as exc:
        logger.debug("Could not release camera: %s", exc)
