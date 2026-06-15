"""Quality gate for enrolment frames.

``DatasetValidator`` rejects frames that are unusable for training: those with
no detectable face, and those too blurry to yield good features. Thresholds come
from ``config.yaml`` (``dataset.blur_threshold``); the face check delegates to a
:class:`~src.core.detector.FaceDetector`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.core.detector import FaceDetector
from src.utils.config import Config, get_config
from src.utils.image_utils import BoundingBox, laplacian_variance
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Rejection reason codes (stable identifiers, safe to branch on in callers/tests).
REASON_OK = "ok"
REASON_EMPTY = "empty_image"
REASON_NO_FACE = "no_face"
REASON_BLURRY = "blurry"


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a single frame.

    Attributes:
        ok: ``True`` when the frame is acceptable for enrolment.
        reason: A stable reason code (one of the ``REASON_*`` constants).
        bbox: The detected face box when ``ok``; otherwise ``None``.
        focus: The measured Laplacian variance (sharpness) of the frame.
    """

    ok: bool
    reason: str
    bbox: Optional[BoundingBox] = None
    focus: float = 0.0


class DatasetValidator:
    """Validate enrolment frames for face presence and sharpness.

    Args:
        config: Configuration source. Defaults to the shared instance.
        detector: Face detector to reuse. A new one is created if omitted.
    """

    def __init__(self, config: Optional[Config] = None, detector: Optional[FaceDetector] = None) -> None:
        self._config = config or get_config()
        self._detector = detector or FaceDetector(self._config)
        self.blur_threshold = self._config.get_float("dataset.blur_threshold", 100.0)
        self.capture_blur_threshold = self._config.get_float(
            "dataset.capture_blur_threshold", self.blur_threshold
        )
        self.capture_blur_check_enabled = self._config.get_bool(
            "dataset.capture_blur_check_enabled", False
        )

    def is_blurry(self, image: np.ndarray) -> bool:
        """Return ``True`` if ``image`` is blurrier than the configured threshold.

        Args:
            image: Frame to assess.

        Returns:
            ``True`` when the focus measure is below ``dataset.blur_threshold``.
        """
        return laplacian_variance(image) < self.blur_threshold

    def has_face(self, image: np.ndarray) -> bool:
        """Return ``True`` if at least one face is detected in ``image``.

        Args:
            image: Frame to inspect.

        Returns:
            ``True`` when the detector finds one or more faces.
        """
        return len(self._detector.detect(image)) > 0

    def validate(self, image: np.ndarray) -> ValidationResult:
        """Validate a single frame for enrolment.

        Checks are ordered cheapest-rejection-first: empty image, then face
        presence, then sharpness. A frame must pass all checks to be accepted.

        Args:
            image: Candidate frame (BGR or grayscale).

        Returns:
            A :class:`ValidationResult` describing the outcome.
        """
        if image is None or getattr(image, "size", 0) == 0:
            return ValidationResult(ok=False, reason=REASON_EMPTY)

        bbox = self._detector.detect_largest(image)
        if bbox is None:
            return ValidationResult(ok=False, reason=REASON_NO_FACE)

        focus = laplacian_variance(image)
        if focus < self.blur_threshold:
            return ValidationResult(ok=False, reason=REASON_BLURRY, bbox=bbox, focus=focus)

        return ValidationResult(ok=True, reason=REASON_OK, bbox=bbox, focus=focus)

    def validate_for_capture(self, image: np.ndarray) -> ValidationResult:
        """Validate a frame for live enrolment (blur check optional via config)."""
        if image is None or getattr(image, "size", 0) == 0:
            return ValidationResult(ok=False, reason=REASON_EMPTY)

        bbox = self._detector.detect_largest_for_capture(image)
        if bbox is None:
            focus = laplacian_variance(image)
            return ValidationResult(ok=False, reason=REASON_NO_FACE, focus=focus)

        focus = laplacian_variance(image)
        if self.capture_blur_check_enabled and focus < self.capture_blur_threshold:
            return ValidationResult(ok=False, reason=REASON_BLURRY, bbox=bbox, focus=focus)

        return ValidationResult(ok=True, reason=REASON_OK, bbox=bbox, focus=focus)
