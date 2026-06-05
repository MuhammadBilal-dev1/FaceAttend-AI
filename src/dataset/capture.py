"""Face dataset generation from a webcam.

``DatasetCapture`` turns raw camera frames into clean, uniformly sized face
crops stored under ``data/raw_faces/<student_id>/``. The per-frame logic
(:meth:`DatasetCapture.process_frame`) is pure and unit-testable; the webcam
loop (:meth:`DatasetCapture.capture_from_camera`) is a thin driver around it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from src.core.detector import FaceDetector
from src.dataset.validator import DatasetValidator, ValidationResult
from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir, normalise_face
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CaptureError(RuntimeError):
    """Raised when the capture device cannot be opened or written to."""


@dataclass
class CaptureResult:
    """Summary of a capture session.

    Attributes:
        student_id: The student the faces were captured for.
        target: Requested number of images.
        saved: Paths of the face images actually written.
        directory: Folder the images were written to.
    """

    student_id: str
    target: int
    saved: List[Path] = field(default_factory=list)
    directory: Optional[Path] = None

    @property
    def saved_count(self) -> int:
        """Number of face images saved."""
        return len(self.saved)

    @property
    def complete(self) -> bool:
        """Whether the requested number of images was reached."""
        return self.saved_count >= self.target


class DatasetCapture:
    """Capture and persist normalised face crops for a student.

    Args:
        config: Configuration source. Defaults to the shared instance.
        detector: Face detector to reuse. Created if omitted.
        validator: Frame validator to reuse. Created if omitted.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        detector: Optional[FaceDetector] = None,
        validator: Optional[DatasetValidator] = None,
    ) -> None:
        self._config = config or get_config()
        self._detector = detector or FaceDetector(self._config)
        self._validator = validator or DatasetValidator(self._config, self._detector)
        self.images_per_student = self._config.get_int("dataset.images_per_student", 30)
        self.face_size = self._config.get_int("dataset.face_size", 200)
        self.capture_interval = self._config.get_int("dataset.capture_interval_frames", 5)
        self.warmup_frames = self._config.get_int("dataset.warmup_frames", 10)
        self.extension = self._config.get_str("dataset.image_extension", ".png")
        self._raw_faces_dir = self._config.get_path("paths.raw_faces_dir")

    def student_dir(self, student_id: str) -> Path:
        """Return (and create) the storage folder for ``student_id``.

        Args:
            student_id: The student identifier.

        Returns:
            Path to ``data/raw_faces/<student_id>/``.
        """
        return ensure_dir(self._raw_faces_dir / str(student_id))

    def process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Validate a frame and return a normalised face crop, or ``None``.

        Args:
            frame: Raw camera frame (BGR).

        Returns:
            A ``face_size`` x ``face_size`` grayscale face when the frame passes
            validation; otherwise ``None``.
        """
        result: ValidationResult = self._validator.validate(frame)
        if not result.ok or result.bbox is None:
            logger.debug("Frame rejected: %s", result.reason)
            return None
        return normalise_face(frame, result.bbox, self.face_size)

    def save_face(self, student_id: str, face: np.ndarray, index: int) -> Path:
        """Write a single normalised face image to disk.

        Args:
            student_id: Owner of the face image.
            face: Normalised grayscale face.
            index: Zero-based sequence number used in the filename.

        Returns:
            The path written.

        Raises:
            CaptureError: If the image cannot be written.
        """
        directory = self.student_dir(student_id)
        path = directory / f"{student_id}_{index:03d}{self.extension}"
        if not cv2.imwrite(str(path), face):
            raise CaptureError(f"Failed to write face image to {path}")
        return path

    def capture_from_camera(
        self,
        student_id: str,
        count: Optional[int] = None,
        camera_index: int = 0,
        on_progress: Optional[Callable[[int, int], None]] = None,
        on_face: Optional[Callable[[np.ndarray], None]] = None,
    ) -> CaptureResult:
        """Drive the webcam to capture ``count`` validated faces.

        Not exercised by the unit tests (it requires a live camera); the
        testable work lives in :meth:`process_frame`.

        Args:
            student_id: Student to capture for.
            count: Number of images to capture. Defaults to config.
            camera_index: OpenCV camera device index.
            on_progress: Optional callback ``(saved, target)`` after each save.
            on_face: Optional callback receiving each saved face image.

        Returns:
            A :class:`CaptureResult` summarising what was captured.

        Raises:
            CaptureError: If the camera cannot be opened.
        """
        target = count if count is not None else self.images_per_student
        result = CaptureResult(student_id=student_id, target=target, directory=self.student_dir(student_id))

        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise CaptureError(f"Could not open camera at index {camera_index}")

        try:
            for _ in range(self.warmup_frames):
                camera.read()

            frame_index = 0
            while result.saved_count < target:
                ok, frame = camera.read()
                if not ok:
                    logger.warning("Camera read failed; stopping capture")
                    break
                frame_index += 1
                if frame_index % self.capture_interval != 0:
                    continue
                face = self.process_frame(frame)
                if face is None:
                    continue
                path = self.save_face(student_id, face, result.saved_count)
                result.saved.append(path)
                if on_face is not None:
                    on_face(face)
                if on_progress is not None:
                    on_progress(result.saved_count, target)
        finally:
            camera.release()

        logger.info("Captured %d/%d faces for student %s", result.saved_count, target, student_id)
        return result
