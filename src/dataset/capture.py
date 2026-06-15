"""Face dataset generation from a webcam.

``DatasetCapture`` turns raw camera frames into clean, uniformly sized face
crops stored under ``data/raw_faces/<student_id>/``. The per-frame logic
(:meth:`DatasetCapture.process_frame`) is pure and unit-testable; the webcam
loop (:meth:`DatasetCapture.capture_from_camera`) is a thin driver around it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

import cv2
import numpy as np

from src.core.detector import FaceDetector
from src.dataset.validator import DatasetValidator, ValidationResult
from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir, normalise_face, resize_square, to_grayscale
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
        self.hardware_warmup_seconds = self._config.get_float("dataset.hardware_warmup_seconds", 1.5)
        max_frames = self._config.get_int("dataset.capture_max_frames", 600)
        read_pool = self._config.get_int("dataset.capture_read_pool", max_frames)
        self.capture_read_pool = max(read_pool, max_frames)
        self.max_consecutive_read_failures = self._config.get_int(
            "dataset.capture_max_consecutive_read_failures", 20
        )
        self.rejection_log_interval = self._config.get_int(
            "dataset.capture_rejection_log_interval", 25
        )
        self.capture_raw_fallback = self._config.get_bool("dataset.capture_raw_fallback_enabled", True)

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

    def _log_capture_rejection(
        self,
        frame: np.ndarray,
        frame_index: int,
        result: ValidationResult,
    ) -> None:
        """Log diagnostic detail when a capture frame is rejected."""
        mean_intensity = float(np.mean(frame)) if frame is not None and frame.size else 0.0
        logger.warning(
            "Capture frame %d rejected (%s): shape=%s dtype=%s mean=%.1f focus=%.1f "
            "detector=%s cascade_empty=%s",
            frame_index,
            result.reason,
            getattr(frame, "shape", None),
            getattr(frame, "dtype", None),
            mean_intensity,
            result.focus,
            self._detector.backend,
            self._detector.haar_cascade_is_empty(),
        )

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

    def _frame_to_enrolment_image(self, frame: np.ndarray) -> tuple[Optional[np.ndarray], str]:
        """Convert a camera frame into a storable enrolment image.

        Prefer a Haar face crop. When detection fails and raw fallback is enabled,
        store a centre-cropped/resized grayscale frame so enrolment never stalls on
        strict quality analytics.

        Args:
            frame: Raw BGR camera frame.

        Returns:
            A tuple of ``(image, source_tag)`` where ``source_tag`` is ``face``,
            ``raw_fallback``, or ``skipped``.
        """
        validation = self._validator.validate_for_capture(frame)
        if validation.ok and validation.bbox is not None:
            return normalise_face(frame, validation.bbox, self.face_size), "face"

        if self.capture_raw_fallback:
            logger.debug(
                "Using raw-frame fallback for enrolment (reason=%s focus=%.1f)",
                validation.reason,
                validation.focus,
            )
            return resize_square(to_grayscale(frame), self.face_size), "raw_fallback"

        return None, "skipped"

    def capture_from_video_capture(
        self,
        camera: Any,
        student_id: str,
        target: Optional[int] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
        on_face: Optional[Callable[[np.ndarray], None]] = None,
    ) -> CaptureResult:
        """Capture enrolment images from an already-open camera handle.

        Applies a hardware warm-up delay, discards warm-up frames, then reads up
        to ``dataset.capture_read_pool`` frames. Blur checks are bypassed for live
        enrolment; when Haar detection fails, a resized raw frame is saved instead.

        Args:
            camera: Open OpenCV ``VideoCapture`` from :func:`camera_handle`.
            student_id: Student identifier for the output folder.
            target: Number of images to capture. Defaults to config.

        Returns:
            A :class:`CaptureResult` summarising what was captured.

        Raises:
            CaptureError: If the camera cannot be read or files cannot be written.
        """
        goal = target if target is not None else self.images_per_student
        result = CaptureResult(
            student_id=student_id,
            target=goal,
            directory=self.student_dir(student_id),
        )

        if not hasattr(camera, "isOpened") or not camera.isOpened():
            raise CaptureError("Camera is not open for dataset capture")

        logger.info(
            "Starting capture for %s: target=%d warmup=%.1fs read_pool=%d interval=%d "
            "blur_check=%s raw_fallback=%s",
            student_id,
            goal,
            self.hardware_warmup_seconds,
            self.capture_read_pool,
            self.capture_interval,
            self._validator.capture_blur_check_enabled,
            self.capture_raw_fallback,
        )

        time.sleep(self.hardware_warmup_seconds)

        for warmup_index in range(self.warmup_frames):
            self._read_camera_frame(camera, warmup_index + 1, student_id, abort_on_failure=False)

        frame_index = 0
        consecutive_read_failures = 0
        save_counts = {"face": 0, "raw_fallback": 0}
        skip_counts = {"empty": 0, "skipped": 0}

        try:
            while result.saved_count < goal and frame_index < self.capture_read_pool:
                frame = self._read_camera_frame(
                    camera,
                    frame_index + 1,
                    student_id,
                    abort_on_failure=False,
                )
                frame_index += 1

                if frame is None:
                    consecutive_read_failures += 1
                    skip_counts["empty"] += 1
                    if consecutive_read_failures >= self.max_consecutive_read_failures:
                        logger.error(
                            "Aborting capture for %s after %d consecutive read failures",
                            student_id,
                            consecutive_read_failures,
                        )
                        break
                    continue

                consecutive_read_failures = 0

                if frame_index % self.capture_interval != 0:
                    continue

                enrolment_image, source_tag = self._frame_to_enrolment_image(frame)
                if enrolment_image is None:
                    skip_counts["skipped"] += 1
                    if frame_index == 1 or frame_index % self.rejection_log_interval == 0:
                        validation = self._validator.validate_for_capture(frame)
                        self._log_capture_rejection(frame, frame_index, validation)
                    continue

                path = self.save_face(student_id, enrolment_image, result.saved_count)
                result.saved.append(path)
                save_counts[source_tag] = save_counts.get(source_tag, 0) + 1
                if on_face is not None:
                    on_face(enrolment_image)
                if on_progress is not None:
                    on_progress(result.saved_count, goal)
                logger.info(
                    "Saved %s %d/%d for %s -> %s",
                    source_tag,
                    result.saved_count,
                    goal,
                    student_id,
                    path.name,
                )
        finally:
            logger.info(
                "Capture finished for %s: saved=%d/%d frames_read=%d saved_by_source=%s skips=%s",
                student_id,
                result.saved_count,
                goal,
                frame_index,
                save_counts,
                skip_counts,
            )

        return result

    @staticmethod
    def _read_camera_frame(
        camera: Any,
        frame_index: int,
        student_id: str,
        *,
        abort_on_failure: bool,
    ) -> Optional[np.ndarray]:
        """Read one frame from ``camera``, logging failures without raising."""
        try:
            ok, frame = camera.read()
        except cv2.error as exc:
            logger.warning(
                "Camera read error for %s on frame %d: %s",
                student_id,
                frame_index,
                exc,
            )
            if abort_on_failure:
                raise CaptureError(f"Could not read from camera: {exc}") from exc
            return None

        if not ok or not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.debug(
                "Camera read returned no frame for %s on attempt %d (ok=%s)",
                student_id,
                frame_index,
                ok,
            )
            if abort_on_failure:
                raise CaptureError(f"Camera returned no frame on attempt {frame_index}")
            return None
        return frame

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
            result = self.capture_from_video_capture(
                camera,
                student_id,
                target,
                on_progress=on_progress,
                on_face=on_face,
            )
        finally:
            camera.release()

        logger.info("Captured %d/%d faces for student %s", result.saved_count, target, student_id)
        return result
