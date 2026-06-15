"""Face detection — locating face regions within an image.

Two backends are supported, selected via ``detection.backend`` in
``config.yaml``:

* ``"haar"`` — OpenCV Haar cascade. The default: fast, offline, GPU-free, and
  always available with the installed OpenCV.
* ``"dlib"`` — HOG/CNN detector from the optional ``face_recognition`` package.

The detector returns plain ``(x, y, w, h)`` integer tuples so the rest of the
pipeline never depends on a specific backend's data structures.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.utils.config import Config, get_config
from src.utils.image_utils import BoundingBox, bundled_haar_cascade_path, largest_bbox, to_grayscale
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FaceDetectorError(RuntimeError):
    """Raised when the detector cannot be initialised or run."""


class FaceDetector:
    """Detect human faces in images.

    Args:
        config: Configuration source. Defaults to the shared instance.

    Raises:
        FaceDetectorError: If the configured backend cannot be initialised.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self._config = config or get_config()
        self.backend = self._config.get_str("detection.backend", "haar").lower()
        if self.backend == "haar":
            self._init_haar()
        elif self.backend == "dlib":
            self._init_dlib()
        else:
            raise FaceDetectorError(
                f"Unknown detection backend '{self.backend}' (expected 'haar' or 'dlib')"
            )
        logger.debug("FaceDetector initialised with backend=%s", self.backend)

    # -- Backend initialisation ------------------------------------------------

    def _init_haar(self) -> None:
        """Load the Haar cascade classifier from config or the OpenCV bundle."""
        configured = self._config.get_str("paths.haarcascade", "").strip()
        cascade_path = Path(configured) if configured else bundled_haar_cascade_path()
        if not cascade_path.exists():
            raise FaceDetectorError(f"Haar cascade file not found: {cascade_path}")
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise FaceDetectorError(f"Failed to load Haar cascade: {cascade_path}")
        self._scale_factor = self._config.get_float("detection.haar_scale_factor", 1.1)
        self._min_neighbors = self._config.get_int("detection.haar_min_neighbors", 4)
        min_side = self._config.get_int("detection.haar_min_size", 40)
        self._min_size = (min_side, min_side)
        self._capture_min_neighbors = self._config.get_int(
            "detection.capture_haar_min_neighbors", self._min_neighbors
        )
        capture_min_side = self._config.get_int("detection.capture_haar_min_size", min_side)
        self._capture_min_size = (capture_min_side, capture_min_side)
        logger.info("Haar cascade loaded from %s", cascade_path)

    def _init_dlib(self) -> None:
        """Prepare the optional face_recognition (dlib) backend."""
        try:
            import face_recognition  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without dlib
            raise FaceDetectorError(
                "detection.backend='dlib' requires the optional 'face_recognition' "
                "package. Install it (see requirements.txt) or switch to 'haar'."
            ) from exc
        self._fr = face_recognition
        self._dlib_model = self._config.get_str("detection.dlib_model", "hog")
        self._dlib_upsample = self._config.get_int("detection.dlib_upsample", 1)

    # -- Detection -------------------------------------------------------------

    def detect(self, image: np.ndarray) -> List[BoundingBox]:
        """Detect all faces in ``image``.

        Args:
            image: A BGR or grayscale image array.

        Returns:
            A list of ``(x, y, w, h)`` bounding boxes (empty if none found).

        Raises:
            FaceDetectorError: If detection fails unexpectedly.
        """
        if image is None or getattr(image, "size", 0) == 0:
            raise FaceDetectorError("Cannot detect faces in an empty image")
        if self.backend == "haar":
            return self._detect_haar(image)
        return self._detect_dlib(image)

    def detect_for_capture(self, image: np.ndarray) -> List[BoundingBox]:
        """Detect faces using enrolment-tuned Haar settings when available."""
        if image is None or getattr(image, "size", 0) == 0:
            raise FaceDetectorError("Cannot detect faces in an empty image")
        if self.backend == "haar":
            return self._detect_haar(
                image,
                min_neighbors=self._capture_min_neighbors,
                min_size=self._capture_min_size,
            )
        return self._detect_dlib(image)

    def detect_largest_for_capture(self, image: np.ndarray) -> Optional[BoundingBox]:
        """Return the largest face using enrolment-tuned detection settings."""
        return largest_bbox(self.detect_for_capture(image))

    def _detect_haar(
        self,
        image: np.ndarray,
        *,
        min_neighbors: Optional[int] = None,
        min_size: Optional[tuple[int, int]] = None,
    ) -> List[BoundingBox]:
        """Run Haar-cascade detection and return integer bounding boxes."""
        if self._cascade.empty():
            logger.error("Haar cascade classifier is empty during detection")
            return []

        gray = to_grayscale(image)
        gray = cv2.equalizeHist(gray)
        detections = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=min_neighbors if min_neighbors is not None else self._min_neighbors,
            minSize=min_size if min_size is not None else self._min_size,
        )
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]
        if not boxes:
            logger.debug(
                "Haar detected no faces (shape=%s, dtype=%s, min_size=%s, neighbors=%s)",
                image.shape,
                image.dtype,
                min_size if min_size is not None else self._min_size,
                min_neighbors if min_neighbors is not None else self._min_neighbors,
            )
        return boxes

    def _detect_dlib(self, image: np.ndarray) -> List[BoundingBox]:
        """Run the dlib HOG/CNN detector and convert to ``(x, y, w, h)``."""
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        locations = self._fr.face_locations(
            rgb, number_of_times_to_upsample=self._dlib_upsample, model=self._dlib_model
        )
        # face_recognition returns (top, right, bottom, left).
        return [(int(left), int(top), int(right - left), int(bottom - top))
                for (top, right, bottom, left) in locations]

    def haar_cascade_is_empty(self) -> bool:
        """Return whether the Haar backend was loaded but reports empty."""
        return self.backend == "haar" and self._cascade.empty()

    def detect_largest(self, image: np.ndarray) -> Optional[BoundingBox]:
        """Return the largest detected face, or ``None`` if no face is found.

        Args:
            image: A BGR or grayscale image array.

        Returns:
            The largest ``(x, y, w, h)`` box, or ``None``.
        """
        return largest_bbox(self.detect(image))
