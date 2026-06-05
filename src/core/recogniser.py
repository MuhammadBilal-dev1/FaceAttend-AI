"""Face recognition — mapping a normalised face image to an enrolled student.

Two backends, selected via ``recognition.backend`` in ``config.yaml``:

* ``"lbph"`` — OpenCV Local Binary Patterns Histograms. The default baseline:
  fast, offline, GPU-free, trainable from a handful of samples per subject.
* ``"dlib"`` — 128-dimensional dlib embeddings via ``face_recognition``
  (optional deep-learning path).

Integer class labels are used internally; a label→student-id map is persisted
in a sidecar JSON next to the model so attendance can resolve identities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.config import Config, get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_LABELS_SIDECAR_SUFFIX = ".labels.json"


class FaceRecogniserError(RuntimeError):
    """Raised when the recogniser is used incorrectly or a backend fails."""


class FaceRecogniser:
    """Train, persist, and query a face-recognition model.

    Args:
        config: Configuration source. Defaults to the shared instance.

    Raises:
        FaceRecogniserError: If the configured backend is unavailable.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self._config = config or get_config()
        self.backend = self._config.get_str("recognition.backend", "lbph").lower()
        self.confidence_threshold = self._config.get_float("recognition.confidence_threshold", 0.75)
        self._label_names: Dict[int, str] = {}
        self._trained = False

        if self.backend == "lbph":
            self._init_lbph()
        elif self.backend == "dlib":
            self._init_dlib()
        else:
            raise FaceRecogniserError(
                f"Unknown recognition backend '{self.backend}' (expected 'lbph' or 'dlib')"
            )
        logger.debug("FaceRecogniser initialised with backend=%s", self.backend)

    # -- Backend initialisation ------------------------------------------------

    def _init_lbph(self) -> None:
        """Construct the OpenCV LBPH recogniser from config parameters."""
        if not hasattr(cv2, "face"):
            raise FaceRecogniserError(
                "cv2.face is unavailable. Install 'opencv-contrib-python' "
                "(not plain 'opencv-python') — see requirements.txt."
            )
        self._max_distance = self._config.get_float("recognition.lbph_max_distance", 200.0)
        self._model = cv2.face.LBPHFaceRecognizer_create(
            radius=self._config.get_int("recognition.lbph_radius", 1),
            neighbors=self._config.get_int("recognition.lbph_neighbors", 8),
            grid_x=self._config.get_int("recognition.lbph_grid_x", 8),
            grid_y=self._config.get_int("recognition.lbph_grid_y", 8),
        )

    def _init_dlib(self) -> None:
        """Prepare the optional dlib embedding backend."""
        try:
            import face_recognition  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without dlib
            raise FaceRecogniserError(
                "recognition.backend='dlib' requires the optional 'face_recognition' "
                "package. Install it (see requirements.txt) or switch to 'lbph'."
            ) from exc
        self._fr = face_recognition
        self._tolerance = self._config.get_float("recognition.dlib_tolerance", 0.6)
        self._known_encodings: List[np.ndarray] = []
        self._known_labels: List[int] = []

    # -- Properties ------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        """Whether the model has been trained or loaded and can predict."""
        return self._trained

    @property
    def label_names(self) -> Dict[int, str]:
        """Mapping of integer class label → student id."""
        return dict(self._label_names)

    @property
    def num_subjects(self) -> int:
        """Number of distinct enrolled subjects in the current model."""
        return len(self._label_names)

    # -- Training --------------------------------------------------------------

    def train(
        self,
        faces: List[np.ndarray],
        labels: List[int],
        label_names: Optional[Dict[int, str]] = None,
    ) -> None:
        """Train the model on normalised grayscale faces.

        Args:
            faces: Grayscale face images (square, equally sized).
            labels: Integer class label per face (parallel to ``faces``).
            label_names: Optional map of label → student id for identity lookup.

        Raises:
            FaceRecogniserError: If inputs are empty or mismatched.
        """
        if not faces or not labels:
            raise FaceRecogniserError("Cannot train on an empty dataset")
        if len(faces) != len(labels):
            raise FaceRecogniserError(
                f"faces ({len(faces)}) and labels ({len(labels)}) length mismatch"
            )
        self._label_names = dict(label_names) if label_names else {int(l): str(l) for l in set(labels)}

        if self.backend == "lbph":
            self._model.train([np.asarray(f, dtype=np.uint8) for f in faces], np.asarray(labels, dtype=np.int32))
        else:
            self._train_dlib(faces, labels)
        self._trained = True
        logger.info("Trained %s recogniser on %d samples / %d subjects",
                    self.backend, len(faces), self.num_subjects)

    def _train_dlib(self, faces: List[np.ndarray], labels: List[int]) -> None:
        """Compute and store dlib embeddings for each training face."""
        self._known_encodings, self._known_labels = [], []
        for face, label in zip(faces, labels):
            rgb = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB) if face.ndim == 2 else cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            encodings = self._fr.face_encodings(rgb)
            if encodings:
                self._known_encodings.append(encodings[0])
                self._known_labels.append(int(label))
        if not self._known_encodings:
            raise FaceRecogniserError("dlib backend found no encodable faces in the training set")

    # -- Prediction ------------------------------------------------------------

    def predict(self, face: np.ndarray) -> Tuple[int, float]:
        """Predict the class label and normalised confidence for ``face``.

        Args:
            face: A grayscale face image matching the training geometry.

        Returns:
            ``(label, confidence)`` where confidence is in ``[0, 1]``. A label
            of ``-1`` indicates no candidate could be produced.

        Raises:
            FaceRecogniserError: If the model has not been trained/loaded.
        """
        if not self._trained:
            raise FaceRecogniserError("Recogniser is not trained — call train() or load() first")
        if self.backend == "lbph":
            label, distance = self._model.predict(np.asarray(face, dtype=np.uint8))
            confidence = max(0.0, 1.0 - float(distance) / self._max_distance)
            return int(label), confidence
        return self._predict_dlib(face)

    def _predict_dlib(self, face: np.ndarray) -> Tuple[int, float]:
        """Predict using nearest dlib embedding within tolerance."""
        rgb = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB) if face.ndim == 2 else cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        encodings = self._fr.face_encodings(rgb)
        if not encodings:
            return -1, 0.0
        distances = self._fr.face_distance(self._known_encodings, encodings[0])
        best = int(np.argmin(distances))
        best_distance = float(distances[best])
        confidence = max(0.0, 1.0 - best_distance / self._tolerance) if self._tolerance else 0.0
        return self._known_labels[best], confidence

    def predict_identity(self, face: np.ndarray) -> Tuple[Optional[str], float]:
        """Resolve ``face`` to a student id, applying the confidence threshold.

        Args:
            face: A grayscale face image.

        Returns:
            ``(student_id, confidence)``. ``student_id`` is ``None`` when the
            confidence is below the threshold or the label is unknown — i.e. the
            face should be treated as UNKNOWN.
        """
        label, confidence = self.predict(face)
        if label < 0 or confidence < self.confidence_threshold:
            return None, confidence
        return self._label_names.get(label), confidence

    # -- Persistence -----------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Persist the model and its label sidecar.

        Args:
            path: Destination model path (e.g. ``data/trained_model/face_model.yml``).

        Returns:
            The path the model was written to.

        Raises:
            FaceRecogniserError: If the model is untrained or writing fails.
        """
        if not self._trained:
            raise FaceRecogniserError("Cannot save an untrained recogniser")
        model_path = Path(path)
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if self.backend == "lbph":
                self._model.write(str(model_path))
            else:
                np.savez(model_path.with_suffix(".npz"),
                         encodings=np.asarray(self._known_encodings),
                         labels=np.asarray(self._known_labels))
            sidecar = model_path.with_suffix(_LABELS_SIDECAR_SUFFIX)
            with sidecar.open("w", encoding="utf-8") as handle:
                json.dump({"backend": self.backend,
                           "label_names": {str(k): v for k, v in self._label_names.items()}},
                          handle, indent=2)
        except OSError as exc:
            raise FaceRecogniserError(f"Failed to save model to {model_path}: {exc}") from exc
        logger.info("Saved %s model to %s", self.backend, model_path)
        return model_path

    def load(self, path: str | Path) -> None:
        """Load a previously saved model and its label sidecar.

        Args:
            path: Path to the saved model file.

        Raises:
            FaceRecogniserError: If the model or sidecar cannot be read.
        """
        model_path = Path(path)
        try:
            if self.backend == "lbph":
                if not model_path.exists():
                    raise FaceRecogniserError(f"Model file not found: {model_path}")
                self._model.read(str(model_path))
            else:
                data = np.load(model_path.with_suffix(".npz"))
                self._known_encodings = list(data["encodings"])
                self._known_labels = [int(x) for x in data["labels"]]
            sidecar = model_path.with_suffix(_LABELS_SIDECAR_SUFFIX)
            if sidecar.exists():
                with sidecar.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                self._label_names = {int(k): v for k, v in payload.get("label_names", {}).items()}
        except (OSError, ValueError, KeyError) as exc:
            raise FaceRecogniserError(f"Failed to load model from {model_path}: {exc}") from exc
        self._trained = True
        logger.info("Loaded %s model from %s (%d subjects)", self.backend, model_path, self.num_subjects)
