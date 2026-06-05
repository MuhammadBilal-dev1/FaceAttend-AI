"""Trained-model bookkeeping.

Bridges the trainer (which writes versioned model files) and the attendance
runtime (which must locate the *current* model and its label map). Persists a
``model_info.json`` manifest next to the models, as required by ``CLAUDE.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelStoreError(Exception):
    """Raised when the model manifest cannot be read or written."""


class ModelStore:
    """Locate, read, and write trained models and their manifest.

    Args:
        config: Configuration source. Defaults to the shared instance.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self._config = config or get_config()
        self._dir = self._config.get_path("paths.trained_model_dir")
        self._manifest_path = self._config.get_path("paths.model_info")
        self._prefix = self._config.get_str("recognition.model_filename_prefix", "face_model")
        # The on-disk file format differs by backend: LBPH writes a YAML model,
        # while the dlib backend stores NumPy embeddings. Keep the extension in
        # step with what FaceRecogniser.save()/load() actually write so the
        # manifest's model_file always points at a file that exists.
        backend = self._config.get_str("recognition.backend", "lbph").lower()
        if backend == "dlib":
            self._extension = self._config.get_str("recognition.dlib_model_extension", ".npz")
        else:
            self._extension = self._config.get_str("recognition.model_extension", ".yml")

    @property
    def directory(self) -> Path:
        """Directory holding model files and the manifest."""
        return self._dir

    @property
    def manifest_path(self) -> Path:
        """Path to ``model_info.json``."""
        return self._manifest_path

    def new_model_path(self, version_tag: str) -> Path:
        """Return a versioned model path for ``version_tag`` (creates the dir).

        Args:
            version_tag: A filesystem-safe tag, e.g. a ``YYYYmmdd_HHMMSS`` stamp.

        Returns:
            ``<trained_model_dir>/<prefix>_<tag><extension>``.
        """
        ensure_dir(self._dir)
        return self._dir / f"{self._prefix}_{version_tag}{self._extension}"

    def write_manifest(self, manifest: Dict) -> Path:
        """Persist the model manifest as JSON.

        Args:
            manifest: Manifest fields (model_file, accuracy, subjects, etc.).

        Returns:
            The manifest path.

        Raises:
            ModelStoreError: If writing fails.
        """
        try:
            ensure_dir(self._manifest_path.parent)
            with self._manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, ensure_ascii=False)
        except OSError as exc:
            raise ModelStoreError(f"Could not write manifest {self._manifest_path}: {exc}") from exc
        return self._manifest_path

    def read_manifest(self) -> Optional[Dict]:
        """Return the manifest dict, or ``None`` if no model has been trained.

        Raises:
            ModelStoreError: If the manifest exists but is unreadable/corrupt.
        """
        if not self._manifest_path.exists():
            return None
        try:
            with self._manifest_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelStoreError(f"Could not read manifest {self._manifest_path}: {exc}") from exc

    def has_model(self) -> bool:
        """Return ``True`` if a trained model is recorded and present on disk."""
        return self.latest_model_path() is not None

    def latest_model_path(self) -> Optional[Path]:
        """Return the path of the current model, or ``None`` if unavailable.

        Resolves ``model_file`` from the manifest (relative paths are taken
        relative to the model directory) and confirms the file exists.
        """
        manifest = self.read_manifest()
        if not manifest:
            return None
        model_file = manifest.get("model_file")
        if not model_file:
            return None
        path = Path(model_file)
        if not path.is_absolute():
            path = self._dir / path
        return path if path.exists() else None
