#!/usr/bin/env python3
"""Training runner for the FaceAttend recogniser.

Loads enrolment faces from ``data/raw_faces/<student_id>/``, trains the
configured recogniser, scores it, and writes a versioned model plus a
``model_info.json`` manifest. Usable standalone (``python scripts/train.py``)
or programmatically via :func:`train_model` (called by the API/UI).

As a script, this module prints human-readable progress; the library code it
calls logs through the :mod:`logging` module.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Allow `python scripts/train.py` to import the `src` package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.model_store import ModelStore  # noqa: E402
from src.core.recogniser import FaceRecogniser, FaceRecogniserError  # noqa: E402
from src.utils.config import Config, get_config  # noqa: E402
from src.utils.image_utils import list_images, resize_square, to_grayscale  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

_VERSION_TAG_FORMAT = "%Y%m%d_%H%M%S"


class TrainingError(Exception):
    """Raised when training cannot proceed (e.g. no enrolment data)."""


def load_face_dataset(
    raw_faces_dir: Path, face_size: int
) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    """Load normalised grayscale faces and integer labels from disk.

    Each immediate sub-directory of ``raw_faces_dir`` is treated as one student
    whose folder name is the student id.

    Args:
        raw_faces_dir: Root enrolment directory.
        face_size: Square side to which every face is resized.

    Returns:
        ``(faces, labels, label_names)`` where ``label_names`` maps the integer
        label back to the student id.

    Raises:
        TrainingError: If no usable faces are found.
    """
    if not raw_faces_dir.is_dir():
        raise TrainingError(f"Enrolment directory not found: {raw_faces_dir}")

    student_dirs = sorted(p for p in raw_faces_dir.iterdir() if p.is_dir())
    faces: List[np.ndarray] = []
    labels: List[int] = []
    label_names: Dict[int, str] = {}

    for label, student_dir in enumerate(student_dirs):
        image_paths = list_images(student_dir)
        loaded = 0
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning("Skipping unreadable image: %s", image_path)
                continue
            gray = to_grayscale(image)
            if gray.shape[:2] != (face_size, face_size):
                gray = resize_square(gray, face_size)
            faces.append(gray)
            labels.append(label)
            loaded += 1
        if loaded:
            label_names[label] = student_dir.name
            logger.info("Loaded %d faces for student '%s'", loaded, student_dir.name)
        else:
            logger.warning("No usable faces for student '%s'", student_dir.name)

    if not faces:
        raise TrainingError(f"No usable enrolment faces under {raw_faces_dir}")
    # Re-pack labels so they are contiguous even if some folders were empty.
    return _compact_labels(faces, labels, label_names)


def _compact_labels(
    faces: List[np.ndarray], labels: List[int], label_names: Dict[int, str]
) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    """Renumber labels to a contiguous ``0..n-1`` range."""
    used = sorted(set(labels))
    remap = {old: new for new, old in enumerate(used)}
    new_labels = [remap[label] for label in labels]
    new_names = {remap[old]: label_names[old] for old in used}
    return faces, new_labels, new_names


def _resubstitution_accuracy(
    recogniser: FaceRecogniser, faces: List[np.ndarray], labels: List[int]
) -> float:
    """Return the fraction of training faces classified to their own label."""
    correct = sum(1 for face, label in zip(faces, labels) if recogniser.predict(face)[0] == label)
    return correct / len(faces) if faces else 0.0


def train_model(
    config: Optional[Config] = None,
    raw_faces_dir: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict:
    """Train, score, and persist the recogniser; return the manifest.

    Args:
        config: Configuration source. Defaults to the shared instance.
        raw_faces_dir: Override enrolment directory. Defaults to config.
        now: Timestamp source for the version tag (injectable for tests).

    Returns:
        The written manifest dictionary.

    Raises:
        TrainingError: If data is missing.
        FaceRecogniserError: If model training/saving fails.
    """
    cfg = config or get_config()
    raw_dir = raw_faces_dir or cfg.get_path("paths.raw_faces_dir")
    face_size = cfg.get_int("dataset.face_size", 200)

    faces, labels, label_names = load_face_dataset(raw_dir, face_size)

    recogniser = FaceRecogniser(cfg)
    recogniser.train(faces, labels, label_names)
    accuracy = _resubstitution_accuracy(recogniser, faces, labels)

    timestamp = now or datetime.now()
    store = ModelStore(cfg)
    model_path = store.new_model_path(timestamp.strftime(_VERSION_TAG_FORMAT))
    recogniser.save(model_path)

    manifest = {
        "version": cfg.get_str("app.version", "0.0.0"),
        "backend": recogniser.backend,
        "model_file": model_path.name,
        "created_at": timestamp.isoformat(timespec="seconds"),
        "num_subjects": recogniser.num_subjects,
        "num_samples": len(faces),
        "image_size": face_size,
        "training_accuracy": round(accuracy, 4),
        "label_names": {str(k): v for k, v in label_names.items()},
    }
    store.write_manifest(manifest)
    logger.info(
        "Training complete: %d subjects, %d samples, accuracy=%.2f%%",
        manifest["num_subjects"], manifest["num_samples"], accuracy * 100,
    )
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Train the FaceAttend recogniser.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override enrolment directory")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _build_arg_parser().parse_args(argv)
    cfg = get_config(args.config, reload=bool(args.config))
    raw_dir = Path(args.raw_dir) if args.raw_dir else None

    print("FaceAttend — training recogniser...")
    try:
        manifest = train_model(cfg, raw_faces_dir=raw_dir)
    except (TrainingError, FaceRecogniserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Training complete.")
    print(f"  Backend         : {manifest['backend']}")
    print(f"  Subjects        : {manifest['num_subjects']}")
    print(f"  Samples         : {manifest['num_samples']}")
    print(f"  Training accuracy: {manifest['training_accuracy'] * 100:.2f}%")
    print(f"  Model file      : {manifest['model_file']}")
    print(f"  Created at      : {manifest['created_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
