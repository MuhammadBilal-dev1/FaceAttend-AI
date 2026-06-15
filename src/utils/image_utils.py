"""Pure image-processing helpers for FaceAttend.

These functions are deliberately free of configuration lookups so they remain
trivially unit-testable. Callers pass thresholds and sizes that originate from
``config.yaml`` (see ``CLAUDE.md`` — no magic numbers in source).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# A face bounding box expressed as (x, y, width, height) in pixels.
BoundingBox = Tuple[int, int, int, int]

# Array shape constants used to decide whether an image is already grayscale.
_GRAYSCALE_NDIM = 2
_COLOUR_NDIM = 3
_BGR_CHANNELS = 3


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create ``path`` (and parents) if missing and return it as a ``Path``.

    Args:
        path: Directory to ensure exists.

    Returns:
        The directory as a :class:`~pathlib.Path`.

    Raises:
        OSError: If the directory cannot be created.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel grayscale view of ``image``.

    Args:
        image: A BGR or already-grayscale image array.

    Returns:
        A 2-D grayscale array (unchanged if the input is already grayscale).

    Raises:
        ValueError: If ``image`` is not a 2-D or 3-channel array.
    """
    if image.ndim == _GRAYSCALE_NDIM:
        return image
    if image.ndim == _COLOUR_NDIM and image.shape[2] == _BGR_CHANNELS:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def laplacian_variance(image: np.ndarray) -> float:
    """Return the variance of the Laplacian — a focus/sharpness metric.

    Higher values indicate a sharper image; low values indicate blur.

    Args:
        image: A BGR or grayscale image array.

    Returns:
        The Laplacian variance as a float.
    """
    gray = to_grayscale(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_blurry(image: np.ndarray, threshold: float) -> bool:
    """Return ``True`` if ``image`` is blurrier than ``threshold``.

    Args:
        image: Image to assess.
        threshold: Minimum acceptable Laplacian variance (from config).

    Returns:
        ``True`` when the focus measure is strictly below ``threshold``.
    """
    return laplacian_variance(image) < threshold


def largest_bbox(boxes: Sequence[BoundingBox]) -> Optional[BoundingBox]:
    """Return the bounding box with the greatest area, or ``None`` if empty.

    Args:
        boxes: Candidate bounding boxes as ``(x, y, w, h)`` tuples.

    Returns:
        The largest box, or ``None`` when ``boxes`` is empty.
    """
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_to_bbox(image: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    """Crop ``image`` to ``bbox``, clamped to the image bounds.

    Args:
        image: Source image.
        bbox: Region as ``(x, y, w, h)``.

    Returns:
        The cropped sub-image.

    Raises:
        ValueError: If the box has no overlap with the image.
    """
    height, width = image.shape[:2]
    x, y, w, h = bbox
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(width, int(x + w))
    y1 = min(height, int(y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Bounding box {bbox} does not overlap image {image.shape[:2]}")
    return image[y0:y1, x0:x1]


def resize_square(image: np.ndarray, size: int) -> np.ndarray:
    """Resize ``image`` to a ``size`` x ``size`` square.

    Uses area interpolation when shrinking and cubic when enlarging, which
    yields the cleanest faces for downstream recognition.

    Args:
        image: Source image.
        size: Target side length in pixels.

    Returns:
        The resized square image.

    Raises:
        ValueError: If ``size`` is not positive.
    """
    if size <= 0:
        raise ValueError(f"Target size must be positive, got {size}")
    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if (width > size or height > size) else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def normalise_face(image: np.ndarray, bbox: BoundingBox, size: int) -> np.ndarray:
    """Crop to ``bbox``, convert to grayscale, and resize to a square face.

    This is the canonical preprocessing applied before both enrolment storage
    and recognition so the two stages see identically shaped inputs.

    Args:
        image: Full frame.
        bbox: Detected face region ``(x, y, w, h)``.
        size: Output square side length, px.

    Returns:
        A ``size`` x ``size`` single-channel face image.
    """
    cropped = crop_to_bbox(image, bbox)
    gray = to_grayscale(cropped)
    return resize_square(gray, size)


def draw_label_box(
    frame: np.ndarray,
    bbox: BoundingBox,
    label: str,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    """Draw a labelled rectangle on ``frame`` in place and return it.

    Args:
        frame: BGR image to annotate (mutated in place).
        bbox: Box to draw as ``(x, y, w, h)``.
        label: Caption rendered above the box.
        color: BGR colour tuple for the box and caption background.
        thickness: Rectangle line thickness in pixels.

    Returns:
        The annotated frame (same object as ``frame``).
    """
    x, y, w, h = (int(v) for v in bbox)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
        top = max(0, y - text_h - baseline - 2)
        cv2.rectangle(frame, (x, top), (x + text_w + 4, y), color, cv2.FILLED)
        cv2.putText(frame, label, (x + 2, y - baseline - 1), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def list_images(directory: Union[str, Path], extensions: Sequence[str] = (".png", ".jpg", ".jpeg")) -> List[Path]:
    """Return sorted image paths in ``directory`` matching ``extensions``.

    Args:
        directory: Folder to scan (non-recursively).
        extensions: Accepted lower-cased file extensions.

    Returns:
        A sorted list of matching image paths (empty if the folder is absent).
    """
    folder = Path(directory)
    if not folder.is_dir():
        return []
    exts = {e.lower() for e in extensions}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"


def bundled_haar_cascade_path(
    filename: str = HAAR_CASCADE_FILENAME,
) -> Path:
    """Return the default bundled Haar cascade path with safe OpenCV fallbacks.

    Some OpenCV builds (or partial installs) omit ``cv2.data``; this helper
    avoids ``AttributeError`` and falls back to the package ``data/`` tree or a
    local filename before callers attempt to load the cascade.

    Args:
        filename: Haar cascade XML filename.

    Returns:
        Candidate path to the cascade file (may not exist on disk).
    """
    cascade_dir = getattr(cv2, "data", None)
    if cascade_dir is not None and hasattr(cascade_dir, "haarcascades"):
        return Path(cascade_dir.haarcascades) / filename

    cv2_file = getattr(cv2, "__file__", None)
    if cv2_file:
        package_path = Path(cv2_file).resolve().parent / "data" / filename
        if package_path.exists():
            return package_path

    return Path(filename)
