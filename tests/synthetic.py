"""Deterministic synthetic image generators for tests and verification.

The project must never depend on a live webcam or real biometric data in CI
(see ``CLAUDE.md``). These helpers synthesise:

* a Haar-detectable, sufficiently sharp "face" (passes detection + blur gate),
* a detectable-but-blurry face (fails the blur gate),
* a face-free image, plus sharp/blurry non-face images,
* two well-separated synthetic "subjects" for recognition tests.

All generators are seeded with explicit integers (never :func:`hash`, which is
salted per-process) so the committed fixtures are exactly reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

# Default canvas/face sizes (px). The recognition subjects use FACE_SIZE so they
# match the enrolment normalisation geometry.
FRAME_SIZE = 300
FACE_SIZE = 200

# Stable per-subject seed bases for reproducible within-subject variation.
_SUBJECT_SEEDS: Dict[str, int] = {"alice": 1000, "bob": 2000}


def _draw_face(blur: int = 0, texture: float = 0.0, size: int = FRAME_SIZE) -> np.ndarray:
    """Draw a frontal synthetic face with tunable sharpness.

    Args:
        blur: Gaussian kernel size for a final softening pass (0 = none).
        texture: Amplitude of a fine high-frequency overlay (raises sharpness).
        size: Square canvas side length, px.

    Returns:
        A grayscale ``uint8`` image containing one Haar-detectable face.
    """
    img = np.full((size, size), 200, np.float32)
    cx, cy = size // 2, size // 2
    cv2.ellipse(img, (cx, cy + 10), (100, 128), 0, 0, 360, 165, -1)
    cv2.circle(img, (cx - 40, cy - 28), 16, 55, -1)
    cv2.circle(img, (cx + 40, cy - 28), 16, 55, -1)
    cv2.ellipse(img, (cx - 40, cy - 50), (26, 8), 0, 0, 360, 70, -1)
    cv2.ellipse(img, (cx + 40, cy - 50), (26, 8), 0, 0, 360, 70, -1)
    cv2.line(img, (cx, cy - 15), (cx, cy + 22), 135, 4)
    cv2.ellipse(img, (cx, cy + 30), (14, 7), 0, 0, 360, 95, -1)
    cv2.ellipse(img, (cx, cy + 64), (38, 14), 0, 0, 180, 60, -1)
    out = img.astype(np.uint8)
    if blur >= 3:
        out = cv2.GaussianBlur(out, (blur, blur), 0)
    if texture > 0:
        yy, xx = np.mgrid[0:size, 0:size]
        overlay = (np.sin(xx / 2.0) * np.sin(yy / 2.0)) * texture
        out = np.clip(out.astype(np.float32) + overlay, 0, 255).astype(np.uint8)
    return out


def make_face() -> np.ndarray:
    """Return a sharp, Haar-detectable face (passes the blur gate)."""
    return _draw_face(blur=0, texture=0.0)


def make_blurry_face() -> np.ndarray:
    """Return a face that is still detectable but fails the blur gate."""
    return _draw_face(blur=3, texture=25.0)


def make_no_face(size: int = FRAME_SIZE) -> np.ndarray:
    """Return a smooth gradient image containing no detectable face."""
    ramp = np.linspace(40, 220, size, dtype=np.float32)
    return np.tile(ramp, (size, 1)).astype(np.uint8)


def make_sharp_noise(size: int = FACE_SIZE) -> np.ndarray:
    """Return a high-frequency image with high Laplacian variance (not blurry)."""
    rs = np.random.RandomState(42)
    return (rs.rand(size, size) * 255).astype(np.uint8)


def make_blurry_blob(size: int = FACE_SIZE) -> np.ndarray:
    """Return a heavily blurred image with low Laplacian variance (blurry)."""
    return cv2.GaussianBlur(make_no_face(size), (31, 31), 0)


def make_subject_face(kind: str, variant: int, size: int = FACE_SIZE) -> np.ndarray:
    """Return a normalised synthetic face for recognition tests.

    Each ``kind`` carries a distinct directional banding texture so LBPH
    histograms separate cleanly; ``variant`` introduces small, label-preserving
    brightness/shift/noise differences.

    Args:
        kind: Subject key (``"alice"`` or ``"bob"``).
        variant: Variant index producing within-subject variation.
        size: Output square side length, px.

    Returns:
        A ``size`` x ``size`` grayscale ``uint8`` face image.

    Raises:
        KeyError: If ``kind`` is not a known subject.
    """
    seed = _SUBJECT_SEEDS[kind] + variant
    rs = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = np.full((size, size), 120.0, np.float32)
    if kind == "alice":
        base += 45 * np.sin(2 * np.pi * yy / 90.0)
        eye_dx, eye_y, mouth_y = 34, 78, 140
    else:
        base += 45 * np.sin(2 * np.pi * xx / 90.0)
        eye_dx, eye_y, mouth_y = 46, 70, 150

    base += rs.uniform(-8, 8)
    shift = int(rs.uniform(-2, 3))
    cx = size // 2
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (cx, size // 2 + 6), (78, 96), 0, 0, 360, 255, -1)
    img = np.where(mask > 0, base, 150.0).astype(np.uint8)
    cv2.circle(img, (cx - eye_dx + shift, eye_y), 12, 40, -1)
    cv2.circle(img, (cx + eye_dx + shift, eye_y), 12, 40, -1)
    cv2.ellipse(img, (cx + shift, mouth_y), (30, 10), 0, 0, 180, 60, -1)
    grain = (rs.randn(size, size) * 3).astype(np.int16).clip(-12, 12).astype(np.uint8)
    return cv2.add(img, grain)


# Subjects and how many enrolment samples to write per subject.
SUBJECTS: List[str] = ["alice", "bob"]
SAMPLES_PER_SUBJECT = 6


def write_fixtures(fixtures_dir: str | Path) -> Dict[str, Path]:
    """Write all canonical fixtures under ``fixtures_dir`` and return a manifest.

    Args:
        fixtures_dir: Target directory (created if missing).

    Returns:
        A mapping of logical fixture name → written path.
    """
    root = Path(fixtures_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Path] = {}

    singles = {
        "face_sample": make_face(),
        "blurry_face": make_blurry_face(),
        "no_face": make_no_face(),
        "sharp": make_sharp_noise(),
        "blurry": make_blurry_blob(),
    }
    for name, image in singles.items():
        path = root / f"{name}.png"
        cv2.imwrite(str(path), image)
        manifest[name] = path

    for kind in SUBJECTS:
        subject_dir = root / "subjects" / kind
        subject_dir.mkdir(parents=True, exist_ok=True)
        for variant in range(1, SAMPLES_PER_SUBJECT + 1):
            path = subject_dir / f"{kind}_{variant:02d}.png"
            cv2.imwrite(str(path), make_subject_face(kind, variant))
            manifest[f"subject_{kind}_{variant}"] = path
        # A held-out probe (variant 0 is never part of the enrolment set).
        probe_path = root / f"probe_{kind}.png"
        cv2.imwrite(str(probe_path), make_subject_face(kind, 0))
        manifest[f"probe_{kind}"] = probe_path

    return manifest


if __name__ == "__main__":  # pragma: no cover - manual fixture (re)generation
    written = write_fixtures(Path(__file__).resolve().parent / "fixtures")
    print(f"Wrote {len(written)} fixtures to tests/fixtures/")
