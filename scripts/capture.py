#!/usr/bin/env python3
"""Webcam face-capture CLI for student enrolment.

Captures the configured number of validated face crops for a student and stores
them under ``data/raw_faces/<student_id>/``. Run after registering a student::

    python -m scripts.capture CS-2026-001 --count 30

As a script this prints progress; the underlying :class:`DatasetCapture` logs
through the :mod:`logging` module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Allow `python scripts/capture.py` (as well as `-m scripts.capture`) to import src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.capture import CaptureError, DatasetCapture  # noqa: E402
from src.dataset.students import StudentRepository  # noqa: E402
from src.utils.config import get_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Capture enrolment faces from a webcam.")
    parser.add_argument("student_id", help="Student id (matches the registered record / folder name)")
    parser.add_argument("--count", type=int, default=None, help="Number of faces to capture (default: config)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera device index (default: 0)")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _build_arg_parser().parse_args(argv)
    config = get_config(args.config, reload=bool(args.config))

    students = StudentRepository(config=config)
    if not students.exists(args.student_id):
        print(f"WARNING: '{args.student_id}' is not a registered student; capturing anyway.", file=sys.stderr)

    capture = DatasetCapture(config)
    target = args.count if args.count is not None else capture.images_per_student
    print(f"Capturing up to {target} faces for '{args.student_id}'. Look at the camera; press Ctrl+C to stop.")

    def on_progress(saved: int, total: int) -> None:
        print(f"\r  captured {saved}/{total}", end="", flush=True)

    try:
        result = capture.capture_from_camera(
            args.student_id, count=args.count, camera_index=args.camera, on_progress=on_progress
        )
    except CaptureError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCapture interrupted by user.", file=sys.stderr)
        return 130

    print(f"\nDone. Saved {result.saved_count} face(s) to {result.directory}.")
    if not result.complete:
        print("Note: fewer than requested were captured (no face / blurry frames were skipped).")
    print("Next: run `python -m scripts.train` to (re)train the recogniser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
