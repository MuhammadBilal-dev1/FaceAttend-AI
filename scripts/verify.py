#!/usr/bin/env python3
"""Self-verification tool for FaceAttend.

Runs a battery of structural and functional checks and prints a PASS/FAIL/SKIP
report (see ``CLAUDE.md``). Components belonging to phases that have not been
built yet report **SKIP** rather than FAIL, so this tool can be run after every
phase: only genuinely broken things fail. The process exits non-zero if any
check FAILs.

Checks:
  * required files and folders exist;
  * every module imports cleanly;
  * config loads with working type coercion and missing-key handling;
  * face detection on a fixture returns a bounding box;
  * recognition on labelled fixtures returns the correct labels;
  * validator / capture / student-store behave;
  * attendance duplicate+cooldown logic holds;
  * exported CSV reports have the configured schema.

Usage:
    python scripts/verify.py            # full report
    python scripts/verify.py --quiet    # only the summary line
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
import tempfile
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"

# ANSI colours (disabled automatically when output is not a TTY).
_COLOURS = {PASS: "\033[32m", FAIL: "\033[31m", SKIP: "\033[33m"}
_RESET = "\033[0m"

FIXTURES = ROOT / "tests" / "fixtures"


class CheckResult:
    """A single check's outcome."""

    def __init__(self, name: str, status: str, detail: str = "") -> None:
        self.name = name
        self.status = status
        self.detail = detail


class SkipCheck(Exception):
    """Raised inside a check to report SKIP (a prerequisite is absent)."""


def _exists(relpath: str) -> bool:
    """Return ``True`` if ``relpath`` exists under the project root."""
    return (ROOT / relpath).exists()


# Files/folders that must exist once the foundation + vision pipeline are built.
_CORE_PATHS = [
    "config.yaml", "requirements.txt", ".gitignore",
    "src/utils/config.py", "src/utils/logger.py", "src/utils/image_utils.py",
    "src/utils/camera.py",
    "src/core/detector.py", "src/core/recogniser.py", "src/core/model_store.py",
    "src/dataset/validator.py", "src/dataset/capture.py", "src/dataset/students.py",
    "scripts/train.py", "scripts/verify.py",
    "data/raw_faces", "data/trained_model", "data/reports", "attendance",
    "tests/fixtures/face_sample.png", "tests/fixtures/no_face.png",
    "tests/fixtures/probe_alice.png", "tests/fixtures/probe_bob.png",
]

# Files built in later phases — SKIP (not FAIL) when still absent.
_OPTIONAL_PATHS = [
    "src/attendance/session.py", "src/attendance/logger.py", "src/attendance/reporter.py",
    "src/api/routes.py", "src/ui/views.py", "main.py", "Makefile",
    "README.md", "ARCHITECTURE.md", "TESTING.md", "SECURITY.md", "CHANGELOG.md",
    "docs/api-reference.md", "docs/user-guide.md",
]

# (module, source file) pairs. Missing file => SKIP; import error => FAIL.
_MODULES = [
    ("src.utils.config", "src/utils/config.py"),
    ("src.utils.logger", "src/utils/logger.py"),
    ("src.utils.image_utils", "src/utils/image_utils.py"),
    ("src.utils.camera", "src/utils/camera.py"),
    ("src.core.detector", "src/core/detector.py"),
    ("src.core.recogniser", "src/core/recogniser.py"),
    ("src.core.model_store", "src/core/model_store.py"),
    ("src.dataset.validator", "src/dataset/validator.py"),
    ("src.dataset.capture", "src/dataset/capture.py"),
    ("src.dataset.students", "src/dataset/students.py"),
    ("src.attendance.session", "src/attendance/session.py"),
    ("src.attendance.logger", "src/attendance/logger.py"),
    ("src.attendance.reporter", "src/attendance/reporter.py"),
    ("src.api.routes", "src/api/routes.py"),
    ("src.ui.views", "src/ui/views.py"),
]


class Verifier:
    """Runs checks and accumulates results."""

    def __init__(self) -> None:
        self.results: List[CheckResult] = []

    def run(self, name: str, fn: Callable[[], Optional[str]]) -> None:
        """Execute one check, capturing PASS/FAIL/SKIP and any detail string."""
        try:
            detail = fn() or ""
            self.results.append(CheckResult(name, PASS, detail))
        except SkipCheck as exc:
            self.results.append(CheckResult(name, SKIP, str(exc)))
        except Exception as exc:  # noqa: BLE001 - verify must report, not crash
            tb = traceback.format_exc(limit=2).strip().splitlines()[-1]
            self.results.append(CheckResult(name, FAIL, f"{type(exc).__name__}: {exc} | {tb}"))

    # -- Individual checks -----------------------------------------------------

    def check_core_files(self) -> str:
        missing = [p for p in _CORE_PATHS if not _exists(p)]
        if missing:
            raise AssertionError(f"missing required paths: {', '.join(missing)}")
        return f"{len(_CORE_PATHS)} core paths present"

    def check_optional_files(self) -> str:
        present = [p for p in _OPTIONAL_PATHS if _exists(p)]
        missing = [p for p in _OPTIONAL_PATHS if not _exists(p)]
        if missing:
            raise SkipCheck(f"{len(present)}/{len(_OPTIONAL_PATHS)} later-phase files present; "
                            f"pending: {', '.join(missing)}")
        return f"all {len(_OPTIONAL_PATHS)} later-phase files present"

    def check_config(self) -> str:
        from src.utils.config import get_config, ConfigKeyError, ConfigTypeError
        cfg = get_config(reload=True)
        assert cfg.get_str("app.name"), "app.name missing"
        assert isinstance(cfg.get_int("dataset.face_size"), int)
        assert isinstance(cfg.get_float("recognition.confidence_threshold"), float)
        assert cfg.get_bool("attendance.duplicate_guard", "yes") is True
        assert cfg.get("missing.key", "default") == "default"
        try:
            cfg.get("missing.key")
        except ConfigKeyError:
            pass
        else:
            raise AssertionError("missing key did not raise ConfigKeyError")
        return "config loads; coercion + missing-key handling OK"

    def check_imports(self) -> str:
        failed: List[str] = []
        skipped: List[str] = []
        for modname, filepath in _MODULES:
            if not _exists(filepath):
                skipped.append(modname)
                continue
            try:
                importlib.import_module(modname)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{modname} ({type(exc).__name__}: {exc})")
        if failed:
            raise AssertionError("import failures: " + "; ".join(failed))
        detail = f"{len(_MODULES) - len(skipped)} modules import OK"
        if skipped:
            detail += f"; {len(skipped)} not yet built ({', '.join(skipped)})"
        return detail

    def _load_fixture(self, name: str):
        import cv2
        path = FIXTURES / f"{name}.png"
        if not path.exists():
            raise SkipCheck(f"fixture {path.name} not found")
        image = cv2.imread(str(path))
        if image is None:
            raise AssertionError(f"could not read fixture {path}")
        return image

    def check_detection(self) -> str:
        from src.core.detector import FaceDetector
        detector = FaceDetector()
        face = self._load_fixture("face_sample")
        boxes = detector.detect(face)
        assert len(boxes) >= 1, "no face detected in face_sample fixture"
        x, y, w, h = boxes[0]
        assert w > 0 and h > 0, f"degenerate bounding box {boxes[0]}"
        no_face = self._load_fixture("no_face")
        assert detector.detect(no_face) == [], "false positive on no_face fixture"
        return f"detected {len(boxes)} face(s); bbox={boxes[0]}; no false positive"

    def check_recognition(self) -> str:
        import cv2
        from src.core.recogniser import FaceRecogniser
        from src.utils.image_utils import to_grayscale, list_images
        subjects = {0: "alice", 1: "bob"}
        faces, labels = [], []
        for label, kind in subjects.items():
            paths = list_images(FIXTURES / "subjects" / kind)
            if not paths:
                raise SkipCheck(f"no enrolment fixtures for subject '{kind}'")
            for p in paths:
                faces.append(to_grayscale(cv2.imread(str(p))))
                labels.append(label)
        rec = FaceRecogniser()
        rec.train(faces, labels, subjects)
        details = []
        for label, kind in subjects.items():
            probe = to_grayscale(self._load_fixture(f"probe_{kind}"))
            sid, conf = rec.predict_identity(probe)
            assert sid == kind, f"expected '{kind}', got '{sid}' (conf={conf:.2f})"
            assert conf >= rec.confidence_threshold, f"confidence {conf:.2f} below threshold"
            details.append(f"{kind}={conf:.2f}")
        return "correct labels; confidences " + ", ".join(details)

    def check_validator(self) -> str:
        from src.dataset.validator import DatasetValidator, REASON_OK, REASON_NO_FACE, REASON_BLURRY
        validator = DatasetValidator()
        assert validator.validate(self._load_fixture("face_sample")).reason == REASON_OK
        assert validator.validate(self._load_fixture("no_face")).reason == REASON_NO_FACE
        assert validator.validate(self._load_fixture("blurry_face")).reason == REASON_BLURRY
        assert validator.is_blurry(self._load_fixture("blurry")) is True
        assert validator.is_blurry(self._load_fixture("sharp")) is False
        return "OK / NO_FACE / BLURRY paths + is_blurry all correct"

    def check_capture(self) -> str:
        from src.dataset.capture import DatasetCapture
        cap = DatasetCapture()
        face = cap.process_frame(self._load_fixture("face_sample"))
        size = cap.face_size
        assert face is not None and face.shape == (size, size), "process_frame did not normalise"
        assert cap.process_frame(self._load_fixture("no_face")) is None
        return f"process_frame yields {size}x{size} face; rejects no-face"

    def check_students(self) -> str:
        from src.dataset.students import StudentRepository, StudentError
        with tempfile.TemporaryDirectory() as tmp:
            repo = StudentRepository(path=Path(tmp) / "students.json")
            repo.add({"id": "S1", "name": "Test", "roll_no": "R1", "department": "CS"})
            assert repo.exists("S1") and repo.count() == 1
            try:
                repo.add({"id": "S1", "name": "Dup", "roll_no": "R2", "department": "CS"})
            except StudentError:
                pass
            else:
                raise AssertionError("duplicate id did not raise")
            assert repo.remove("S1") is True and repo.count() == 0
        return "add / get / duplicate-guard / remove OK"

    def check_attendance_logic(self) -> str:
        if not _exists("src/attendance/logger.py"):
            raise SkipCheck("attendance logger not yet built")
        from src.attendance.logger import AttendanceLogger
        from src.utils.config import get_config
        cfg = get_config()
        present = cfg.get_str("reports.status_present")
        late_status = cfg.get_str("reports.status_late")
        late_after = cfg.get_int("attendance.late_threshold_minutes")
        students = [
            {"id": "S1", "name": "A", "roll_no": "R1", "department": "CS"},
            {"id": "S2", "name": "B", "roll_no": "R2", "department": "CS"},
        ]
        start = datetime(2026, 1, 1, 9, 0, 0)
        logger = AttendanceLogger(students=students, session_start=start)
        first = logger.mark("S1", confidence=0.9, now=start)
        assert first.accepted and first.status == present, "first on-time mark should be Present"
        dup = logger.mark("S1", confidence=0.9, now=start + timedelta(seconds=5))
        assert not dup.accepted, "duplicate within cooldown should be rejected"
        late = logger.mark("S2", confidence=0.9, now=start + timedelta(minutes=late_after + 5))
        assert late.accepted and late.status == late_status, "late mark should be Late"
        return f"first={first.status}; duplicate rejected; late={late.status}"

    def check_csv_schema(self) -> str:
        if not _exists("src/attendance/reporter.py"):
            raise SkipCheck("reporter not yet built")
        from src.attendance.reporter import ReportExporter
        from src.utils.config import get_config
        cfg = get_config()
        expected = [str(c) for c in cfg.get_list("reports.session_columns")]
        allowed_status = {
            cfg.get_str("reports.status_present"),
            cfg.get_str("reports.status_absent"),
            cfg.get_str("reports.status_late"),
        }
        students = [
            {"id": "S1", "name": "Alice", "roll_no": "R1", "department": "CS"},
            {"id": "S2", "name": "Bob", "roll_no": "R2", "department": "ENG"},
        ]
        records = [{"student_id": "S1", "status": cfg.get_str("reports.status_present"),
                    "time_in": datetime(2026, 1, 1, 9, 1)}]
        with tempfile.TemporaryDirectory() as tmp:
            exporter = ReportExporter(students=students, attendance_dir=Path(tmp))
            out = exporter.export_session("S-TEST", records, date=datetime(2026, 1, 1), all_students=students)
            with open(out, newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                rows = list(reader)
        assert header == expected, f"header {header} != configured {expected}"
        assert len(rows) == len(students), f"expected {len(students)} rows, got {len(rows)}"
        for row in rows:
            assert len(row) == len(expected), f"row width {len(row)} != {len(expected)}"
            status = row[expected.index("Status")]
            assert status in allowed_status, f"invalid status '{status}'"
            assert row[expected.index("Student_ID")], "empty Student_ID"
        return f"header matches {expected}; {len(rows)} rows; statuses valid"


def _ordered_checks(verifier: Verifier) -> List[Tuple[str, Callable[[], Optional[str]]]]:
    """Return the ordered list of (name, callable) checks to run."""
    return [
        ("Core files & folders exist", verifier.check_core_files),
        ("Later-phase files present", verifier.check_optional_files),
        ("Config load + coercion + missing-key", verifier.check_config),
        ("All modules import", verifier.check_imports),
        ("Face detection returns a bounding box", verifier.check_detection),
        ("Recognition returns correct labels", verifier.check_recognition),
        ("Dataset validator paths", verifier.check_validator),
        ("Dataset capture normalisation", verifier.check_capture),
        ("Student repository CRUD", verifier.check_students),
        ("Attendance duplicate/cooldown logic", verifier.check_attendance_logic),
        ("CSV report schema", verifier.check_csv_schema),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    """Run all checks, print the report, and return an exit code."""
    parser = argparse.ArgumentParser(description="Verify the FaceAttend installation.")
    parser.add_argument("--quiet", action="store_true", help="Print only the summary line.")
    args = parser.parse_args(argv)

    use_colour = sys.stdout.isatty()
    verifier = Verifier()
    for name, fn in _ordered_checks(verifier):
        verifier.run(name, fn)

    counts = {PASS: 0, FAIL: 0, SKIP: 0}
    if not args.quiet:
        print("\n" + "=" * 72)
        print("  FaceAttend — Self-Verification Report")
        print("=" * 72)
    for result in verifier.results:
        counts[result.status] += 1
        if args.quiet:
            continue
        tag = f"{_COLOURS[result.status]}{result.status}{_RESET}" if use_colour else result.status
        print(f"  [{tag}] {result.name}")
        if result.detail:
            print(f"         └─ {result.detail}")

    summary = f"{counts[PASS]} PASS · {counts[FAIL]} FAIL · {counts[SKIP]} SKIP"
    if not args.quiet:
        print("-" * 72)
    print(f"  RESULT: {summary}")
    if not args.quiet:
        print("=" * 72 + "\n")
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    raise SystemExit(main())
