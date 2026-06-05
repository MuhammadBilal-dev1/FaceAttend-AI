# Changelog

All notable changes to **FaceAttend** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Planned work that is not yet released:

- Real authentication to replace the demo session login (currently any non-empty
  email and password is accepted; this is **not** production auth).
- Browser-based webcam streaming for the live attendance view.
- Search and filter controls on the reports screen.

## [0.1.0] - 2026-06-05

First tagged release. Initial end-to-end implementation of the AI-based
attendance system.

### Added

- **Project foundation and configuration system.** Repository structure under
  `src/` (`utils`, `core`, `dataset`, `attendance`, `api`, `ui`) with `config.yaml`
  at the repo root as the single source of truth, read through
  `src/utils/config.py` (dotted keys, typed getters, and `ConfigKeyError` /
  `ConfigTypeError`). Logging setup in `src/utils/logger.py` and image helpers
  (blur / Laplacian, crop, resize, normalise, label-box drawing) in
  `src/utils/image_utils.py`.
- **Haar face detection.** `FaceDetector` (`src/core/detector.py`) using the
  OpenCV Haar cascade backend (`detection.backend: haar`) with `detect` and
  `detect_largest`. Optional dlib HOG/CNN detection path.
- **Dataset capture and validation.** `DatasetCapture` (`src/dataset/capture.py`)
  for webcam enrolment to `data/raw_faces/<student_id>/` as 200×200 grayscale PNGs,
  and `DatasetValidator` (`src/dataset/validator.py`) enforcing blur and
  face-presence gates (`is_blurry`, `has_face`, `validate`). Student metadata is
  managed by `StudentRepository` (`src/dataset/students.py`) in
  `data/students.json`.
- **LBPH training with versioned model and manifest.** `FaceRecogniser`
  (`src/core/recogniser.py`) baseline using OpenCV LBPH (`recognition.backend: lbph`)
  with `train` / `predict` / `predict_identity` / `save` / `load`. `ModelStore`
  (`src/core/model_store.py`) writes versioned `face_model_<ts>.yml` files (plus a
  `.labels.json` sidecar) and a `model_info.json` manifest recording version,
  backend, model file, timestamp, subject and sample counts, image size, training
  accuracy, and label names. Optional dlib 128-d embedding path
  (`recognition.backend: dlib`).
- **Real-time attendance marking.** `SessionManager`, `AttendanceSession`, and
  `Detection` (`src/attendance/session.py`) for `start` / `end` / `mark` /
  `process_frame` / `annotate`. Matches are accepted at normalised confidence
  ≥ `recognition.confidence_threshold` (default `0.75`); below threshold faces are
  labelled **UNKNOWN**. `AttendanceLogger` (`src/attendance/logger.py`) records
  Present / Late / Absent status — **Late** when check-in is more than
  `attendance.late_threshold_minutes` (default `15`) after session start — with an
  anti-duplicate cooldown guard that ignores re-detections within
  `attendance.cooldown_seconds` (default `300`). Unknown sightings are logged to
  `data/reports/unknowns.csv`.
- **CSV reporting.** `ReportExporter` (`src/attendance/reporter.py`) producing
  per-session reports at `attendance/<YYYY-MM-DD>/<session_id>.csv`
  (`Student_ID, Name, Roll_No, Department, Time_In, Status`) and monthly summaries
  at `attendance/summary_<YYYY-MM>.csv`
  (`Student_ID, Name, Roll_No, Department, Sessions_Present, Sessions_Late,
  Sessions_Absent, Total_Sessions, Attendance_Rate`).
- **Flask JSON API.** Blueprint `api` mounted at `/api/v1` (`src/api/routes.py`)
  exposing health, student CRUD, training status and run, session lifecycle and
  marking, and session / summary CSV report downloads (with path-traversal
  guarding on session report paths).
- **Server-rendered web UI.** Blueprint `ui` (`src/ui/views.py`) with templates
  extending `base.html`, matching the Stitch designs in
  `design/stitch-exports/`: login/logout, dashboard, student registration, live
  attendance (start/end), reports, and settings. Wired together via
  `create_app()` and the `Services` container in `src/app.py`, with `main.py` as
  the entry point.
- **Self-verification tool and test suite.** `scripts/verify.py` produces a
  PASS / FAIL / SKIP report, and the pytest suite (`make test` →
  `pytest tests/ -v --cov=src`) runs against synthetic fixtures with a coverage
  target of ≥ 80%.

[Unreleased]: https://keepachangelog.com/en/1.1.0/
[0.1.0]: https://semver.org/spec/v2.0.0.html
