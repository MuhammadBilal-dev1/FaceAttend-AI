# CLAUDE.md — Agent Instructions

## Project identity
Name: AI-Based Attendance System (FaceAttend)
Language: Python 3.11+
Stack: OpenCV, face_recognition, Flask, SQLite/CSV, Tkinter or React (web UI)

## Behaviour rules
- Always read this file fully before starting any task
- Work in the build order defined here; never skip a phase
- After creating any file, self-review it against the checklist below before moving on
- Run scripts/verify.py after completing each phase and fix all FAIL items

## Self-review checklist (apply to every file)
- [ ] All imports are used
- [ ] Every public function has a type hint and Google-style docstring
- [ ] No bare `except:` — always catch specific exceptions
- [ ] No magic numbers — all constants reference config.yaml
- [ ] Error paths are handled with meaningful messages
- [ ] Logging uses Python's logging module, not print statements

## Configuration source of truth
All runtime config lives in config.yaml. Never hardcode paths or thresholds.

## File naming
- Modules: snake_case.py
- Classes: PascalCase
- Constants: UPPER_SNAKE_CASE

---

## Required features

### 1. Face Dataset Generation
- Capture N images per student via webcam using OpenCV
- Detect face ROI, auto-crop, resize to 200×200 px, store in data/raw_faces/<student_id>/
- Validate: reject blurry frames (Laplacian variance < threshold), reject if no face detected
- Store metadata in data/students.json (id, name, roll_no, department, capture_date)

### 2. Neural Network Training
- Use OpenCV's LBPH face recogniser as baseline (fast, offline, no GPU required)
- Add an optional deep learning path using face_recognition (128-d dlib embeddings)
- Training script: scripts/train.py — callable standalone or via UI
- Save model to data/trained_model/ with a versioned filename and a model_info.json manifest
- Report training accuracy, number of subjects, and timestamp upon completion

### 3. Real-Time Attendance Marking
- Live webcam feed with annotated bounding boxes (name + confidence score)
- Mark attendance only when confidence > configurable threshold (default 0.75)
- Anti-duplicate guard: one mark per student per session (configurable cooldown window)
- Unknown face handling: label "UNKNOWN", log to data/reports/unknowns.csv
- Graceful degradation: if no model exists, show clear error and redirect to training

### 4. CSV Report Generation
- Per-session CSV: attendance/<date>/<session_id>.csv
  Columns: Student_ID, Name, Roll_No, Department, Time_In, Status (Present/Absent/Late)
- Summary report: attendance/summary_<month>.csv with aggregate stats per student
- One-click export from the UI
- Late threshold configurable in config.yaml

---

## Architecture requirements

Follow clean separation of concerns:

- src/core/       — FaceDetector, FaceRecogniser (pure logic, no UI)
- src/dataset/    — DatasetCapture, DatasetValidator
- src/attendance/ — SessionManager, AttendanceLogger, ReportExporter
- src/api/        — Flask Blueprint routes (/api/v1/...)
- src/ui/         — Screen components or Tkinter frames
- src/utils/      — Config loader (from config.yaml), Logger, ImageUtils

No magic numbers anywhere in source code — every constant must reference config.

---

## Custom tools to create

### scripts/verify.py — Self-Verification Tool
Run after every major milestone. It must:
- Check all required files and folders exist
- Import every module and report import errors
- Run a mock face detection on a fixture image and assert it returns a bounding box
- Run a mock recognition on a labelled fixture image and assert correct label
- Verify CSV output schema (correct column names and types)
- Print a PASS/FAIL report per check

### tests/ — Automated Test Suite
Write pytest unit tests for:
- DatasetValidator (blur detection, face presence)
- AttendanceLogger (duplicate prevention, cooldown logic)
- ReportExporter (correct CSV columns, correct date formatting)
- Config loader (missing key handling, type coercion)
Use fixture images in tests/fixtures/ — do not rely on a live webcam in tests.
Provide a Makefile target: `make test`

### Self-Review Protocol
After generating any file, immediately re-read it and check all items in the
self-review checklist above. Fix every failure before moving to the next file.

---

## Code quality standards
- Python: PEP 8 compliant, type hints everywhere, f-strings only (no % or .format)
- Every public function has a Google-style docstring
- No bare except: clauses — always catch specific exceptions
- Logging via Python's logging module (not print statements) except in scripts
- All file I/O wrapped in try/except with meaningful error messages
- requirements.txt pinned to exact versions

---

## Testing
`pytest tests/ -v --cov=src` must pass with ≥80% coverage before any phase is marked complete.

---

## Build order

### Phase 1 — Foundation
1. Create full folder structure
2. Write config.yaml with all defaults
3. Write src/utils/config.py and src/utils/logger.py
4. Write README.md skeleton

### Phase 2 — Core Vision Pipeline
5. src/core/detector.py — FaceDetector class
6. src/dataset/capture.py — DatasetCapture class
7. src/dataset/validator.py — DatasetValidator class
8. scripts/train.py — training runner
9. src/core/recogniser.py — FaceRecogniser class
10. Run scripts/verify.py — fix all failures before continuing

### Phase 3 — Attendance Logic
11. src/attendance/session.py — SessionManager
12. src/attendance/logger.py — AttendanceLogger
13. src/attendance/reporter.py — ReportExporter

### Phase 4 — API and UI
14. src/api/routes.py — Flask Blueprint endpoints
15. src/ui/ — all screens (match Stitch designs exactly — see Design assets below)
16. Wire everything together in main.py

### Phase 5 — Tests and Documentation
17. Write full pytest test suite in tests/
18. Run make test — fix all failures
19. Complete all markdown documentation:
    - README.md, ARCHITECTURE.md, TESTING.md, SECURITY.md, CHANGELOG.md
    - docs/api-reference.md, docs/user-guide.md
20. Final run of scripts/verify.py — all checks must PASS

---

## Documentation to produce
- README.md — project overview, features, setup, usage, screenshots placeholder
- ARCHITECTURE.md — ASCII system diagram, module responsibilities, data flow, tech choices
- DESIGN.md — do not overwrite; this file already contains the Stitch design system
- TESTING.md — test strategy, coverage targets, how to run, CI notes
- SECURITY.md — biometric data handling policy, .gitignore rules, consent notice
- CHANGELOG.md — version log starting at v0.1.0
- docs/api-reference.md — all Flask endpoints, request/response schema, status codes
- docs/user-guide.md — step-by-step instructions for lab demonstrators and students

---

## Design assets
All Stitch-generated screen designs are in /design/stitch-exports/.
Each screen has a .png screenshot and a .html file showing the exact intended UI.

Screen inventory:
- login.png / login.html — Login screen
- student-registration.png / student-registration.html — Student enrollment
- live-attendance.png / live-attendance.html — Live session 
- dashboard.png / dashboard.html — Attendance Dashboard 
- reports.png / reports.html — Attendance reports

The complete design system (colors, typography, spacing, components) is in DESIGN.md in the project root.

When building any UI screen:
1. Open the matching .html file from /design/stitch-exports/ and read it fully
2. Open the matching .png and treat it as the visual spec
3. Read DESIGN.md for color values, typography, and component rules
4. Your built UI must match the Stitch design — same layout, same colors, same components
5. Do not invent a different design
