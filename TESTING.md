# Testing

This document describes the test strategy for **FaceAttend**, what the suite
covers, how to run it, and the self-verification tooling that guards each build
phase.

All tests are deterministic and run fully headless: they use synthetic image
fixtures only and never touch a live webcam or any real biometric data.

## Test strategy

FaceAttend is tested with [pytest](https://docs.pytest.org/) unit and
integration tests built on **deterministic synthetic fixtures**. The project
must never depend on a live webcam or real biometric data in CI, so every image
used by a test is generated programmatically.

Fixture generation lives in
[`tests/synthetic.py`](tests/synthetic.py). Every generator is seeded with
explicit integers (never Python's per-process-salted `hash`), so the committed
PNGs in `tests/fixtures/` are exactly reproducible. The module synthesises:

| Generator | Produces | Used to test |
| --- | --- | --- |
| `make_face()` | A sharp, Haar-detectable face that passes the blur gate | Detection and the `REASON_OK` validator path |
| `make_blurry_face()` | A still-detectable face that fails the blur gate | The `REASON_BLURRY` validator path |
| `make_no_face()` | A smooth gradient with no detectable face | The `REASON_NO_FACE` path and detector false-positive guard |
| `make_sharp_noise()` | High-frequency image, high Laplacian variance | `is_blurry` returning `False` |
| `make_blurry_blob()` | Heavily blurred image, low Laplacian variance | `is_blurry` returning `True` |
| `make_subject_face(kind, variant)` | Two well-separated subjects (`alice`, `bob`) with directional banding texture and small label-preserving variation | LBPH train/predict separability |

Each subject is written with `SAMPLES_PER_SUBJECT` (6) enrolment images plus a
held-out probe (`variant=0`, never part of the enrolment set) so recognition is
verified against unseen data. The subject faces are drawn at `FACE_SIZE`
(200&nbsp;px) to match the enrolment normalisation geometry.

Regenerate the fixtures at any time with:

```bash
python -m tests.synthetic
# Wrote N fixtures to tests/fixtures/
```

## What is covered

The suite targets the pure-logic modules in `src/` directly, plus the Flask
application through the test client. Coverage is intentionally focused on the
behaviour described in the project requirements:

- **`DatasetValidator`** (`src/dataset/validator.py`) — blur detection
  (`is_blurry` on the `sharp` vs `blurry` fixtures) and face presence, asserting
  the `REASON_OK`, `REASON_NO_FACE`, and `REASON_BLURRY` outcomes from
  `validate()`.
- **`AttendanceLogger`** (`src/attendance/logger.py`) — duplicate prevention and
  the cooldown window (a re-mark within `attendance.cooldown_seconds`, default
  300, is rejected), plus the **Late** rule (a check-in more than
  `attendance.late_threshold_minutes`, default 15, after the session start is
  marked `Late`, otherwise `Present`).
- **`ReportExporter`** (`src/attendance/reporter.py`) — that per-session CSVs
  carry exactly the configured columns (`reports.session_columns`) and that
  dates/times are formatted correctly; the summary export columns are likewise
  validated.
- **Config loader** (`src/utils/config.py`) — missing-key handling
  (`ConfigKeyError` raised when no default is supplied) and type coercion via
  the typed getters (`get_int`, `get_float`, `get_bool`, `get_str`,
  `get_list`), including `ConfigTypeError` on bad coercion.

In addition, the suite exercises the rest of the pipeline:

- **`FaceDetector`** (`src/core/detector.py`) — `detect` returns a bounding box
  for the face fixture and an empty list for the no-face fixture.
- **`FaceRecogniser`** (`src/core/recogniser.py`) — `train` then
  `predict_identity` returns the correct subject label, at or above
  `recognition.confidence_threshold` (default 0.75), for each held-out probe.
- **`StudentRepository`** (`src/dataset/students.py`) — add / get / exists /
  duplicate-guard / remove / count against a temporary JSON store.
- **`ModelStore`** (`src/core/model_store.py`) — versioned model paths and the
  `model_info.json` manifest.
- **`SessionManager`** / **`AttendanceSession`** (`src/attendance/session.py`)
  — start / mark / end and frame processing.
- **Flask API and UI** — the `/api/v1` JSON endpoints and the server-rendered UI
  routes are driven through the Flask test client (no running server required).

`tests/synthetic.py` and the committed fixtures support both the unit suite and
[`scripts/verify.py`](scripts/verify.py).

## Coverage target

The target is **≥ 80% line coverage on `src/`**, enforced via
`pytest --cov=src`, before any build phase is marked complete.

Two areas are deliberately excluded from unit coverage because they cannot be
exercised deterministically in CI:

- The **webcam capture loop** (`DatasetCapture.capture_from_camera` and the live
  attendance read loop) — the testable core, `process_frame`, is covered; the
  camera I/O loop is not.
- The **optional `dlib` branches** (`recognition.backend: dlib` 128-d embeddings
  and the dlib HOG/CNN detector) — `face_recognition`/`dlib` is an optional,
  commented dependency, so those branches are skipped rather than failed when
  the library is absent.

## How to run

The repository provides a `make test` target. The canonical invocations are:

```bash
# Full suite with coverage (the make target)
make test

# Equivalent direct invocation
pytest tests/ -v --cov=src

# Run a single test
pytest tests/test_validator.py::test_blurry_face_is_rejected
```

Use a virtual environment with the pinned dependencies installed first:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`opencv-contrib-python` is required (it provides `cv2.face` for the LBPH
recogniser). The optional `face_recognition`/`dlib` stack is not needed to run
the suite.

## Fixtures

Synthetic fixtures are generated by [`tests/synthetic.py`](tests/synthetic.py)
and committed as PNGs under `tests/fixtures/` so the suite is self-contained:

```
tests/fixtures/
├── face_sample.png        # sharp, Haar-detectable face
├── blurry_face.png        # detectable but fails the blur gate
├── no_face.png            # gradient, no detectable face
├── sharp.png              # high Laplacian variance (not blurry)
├── blurry.png             # low Laplacian variance (blurry)
├── probe_alice.png        # held-out recognition probe (alice)
├── probe_bob.png          # held-out recognition probe (bob)
└── subjects/
    ├── alice/alice_01..06.png   # 6 enrolment samples
    └── bob/bob_01..06.png       # 6 enrolment samples
```

Shared pytest fixtures (temporary directories, a configured app/test client,
sample student records, and loaders for the images above) are provided by
`tests/conftest.py`. Tests consume these fixtures rather than reading files by
hand-built paths.

## The `verify.py` self-check

[`scripts/verify.py`](scripts/verify.py) is a standalone self-verification tool,
separate from pytest, intended to be run after every build phase. It runs an
ordered battery of checks and prints a **PASS / FAIL / SKIP** report:

```bash
python scripts/verify.py            # full report
python scripts/verify.py --quiet    # only the summary line
```

It asserts, in order:

1. **Core files & folders exist** — the foundation and vision-pipeline files,
   plus the data/attendance folders and the core fixtures (FAIL if missing).
2. **Later-phase files present** — attendance, API, UI, `main.py`, `Makefile`,
   and the documentation files; reported as **SKIP** until those phases are
   built.
3. **Config load + coercion + missing-key** — `get_config(reload=True)` loads,
   typed getters coerce correctly, defaults work, and an undefaulted missing key
   raises `ConfigKeyError`.
4. **All modules import** — every `src` module imports cleanly; a not-yet-built
   module SKIPs, an import error FAILs.
5. **Face detection returns a bounding box** — a box on `face_sample`, no false
   positive on `no_face`.
6. **Recognition returns correct labels** — train on the subject fixtures, then
   each held-out probe predicts its correct label at or above the threshold.
7. **Dataset validator paths** — `REASON_OK` / `REASON_NO_FACE` /
   `REASON_BLURRY` and `is_blurry` on the sharp/blurry fixtures.
8. **Dataset capture normalisation** — `process_frame` yields a
   `face_size`×`face_size` face and rejects the no-face image.
9. **Student repository CRUD** — add / exists / duplicate-guard / remove against
   a temporary store.
10. **Attendance duplicate/cooldown logic** — first on-time mark is `Present`, a
    re-mark within cooldown is rejected, and a mark past the late threshold is
    `Late` (SKIP until the attendance logger exists).
11. **CSV report schema** — an exported session CSV header equals the configured
    `reports.session_columns`, one row per student, and only allowed statuses
    (SKIP until the reporter exists).

A check that depends on a component built in a later phase reports **SKIP**
rather than FAIL, so the tool is meaningful after every phase: only genuinely
broken things fail. The process exits non-zero if any check FAILs. The **final
run, after all phases are complete, must be all-PASS** (zero FAIL, zero SKIP).

## CI notes

The suite is designed to run on a headless CI runner:

- Install `opencv-contrib-python` (required for `cv2.face`); no system GUI,
  display server, or webcam is needed — nothing opens a window.
- The optional `face_recognition`/`dlib` stack is not installed; the dlib code
  paths are skipped, not failed.
- All randomness is explicitly seeded in `tests/synthetic.py`, and fixtures are
  committed, so runs are deterministic and reproducible across machines.
- Recommended gate: `pytest tests/ -v --cov=src` (≥ 80%) followed by
  `python scripts/verify.py --quiet`, treating a non-zero exit from either as a
  build failure.

See also: [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[SECURITY.md](SECURITY.md).
