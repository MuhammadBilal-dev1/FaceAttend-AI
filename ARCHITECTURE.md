# Architecture

FaceAttend is an AI-based attendance system that enrols students from a webcam,
trains a face-recognition model, marks attendance from a live feed, and exports
CSV reports. This document describes how the pieces fit together: the layered
Flask application, the `Services` container that holds the long-lived backend
objects, the core vision/attendance modules, and the data files they read and
write.

For setup and usage see [README.md](README.md). For configuration keys see
[config.yaml](config.yaml). For the visual design system see [DESIGN.md](DESIGN.md).

## Overview

The system has two entry surfaces that share one backend:

- **Web app** — `python main.py` builds the Flask app via `create_app()` in
  [`src/app.py`](src/app.py) and serves a server-rendered UI plus a JSON API at
  `http://127.0.0.1:5000` (host/port/debug from `config.yaml` `app.*`).
- **CLI tools** — the importable `scripts/` package provides webcam enrolment
  (`python -m scripts.capture`), model training (`python -m scripts.train`), and
  a self-verification report (`python scripts/verify.py`).

Both surfaces drive the same modules under `src/` and read all tunables from a
single source of truth: `config.yaml`, loaded through `src/utils/config.py`. No
thresholds, paths, or dimensions are hardcoded in source.

The backend is layered with strict separation of concerns:

- `src/utils/` — config, logging, image helpers (no domain logic, no UI).
- `src/core/` — face detection and recognition (pure vision logic, no UI).
- `src/dataset/` — capture, validation, and the enrolled-student roster.
- `src/attendance/` — session lifecycle, the marking ledger, and CSV export.
- `src/api/` — Flask JSON API blueprint (`/api/v1`).
- `src/ui/` — Flask server-rendered UI blueprint + Jinja templates.
- `src/app.py` — the application factory and the `Services` container that wires
  everything together.

## System Diagram

```
 ┌────────────────────────────────────────────────────────────────────────────┐
 │                               Browser / Client                              │
 │       Server-rendered Jinja pages   +   JSON over HTTP (fetch / curl)       │
 └───────────────┬──────────────────────────────────────┬──────────────────────┘
                 │ HTML requests                         │ JSON requests
                 ▼                                       ▼
 ┌────────────────────────────────────────────────────────────────────────────┐
 │                   Flask app  —  create_app()  (src/app.py)                  │
 │       template_folder=ui/templates   secret_key=FACEATTEND_SECRET_KEY       │
 │   ┌──────────────────────────────┐     ┌──────────────────────────────┐    │
 │   │   ui_bp  (src/ui/views.py)   │     │  api_bp  (src/api/routes.py)  │    │
 │   │  /login /dashboard /register │     │   prefix /api/v1              │    │
 │   │  /attendance /reports /...   │     │   /health /students /sessions │    │
 │   └──────────────┬───────────────┘     └───────────────┬──────────────┘    │
 │                  │        both reach the backend via    │                   │
 │                  │        services() -> current_app     │                   │
 │                  ▼        .extensions["faceattend"]      ▼                   │
 │   ┌─────────────────────────────────────────────────────────────────────┐  │
 │   │                  Services  (long-lived, per app)                      │ │
 │   │   config · students(StudentRepository) · model_store(ModelStore)     │ │
 │   │   recogniser(FaceRecogniser?) · sessions(SessionManager)             │ │
 │   │   reporter(ReportExporter)                                           │ │
 │   └───────┬───────────────┬───────────────┬───────────────┬─────────────┘  │
 └───────────┼───────────────┼───────────────┼───────────────┼────────────────┘
             ▼               ▼               ▼               ▼
   ┌──────────────┐  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
   │  src/core/   │  │ src/dataset/ │ │src/attendance│ │  src/utils/  │
   │ FaceDetector │  │DatasetCapture│ │SessionManager│ │ Config       │
   │FaceRecogniser│  │  Validator   │ │AttendanceLog.│ │ Logger       │
   │ ModelStore   │  │ StudentRepo  │ │ReportExporter│ │ image_utils  │
   └──────┬───────┘  └──────┬───────┘ └──────┬───────┘ └──────────────┘
          │                 │                │
          ▼                 ▼                ▼
 ┌────────────────────────────────────────────────────────────────────────────┐
 │                               Data files (disk)                             │
 │  data/students.json             data/raw_faces/<id>/*.png                   │
 │  data/trained_model/face_model_<ts>.yml (+ .labels.json) + model_info.json  │
 │  data/reports/unknowns.csv                                                  │
 │  attendance/<YYYY-MM-DD>/<session_id>.csv  attendance/summary_<YYYY-MM>.csv │
 └────────────────────────────────────────────────────────────────────────────┘
```

The CLI tools bypass Flask and call the same `src/` modules directly:

```
 python -m scripts.capture  ──► src/dataset (DatasetCapture, DatasetValidator, StudentRepository)
 python -m scripts.train    ──► src/core    (FaceRecogniser, ModelStore) + src/dataset roster
 python scripts/verify.py   ──► imports + exercises every package against tests/fixtures
```

## Module Responsibilities

### `src/utils/` — cross-cutting helpers

| File | Responsibility |
| --- | --- |
| `config.py` | `Config` loader for `config.yaml`. Dotted-key access with typed getters (`get_str`, `get_int`, `get_float`, `get_list`) and `ConfigKeyError` / `ConfigTypeError`. Sole source of all runtime constants. |
| `logger.py` | `get_logger()` / logging setup driven by the `logging.*` config (level, format, file/console handlers). |
| `image_utils.py` | Frame helpers: `BoundingBox`, blur/Laplacian variance check, crop, resize, `normalise_face` (crop + grayscale + resize to the configured face size), and `draw_label_box` for annotated overlays. |

### `src/core/` — vision logic

| File | Responsibility |
| --- | --- |
| `detector.py` | `FaceDetector` — `detect()` returns all face boxes, `detect_largest()` the dominant one. Default backend is the OpenCV Haar cascade (`detection.backend: haar`); optional dlib HOG/CNN. |
| `recogniser.py` | `FaceRecogniser` — `train` / `predict` / `predict_identity` / `save` / `load`. Baseline backend is OpenCV LBPH (`recognition.backend: lbph`); optional dlib 128-d embeddings. Maps the raw backend distance to a normalised 0..1 confidence and applies `recognition.confidence_threshold`. |
| `model_store.py` | `ModelStore` — resolves versioned model paths (`face_model_<ts>.yml`) and reads/writes the `model_info.json` manifest; `latest_model_path()` finds the newest trained model. |

### `src/dataset/` — enrolment data

| File | Responsibility |
| --- | --- |
| `capture.py` | `DatasetCapture` — `process_frame` validates and normalises a single frame; `capture_from_camera` drives a webcam to collect N face images into `data/raw_faces/<student_id>/`. |
| `validator.py` | `DatasetValidator` — `is_blurry` (Laplacian variance vs `dataset.blur_threshold`), `has_face`, and `validate` (combined accept/reject decision). |
| `students.py` | `StudentRepository` — CRUD over `data/students.json`: `add` / `get` / `exists` / `remove` / `all` / `count`. |

### `src/attendance/` — session and reporting logic

| File | Responsibility |
| --- | --- |
| `session.py` | `SessionManager` owns the single active `AttendanceSession`. `start_session` / `end_session` manage lifecycle; `process_frame` runs the live detect→recognise→mark pipeline and returns `Detection` records; `annotate` draws labelled boxes; `mark` allows a manual override. |
| `logger.py` | `AttendanceLogger` — the per-session ledger. `mark` applies the anti-duplicate cooldown and Present/Late classification (returning a `MarkResult`); `log_unknown` records unknown sightings; `counts` summarises the session. Holds `AttendanceRecord` rows. |
| `reporter.py` | `ReportExporter` — `export_session` writes `attendance/<date>/<session_id>.csv`; `export_summary` writes `attendance/summary_<YYYY-MM>.csv`. Column schemas come from `reports.*`. |

### `src/api/` and `src/ui/` — Flask blueprints

| File | Responsibility |
| --- | --- |
| `api/routes.py` | Blueprint `api` (prefix `/api/v1`): JSON endpoints for health, students, training, sessions, marking, and report downloads. Reaches the backend via `services()`. Report-download routes are path-traversal guarded. |
| `ui/views.py` | Blueprint `ui`: server-rendered pages (`/login`, `/dashboard`, `/register`, `/attendance`, `/reports`, `/settings`). Demo session auth (any non-empty email + password) — **not** production authentication. |
| `ui/templates/*.html` | Jinja templates extending `base.html`, matching the Stitch exports in `design/stitch-exports/`. |

### Entry points and tooling

| File | Responsibility |
| --- | --- |
| `src/app.py` | `create_app()` application factory; `Services` container of long-lived backend objects; `services()` accessor bound to `current_app`. |
| `main.py` | Process entry point — builds the app and runs it with host/port/debug from `app.*`. |
| `scripts/capture.py` | CLI webcam enrolment → `data/raw_faces/<id>/`. |
| `scripts/train.py` | CLI training runner → `data/trained_model/` + `model_info.json`. |
| `scripts/verify.py` | Self-verification PASS / FAIL / SKIP report across imports, fixtures, and output schemas. |

## Data Flow

### 1. Enrolment (capture → validate → store)

1. The operator runs `python -m scripts.capture <student_id> [--count N] [--camera 0]`,
   or submits the `/register` UI form.
2. `DatasetCapture` reads frames from the webcam, skipping `dataset.warmup_frames`
   while the camera auto-exposes.
3. For each candidate frame, `FaceDetector` locates the face and `DatasetValidator`
   rejects it if no face is present or if it is blurry (Laplacian variance below
   `dataset.blur_threshold`).
4. `normalise_face` crops, grayscales, and resizes the accepted face to
   `dataset.face_size` (200×200), saving one image every
   `dataset.capture_interval_frames` until `dataset.images_per_student` is reached.
5. Faces are written to `data/raw_faces/<student_id>/*.png`; `StudentRepository`
   records the student's metadata (id, name, roll_no, department, optional email/year,
   capture_date) in `data/students.json`.

### 2. Training (load raw faces → train LBPH → model + manifest)

1. The operator runs `python -m scripts.train [--raw-dir DIR]`, or POSTs to
   `/api/v1/training/run`.
2. The trainer walks `data/raw_faces/`, loading each subject's images and assigning
   an integer class label, while building a label → student-id map.
3. `FaceRecogniser.train` fits the configured backend — the LBPH baseline by default
   (`recognition.backend: lbph`) with the `lbph_radius` / `lbph_neighbors` /
   `lbph_grid_x` / `lbph_grid_y` parameters.
4. `FaceRecogniser.save` writes the model to a versioned path
   `data/trained_model/face_model_<ts>.yml` plus a `face_model_<ts>.labels.json`
   sidecar holding the backend name and label map.
5. `ModelStore` writes `data/trained_model/model_info.json` — the manifest with
   version, backend, model_file, created_at, num_subjects, num_samples, image_size,
   training_accuracy, and label_names.
6. In the web app, `Services.reload_model()` then loads the newest model so live
   sessions can use it immediately.

### 3. Recognition and marking (frame → detect → normalise → recognise → mark)

1. A session must be active. `SessionManager.process_frame` raises `SessionError`
   if no session is open **or** no trained model is loaded — callers route the user
   to training (graceful degradation).
2. `FaceDetector.detect` returns every face box in the BGR frame.
3. Each box is passed through `normalise_face` to produce a grayscale,
   correctly-sized face.
4. `FaceRecogniser.predict_identity` maps the face to a class label and a normalised
   0..1 confidence. If the label is unknown **or** confidence is below
   `recognition.confidence_threshold` (default 0.75), it returns `None`.
5. For an unknown face, `AttendanceLogger.log_unknown` appends a row to
   `data/reports/unknowns.csv` (Timestamp, Session_ID, Confidence, Snapshot) and the
   `Detection` is flagged `is_unknown`.
6. For a recognised student, `AttendanceLogger.mark` applies the anti-duplicate guard
   — a re-detection within `attendance.cooldown_seconds` (default 300) is ignored —
   and classifies status as **Late** if check-in is more than
   `attendance.late_threshold_minutes` (default 15) after the session start,
   otherwise **Present**. It returns a `MarkResult` (`accepted`, `status`, `reason`).
7. `SessionManager.annotate` draws labelled boxes coloured per status using the
   `ui.annotation.*` BGR triples (present / late / unknown), with unknown faces
   labelled `UNKNOWN`.

### 4. Reporting (records → ReportExporter → CSV)

1. On session end (`/api/v1/sessions/current/end` or the `/attendance/end` UI action),
   `ReportExporter.export_session` writes the per-session CSV to
   `attendance/<YYYY-MM-DD>/<session_id>.csv` with columns
   Student_ID, Name, Roll_No, Department, Time_In, Status. Roster students never
   marked are written as **Absent** with the configured time placeholder.
2. `ReportExporter.export_summary` aggregates across a month into
   `attendance/summary_<YYYY-MM>.csv` with columns Student_ID, Name, Roll_No,
   Department, Sessions_Present, Sessions_Late, Sessions_Absent, Total_Sessions,
   Attendance_Rate.
3. The API serves these as file downloads via
   `/api/v1/reports/summary?month=YYYY-MM` and
   `/api/v1/reports/session/<date>/<session_id>`, with path-traversal protection.

## Request Lifecycle

The application factory wires everything once, at startup, so requests never
re-build backend state:

1. `main.py` calls `create_app()` in `src/app.py`.
2. `create_app` loads the shared `Config` (or an injected one), constructs the
   `Flask` app with `template_folder="ui/templates"`, and sets `secret_key` from the
   `FACEATTEND_SECRET_KEY` environment variable (falling back to `app.secret_key`).
3. It instantiates a single `Services` object and stores it under
   `app.extensions["faceattend"]`. `Services.__init__` builds the
   `StudentRepository`, `ModelStore`, `ReportExporter`, and `SessionManager`, then
   calls `reload_model()` to load the latest trained model if one exists.
4. It registers the two blueprints: `api_bp` under `api.prefix` (`/api/v1`) and
   `ui_bp` at the root. Blueprints are imported inside `create_app` to avoid import
   cycles.
5. On each request, a view calls `services()`, which returns
   `current_app.extensions["faceattend"]` — the same long-lived container. The view
   reads or mutates `Services.students`, `Services.sessions`, `Services.recogniser`,
   or `Services.reporter` and renders a template or returns JSON.
6. State-changing operations keep the container coherent: after enrolment changes,
   `Services.refresh_roster()` re-reads the roster into the reporter and (if no
   session is active) the `SessionManager`; after training,
   `Services.reload_model()` swaps in the new recogniser for both `Services` and the
   `SessionManager`.

```
 main.py ─► create_app() ─► Config ─► Flask(secret_key, templates)
                                │
                                ├─► Services(cfg) ──► StudentRepository
                                │                     ModelStore ─► reload_model()
                                │                     ReportExporter
                                │                     SessionManager
                                │   stored at app.extensions["faceattend"]
                                │
                                └─► register_blueprint(api_bp, /api/v1)
                                    register_blueprint(ui_bp,  /)

 request ─► view ─► services() ─► app.extensions["faceattend"] ─► backend objects
```

## Technology Choices

- **OpenCV LBPH as the recognition baseline.** Local Binary Patterns Histograms
  is fast, runs offline with no GPU, and trains well from only a handful of samples
  per subject — ideal for a lab attendance demo on commodity hardware. It requires
  `opencv-contrib-python` for `cv2.face`; the recogniser raises a clear error if the
  plain `opencv-python` wheel is installed instead.
- **Optional dlib 128-d embeddings.** Setting `recognition.backend: dlib` switches
  to `face_recognition` embeddings for higher accuracy when the optional dependency
  is available. The recogniser fails loudly with installation guidance if it is not,
  so the baseline path never silently depends on dlib.
- **Haar cascade detection by default.** Always available with OpenCV and GPU-free,
  with an optional dlib HOG/CNN path for harder conditions.
- **Normalised 0..1 confidence with a single threshold.** Both backends expose a
  comparable confidence so `recognition.confidence_threshold` (default 0.75) governs
  accept-vs-UNKNOWN uniformly, regardless of the underlying distance metric.
- **Config-driven everything.** All thresholds, paths, dimensions, colours, and
  column schemas live in `config.yaml` and are read via typed getters in
  `src/utils/config.py`. No magic numbers in source; behaviour is tuned by editing
  one file.
- **Server-rendered Jinja matching Stitch.** The UI is plain Flask + Jinja templates
  (Tailwind + Material Symbols via CDN) that mirror the Stitch exports in
  `design/stitch-exports/`. This keeps the stack dependency-light, avoids a separate
  build step, and lets the API and UI share the exact same backend objects through
  the `Services` container.

## Directory Layout

```
FaceAttend-AI/
├── main.py                     # entry point: create_app() + app.run()
├── config.yaml                 # single source of truth for all config
├── requirements.txt            # pinned dependencies (opencv-contrib-python, ...)
├── README.md  ARCHITECTURE.md  DESIGN.md  TESTING.md  SECURITY.md
├── design/
│   └── stitch-exports/         # login/dashboard/live-attendance/reports/registration .html + .png
├── scripts/                    # importable CLI package
│   ├── capture.py              # python -m scripts.capture <id>
│   ├── train.py                # python -m scripts.train
│   └── verify.py               # python scripts/verify.py
├── src/
│   ├── app.py                  # create_app() factory + Services container
│   ├── utils/
│   │   ├── config.py           # Config loader (dotted keys, typed getters)
│   │   ├── logger.py           # logging setup
│   │   └── image_utils.py      # blur/crop/resize/normalise_face/draw_label_box
│   ├── core/
│   │   ├── detector.py         # FaceDetector (Haar default, optional dlib)
│   │   ├── recogniser.py       # FaceRecogniser (LBPH baseline, optional dlib)
│   │   └── model_store.py      # ModelStore (versioned paths + manifest)
│   ├── dataset/
│   │   ├── capture.py          # DatasetCapture
│   │   ├── validator.py        # DatasetValidator
│   │   └── students.py         # StudentRepository
│   ├── attendance/
│   │   ├── session.py          # SessionManager + AttendanceSession + Detection
│   │   ├── logger.py           # AttendanceLogger (mark/log_unknown/counts)
│   │   └── reporter.py         # ReportExporter (session + summary CSV)
│   ├── api/
│   │   └── routes.py           # Flask Blueprint 'api' (prefix /api/v1)
│   └── ui/
│       ├── views.py            # Flask Blueprint 'ui'
│       ├── templates/          # base.html + per-screen templates
│       └── static/
├── tests/
│   └── fixtures/               # synthetic faces/subjects (no live webcam)
├── data/                       # runtime artefacts (gitignored — see SECURITY.md)
│   ├── students.json
│   ├── raw_faces/<student_id>/*.png
│   ├── trained_model/face_model_<ts>.yml (+ .labels.json) + model_info.json
│   └── reports/unknowns.csv
└── attendance/
    ├── <YYYY-MM-DD>/<session_id>.csv
    └── summary_<YYYY-MM>.csv
```
