# FaceAttend

> An AI-based attendance system that enrols students from a webcam, trains a face recogniser, and marks attendance live — with CSV reporting and a Flask web UI.

**Stack:** Python 3.11+ (developed on 3.12) · OpenCV (`opencv-contrib-python`) · NumPy · Flask · PyYAML · optional `face_recognition` (dlib)

---

## Features

- **Face Dataset Generation** — Capture face images per student straight from the webcam. Frames are face-detected, auto-cropped, and saved as `200×200` grayscale PNGs under `data/raw_faces/<student_id>/`, with blurry or face-less frames rejected automatically.
- **Neural-Network Training** — Trains an OpenCV **LBPH** recogniser as the offline, GPU-free baseline, with an **optional dlib 128-d embedding** backend. Produces a versioned model plus a `model_info.json` manifest recording subjects, samples, accuracy, and timestamp.
- **Real-Time Attendance Marking** — Annotates a live feed with names and a normalised `0..1` confidence score. Matches at or above the confidence threshold are marked (others labelled `UNKNOWN`), with a per-student cooldown guard preventing duplicate marks and unknown sightings logged to `data/reports/unknowns.csv`.
- **CSV Report Generation** — Writes a per-session report under `attendance/<YYYY-MM-DD>/<session_id>.csv` (Present / Late / Absent) and an aggregated monthly summary at `attendance/summary_<YYYY-MM>.csv`, both downloadable from the web UI.

---

## Project Structure

```
FaceAttend/
├── main.py                 # entry point: builds the Flask app and serves it
├── config.yaml             # single source of truth for all runtime config
├── requirements.txt        # pinned dependencies
├── scripts/                # CLI tools (importable package)
│   ├── capture.py          #   python -m scripts.capture <student_id>
│   ├── train.py            #   python -m scripts.train
│   └── verify.py           #   python scripts/verify.py
├── src/
│   ├── app.py              # create_app() factory + Services container
│   ├── utils/              # config loader, logging, image utilities
│   ├── core/               # FaceDetector, FaceRecogniser, ModelStore
│   ├── dataset/            # DatasetCapture, DatasetValidator, StudentRepository
│   ├── attendance/         # SessionManager, AttendanceLogger, ReportExporter
│   ├── api/                # Flask JSON API blueprint (/api/v1)
│   └── ui/                 # server-rendered UI blueprint + templates
├── tests/                  # pytest suite (synthetic fixtures, no webcam)
├── design/stitch-exports/  # reference UI designs (.html + .png)
├── docs/                   # api-reference.md, user-guide.md
└── data/                   # students.json, raw_faces/, trained_model/, reports/
```

---

## Setup

Requires Python 3.11+ (developed on 3.12).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> **Note:** `opencv-contrib-python` is **required** (not plain `opencv-python`) because the LBPH recogniser lives in the contrib-only `cv2.face` module. The deep-learning path (`face_recognition` / `dlib`) is **optional** and ships commented out in `requirements.txt`; uncomment it only if you want the dlib backend.

---

## Usage

Run the web app (host, port, and debug are read from `config.yaml` under `app.*`):

```bash
python main.py        # serves http://127.0.0.1:5000
```

CLI tools (`scripts/` is an importable package):

```bash
# Enrol a student from the webcam -> data/raw_faces/<student_id>/
python -m scripts.capture <student_id> [--count N] [--camera 0]

# Train the recogniser -> data/trained_model/ + model_info.json
python -m scripts.train [--raw-dir DIR]

# Self-verification PASS/FAIL/SKIP report
python scripts/verify.py [--quiet]

# Run the test suite
make test
```

### Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python -m scripts.capture s001 --count 30   # capture faces for one student
python -m scripts.train                      # train the recogniser
python scripts/verify.py                      # confirm everything is wired up
python main.py                                # open http://127.0.0.1:5000
```

---

## Configuration

All runtime configuration lives in [`config.yaml`](config.yaml) at the repo root and is read through `src/utils/config.py` — there are **no hardcoded constants** in the source. Key sections:

| Section | Controls |
| --- | --- |
| `app` | name, version, secret key, host, port, debug |
| `paths` | data, model, reports, attendance, and log locations |
| `detection` | detection backend (`haar` default / `dlib`) and tuning |
| `dataset` | images per student, `face_size`, blur threshold, capture cadence |
| `recognition` | backend (`lbph` / `dlib`) and `confidence_threshold` (default `0.75`) |
| `attendance` | `late_threshold_minutes` (15), `cooldown_seconds` (300), session start |
| `reports` | CSV column schemas, date/time formats |
| `api` / `ui` | API prefix and UI branding/CDN/annotation colours |

---

## Testing

```bash
make test        # runs: pytest tests/ -v --cov=src
```

Targets **≥ 80 % coverage** on `src`. Fixtures are synthetic, so the suite runs without a webcam. See [TESTING.md](TESTING.md) for the full test strategy and CI notes.

---

## Documentation

| Document | Contents |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System diagram, module responsibilities, data flow |
| [TESTING.md](TESTING.md) | Test strategy, coverage targets, how to run |
| [SECURITY.md](SECURITY.md) | Biometric data handling, `.gitignore` rules, consent |
| [CHANGELOG.md](CHANGELOG.md) | Version history (from v0.1.0) |
| [docs/api-reference.md](docs/api-reference.md) | All `/api/v1` endpoints with request/response schema |
| [docs/user-guide.md](docs/user-guide.md) | Step-by-step guide for demonstrators and students |

---

## Screenshots

The intended UI is specified by the Stitch design exports in [`design/stitch-exports/`](design/stitch-exports/):

| Screen | Reference |
| --- | --- |
| Login | [`login.png`](design/stitch-exports/login.png) |
| Dashboard | [`dashboard.png`](design/stitch-exports/dashboard.png) |
| Student Registration | [`student-registration.png`](design/stitch-exports/student-registration.png) |
| Live Attendance | [`live-attendance.png`](design/stitch-exports/live-attendance.png) |
| Reports | [`reports.png`](design/stitch-exports/reports.png) |

---

## Academic project / responsible use

FaceAttend is an academic project that processes **biometric facial data**. The bundled login is a demo session check (any non-empty email and password) and is **not** production authentication. Before enrolling anyone, obtain consent and review the data-handling policy and `.gitignore` rules in [SECURITY.md](SECURITY.md).
