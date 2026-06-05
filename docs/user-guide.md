# FaceAttend — User Guide

A friendly, step-by-step guide for **lab demonstrators / faculty** (who enrol
students, run sessions, and export reports) and **students** (who get registered
and recognised). No prior knowledge of the codebase is assumed.

Looking for the technical contract instead? See the
[API Reference](api-reference.md) and the
[Architecture overview](../ARCHITECTURE.md).

---

## Before You Start

### 1. Install the application

You need **Python 3.11+** (the project is developed on 3.12) and a webcam for
enrolment and live sessions. From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

This installs OpenCV (`opencv-contrib-python`, which provides the LBPH face
recogniser), NumPy, Flask, and PyYAML. The optional deep-learning backend
(`face_recognition` / dlib) is left commented out in `requirements.txt`; you do
**not** need it for the default setup.

### 2. Run the web app

```bash
python main.py
```

Then open **http://127.0.0.1:5000** in your browser. The host, port, and debug
flag all come from `config.yaml` under `app.*` — edit that file if you need to
change them rather than hardcoding anything.

### 3. Log in

The first screen is **`/login`**. Enter an email and a password and choose your
role, then continue.

> **Demo authentication only.** The login screen accepts **any** non-empty email
> and password — it exists so the demo has a session and a display name. It is
> **not** real authentication and must not be used to protect real data. See
> [SECURITY.md](../SECURITY.md) for the data-handling policy.

Once logged in you land on the **Dashboard** (`/` or `/dashboard`), with top
navigation to Dashboard, Register, Attendance, Reports, and Settings.

---

## Part A — Enrolling a Student

Enrolment has three steps: **register the record**, **capture faces**, then
**train the recogniser**. All three must be done before a student can be marked
present in a live session.

### Step 1 — Register on the `/register` screen

1. From the top navigation, open **Register**.
2. Fill in the student details:
   - **Student ID** (used as both the record id and the roll number, and as the
     folder name where faces are stored)
   - **Name**
   - **Department** (Computer Science, Engineering, Arts & Humanities, Business)
   - **Email** (optional)
   - **Year** (First through Fourth Year, or Post Graduate — optional)
3. Click submit. The student is written to **`data/students.json`**.
4. On success you are returned to the Dashboard with a confirmation that also
   reminds you of the exact capture command, for example:

   ```
   Registered Ada Lovelace (CS-2026-001). Capture faces with: python -m scripts.capture CS-2026-001
   ```

If the **Student ID is missing or already registered**, the form shows an error
and the record is not created — fix the field and submit again.

### Step 2 — Capture faces with the webcam

Run the capture tool from a terminal (with the virtual environment active),
passing the **same student id** you just registered:

```bash
python -m scripts.capture CS-2026-001
```

What happens:

- The tool opens your webcam and captures up to the configured number of faces
  (default **30**, from `dataset.images_per_student`). Look at the camera; it
  prints live progress like `captured 12/30`.
- Each accepted face is auto-cropped, converted to grayscale, resized, and saved
  to **`data/raw_faces/CS-2026-001/`** as `.png` files.
- **Blurry frames and frames with no detectable face are skipped** automatically,
  so the count only advances on good frames.
- Press **Ctrl+C** at any time to stop early.

Useful options:

| Option | Meaning | Default |
| --- | --- | --- |
| `--count N` | Capture exactly `N` faces | `dataset.images_per_student` (30) |
| `--camera 0` | Choose the webcam device index | `0` |
| `--config PATH` | Use an alternate `config.yaml` | shared default |

> If you run capture for an id that is **not** registered, the tool warns you and
> captures anyway. Registering first (Step 1) keeps the metadata and the face
> folder in sync.

When it finishes, it tells you how many faces were saved and where, and reminds
you to run training next. If fewer than requested were captured, that simply
means some frames were rejected as blurry or face-less — re-run capture to top up.

### Step 3 — Train the recogniser

Training builds (or rebuilds) the model from **every** student folder under
`data/raw_faces/`. Do this after enrolling new students.

**Option A — command line:**

```bash
python -m scripts.train
```

Add `--raw-dir DIR` to train from an alternate enrolment directory. On success it
prints a summary:

```
Training complete.
  Backend          : lbph
  Subjects         : 3
  Samples          : 87
  Training accuracy: 100.00%
  Model file       : face_model_20260605_141200.yml
  Created at       : 2026-06-05T14:12:00
```

**Option B — from the app / API:** send a `POST` to
[`/api/v1/training/run`](api-reference.md). It returns the same manifest, or a
`400` if there is no enrolment data yet.

Either way, training writes a **versioned model** to
`data/trained_model/face_model_<timestamp>.yml` (with a `.labels.json` sidecar)
plus a **`model_info.json`** manifest recording the backend, number of subjects
and samples, image size, training accuracy, and the label names. The current
manifest is also visible on the **Settings** screen.

> **Retrain whenever you enrol someone new.** A model only recognises the
> students whose faces were present at training time.

---

## Part B — Running a Live Attendance Session

### Step 1 — Open the Attendance screen

From the navigation, open **Attendance** (`/attendance`). If no model has been
trained yet, the screen tells you so — see [Troubleshooting](#troubleshooting).

### Step 2 — Start the session

Click **Start** to begin a session (this `POST`s to `/attendance/start`). Only
**one** session can be active at a time; if one is already running you will be
told. While a session is live, the screen shows the session name, when it
started, the present/absent counts, and a running list of check-ins with their
times.

### Step 3 — Understand the statuses

As students are recognised they are marked with one of three statuses:

| Status | Meaning |
| --- | --- |
| **Present** | Checked in on time (at or before the late cut-off). |
| **Late** | Checked in **more than** `attendance.late_threshold_minutes` (default **15**) after the session start time. |
| **Absent** | Enrolled but never checked in during the session. |

A face is only marked when the recogniser's **confidence is at or above
`recognition.confidence_threshold`** (normalised 0..1, default **0.75**). Below
that threshold the face is treated as **UNKNOWN**.

### Step 4 — Cooldown (no double-marking)

Once a student is marked, any re-detection of the **same** student within
`attendance.cooldown_seconds` (default **300** seconds = 5 minutes) is **ignored**.
This anti-duplicate guard means a student can stand in front of the camera
without being recorded over and over.

### Step 5 — Unknown faces

Faces that are detected but not recognised above the confidence threshold are
labelled **UNKNOWN** and logged to **`data/reports/unknowns.csv`** with a
timestamp, the session id, the confidence, and a snapshot reference. They do not
count toward attendance. Frequent unknowns usually mean the person is not enrolled
or the model needs retraining.

### Step 6 — End the session and export

Click **End** (this `POST`s to `/attendance/end`). FaceAttend then:

1. Closes the active session.
2. **Exports the per-session CSV automatically** to
   `attendance/<YYYY-MM-DD>/<session_id>.csv`.
3. Sends you to the **Reports** screen with a confirmation of where the file was
   written.

If you click End with no active session, you are told there is nothing to end.

---

## Part C — Viewing & Exporting Reports

### The Reports screen

Open **Reports** (`/reports`) to review attendance. It shows the rows from the
most recently exported session — student name, roll number, department, date,
check-in time, and status — alongside a per-day attendance chart for the last
several days.

### Where session CSVs live

Every ended session is saved as its own CSV at:

```
attendance/<YYYY-MM-DD>/<session_id>.csv
```

with these columns:

| Column | Description |
| --- | --- |
| `Student_ID` | The enrolled student id |
| `Name` | Display name |
| `Roll_No` | Roll number |
| `Department` | Department |
| `Time_In` | Check-in time (blank for absentees) |
| `Status` | Present / Late / Absent |

You can also fetch any session CSV directly from the API:
[`GET /api/v1/reports/session/<date>/<session_id>`](api-reference.md).

### Export the monthly summary

The **Reports** screen offers a one-click summary export, which downloads the
monthly aggregate file:

```
attendance/summary_<YYYY-MM>.csv
```

This is the same as calling
[`GET /api/v1/reports/summary?month=YYYY-MM`](api-reference.md). Its columns are:

| Column | Description |
| --- | --- |
| `Student_ID` | The enrolled student id |
| `Name` | Display name |
| `Roll_No` | Roll number |
| `Department` | Department |
| `Sessions_Present` | Number of sessions marked Present |
| `Sessions_Late` | Number of sessions marked Late |
| `Sessions_Absent` | Number of sessions marked Absent |
| `Total_Sessions` | Total sessions counted |
| `Attendance_Rate` | Present-or-late share of total sessions |

---

## Troubleshooting

### "No trained model" message on the Attendance screen

The recogniser cannot run until a model exists. Enrol at least one student
(**Part A**), then train:

```bash
python -m scripts.train
```

or `POST /api/v1/training/run`. Reload the Attendance screen and the message
clears. You can confirm a model is present on the **Settings** screen, which
shows the current `model_info.json` manifest.

### The camera won't open

- Make sure no other application (video call, another capture process) is using
  the webcam, then try again.
- If you have more than one camera, pass an explicit device index:

  ```bash
  python -m scripts.capture CS-2026-001 --camera 1
  ```

- On macOS, the terminal/Python may need camera permission under
  **System Settings → Privacy & Security → Camera**.

### Capture keeps skipping frames ("blurry / no-face frames were skipped")

This is expected — capture only saves clear frames that contain a detectable
face. If progress is slow:

- Improve lighting and face the camera directly.
- Hold still so frames are not motion-blurred (the blur cut-off is
  `dataset.blur_threshold`, default Laplacian variance **100.0**).
- Re-run capture to top up to the requested count.

### A student is recognised as UNKNOWN, or not marked at all

- Confirm the student was **trained**, not just registered (rerun
  `python -m scripts.train` after enrolling).
- Recognition only accepts matches at or above the confidence threshold
  (`recognition.confidence_threshold`, default **0.75**). Better lighting and a
  clear, front-facing view raise confidence. Capturing more enrolment faces and
  retraining also helps.
- Remember the **cooldown**: once marked, a student is intentionally not
  re-marked for `attendance.cooldown_seconds` (default 300s).

### Where do I change thresholds and defaults?

All tunable values — image count, blur threshold, confidence threshold, late
threshold, cooldown, paths, host/port — live in **`config.yaml`** at the repo
root. Edit that single file; nothing is hardcoded in the source.
