# API Reference

The FaceAttend JSON API is exposed by the Flask Blueprint registered in
[`src/api/routes.py`](../src/api/routes.py). It covers student enrolment
metadata, model training, attendance session lifecycle, and report downloads.

## Conventions

| Item | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:5000/api/v1` |
| Prefix | `/api/v1` (configured by `api.prefix` in [`config.yaml`](../config.yaml)) |
| Request body | JSON, `Content-Type: application/json` |
| Response body | JSON, except the two report endpoints which return CSV file downloads |

The host and port come from `app.host` / `app.port` in `config.yaml` (defaults
`127.0.0.1:5000`). Start the server with `python main.py`.

### Error format

Every HTTP error is rendered as JSON with two fields:

```json
{
  "error": "Not Found",
  "message": "Student 'S999' not found"
}
```

`error` is the standard HTTP status name and `message` is a human-readable
description. The status codes used across the API are `200`, `201`, `400`,
`404`, and `409`.

---

## Health

### `GET /api/v1/health`

Return service health and whether a trained model is available.

- Path params: none
- Query params: none
- Request body: none

**Success — `200 OK`**

```json
{
  "status": "ok",
  "version": "0.1.0",
  "has_model": true,
  "students_enrolled": 12,
  "session_active": false
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | string | Always `"ok"` when the service responds |
| `version` | string | `app.version` from `config.yaml` |
| `has_model` | bool | Whether a trained model is loaded |
| `students_enrolled` | int | Number of enrolled students |
| `session_active` | bool | Whether an attendance session is running |

---

## Students

### `GET /api/v1/students`

List all enrolled students.

**Success — `200 OK`**

```json
{
  "students": [
    {
      "id": "S001",
      "name": "Ada Lovelace",
      "roll_no": "CS-01",
      "department": "Computer Science",
      "email": "ada@example.edu",
      "year": "2",
      "capture_date": "2026-06-05"
    }
  ]
}
```

The record fields depend on what was stored at enrolment time (`email` and
`year` are optional).

### `GET /api/v1/students/<student_id>`

Return a single student record.

- Path param: `student_id` — the student identifier.

**Success — `200 OK`** returns the student record object directly:

```json
{
  "id": "S001",
  "name": "Ada Lovelace",
  "roll_no": "CS-01",
  "department": "Computer Science"
}
```

**Errors**

| Status | When |
| --- | --- |
| `404 Not Found` | No student matches `student_id` |

### `POST /api/v1/students`

Create a new student from a JSON body.

**Request body**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `id` | string | yes | Unique student identifier |
| `name` | string | yes | Full name |
| `roll_no` | string | yes | Roll number |
| `department` | string | yes | Department |
| `email` | string | no | Optional contact email |
| `year` | string | no | Optional year/level |

```json
{
  "id": "S002",
  "name": "Grace Hopper",
  "roll_no": "CS-02",
  "department": "Computer Science"
}
```

**Success — `201 Created`** returns the stored record:

```json
{
  "id": "S002",
  "name": "Grace Hopper",
  "roll_no": "CS-02",
  "department": "Computer Science",
  "capture_date": "2026-06-05"
}
```

**Errors**

| Status | When |
| --- | --- |
| `400 Bad Request` | Missing required field or duplicate `id` |

### `DELETE /api/v1/students/<student_id>`

Delete a student record.

- Path param: `student_id` — the student to remove.

**Success — `200 OK`**

```json
{ "deleted": "S002" }
```

**Errors**

| Status | When |
| --- | --- |
| `404 Not Found` | No student matches `student_id` |

---

## Training

### `GET /api/v1/training`

Return the current model manifest, or `trained: false` if no model exists.

**Success — `200 OK` (model present)**

```json
{
  "trained": true,
  "manifest": {
    "version": "0.1.0",
    "backend": "lbph",
    "model_file": "data/trained_model/face_model_20260605_120000.yml",
    "created_at": "2026-06-05T12:00:00",
    "num_subjects": 12,
    "num_samples": 360,
    "image_size": 200,
    "training_accuracy": 0.98,
    "label_names": ["S001", "S002"]
  }
}
```

**Success — `200 OK` (no model present)**

```json
{ "trained": false }
```

### `POST /api/v1/training/run`

Train the recogniser from enrolled faces and reload the model. Takes no request
body.

**Success — `200 OK`** returns `trained: true` and the new manifest (same shape
as `GET /training`):

```json
{
  "trained": true,
  "manifest": {
    "backend": "lbph",
    "num_subjects": 12,
    "num_samples": 360,
    "training_accuracy": 0.98
  }
}
```

**Errors**

| Status | When |
| --- | --- |
| `400 Bad Request` | No enrolment data available, or training failed |

---

## Sessions

### `POST /api/v1/sessions`

Start a new attendance session.

**Request body**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `name` | string | no | Optional session label (defaults to empty string) |

```json
{ "name": "Morning Lab" }
```

**Success — `201 Created`** returns the session payload:

```json
{
  "active": true,
  "session_id": "20260605_090000",
  "name": "Morning Lab",
  "started_at": "2026-06-05T09:00:00",
  "counts": { "present": 0, "late": 0, "absent": 12 },
  "records": [],
  "unknowns": 0
}
```

**Errors**

| Status | When |
| --- | --- |
| `409 Conflict` | A session is already active |

### `GET /api/v1/sessions/current`

Return the active session and its live counts.

**Success — `200 OK` (session active)** returns the same session payload shape as
above, including the per-student `records` list:

```json
{
  "active": true,
  "session_id": "20260605_090000",
  "name": "Morning Lab",
  "started_at": "2026-06-05T09:00:00",
  "counts": { "present": 3, "late": 1, "absent": 8 },
  "records": [
    { "student_id": "S001", "status": "Present", "time_in": "2026-06-05T09:02:11" }
  ],
  "unknowns": 2
}
```

**Success — `200 OK` (no session active)**

```json
{ "active": false }
```

### `POST /api/v1/sessions/current/mark`

Manually mark a student present in the active session.

**Request body**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `student_id` | string | yes | Student to mark |
| `confidence` | number | no | Normalised confidence `0..1` |

```json
{ "student_id": "S001", "confidence": 0.9 }
```

**Success — `200 OK`**

```json
{
  "accepted": true,
  "status": "Present",
  "reason": ""
}
```

`status` is one of `Present` / `Late` (Late when the check-in is more than
`attendance.late_threshold_minutes` — default 15 — after the session start). If
the mark is rejected (for example a re-detection within
`attendance.cooldown_seconds`, default 300), `accepted` is `false` and `reason`
explains why.

**Errors**

| Status | When |
| --- | --- |
| `400 Bad Request` | `student_id` is missing |
| `409 Conflict` | No active session, or the mark could not be applied |

### `POST /api/v1/sessions/current/end`

End the active session and export its CSV report. Takes no request body.

**Success — `200 OK`**

```json
{
  "session_id": "20260605_090000",
  "report": "attendance/2026-06-05/20260605_090000.csv",
  "counts": { "present": 3, "late": 1, "absent": 8 }
}
```

`report` is the filesystem path of the exported per-session CSV.

**Errors**

| Status | When |
| --- | --- |
| `409 Conflict` | No active session to end |

---

## Reports

Both report endpoints return a **CSV file download** (`Content-Disposition:
attachment`), not JSON.

### `GET /api/v1/reports/summary`

Generate and download the monthly summary CSV.

- Query param: `month` — optional, format `YYYY-MM`. When omitted, the current
  month is used.

The downloaded file is `summary_<YYYY-MM>.csv` with columns: `Student_ID`,
`Name`, `Roll_No`, `Department`, `Sessions_Present`, `Sessions_Late`,
`Sessions_Absent`, `Total_Sessions`, `Attendance_Rate`.

**Errors**

| Status | When |
| --- | --- |
| `400 Bad Request` | `month` is not in `YYYY-MM` format |
| `404 Not Found` | The summary report could not be generated |

### `GET /api/v1/reports/session/<date>/<session_id>`

Download a previously exported per-session CSV.

- Path param: `date` — session date, format `YYYY-MM-DD`.
- Path param: `session_id` — the session identifier.

The downloaded file is `<session_id>.csv` with columns: `Student_ID`, `Name`,
`Roll_No`, `Department`, `Time_In`, `Status`. The resolved path is guarded
against path traversal and must stay within the configured `attendance` directory.

**Errors**

| Status | When |
| --- | --- |
| `404 Not Found` | The session report does not exist, or the path escapes the attendance directory |

---

## End-to-end examples

All examples assume the server is running at `http://127.0.0.1:5000`.

### 1. Enrol a student

```bash
curl -X POST http://127.0.0.1:5000/api/v1/students \
  -H "Content-Type: application/json" \
  -d '{
    "id": "S001",
    "name": "Ada Lovelace",
    "roll_no": "CS-01",
    "department": "Computer Science"
  }'
```

### 2. Run training

```bash
curl -X POST http://127.0.0.1:5000/api/v1/training/run
```

Inspect the resulting model manifest:

```bash
curl http://127.0.0.1:5000/api/v1/training
```

### 3. Start a session, mark a student, end the session

```bash
# Start
curl -X POST http://127.0.0.1:5000/api/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"name": "Morning Lab"}'

# Mark
curl -X POST http://127.0.0.1:5000/api/v1/sessions/current/mark \
  -H "Content-Type: application/json" \
  -d '{"student_id": "S001", "confidence": 0.9}'

# End (exports the per-session CSV)
curl -X POST http://127.0.0.1:5000/api/v1/sessions/current/end
```

Then download the monthly summary CSV to a file:

```bash
curl -o summary.csv "http://127.0.0.1:5000/api/v1/reports/summary?month=2026-06"
```

---

See also: [user guide](user-guide.md) and the project [README](../README.md).
