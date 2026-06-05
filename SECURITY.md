# Security Policy

FaceAttend is an AI-based attendance system that captures, stores, and processes
**facial biometric data**. This document describes how that data is handled, what
is excluded from version control, the consent obligations placed on operators, and
the security caveats that must be addressed before any real-world deployment.

> This project is built for academic and laboratory demonstration. It is **not**
> production-hardened. Read the [Access Control](#access-control) section before
> exposing it to any network or using it with real students.

---

## Biometric Data Policy

FaceAttend generates and stores several categories of **personal and biometric
data**. Under most data-protection regimes (e.g. GDPR Art. 9, BIPA), facial
images and the templates derived from them are *special-category* / *sensitive*
data and must be treated accordingly.

The following artifacts are considered personal/biometric data:

| Artifact | Path | Why it is sensitive |
| --- | --- | --- |
| Captured face images | `data/raw_faces/<student_id>/*.png` | Raw 200×200 grayscale photographs of identifiable individuals. |
| Trained recognition model | `data/trained_model/face_model_<ts>.yml` + `.labels.json` | An LBPH (or dlib) template derived directly from the face images; reconstructs identity. |
| Model manifest | `data/trained_model/model_info.json` | Lists subject label names and sample counts. |
| Enrolment metadata | `data/students.json` | Names, roll numbers, departments, optional emails. |
| Attendance records | `attendance/<YYYY-MM-DD>/<session_id>.csv`, `attendance/summary_<YYYY-MM>.csv` | Links identified individuals to times and locations. |
| Unknown sightings | `data/reports/unknowns.csv` | Snapshots/observations of unidentified individuals. |

All of these are produced at runtime and live on the **local filesystem only**.
The paths above are configured in [`config.yaml`](config.yaml) under `paths:` and
read through `src/utils/config.py`; they are never hardcoded.

---

## What Is Never Committed

None of the biometric or generated data may enter version control. This is
enforced by [`.gitignore`](.gitignore), which excludes:

```gitignore
# --- Biometric & generated data (NEVER COMMIT) ---
data/raw_faces/
data/trained_model/
data/reports/
data/students.json
data/*.log
attendance/
```

Only **code, configuration, test fixtures, and documentation** belong in the
repository. The test fixtures under `tests/fixtures/` are synthetic (no real
faces) and are explicitly re-included via the `!tests/fixtures/` rule.

Before committing, verify that no sensitive files are staged:

```bash
git status --porcelain
git ls-files | grep -E '^(data/|attendance/)' || echo "clean: no data tracked"
```

If you ever discover that biometric data was committed, treat it as a breach:
rotate/remove the data, rewrite history (`git filter-repo`), and notify affected
subjects per your local policy.

---

## Consent Notice

Operators **must obtain informed consent from each student before enrolment**.
Capturing a face via `python -m scripts.capture <student_id>` without consent is
not permitted. Consent should be freely given, specific, and revocable.

Suggested consent wording (adapt to your institution's policy and local law):

> **FaceAttend — Biometric Data Consent**
>
> I consent to FaceAttend capturing photographs of my face and creating a facial
> recognition template for the sole purpose of recording my attendance in
> *[course / lab name]*.
>
> I understand that:
> - My face images and recognition template are stored locally and are not shared
>   with third parties.
> - The data is used only to mark my attendance.
> - I may withdraw consent at any time and request deletion of my data.
>
> Name: ____________________  Roll No: ____________  Date: __________  Signature: __________

Keep signed consent records separately from the system and retain them for at
least as long as the biometric data is retained.

---

## Data Storage & Retention

- **Storage location.** All data is stored unencrypted on the local filesystem in
  the directories listed under `paths:` in [`config.yaml`](config.yaml). There is
  no built-in database server or cloud component.
- **Encryption at rest (recommended).** Because face images and models are
  sensitive, store the project on an encrypted volume (e.g. FileVault, LUKS,
  BitLocker) or a dedicated encrypted container. FaceAttend does not encrypt these
  files itself.
- **Retention & deletion policy (recommended).** Define and document how long
  enrolment data and attendance records are kept, and delete them once they are no
  longer needed (for example, at the end of a term). Biometric data should be kept
  to the minimum period necessary.
- **Deleting a single student.** Removing a student requires deleting both their
  metadata and their captured images:
  1. Remove the metadata record via `StudentRepository.remove(<student_id>)`
     (`src/dataset/students.py`), or call `DELETE /api/v1/students/<id>`.
  2. Delete their face directory: `data/raw_faces/<student_id>/`.
  3. Re-run `python -m scripts.train` so the model no longer contains that subject.

  ```bash
  # Example: fully purge a student's biometric data
  rm -rf data/raw_faces/<student_id>/
  curl -X DELETE http://127.0.0.1:5000/api/v1/students/<student_id>
  python -m scripts.train   # retrain so the model drops the removed subject
  ```

  Note: existing attendance CSVs under `attendance/` already contain that
  student's historical records; delete or redact them separately if required by
  your retention policy.

---

## Access Control

> **Critical:** the web UI ships with **demo authentication only.** It accepts
> **any non-empty email and password** on `/login` and stores a server-side
> session. This is **not** real authentication and provides **no** protection of
> the biometric data behind it.

Before any real deployment you **must**:

- Replace the demo login (`src/ui/views.py`) with a real authentication system
  (proper credential storage, password hashing, account management, and
  authorization checks on every route and `/api/v1` endpoint).
- Serve the application over **HTTPS** behind a reverse proxy; never expose the
  built-in Flask development server (`python main.py`, default
  `http://127.0.0.1:5000`) directly to a network.
- Set a strong Flask session signing key via the **`FACEATTEND_SECRET_KEY`**
  environment variable. The default in [`config.yaml`](config.yaml)
  (`secret_key: "dev-only-change-me"`) is for development only and must never be
  used in production.

  ```bash
  export FACEATTEND_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
  python main.py
  ```

- Run with `app.debug: false` (the default) — never enable Flask debug mode on a
  reachable host.

Note that the API report-download endpoint
(`GET /api/v1/reports/session/<date>/<session_id>`) is path-traversal guarded,
but this does not substitute for authentication.

---

## Unknown-Face Handling

When a detected face is below the acceptance threshold
(`recognition.confidence_threshold`, default `0.75`), it is labelled `UNKNOWN`
and recorded to `data/reports/unknowns.csv` with the columns
`Timestamp, Session_ID, Confidence, Snapshot`. These rows may reference images of
**unidentified individuals who have not consented** to processing. Treat the
unknowns log as sensitive: keep it out of version control (it lives under the
git-ignored `data/reports/`), restrict access, and purge it in line with your
retention policy.

---

## Responsible Use

- **Context.** FaceAttend is intended for academic / laboratory attendance
  demonstrations, not for surveillance or unsupervised production use.
- **Lawful basis.** Ensure you have a lawful basis (typically explicit, informed
  consent — see [Consent Notice](#consent-notice)) before collecting any
  biometric data, and comply with applicable laws (GDPR, BIPA, and local
  regulations).
- **Data minimisation.** Capture only what is needed. The number of images per
  student (`dataset.images_per_student`) and which fields are collected
  (`id, name, roll_no, department`, with `email` and `year` optional) should be
  kept to the minimum required to operate the system.
- **Transparency.** Tell subjects what is collected, why, where it is stored, and
  how to request deletion.

---

## Reporting a Vulnerability

If you discover a security or privacy issue in FaceAttend, please report it
privately rather than opening a public issue.

- **Contact:** `<security-contact@example.com>` *(placeholder — replace with the
  maintainer's address for your deployment).*

Please include a description of the issue, steps to reproduce, and the potential
impact. Do **not** include real biometric data or student records in your report.

---

See also: [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) ·
[TESTING.md](TESTING.md) · [docs/api-reference.md](docs/api-reference.md)
