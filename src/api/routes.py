"""Flask Blueprint exposing the FaceAttend JSON API under ``/api/v1``.

Endpoints cover student enrolment metadata, model training, attendance session
lifecycle, and report generation/download. Handlers translate domain
exceptions into JSON error responses with appropriate HTTP status codes.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Tuple

from flask import Blueprint, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from src.app import services
from src.attendance.session import SessionError
from src.core.recogniser import FaceRecogniserError
from src.dataset.students import StudentError
from src.utils.logger import get_logger
import cv2
import os

logger = get_logger(__name__)

api_bp = Blueprint("api", __name__)

JsonResponse = Tuple[object, int]


@api_bp.errorhandler(HTTPException)
def _handle_http_error(exc: HTTPException):
    """Render any HTTP error raised within the API as JSON."""
    return jsonify({"error": exc.name, "message": exc.description}), exc.code or 500


# -- Health -------------------------------------------------------------------

@api_bp.get("/health")
def health() -> JsonResponse:
    """Return service health and whether a trained model is available."""
    svc = services()
    return jsonify({
        "status": "ok",
        "version": svc.config.get_str("app.version", "0.0.0"),
        "has_model": svc.has_model,
        "students_enrolled": svc.students.count(),
        "session_active": svc.sessions.is_active,
    }), 200


# -- Students -----------------------------------------------------------------

@api_bp.get("/students")
def list_students() -> JsonResponse:
    """List all enrolled students."""
    return jsonify({"students": services().students.all()}), 200


@api_bp.get("/students/<student_id>")
def get_student(student_id: str) -> JsonResponse:
    """Return a single student record, or 404."""
    student = services().students.get(student_id)
    if student is None:
        abort(404, description=f"Student '{student_id}' not found")
    return jsonify(student), 200


@api_bp.post("/students")
def create_student() -> JsonResponse:
    """Create a new student from a JSON body (id, name, roll_no, department)."""
    payload = _json_body()
    svc = services()
    try:
        record = svc.students.add(payload)
    except StudentError as exc:
        abort(400, description=str(exc))
    svc.refresh_roster()
    return jsonify(record), 201


@api_bp.delete("/students/<student_id>")
def delete_student(student_id: str) -> JsonResponse:
    """Delete a student record."""
    svc = services()
    if not svc.students.remove(student_id):
        abort(404, description=f"Student '{student_id}' not found")
    svc.refresh_roster()
    return jsonify({"deleted": student_id}), 200


# -- Training -----------------------------------------------------------------

@api_bp.get("/training")
def training_status() -> JsonResponse:
    """Return the current model manifest, or trained=false if none."""
    manifest = services().model_store.read_manifest()
    if manifest is None:
        return jsonify({"trained": False}), 200
    return jsonify({"trained": True, "manifest": manifest}), 200


@api_bp.post("/training/run")
def run_training_endpoint() -> JsonResponse:
    """Train the recogniser from enrolled faces and reload the model."""
    from scripts.train import train_model, TrainingError

    svc = services()
    try:
        manifest = train_model(svc.config)
    except (TrainingError, FaceRecogniserError) as exc:
        abort(400, description=str(exc))
    svc.reload_model()
    return jsonify({"trained": True, "manifest": manifest}), 200


# -- Sessions -----------------------------------------------------------------

@api_bp.post("/sessions")
def start_session() -> JsonResponse:
    """Start a new attendance session."""
    payload = _json_body()
    svc = services()
    try:
        session = svc.sessions.start_session(name=payload.get("name", ""))
    except SessionError as exc:
        abort(409, description=str(exc))
    return jsonify(_session_payload(svc)), 201


@api_bp.get("/sessions/current")
def current_session() -> JsonResponse:
    """Return the active session and its live counts, or active=false."""
    svc = services()
    if not svc.sessions.is_active:
        return jsonify({"active": False}), 200
    return jsonify(_session_payload(svc)), 200


@api_bp.post("/sessions/current/mark")
def mark_attendance() -> JsonResponse:
    """Manually mark a student present in the active session."""
    payload = _json_body()
    student_id = payload.get("student_id")
    if not student_id:
        abort(400, description="'student_id' is required")
    svc = services()
    try:
        result = svc.sessions.mark(student_id, confidence=payload.get("confidence"))
    except SessionError as exc:
        abort(409, description=str(exc))
    return jsonify({
        "accepted": result.accepted, "status": result.status, "reason": result.reason,
    }), 200


@api_bp.post("/sessions/current/end")
def end_session() -> JsonResponse:
    """End the active session and export its CSV report."""
    svc = services()
    if not svc.sessions.is_active:
        abort(409, description="No active session to end")
    session = svc.sessions.current
    roster = svc.students.all()
    ended = svc.sessions.end_session()
    path = svc.reporter.export_session(
        ended.session_id, ended.attendance.records,
        date=ended.started_at, all_students=roster,
    )
    counts = ended.attendance.counts(total_enrolled=len(roster))
    return jsonify({
        "session_id": ended.session_id, "report": str(path), "counts": counts,
    }), 200


# -- Reports ------------------------------------------------------------------

@api_bp.get("/reports/summary")
def export_summary() -> JsonResponse:
    """Generate and download the monthly summary CSV (``?month=YYYY-MM``)."""
    svc = services()
    month_arg = request.args.get("month")
    month = _parse_month(month_arg) if month_arg else datetime.now()
    path = svc.reporter.export_summary(month=month)
    if not Path(path).exists():
        abort(404, description="Summary report could not be generated")
    return send_file(path, as_attachment=True, download_name=Path(path).name)


@api_bp.get("/reports/session/<date>/<session_id>")
def download_session(date: str, session_id: str) -> JsonResponse:
    """Download a previously exported session CSV by date and id."""
    svc = services()
    attendance_dir = svc.config.get_path("paths.attendance_dir")
    path = (attendance_dir / date / f"{session_id}.csv").resolve()
    # Guard against path traversal: the resolved path must stay within the base.
    if not str(path).startswith(str(attendance_dir.resolve())) or not path.exists():
        abort(404, description="Session report not found")
    return send_file(path, as_attachment=True, download_name=path.name)


# -- Helpers ------------------------------------------------------------------

def _json_body() -> dict:
    """Return the request body as a dict.

    Tolerates absent, malformed, or non-object JSON (e.g. a top-level array or
    string) by returning an empty dict, so handlers never raise ``AttributeError``
    on ``.get(...)``. Validation of required fields happens in the handler.
    """
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


def _session_payload(svc) -> dict:
    """Build the JSON payload describing the active session."""
    session = svc.sessions.current
    roster = svc.students.all()
    counts = session.attendance.counts(total_enrolled=len(roster))
    records = [
        {"student_id": r.student_id, "status": r.status,
         "time_in": r.time_in.isoformat(timespec="seconds")}
        for r in session.attendance.records
    ]
    return {
        "active": True,
        "session_id": session.session_id,
        "name": session.name,
        "started_at": session.started_at.isoformat(timespec="seconds"),
        "counts": counts,
        "records": records,
        "unknowns": session.attendance.unknown_count,
    }


def _parse_month(value: str) -> datetime:
    """Parse a ``YYYY-MM`` month string, aborting with 400 on bad input."""
    try:
        return datetime.strptime(value, "%Y-%m")
    except ValueError:
        abort(400, description=f"Invalid month '{value}', expected YYYY-MM")


# ==========================================
# 📹 NEW FACE CAPTURE API FOR REGISTRATION
# ==========================================

@api_bp.get("/capture")
def capture_student_face():
    """Capture 30 grayscale images of a student's face for training dataset."""
    student_id = request.args.get("student_id", "").strip()
    if not student_id:
        return jsonify({"error": "BadRequest", "message": "Student ID missing hai boss!"}), 400

    svc = services()
    # Path configuration validation
    dataset_dir = svc.config.get_path("paths.dataset_dir") or "./data/dataset"
    student_folder = os.path.join(str(dataset_dir), student_id)
    
    # Folder structural layout hierarchy creation
    if not os.path.exists(student_folder):
        os.makedirs(student_folder)

    # Windows fast streaming configuration capture channel
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        return jsonify({"error": "InternalServerError", "message": "Camera open nahi ho saka, check karein ke kahin aur to use nahi ho raha."}), 500

    # Local Haar Cascade weights verification
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    count = 0
    max_images = svc.config.get_int("dataset.images_per_student", 30)
    
    # 30 Frames face frame analytical execution parsing loop
    while count < max_images:
        ok, frame = camera.read()
        if not ok:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            count += 1
            # Face dimension slicing computation matrix
            face_img = gray[y:y+h, x:x+w]
            face_size = svc.config.get_int("dataset.face_size", 100)
            face_img = cv2.resize(face_img, (face_size, face_size))
            
            # Local disk synchronization image writer
            img_path = os.path.join(student_folder, f"{count}.jpg")
            cv2.imwrite(img_path, face_img)
            break 
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    if count >= max_images:
        return jsonify({"status": "success", "message": f"{max_images} Images dataset folder me generate ho chuki hain!"}), 200
    else:
        return jsonify({"error": "RuntimeError", "message": f"Sirf {count} images capture huin, dobara try karein!"}), 500