"""Flask Blueprint exposing the FaceAttend JSON API under ``/api/v1``.

Endpoints cover student enrolment metadata, model training, attendance session
lifecycle, and report generation/download. Handlers translate domain
exceptions into JSON error responses with appropriate HTTP status codes.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from flask import Blueprint, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from src.app import services
from src.attendance.session import SessionError
from src.core.recogniser import FaceRecogniserError
from src.dataset.capture import CaptureError, CaptureResult, DatasetCapture
from src.dataset.students import StudentError
from src.utils.camera import CameraBusyError, CameraOpenError, camera_handle
from src.utils.logger import get_logger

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


@api_bp.get("/capture")
def capture_student_face() -> JsonResponse:
    """Capture face images for one student into the training dataset."""
    student_id = request.args.get("student_id", "").strip()
    if not student_id:
        return jsonify({"error": "BadRequest", "message": "student_id is required"}), 400

    svc = services()
    capture = DatasetCapture(svc.config)
    target = svc.config.get_int("dataset.images_per_student")
    try:
        result = _capture_faces_for_student(svc, capture, student_id, target)
    except CameraBusyError as exc:
        return jsonify({"error": "CameraBusy", "message": str(exc)}), 409
    except CameraOpenError as exc:
        return jsonify({"error": "CameraUnavailable", "message": str(exc)}), 503
    except CaptureError as exc:
        logger.error("Capture failed for student %s: %s", student_id, exc)
        return jsonify({"error": "CaptureError", "message": str(exc)}), 500

    payload = {
        "student_id": result.student_id,
        "target": result.target,
        "captured": result.saved_count,
        "complete": result.complete,
        "directory": str(result.directory),
        "files": [path.name for path in result.saved],
    }
    if not result.complete:
        payload["message"] = (
            f"Only {result.saved_count} of {result.target} valid face images were captured"
        )
        return jsonify(payload), 422
    payload["message"] = f"{result.saved_count} face images captured successfully"
    return jsonify(payload), 200


@api_bp.delete("/students/<student_id>")
def delete_student(student_id: str) -> JsonResponse:
    """Delete a student record."""
    svc = services()
    if not svc.students.remove(student_id):
        abort(404, description=f"Student '{student_id}' not found")
    svc.refresh_roster()
    return jsonify({"deleted": student_id}), 200


def _capture_faces_for_student(
    svc,
    capture: DatasetCapture,
    student_id: str,
    target: int,
) -> CaptureResult:
    """Capture validated face crops for ``student_id`` from the shared camera.

    Args:
        svc: Application services container.
        capture: Dataset capture processor.
        student_id: Student identifier used for the output folder.
        target: Number of valid face crops to save.

    Returns:
        A capture summary with saved file paths.

    Raises:
        CameraBusyError: If another route owns the camera.
        CameraOpenError: If OpenCV cannot open the camera.
        CaptureError: If a frame or file-write operation fails unexpectedly.
    """
    result = CaptureResult(
        student_id=student_id,
        target=target,
        directory=capture.student_dir(student_id),
    )
    max_frames = svc.config.get_int("dataset.capture_max_frames")
    warmup_frames = svc.config.get_int("dataset.warmup_frames")
    lock_timeout = svc.config.get_float("ui.registration_capture.camera_lock_timeout_seconds")

    with camera_handle(svc.config, timeout_seconds=lock_timeout) as camera:
        for _ in range(warmup_frames):
            _read_camera_frame(camera)

        frame_index = 0
        while result.saved_count < target and frame_index < max_frames:
            frame = _read_camera_frame(camera)
            if frame is None:
                logger.warning("Camera read failed during dataset capture for %s", student_id)
                break
            frame_index += 1
            if frame_index % capture.capture_interval != 0:
                continue

            face = capture.process_frame(frame)
            if face is None:
                continue

            path = capture.save_face(student_id, face, result.saved_count)
            result.saved.append(path)

    logger.info("Captured %d/%d faces for student %s", result.saved_count, target, student_id)
    return result


def _read_camera_frame(camera) -> Optional[np.ndarray]:
    """Read one OpenCV frame, returning ``None`` if the stream is exhausted."""
    try:
        ok, frame = camera.read()
    except cv2.error as exc:
        raise CaptureError(f"Could not read from camera: {exc}") from exc
    return frame if ok and isinstance(frame, np.ndarray) else None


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
