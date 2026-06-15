"""UI Blueprint — server-rendered screens matching the Stitch designs.

Each route renders a Jinja2 template that extends ``base.html`` (which owns the
shared navigation, fonts, and Tailwind theme). This module is the authoritative
source of the context variables each template receives. Read-only aggregation
of report data lives in the private ``_…`` presenter helpers.
"""

from __future__ import annotations

import csv
import functools
import glob
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from flask import (
    Blueprint, Response, flash, redirect, render_template, request, session, url_for,
)
from flask.typing import ResponseReturnValue

from src.app import services
from src.attendance.session import SessionError
from src.core.model_store import ModelStoreError
from src.dataset.students import StudentError
from src.utils.camera import CameraBusyError, CameraOpenError, camera_handle
from src.utils.image_utils import BoundingBox, bundled_haar_cascade_path, draw_label_box, normalise_face
from src.utils.logger import get_logger

logger = get_logger(__name__)

ui_bp = Blueprint("ui", __name__)

# Top navigation, rendered by base.html. ``endpoint`` drives active highlighting.
NAV_ITEMS = [
    {"endpoint": "ui.dashboard", "label": "Dashboard", "icon": "dashboard"},
    {"endpoint": "ui.register", "label": "Register", "icon": "person_add"},
    {"endpoint": "ui.attendance", "label": "Attendance", "icon": "videocam"},
    {"endpoint": "ui.reports", "label": "Reports", "icon": "assessment"},
    {"endpoint": "ui.settings", "label": "Settings", "icon": "settings"},
]

DEPARTMENTS = [
    {"value": "cs", "label": "Computer Science"},
    {"value": "eng", "label": "Engineering"},
    {"value": "arts", "label": "Arts & Humanities"},
    {"value": "bus", "label": "Business"},
]

YEARS = [
    {"value": "1", "label": "First Year"},
    {"value": "2", "label": "Second Year"},
    {"value": "3", "label": "Third Year"},
    {"value": "4", "label": "Fourth Year"},
    {"value": "pg", "label": "Post Graduate"},
]

_MJPEG_MIMETYPE = "multipart/x-mixed-replace; boundary=frame"
_MJPEG_FRAME_PREFIX = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
_MJPEG_FRAME_SUFFIX = b"\r\n"


def login_required(view: Callable) -> Callable:
    """Redirect unauthenticated users to the login screen (demo session auth)."""

    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            return redirect(url_for("ui.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def _safe_next(target: Optional[str]) -> Optional[str]:
    """Return ``target`` only if it is a local, same-site relative path.

    Guards the post-login redirect against open-redirect (CWE-601) attacks: any
    absolute URL (with a scheme or netloc) or protocol-relative ``//host`` target
    is rejected so an attacker cannot use the ``next`` parameter to bounce an
    authenticated user to an external site.

    Args:
        target: The candidate redirect target from the ``next`` query parameter.

    Returns:
        ``target`` when it is a safe local path, otherwise ``None``.
    """
    if not target:
        return None
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc:
        return None
    if not target.startswith("/") or target.startswith("//"):
        return None
    return target


@ui_bp.context_processor
def inject_globals() -> Dict:
    """Inject template globals available to every rendered page."""
    svc = services()
    return {
        "brand_name": svc.config.get_str("ui.brand_name", "FaceAttend"),
        "app_version": svc.config.get_str("app.version", "0.0.0"),
        "nav_items": NAV_ITEMS,
        "has_model": svc.has_model,
        "session_active": svc.sessions.is_active,
        "current_user": session.get("user"),
        "current_year": datetime.now().year,
        "active_endpoint": request.endpoint,
    }


# -- Auth ---------------------------------------------------------------------

@ui_bp.route("/login", methods=["GET", "POST"])
def login() -> ResponseReturnValue:
    """Render the login screen and handle demo authentication."""
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        role = request.form.get("role") or "admin"
        if email and password:
            session["user"] = {"email": email, "role": role,
                               "name": email.split("@")[0].replace(".", " ").title()}
            return redirect(_safe_next(request.args.get("next")) or url_for("ui.dashboard"))
        return render_template("login.html", error="Please enter both an email and password.")
    return render_template("login.html", error=None)


@ui_bp.get("/logout")
def logout() -> ResponseReturnValue:
    """Clear the session and return to login."""
    session.clear()
    return redirect(url_for("ui.login"))


# -- Dashboard ----------------------------------------------------------------

@ui_bp.route("/")
@ui_bp.route("/dashboard")
@login_required
def dashboard() -> ResponseReturnValue:
    """Render the attendance dashboard overview."""
    svc = services()
    total = svc.students.count()
    today_counts = _today_counts(svc)
    present_today = today_counts["present"] + today_counts["late"]
    absent_today = today_counts["absent"]
    denom = max(1, present_today + absent_today)
    stats = {
        "total_students": total,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_rate": f"{round(100 * present_today / denom)}%",
        "present_pct": round(100 * present_today / denom),
        "absent_pct": round(100 * absent_today / denom),
        "sessions_week": _weekly_session_count(svc),
    }
    return render_template(
        "dashboard.html",
        stats=stats,
        recent=_recent_checkins(svc),
        current_date=_pretty_date(datetime.now()),
    )


# -- Registration -------------------------------------------------------------

@ui_bp.route("/register", methods=["GET", "POST"])
@login_required
def register() -> ResponseReturnValue:
    """Render the student registration screen and handle enrolment."""
    svc = services()
    if request.method == "POST":
        record = {
            "id": (request.form.get("student_id") or "").strip(),
            "name": (request.form.get("name") or "").strip(),
            "roll_no": (request.form.get("student_id") or "").strip(),
            "department": request.form.get("department") or "",
            "email": (request.form.get("email") or "").strip(),
            "year": request.form.get("year") or "",
        }
        try:
            svc.students.add(record)
            svc.refresh_roster()
            # In-memory local system backup feedback route trigger
            flash(f"Registered {record['name']} ({record['id']}) successfully!", "success")
            return redirect(url_for("ui.dashboard"))
        except StudentError as exc:
            flash(str(exc), "error")

    return render_template(
        "student-registration.html",
        departments=DEPARTMENTS,
        years=YEARS,
        images_per_student=svc.config.get_int("dataset.images_per_student"),
        capture_release_delay_ms=svc.config.get_int(
            "ui.registration_capture.camera_release_delay_ms"
        ),
        live_preview_ms=svc.config.get_int("ui.registration_capture.live_preview_ms"),
    )


# -- Live attendance ----------------------------------------------------------

@ui_bp.get("/attendance")
@login_required
def attendance() -> ResponseReturnValue:
    """Render the live attendance screen for the active (or idle) session."""
    svc = services()
    mgr = svc.sessions
    total = svc.students.count()
    if mgr.is_active and mgr.current is not None:
        sess = mgr.current
        counts = sess.attendance.counts(total_enrolled=total)
        session_info = {
            "name": sess.name, "session_id": sess.session_id, "active": True,
            "room": "Live Session", "instructor": (session.get("user") or {}).get("name", "Faculty"),
            "started_at": sess.started_at.isoformat(timespec="seconds"),
        }
        attendance_list = [
            {"initials": _initials(_name_for(svc, r.student_id)),
             "name": _name_for(svc, r.student_id),
             "time": r.time_in.strftime(svc.config.get_str("reports.time_format", "%I:%M %p"))}
            for r in reversed(sess.attendance.records)
        ]
    else:
        counts = {"present": 0, "late": 0, "absent": total, "total": total}
        session_info = None
        attendance_list = []

    return render_template(
        "live-attendance.html",
        session=session_info,
        present_count=counts["present"] + counts["late"],
        absent_count=counts["absent"],
        total_enrolled=total,
        attendance_list=attendance_list,
        has_model=svc.has_model,
    )


@ui_bp.get("/video_feed")
@login_required
def video_feed() -> Response:
    """Stream webcam frames with LBPH face recognition annotations."""
    svc = services()
    return Response(_generate_video_frames(svc), mimetype=_MJPEG_MIMETYPE)


@ui_bp.post("/attendance/start")
@login_required
def start_session() -> ResponseReturnValue:
    """Start a new attendance session, then return to the live screen."""
    svc = services()
    try:
        svc.sessions.start_session(name=request.form.get("name", "Attendance Session"))
        flash("Session started.", "success")
    except SessionError as exc:
        flash(str(exc), "error")
    return redirect(url_for("ui.attendance"))


@ui_bp.post("/attendance/end")
@login_required
def end_session() -> ResponseReturnValue:
    """End the active session, export its CSV, and go to reports."""
    svc = services()
    if not svc.sessions.is_active:
        flash("No active session to end.", "error")
        return redirect(url_for("ui.attendance"))
    roster = svc.students.all()
    ended = svc.sessions.end_session()
    path = svc.reporter.export_session(
        ended.session_id, ended.attendance.records, date=ended.started_at, all_students=roster
    )
    flash(f"Session ended. Report exported to {path}.", "success")
    return redirect(url_for("ui.reports"))


# -- Live video stream --------------------------------------------------------

def _generate_video_frames(svc: Any) -> Generator[bytes, None, None]:
    """Yield MJPEG frames from OpenCV with safe model and camera fallbacks."""
    cascade, detector_error = _load_haar_cascade(svc)
    recogniser, label_names, model_error = _load_lbph_model(svc)
    marked_student_ids: set[str] = set()
    active_session_id: Optional[str] = None

    try:
        with camera_handle(svc.config) as camera:
            while True:
                ok, frame = _read_camera_frame(camera)
                if not ok or frame is None:
                    encoded = _mjpeg_frame(svc, _fallback_frame(svc, ["Camera disconnected"]))
                    if encoded:
                        yield encoded
                    return

                current_session_id = _active_session_id(svc)
                if current_session_id != active_session_id:
                    marked_student_ids.clear()
                    active_session_id = current_session_id

                overlay_messages = _frame_status_messages(svc, detector_error, model_error)
                if cascade is not None and recogniser is not None:
                    overlay_messages.extend(
                        _annotate_recognised_faces(
                            svc, frame, cascade, recogniser, label_names, marked_student_ids
                        )
                    )
                if overlay_messages:
                    _draw_overlay_messages(svc, frame, overlay_messages)

                encoded = _mjpeg_frame(svc, frame)
                if encoded:
                    yield encoded
    except (CameraBusyError, CameraOpenError) as exc:
        encoded = _mjpeg_frame(svc, _fallback_frame(svc, [str(exc)]))
        if encoded:
            yield encoded


def _generate_register_live_frames(svc: Any) -> Generator[bytes, None, None]:
    """Yield a live registration preview stream with optional face boxes."""
    cascade, detector_error = _load_haar_cascade(svc)
    try:
        with camera_handle(svc.config) as camera:
            while True:
                ok, frame = _read_camera_frame(camera)
                if not ok or frame is None:
                    encoded = _mjpeg_frame(svc, _fallback_frame(svc, ["Camera disconnected"]))
                    if encoded:
                        yield encoded
                    return

                if cascade is not None:
                    _annotate_preview_faces(svc, frame, cascade)
                if detector_error:
                    _draw_overlay_messages(svc, frame, [detector_error])

                encoded = _mjpeg_frame(svc, frame)
                if encoded:
                    yield encoded
    except (CameraBusyError, CameraOpenError) as exc:
        encoded = _mjpeg_frame(svc, _fallback_frame(svc, [str(exc)]))
        if encoded:
            yield encoded


def _annotate_preview_faces(svc: Any, frame: np.ndarray, cascade: Any) -> None:
    """Draw face boxes on registration-preview frames."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=svc.config.get_float("detection.haar_scale_factor"),
            minNeighbors=svc.config.get_int("detection.haar_min_neighbors"),
            minSize=_haar_min_size(svc),
        )
    except cv2.error as exc:
        logger.error("Registration preview detection failed: %s", exc)
        return
    color = _bgr(svc, "ui.video_feed.recognized_color")
    thickness = _box_thickness(svc)
    for bbox in _normalise_bboxes(faces):
        draw_label_box(frame, bbox, "Ready", color, thickness)


def _read_camera_frame(camera: Any) -> Tuple[bool, Optional[np.ndarray]]:
    """Read one frame from the camera without letting OpenCV errors escape."""
    try:
        ok, frame = camera.read()
    except (AttributeError, cv2.error) as exc:
        logger.error("Could not read from camera: %s", exc)
        return False, None
    return bool(ok), frame if isinstance(frame, np.ndarray) else None


def _load_haar_cascade(svc: Any) -> Tuple[Optional[Any], Optional[str]]:
    """Load OpenCV's Haar frontal-face cascade."""
    configured = svc.config.get_str("paths.haarcascade", "").strip()
    cascade_path = (
        svc.config.get_path("paths.haarcascade")
        if configured
        else bundled_haar_cascade_path()
    )
    try:
        cascade = cv2.CascadeClassifier(str(cascade_path))
    except cv2.error as exc:
        logger.error("Could not initialise Haar cascade %s: %s", cascade_path, exc)
        return None, "Face detector unavailable"
    if cascade.empty():
        logger.error("Haar cascade is empty or unreadable: %s", cascade_path)
        return None, "Face detector unavailable"
    return cascade, None


def _load_lbph_model(svc: Any) -> Tuple[Optional[Any], Dict[int, str], Optional[str]]:
    """Load the newest LBPH ``.yml`` model and its label map."""
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        return None, {}, "OpenCV LBPH support is unavailable"

    model_path = _latest_lbph_model_path(svc)
    if model_path is None:
        return None, {}, "No trained LBPH model found"

    try:
        recogniser = cv2.face.LBPHFaceRecognizer_create(
            radius=svc.config.get_int("recognition.lbph_radius"),
            neighbors=svc.config.get_int("recognition.lbph_neighbors"),
            grid_x=svc.config.get_int("recognition.lbph_grid_x"),
            grid_y=svc.config.get_int("recognition.lbph_grid_y"),
        )
        recogniser.read(str(model_path))
    except (AttributeError, cv2.error) as exc:
        logger.error("Could not load LBPH model %s: %s", model_path, exc)
        return None, {}, "Could not load trained LBPH model"

    label_names = _load_label_names(svc, model_path)
    if not label_names:
        return None, {}, "LBPH model label map is missing"
    logger.info("Loaded live LBPH model %s with %d label(s)", model_path, len(label_names))
    return recogniser, label_names, None


def _latest_lbph_model_path(svc: Any) -> Optional[Path]:
    """Return the active manifest model, falling back to newest ``.yml`` file."""
    extension = svc.config.get_str("recognition.model_extension")
    try:
        manifest_model = svc.model_store.latest_model_path()
    except ModelStoreError as exc:
        logger.warning("Could not read model manifest for live feed: %s", exc)
        manifest_model = None
    if manifest_model and manifest_model.suffix.lower() == extension.lower():
        return manifest_model

    model_dir = svc.config.get_path("paths.trained_model_dir")
    pattern = os.path.join(str(model_dir), f"*{extension}")
    candidates = [Path(path) for path in glob.glob(pattern) if os.path.isfile(path)]
    try:
        candidates.sort(key=lambda path: (os.path.getmtime(path), os.path.basename(path)), reverse=True)
    except OSError as exc:
        logger.warning("Could not sort trained models in %s: %s", model_dir, exc)
        return None
    return candidates[0] if candidates else None


def _load_label_names(svc: Any, model_path: Path) -> Dict[int, str]:
    """Read label→student-id mappings from sidecar, manifest, or roster order."""
    suffix = svc.config.get_str("recognition.label_sidecar_suffix")
    sidecar = model_path.with_suffix(suffix)
    if sidecar.exists():
        try:
            with sidecar.open("r", encoding="utf-8") as handle:
                labels = _coerce_label_names(json.load(handle))
            if labels:
                return labels
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Could not read model label sidecar %s: %s", sidecar, exc)

    try:
        manifest = svc.model_store.read_manifest()
    except ModelStoreError as exc:
        logger.warning("Could not read label map from manifest: %s", exc)
        manifest = None
    labels = _coerce_label_names(manifest or {})
    if labels:
        return labels

    return {
        index: str(student.get("id"))
        for index, student in enumerate(svc.students.all())
        if student.get("id")
    }


def _coerce_label_names(payload: Dict[str, Any]) -> Dict[int, str]:
    """Coerce a JSON ``label_names`` object into ``{int: student_id}``."""
    raw = payload.get("label_names", {})
    if not isinstance(raw, dict):
        return {}
    labels: Dict[int, str] = {}
    for key, value in raw.items():
        try:
            labels[int(key)] = str(value)
        except (TypeError, ValueError) as exc:
            logger.debug("Skipping invalid label map entry %r=%r: %s", key, value, exc)
    return labels


def _annotate_recognised_faces(
    svc: Any,
    frame: np.ndarray,
    cascade: Any,
    recogniser: Any,
    label_names: Dict[int, str],
    marked_student_ids: set[str],
) -> List[str]:
    """Detect faces, draw labels, and mark recognised active-session students."""
    messages: List[str] = []
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=svc.config.get_float("detection.haar_scale_factor"),
            minNeighbors=svc.config.get_int("detection.haar_min_neighbors"),
            minSize=_haar_min_size(svc),
        )
    except cv2.error as exc:
        logger.error("Live face detection failed: %s", exc)
        return ["Face detection failed"]

    students = _students_by_id(svc.students.all())
    for bbox in _normalise_bboxes(faces):
        student_id, confidence = _predict_student_id(svc, frame, bbox, recogniser, label_names, students)
        if student_id is None:
            draw_label_box(frame, bbox, "Unknown Face", _bgr(svc, "ui.video_feed.unknown_color"), _box_thickness(svc))
            continue

        draw_label_box(frame, bbox, student_id, _bgr(svc, "ui.video_feed.recognized_color"), _box_thickness(svc))
        if not svc.sessions.is_active or student_id in marked_student_ids:
            continue
        try:
            svc.sessions.mark(student_id, confidence=float(confidence))
            marked_student_ids.add(student_id)
        except SessionError as exc:
            logger.warning("Could not mark live attendance for %s: %s", student_id, exc)
            messages.append("Could not mark attendance")
    return messages


def _predict_student_id(
    svc: Any,
    frame: np.ndarray,
    bbox: BoundingBox,
    recogniser: Any,
    label_names: Dict[int, str],
    students: Dict[str, Dict],
) -> Tuple[Optional[str], float]:
    """Predict a student id from one face bounding box."""
    try:
        face = normalise_face(frame, bbox, svc.config.get_int("dataset.face_size"))
        label, distance = recogniser.predict(np.asarray(face, dtype=np.uint8))
    except (ValueError, cv2.error) as exc:
        logger.debug("Could not predict face in bbox %s: %s", bbox, exc)
        return None, 0.0

    student_id = label_names.get(int(label))
    threshold = svc.config.get_float("recognition.lbph_unknown_distance_threshold")
    confidence = _normalised_lbph_confidence(svc, float(distance))
    if student_id is None or student_id not in students or float(distance) > threshold:
        return None, confidence
    return student_id, confidence


def _normalised_lbph_confidence(svc: Any, distance: float) -> float:
    """Convert an LBPH distance into the app's 0..1 confidence convention."""
    max_distance = svc.config.get_float("recognition.lbph_max_distance")
    if max_distance <= 0:
        return 0.0
    return max(0.0, 1.0 - distance / max_distance)


def _normalise_bboxes(faces: Any) -> List[BoundingBox]:
    """Return OpenCV Haar results as plain ``(x, y, w, h)`` tuples."""
    if faces is None:
        return []
    return [tuple(int(value) for value in face) for face in faces]


def _students_by_id(students: List[Dict]) -> Dict[str, Dict]:
    """Return enrolled students keyed by string id."""
    return {str(student.get("id")): student for student in students if student.get("id")}


def _active_session_id(svc: Any) -> Optional[str]:
    """Return the active session id, if one exists."""
    if not svc.sessions.is_active or svc.sessions.current is None:
        return None
    return svc.sessions.current.session_id


def _frame_status_messages(svc: Any, detector_error: Optional[str], model_error: Optional[str]) -> List[str]:
    """Return non-fatal live-feed status messages to paint onto the frame."""
    messages: List[str] = []
    if not svc.sessions.is_active:
        messages.append("Start a session to capture attendance")
    if detector_error:
        messages.append(detector_error)
    if model_error:
        messages.append(model_error)
    return messages


def _fallback_frame(svc: Any, messages: List[str]) -> np.ndarray:
    """Create a dark placeholder frame with one or more status messages."""
    width = svc.config.get_int("ui.video_feed.fallback_width")
    height = svc.config.get_int("ui.video_feed.fallback_height")
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = _bgr(svc, "ui.video_feed.fallback_background_color")
    _draw_overlay_messages(svc, frame, messages)
    return frame


def _draw_overlay_messages(svc: Any, frame: np.ndarray, messages: List[str]) -> None:
    """Draw status messages over a live or fallback frame."""
    if not messages:
        return
    x = svc.config.get_int("ui.video_feed.overlay_origin_x")
    y = svc.config.get_int("ui.video_feed.overlay_origin_y")
    line_height = svc.config.get_int("ui.video_feed.overlay_line_height")
    shadow_offset = svc.config.get_int("ui.video_feed.overlay_shadow_offset")
    font_scale = svc.config.get_float("ui.video_feed.overlay_font_scale")
    thickness = svc.config.get_int("ui.video_feed.overlay_font_thickness")
    text_color = _bgr(svc, "ui.video_feed.overlay_text_color")
    shadow_color = _bgr(svc, "ui.video_feed.overlay_shadow_color")
    for index, message in enumerate(messages):
        origin = (x, y + index * line_height)
        shadow = (origin[0] + shadow_offset, origin[1] + shadow_offset)
        cv2.putText(
            frame, message, shadow, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            shadow_color, thickness, cv2.LINE_AA,
        )
        cv2.putText(
            frame, message, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            text_color, thickness, cv2.LINE_AA,
        )


def _mjpeg_frame(svc: Any, frame: np.ndarray) -> Optional[bytes]:
    """Encode one BGR image as an MJPEG multipart chunk."""
    encoded = _encode_frame(svc, frame)
    if encoded is None:
        return None
    return _MJPEG_FRAME_PREFIX + encoded + _MJPEG_FRAME_SUFFIX


def _encode_frame(svc: Any, frame: np.ndarray) -> Optional[bytes]:
    """JPEG-encode one frame, returning ``None`` on encoder failure."""
    extension = svc.config.get_str("ui.video_feed.frame_extension")
    quality = svc.config.get_int("ui.video_feed.jpeg_quality")
    try:
        ok, buffer = cv2.imencode(extension, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    except cv2.error as exc:
        logger.error("Could not encode video frame: %s", exc)
        return None
    return buffer.tobytes() if ok else None


def _haar_min_size(svc: Any) -> Tuple[int, int]:
    """Return Haar detector min-size tuple from config."""
    side = svc.config.get_int("detection.haar_min_size")
    return (side, side)


def _box_thickness(svc: Any) -> int:
    """Return the configured live-feed bounding-box thickness."""
    return svc.config.get_int("ui.annotation.box_thickness")


def _bgr(svc: Any, key: str) -> Tuple[int, int, int]:
    """Read a BGR color triple from config."""
    values = svc.config.get_list(key)
    return (int(values[0]), int(values[1]), int(values[2]))


# -- Reports ------------------------------------------------------------------

@ui_bp.get("/reports")
@login_required
def reports() -> ResponseReturnValue:
    """Render the attendance reports screen with the latest session data."""
    svc = services()
    rows = _recent_session_rows(svc)
    per_page = svc.config.get_int("ui.items_per_page", 10)
    return render_template(
        "reports.html",
        rows=rows[:per_page],
        departments=[d["label"] for d in DEPARTMENTS],
        chart=_daily_chart(svc),
        total_entries=len(rows),
        pagination={
            "showing_from": 1 if rows else 0,
            "showing_to": min(per_page, len(rows)),
            "total": len(rows),
            "current": 1,
            "pages": list(range(1, max(1, (len(rows) + per_page - 1) // per_page) + 1))[:3],
        },
        summary_url=url_for("api.export_summary"),
    )


# -- Settings -----------------------------------------------------------------

@ui_bp.get("/settings")
@login_required
def settings() -> ResponseReturnValue:
    """Render a minimal settings screen (configuration is file-driven)."""
    svc = services()
    manifest = svc.model_store.read_manifest()
    return render_template(
        "settings.html",
        config_path=str(svc.config.path),
        manifest=manifest,
        has_model=svc.has_model,
    )


# -- Presenter helpers (read-only aggregation) --------------------------------

def _initials(name: str) -> str:
    """Return up-to-two uppercase initials for a display name."""
    parts = [p for p in name.split() if p]
    return ("".join(p[0] for p in parts[:2]) or "?").upper()


def _name_for(svc, student_id: str) -> str:
    """Return a student's display name, falling back to the id."""
    student = svc.students.get(student_id)
    return student["name"] if student else student_id


def _pretty_date(when: datetime) -> str:
    """Format ``when`` as e.g. 'Friday, June 5, 2026' (cross-platform)."""
    return f"{when.strftime('%A, %B')} {when.day}, {when.year}"


def _attendance_dir(svc) -> Path:
    """Return the configured attendance output directory."""
    return svc.config.get_path("paths.attendance_dir")


def _session_files_for_day(svc, day: datetime) -> List[Path]:
    """Return session CSV paths exported on ``day``."""
    date_fmt = svc.config.get_str("reports.date_format", "%Y-%m-%d")
    day_dir = _attendance_dir(svc) / day.strftime(date_fmt)
    return sorted(day_dir.glob("*.csv")) if day_dir.is_dir() else []


def _read_rows(path: Path) -> List[Dict[str, str]]:
    """Read a session CSV into a list of row dicts (empty on error)."""
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def _today_counts(svc) -> Dict[str, int]:
    """Aggregate today's present/late/absent, de-duplicated per student.

    A student may appear in several of today's session reports; each student is
    counted once at their best status (Present > Late > Absent) so the totals
    never exceed the enrolled roster. Falls back to the active session's live
    counts when no CSV exists yet.
    """
    present_label = svc.config.get_str("reports.status_present", "Present")
    late_label = svc.config.get_str("reports.status_late", "Late")
    rank = {present_label: 2, late_label: 1}
    best: Dict[str, int] = {}
    for path in _session_files_for_day(svc, datetime.now()):
        for row in _read_rows(path):
            student_id = row.get("Student_ID", "").strip()
            if not student_id:
                continue
            best[student_id] = max(best.get(student_id, 0), rank.get(row.get("Status", ""), 0))
    if not best and svc.sessions.is_active and svc.sessions.current is not None:
        return svc.sessions.current.attendance.counts(total_enrolled=svc.students.count())
    present = sum(1 for score in best.values() if score == 2)
    late = sum(1 for score in best.values() if score == 1)
    total = svc.students.count()
    return {"present": present, "late": late, "absent": max(0, total - present - late)}


def _weekly_session_count(svc) -> int:
    """Count session CSVs exported in the configured trailing window."""
    today = datetime.now()
    days = svc.config.get_int("ui.dashboard_window_days", 7)
    return sum(len(_session_files_for_day(svc, today - timedelta(days=offset))) for offset in range(days))


def _daily_chart(svc, days: Optional[int] = None) -> List[Dict]:
    """Return per-day attendance percentages for the trailing window."""
    present_label = svc.config.get_str("reports.status_present", "Present")
    late_label = svc.config.get_str("reports.status_late", "Late")
    days = days or svc.config.get_int("ui.dashboard_window_days", 7)
    today = datetime.now()
    chart: List[Dict] = []
    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        total = attended = 0
        for path in _session_files_for_day(svc, day):
            for row in _read_rows(path):
                total += 1
                attended += row.get("Status", "") in (present_label, late_label)
        pct = round(100 * attended / total) if total else 0
        chart.append({"label": day.strftime("%b %d"), "pct": pct})
    return chart


def _recent_checkins(svc, limit: int = 6) -> List[Dict]:
    """Return the most recent check-ins from the active session."""
    if not (svc.sessions.is_active and svc.sessions.current is not None):
        return []
    time_fmt = svc.config.get_str("reports.time_format", "%I:%M %p")
    rows = []
    for record in reversed(svc.sessions.current.attendance.records[-limit:]):
        name = _name_for(svc, record.student_id)
        rows.append({
            "initials": _initials(name), "name": name, "student_id": record.student_id,
            "status": record.status, "time": record.time_in.strftime(time_fmt),
        })
    return rows


def _recent_session_rows(svc) -> List[Dict]:
    """Return rows from the most recent exported session for the reports table."""
    attendance_dir = _attendance_dir(svc)
    if not attendance_dir.is_dir():
        return []
    day_dirs = sorted((d for d in attendance_dir.iterdir() if d.is_dir()), reverse=True)
    for day_dir in day_dirs:
        files = sorted(day_dir.glob("*.csv"), reverse=True)
        if files:
            return [
                {
                    "name": row.get("Name", ""),
                    "roll_no": row.get("Roll_No", ""),
                    "department": row.get("Department", ""),
                    "date": day_dir.name,
                    "time_in": row.get("Time_In", ""),
                    "status": row.get("Status", ""),
                }
                for row in _read_rows(files[0])
            ]
    return []


@ui_bp.route("/register_video_feed")
@login_required
def register_video_feed() -> Response:
    """Returns a static placeholder or dark frame to keep the UI intact without locking the hardware camera."""

    def gen_placeholder():
        # Create a simple dark frame (640x480) with a message
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            frame,
            "Camera Ready. Click Start Capture.",
            (80, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        ret, buffer = cv2.imencode(".jpg", frame)
        if ret:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    return Response(gen_placeholder(), mimetype="multipart/x-mixed-replace; boundary=frame")


@ui_bp.get("/register/live_feed")
@login_required
def register_live_feed() -> Response:
    """Stream a live webcam preview for registration positioning (short-lived)."""
    svc = services()
    return Response(_generate_register_live_frames(svc), mimetype=_MJPEG_MIMETYPE)
