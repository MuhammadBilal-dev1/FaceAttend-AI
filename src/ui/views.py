"""UI Blueprint — server-rendered screens matching the Stitch designs.

Each route renders a Jinja2 template that extends ``base.html`` (which owns the
shared navigation, fonts, and Tailwind theme). This module is the authoritative
source of the context variables each template receives. Read-only aggregation
of report data lives in the private ``_…`` presenter helpers.
"""

from __future__ import annotations

import csv
import functools
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

from flask import (
    Blueprint, flash, redirect, render_template, request, session, url_for,
)
from flask.typing import ResponseReturnValue

from src.app import services
from src.attendance.session import SessionError
from src.dataset.students import StudentError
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
            flash(f"Registered {record['name']} ({record['id']}). "
                  f"Capture faces with: python -m scripts.capture {record['id']}", "success")
            return redirect(url_for("ui.dashboard"))
        except StudentError as exc:
            flash(str(exc), "error")

    return render_template(
        "student-registration.html",
        departments=DEPARTMENTS,
        years=YEARS,
        images_per_student=svc.config.get_int("dataset.images_per_student", 30),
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
