"""Attendance session lifecycle and the real-time recognition pipeline.

``SessionManager`` owns the single active :class:`AttendanceSession` and turns
camera frames into attendance marks: detect faces, recognise each, then either
mark the student (anti-duplicate guarded by :class:`AttendanceLogger`) or log an
unknown face. It degrades gracefully — :meth:`process_frame` raises a clear
:class:`SessionError` when no trained model is available, so callers can route
the user to training.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.attendance.logger import AttendanceLogger, MarkResult
from src.core.detector import FaceDetector
from src.core.recogniser import FaceRecogniser
from src.utils.config import Config, get_config
from src.utils.image_utils import BoundingBox, draw_label_box, normalise_face
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class SessionError(RuntimeError):
    """Raised for invalid session operations (e.g. no active session/model)."""


@dataclass
class Detection:
    """A single face detected and resolved within a frame.

    Attributes:
        bbox: Face bounding box ``(x, y, w, h)``.
        student_id: Resolved student id, or ``None`` if unknown.
        name: Display name, or ``None`` if unknown.
        confidence: Recognition confidence (0..1).
        status: Attendance status for a recognised student (Present/Late).
        accepted: Whether this detection produced a *new* attendance mark.
        is_unknown: ``True`` when no enrolled student matched.
    """

    bbox: BoundingBox
    confidence: float
    student_id: Optional[str] = None
    name: Optional[str] = None
    status: Optional[str] = None
    accepted: bool = False
    is_unknown: bool = False


@dataclass
class AttendanceSession:
    """An attendance session and its in-progress records.

    Attributes:
        session_id: Filesystem-safe identifier.
        name: Human-friendly session/course name.
        started_at: Wall-clock start time.
        scheduled_start: Reference time for Late classification.
        attendance: The session's :class:`AttendanceLogger`.
        ended_at: Set when the session is ended.
    """

    session_id: str
    name: str
    started_at: datetime
    scheduled_start: datetime
    attendance: AttendanceLogger
    ended_at: Optional[datetime] = None

    @property
    def is_active(self) -> bool:
        """Whether the session is still open."""
        return self.ended_at is None


def _slugify(text: str) -> str:
    """Return a lowercase, hyphenated, filesystem-safe slug for ``text``."""
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug or "session"


class SessionManager:
    """Manage the active attendance session and process camera frames.

    Args:
        config: Configuration source. Defaults to the shared instance.
        students: Enrolled roster (dicts with id/name/...).
        detector: Face detector to reuse. Created lazily if omitted.
        recogniser: Trained recogniser for live recognition (optional until used).
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        students: Optional[List[Dict]] = None,
        detector: Optional[FaceDetector] = None,
        recogniser: Optional[FaceRecogniser] = None,
    ) -> None:
        self._config = config or get_config()
        self._students = list(students or [])
        self._roster = {str(s.get("id")): s for s in self._students}
        self._detector = detector
        self._recogniser = recogniser
        self._face_size = self._config.get_int("dataset.face_size", 200)
        self._color_present = self._bgr("ui.annotation.color_present", (74, 108, 0))
        self._color_late = self._bgr("ui.annotation.color_late", (0, 96, 176))
        self._color_unknown = self._bgr("ui.annotation.color_unknown", (26, 26, 186))
        self._box_thickness = self._config.get_int("ui.annotation.box_thickness", 2)
        self._status_late = self._config.get_str("reports.status_late", "Late")
        self._active: Optional[AttendanceSession] = None

    def _bgr(self, key: str, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """Read a ``[B, G, R]`` colour triple from config."""
        values = self._config.get_list(key, list(default))
        return (int(values[0]), int(values[1]), int(values[2]))

    @property
    def detector(self) -> FaceDetector:
        """The face detector, created on first use."""
        if self._detector is None:
            self._detector = FaceDetector(self._config)
        return self._detector

    @property
    def recogniser(self) -> Optional[FaceRecogniser]:
        """The recogniser, if one has been provided."""
        return self._recogniser

    @recogniser.setter
    def recogniser(self, value: Optional[FaceRecogniser]) -> None:
        self._recogniser = value

    def set_roster(self, students: List[Dict]) -> None:
        """Replace the enrolled roster used for marking and labelling.

        Args:
            students: New roster (dicts with at least ``id``).

        Raises:
            SessionError: If a session is currently active.
        """
        if self.is_active:
            raise SessionError("Cannot change the roster while a session is active")
        self._students = list(students or [])
        self._roster = {str(s.get("id")): s for s in self._students}

    @property
    def roster(self) -> List[Dict]:
        """The current enrolled roster."""
        return list(self._students)

    @property
    def current(self) -> Optional[AttendanceSession]:
        """The active session, or ``None``."""
        return self._active

    @property
    def is_active(self) -> bool:
        """Whether a session is currently open."""
        return self._active is not None and self._active.is_active

    # -- Lifecycle -------------------------------------------------------------

    def start_session(
        self,
        name: str = "",
        scheduled_start: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> AttendanceSession:
        """Open a new attendance session.

        Args:
            name: Human-friendly session/course name.
            scheduled_start: Reference start for Late classification. Defaults to
                ``now`` (so on-time check-ins are Present).
            now: Actual start time. Defaults to :meth:`datetime.now`.

        Returns:
            The newly created :class:`AttendanceSession`.

        Raises:
            SessionError: If a session is already active.
        """
        if self.is_active:
            raise SessionError("A session is already active; end it before starting another")
        started = now or datetime.now()
        reference = scheduled_start or started
        display_name = name or "Attendance Session"
        session_id = f"{started.strftime('%Y%m%d_%H%M%S')}_{_slugify(display_name)}"
        attendance = AttendanceLogger(
            self._config, students=self._students, session_start=reference, session_id=session_id
        )
        self._active = AttendanceSession(
            session_id=session_id, name=display_name, started_at=started,
            scheduled_start=reference, attendance=attendance,
        )
        logger.info("Started session %s (%s)", session_id, display_name)
        return self._active

    def end_session(self, now: Optional[datetime] = None) -> AttendanceSession:
        """Close the active session and return it.

        Args:
            now: End time. Defaults to :meth:`datetime.now`.

        Returns:
            The just-ended session (still readable for export).

        Raises:
            SessionError: If no session is active.
        """
        if not self.is_active or self._active is None:
            raise SessionError("No active session to end")
        self._active.ended_at = now or datetime.now()
        logger.info("Ended session %s", self._active.session_id)
        ended = self._active
        self._active = None
        return ended

    def mark(
        self, student_id: str, confidence: Optional[float] = None, now: Optional[datetime] = None
    ) -> MarkResult:
        """Manually mark a student in the active session (manual override).

        Args:
            student_id: Student to mark.
            confidence: Optional confidence to record.
            now: Event time. Defaults to :meth:`datetime.now`.

        Returns:
            The :class:`~src.attendance.logger.MarkResult`.

        Raises:
            SessionError: If no session is active.
        """
        if not self.is_active or self._active is None:
            raise SessionError("No active session; start one before marking attendance")
        return self._active.attendance.mark(student_id, confidence=confidence, now=now)

    # -- Real-time recognition -------------------------------------------------

    def process_frame(self, frame: np.ndarray, now: Optional[datetime] = None) -> List[Detection]:
        """Detect, recognise, and mark every face in ``frame``.

        Args:
            frame: A BGR camera frame.
            now: Event time for marks. Defaults to :meth:`datetime.now`.

        Returns:
            One :class:`Detection` per detected face.

        Raises:
            SessionError: If no session is active or no trained model is loaded.
        """
        if not self.is_active or self._active is None:
            raise SessionError("No active session; start one before processing frames")
        if self._recogniser is None or not self._recogniser.is_trained:
            raise SessionError("No trained model available — train the recogniser first")

        moment = now or datetime.now()
        attendance = self._active.attendance
        detections: List[Detection] = []

        for bbox in self.detector.detect(frame):
            face = normalise_face(frame, bbox, self._face_size)
            student_id, confidence = self._recogniser.predict_identity(face)
            if student_id is None:
                attendance.log_unknown(confidence=confidence, now=moment)
                detections.append(Detection(bbox=bbox, confidence=confidence, is_unknown=True))
                continue
            result = attendance.mark(student_id, confidence=confidence, now=moment)
            name = str(self._roster.get(student_id, {}).get("name", student_id))
            detections.append(Detection(
                bbox=bbox, confidence=confidence, student_id=student_id, name=name,
                status=result.status, accepted=result.accepted,
            ))
        return detections

    def annotate(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw labelled bounding boxes for ``detections`` onto ``frame``.

        Args:
            frame: BGR frame to annotate (mutated in place).
            detections: Detections from :meth:`process_frame`.

        Returns:
            The annotated frame.
        """
        for det in detections:
            if det.is_unknown:
                color, label = self._color_unknown, "UNKNOWN"
            else:
                color = self._color_late if det.status == self._status_late else self._color_present
                label = f"{det.name} ({det.confidence * 100:.0f}%)"
            draw_label_box(frame, det.bbox, label, color, self._box_thickness)
        return frame
