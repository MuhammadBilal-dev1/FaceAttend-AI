"""Attendance marking with anti-duplicate protection.

``AttendanceLogger`` decides whether a recognised student should be recorded
*now*. It enforces the configurable per-student cooldown (so the same face seen
in consecutive frames is logged once) and classifies each accepted mark as
Present or Late relative to the session start. Unknown faces are recorded to a
separate CSV. All timing is injectable (``now=...``) so the logic is fully
deterministic under test.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional

from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Stable outcome reason codes (safe to branch on).
REASON_MARKED = "marked"
REASON_DUPLICATE = "duplicate"
REASON_UNKNOWN_STUDENT = "unknown_student"


@dataclass
class AttendanceRecord:
    """One student's attendance for the current session.

    Attributes:
        student_id: Enrolled student identifier.
        status: Present or Late (from config).
        time_in: First accepted detection time.
        confidence: Recognition confidence at mark time (0..1), if known.
    """

    student_id: str
    status: str
    time_in: datetime
    confidence: Optional[float] = None

    def as_dict(self) -> Dict:
        """Return a serialisable view of the record."""
        return {
            "student_id": self.student_id,
            "status": self.status,
            "time_in": self.time_in,
            "confidence": self.confidence,
        }


@dataclass
class MarkResult:
    """Outcome of a single :meth:`AttendanceLogger.mark` call.

    Attributes:
        accepted: Whether this call recorded a *new* attendance mark.
        status: The resulting/known status (Present/Late), or ``""``.
        reason: A stable reason code (one of the ``REASON_*`` constants).
        record: The associated record when one exists.
    """

    accepted: bool
    status: str
    reason: str
    record: Optional[AttendanceRecord] = None


class AttendanceLogger:
    """Record attendance for a single session with cooldown deduplication.

    Args:
        config: Configuration source. Defaults to the shared instance.
        students: Enrolled student records (dicts with at least ``id``). Used to
            reject marks for unknown ids.
        session_start: Scheduled/actual session start, used for Late
            classification. Defaults to today at ``attendance.default_start_time``.
        session_id: Identifier used when logging unknown faces.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        students: Optional[Iterable[Dict]] = None,
        session_start: Optional[datetime] = None,
        session_id: str = "",
    ) -> None:
        self._config = config or get_config()
        self.duplicate_guard = self._config.get_bool("attendance.duplicate_guard", True)
        self.cooldown_seconds = self._config.get_float("attendance.cooldown_seconds", 300.0)
        self.late_threshold_minutes = self._config.get_int("attendance.late_threshold_minutes", 15)
        self._status_present = self._config.get_str("reports.status_present", "Present")
        self._status_late = self._config.get_str("reports.status_late", "Late")
        self._unknowns_path = self._config.get_path("paths.unknowns_csv")
        self._unknown_columns = [str(c) for c in self._config.get_list("reports.unknown_columns")]

        self.session_id = session_id
        self.session_start = session_start or self._default_start()
        self._valid_ids = {str(s["id"]) for s in (students or []) if "id" in s}
        self._records: Dict[str, AttendanceRecord] = {}
        self._last_seen: Dict[str, datetime] = {}
        self._unknown_count = 0

    def _default_start(self) -> datetime:
        """Return today's configured default session start time."""
        hhmm = self._config.get_str("attendance.default_start_time", "09:00")
        hour, minute = (int(part) for part in hhmm.split(":", 1))
        return datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0)

    def _classify(self, now: datetime) -> str:
        """Return Present or Late for a mark occurring at ``now``."""
        elapsed_minutes = (now - self.session_start).total_seconds() / 60.0
        return self._status_late if elapsed_minutes > self.late_threshold_minutes else self._status_present

    def mark(
        self,
        student_id: str,
        confidence: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> MarkResult:
        """Attempt to record attendance for ``student_id``.

        Args:
            student_id: Recognised student identifier.
            confidence: Recognition confidence (0..1), stored on first mark.
            now: Event time. Defaults to :meth:`datetime.now`.

        Returns:
            A :class:`MarkResult` describing whether a new mark was recorded.
        """
        moment = now or datetime.now()
        student_id = str(student_id)

        if self._valid_ids and student_id not in self._valid_ids:
            return MarkResult(False, "", REASON_UNKNOWN_STUDENT)

        last = self._last_seen.get(student_id)
        if (
            self.duplicate_guard
            and last is not None
            and (moment - last).total_seconds() < self.cooldown_seconds
        ):
            existing = self._records.get(student_id)
            return MarkResult(False, existing.status if existing else "", REASON_DUPLICATE, existing)

        self._last_seen[student_id] = moment
        record = self._records.get(student_id)
        if record is None:
            record = AttendanceRecord(student_id, self._classify(moment), moment, confidence)
            self._records[student_id] = record
            logger.info("Marked %s as %s at %s", student_id, record.status, moment.isoformat(timespec="seconds"))
        return MarkResult(True, record.status, REASON_MARKED, record)

    def log_unknown(
        self,
        confidence: float = 0.0,
        now: Optional[datetime] = None,
        snapshot: str = "",
    ) -> None:
        """Append an unknown-face sighting to the unknowns CSV.

        Args:
            confidence: Best (sub-threshold) recognition confidence, if any.
            now: Sighting time. Defaults to :meth:`datetime.now`.
            snapshot: Optional path/reference to a saved snapshot of the face.
        """
        moment = now or datetime.now()
        row = {
            "Timestamp": moment.isoformat(timespec="seconds"),
            "Session_ID": self.session_id,
            "Confidence": f"{confidence:.3f}",
            "Snapshot": snapshot,
        }
        try:
            ensure_dir(self._unknowns_path.parent)
            write_header = not self._unknowns_path.exists()
            with self._unknowns_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self._unknown_columns)
                if write_header:
                    writer.writeheader()
                writer.writerow({col: row.get(col, "") for col in self._unknown_columns})
            self._unknown_count += 1
        except OSError as exc:
            logger.error("Could not write unknown sighting to %s: %s", self._unknowns_path, exc)

    @property
    def records(self) -> List[AttendanceRecord]:
        """All accepted attendance records, ordered by first detection time."""
        return sorted(self._records.values(), key=lambda r: r.time_in)

    @property
    def present_ids(self) -> List[str]:
        """Identifiers of all students marked present (Present or Late)."""
        return list(self._records.keys())

    @property
    def unknown_count(self) -> int:
        """Number of unknown-face sightings logged this session."""
        return self._unknown_count

    def counts(self, total_enrolled: Optional[int] = None) -> Dict[str, int]:
        """Return present/late/absent counts for the session.

        Args:
            total_enrolled: Roster size for the absent count. Defaults to the
                number of enrolled ids known to this logger.

        Returns:
            A dict with ``present``, ``late``, ``absent``, and ``total`` keys.
            (``present`` counts on-time marks only; ``late`` is reported
            separately; both are considered "in attendance".)
        """
        present = sum(1 for r in self._records.values() if r.status == self._status_present)
        late = sum(1 for r in self._records.values() if r.status == self._status_late)
        total = total_enrolled if total_enrolled is not None else len(self._valid_ids)
        absent = max(0, total - present - late)
        return {"present": present, "late": late, "absent": absent, "total": total}
