"""CSV report generation for attendance sessions.

``ReportExporter`` writes two artefacts (see ``CLAUDE.md`` feature 4):

* **Per-session CSV** ``attendance/<date>/<session_id>.csv`` with one row per
  enrolled student — present/late students from the session, plus every other
  enrolled student marked Absent.
* **Monthly summary** ``attendance/summary_<month>.csv`` aggregating each
  student's Present/Late/Absent counts and attendance rate across the month's
  sessions.

Column names, date/time formats, and status labels all come from ``config.yaml``.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from src.attendance.logger import AttendanceRecord
from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

# A record may be supplied either as an AttendanceRecord or a plain dict.
RecordLike = Union[AttendanceRecord, Dict]


class ReportError(Exception):
    """Raised when a report cannot be written or read."""


class ReportExporter:
    """Export attendance sessions and summaries as CSV files.

    Args:
        config: Configuration source. Defaults to the shared instance.
        students: Default enrolled roster (dicts with id/name/roll_no/department).
        attendance_dir: Base output directory. Defaults to ``paths.attendance_dir``.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        students: Optional[Iterable[Dict]] = None,
        attendance_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self._config = config or get_config()
        self._students = list(students or [])
        self._dir = Path(attendance_dir) if attendance_dir is not None else self._config.get_path("paths.attendance_dir")

        self._session_columns = [str(c) for c in self._config.get_list("reports.session_columns")]
        self._summary_columns = [str(c) for c in self._config.get_list("reports.summary_columns")]
        self._date_format = self._config.get_str("reports.date_format", "%Y-%m-%d")
        self._time_format = self._config.get_str("reports.time_format", "%I:%M %p")
        self._month_format = self._config.get_str("reports.month_format", "%Y-%m")
        self._summary_prefix = self._config.get_str("reports.summary_prefix", "summary_")
        self._encoding = self._config.get_str("reports.encoding", "utf-8")
        self._status_present = self._config.get_str("reports.status_present", "Present")
        self._status_absent = self._config.get_str("reports.status_absent", "Absent")
        self._status_late = self._config.get_str("reports.status_late", "Late")
        self._absent_time = self._config.get_str("reports.absent_time_placeholder", "--:--")

    # -- Helpers ---------------------------------------------------------------

    @staticmethod
    def _normalise(record: RecordLike) -> Dict:
        """Coerce a record (dataclass or dict) to a plain dict."""
        if isinstance(record, AttendanceRecord):
            return record.as_dict()
        return dict(record)

    def _format_time(self, value: object) -> str:
        """Format a ``time_in`` value (datetime or pre-formatted string)."""
        if isinstance(value, datetime):
            return value.strftime(self._time_format)
        return str(value) if value else self._absent_time

    def _session_row(self, student: Dict, record: Optional[Dict]) -> Dict[str, str]:
        """Build a session-CSV row for one enrolled student."""
        if record is not None:
            time_in = self._format_time(record.get("time_in"))
            status = str(record.get("status") or self._status_present)
        else:
            time_in = self._absent_time
            status = self._status_absent
        return {
            "Student_ID": str(student.get("id", "")),
            "Name": str(student.get("name", "")),
            "Roll_No": str(student.get("roll_no", "")),
            "Department": str(student.get("department", "")),
            "Time_In": time_in,
            "Status": status,
        }

    def _write_csv(self, path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
        """Write ``rows`` to ``path`` with the given ``columns`` header."""
        try:
            ensure_dir(path.parent)
            with path.open("w", newline="", encoding=self._encoding) as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({col: row.get(col, "") for col in columns})
        except OSError as exc:
            raise ReportError(f"Could not write report {path}: {exc}") from exc

    # -- Session report --------------------------------------------------------

    def export_session(
        self,
        session_id: str,
        records: Iterable[RecordLike],
        date: Optional[datetime] = None,
        all_students: Optional[Iterable[Dict]] = None,
    ) -> Path:
        """Write a per-session attendance CSV.

        Args:
            session_id: Identifier used for the filename.
            records: Accepted attendance records (present/late students).
            date: Session date (controls the ``<date>`` sub-folder). Defaults to now.
            all_students: Roster to render (absent students included). Defaults
                to the roster supplied at construction.

        Returns:
            The path of the written CSV.

        Raises:
            ReportError: If the file cannot be written.
        """
        when = date or datetime.now()
        roster = list(all_students if all_students is not None else self._students)
        present_by_id = {str(self._normalise(r)["student_id"]): self._normalise(r) for r in records}

        rows = [self._session_row(student, present_by_id.get(str(student.get("id")))) for student in roster]
        rows.sort(key=lambda row: row["Student_ID"])

        out_dir = self._dir / when.strftime(self._date_format)
        path = out_dir / f"{session_id}.csv"
        self._write_csv(path, self._session_columns, rows)
        logger.info("Exported session report %s (%d students)", path, len(rows))
        return path

    # -- Monthly summary -------------------------------------------------------

    def export_summary(self, month: Optional[datetime] = None) -> Path:
        """Aggregate the month's sessions into a summary CSV.

        Args:
            month: Any datetime within the target month. Defaults to now.

        Returns:
            The path of the written summary CSV.

        Raises:
            ReportError: If the summary cannot be written.
        """
        when = month or datetime.now()
        month_tag = when.strftime(self._month_format)
        aggregates = self._aggregate_month(month_tag)

        rows: List[Dict[str, str]] = []
        for student_id in sorted(aggregates):
            agg = aggregates[student_id]
            attended = agg["present"] + agg["late"]
            total = agg["total"]
            rate = (attended / total) if total else 0.0
            rows.append({
                "Student_ID": student_id,
                "Name": agg["name"],
                "Roll_No": agg["roll_no"],
                "Department": agg["department"],
                "Sessions_Present": str(agg["present"]),
                "Sessions_Late": str(agg["late"]),
                "Sessions_Absent": str(agg["absent"]),
                "Total_Sessions": str(total),
                "Attendance_Rate": f"{rate * 100:.1f}%",
            })

        path = self._dir / f"{self._summary_prefix}{month_tag}.csv"
        self._write_csv(path, self._summary_columns, rows)
        logger.info("Exported monthly summary %s (%d students)", path, len(rows))
        return path

    def _aggregate_month(self, month_tag: str) -> Dict[str, Dict]:
        """Scan session CSVs in ``month_tag`` and tally per-student counts."""
        aggregates: Dict[str, Dict] = {}
        if not self._dir.is_dir():
            return aggregates

        session_files = [
            csv_path
            for day_dir in sorted(self._dir.iterdir())
            if day_dir.is_dir() and day_dir.name.startswith(month_tag)
            for csv_path in sorted(day_dir.glob("*.csv"))
        ]

        for csv_path in session_files:
            try:
                with csv_path.open("r", newline="", encoding=self._encoding) as handle:
                    for row in csv.DictReader(handle):
                        self._tally_row(aggregates, row)
            except OSError as exc:
                logger.warning("Skipping unreadable session file %s: %s", csv_path, exc)
        return aggregates

    def _tally_row(self, aggregates: Dict[str, Dict], row: Dict[str, str]) -> None:
        """Fold one session-CSV row into the running aggregates."""
        student_id = row.get("Student_ID", "").strip()
        if not student_id:
            return
        agg = aggregates.setdefault(student_id, {
            "name": "", "roll_no": "", "department": "",
            "present": 0, "late": 0, "absent": 0, "total": 0,
        })
        agg["name"] = row.get("Name", agg["name"]) or agg["name"]
        agg["roll_no"] = row.get("Roll_No", agg["roll_no"]) or agg["roll_no"]
        agg["department"] = row.get("Department", agg["department"]) or agg["department"]
        status = row.get("Status", "").strip()
        if status == self._status_present:
            agg["present"] += 1
        elif status == self._status_late:
            agg["late"] += 1
        elif status == self._status_absent:
            agg["absent"] += 1
        agg["total"] += 1
