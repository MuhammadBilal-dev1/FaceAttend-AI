"""Enrolled-student metadata store.

Persists student records to ``data/students.json`` (path from config) as a JSON
array. Each record carries the identity fields required by attendance reports:
``id``, ``name``, ``roll_no``, ``department``, plus optional ``email`` /
``year`` and a ``capture_date`` stamped at enrolment.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.utils.config import Config, get_config
from src.utils.image_utils import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Canonical record fields. ``id`` is the primary key (matches raw_faces/<id>/).
REQUIRED_FIELDS = ("id", "name", "roll_no", "department")
OPTIONAL_FIELDS = ("email", "year", "capture_date")


class StudentError(Exception):
    """Raised for invalid student records or storage failures."""


class StudentRepository:
    """CRUD access to the enrolled-student metadata file.

    Args:
        path: Override path to the JSON store. Defaults to ``paths.students_db``.
        config: Configuration source. Defaults to the shared instance.
    """

    def __init__(self, path: Optional[str | Path] = None, config: Optional[Config] = None) -> None:
        self._config = config or get_config()
        self._path = Path(path) if path is not None else self._config.get_path("paths.students_db")
        self._date_format = self._config.get_str("reports.date_format", "%Y-%m-%d")

    @property
    def path(self) -> Path:
        """Filesystem path of the backing JSON store."""
        return self._path

    def _read(self) -> List[Dict]:
        """Load all records from disk, tolerating a missing file."""
        if not self._path.exists():
            return []
        try:
            with self._path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise StudentError(f"Could not read student store {self._path}: {exc}") from exc
        if not isinstance(data, list):
            raise StudentError(f"Student store {self._path} is corrupt (expected a list)")
        return data

    def _write(self, records: List[Dict]) -> None:
        """Persist all records to disk atomically."""
        try:
            ensure_dir(self._path.parent)
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(records, handle, indent=2, ensure_ascii=False)
            tmp.replace(self._path)
        except OSError as exc:
            raise StudentError(f"Could not write student store {self._path}: {exc}") from exc

    def all(self) -> List[Dict]:
        """Return all student records.

        Returns:
            A list of record dictionaries (possibly empty).
        """
        return self._read()

    def get(self, student_id: str) -> Optional[Dict]:
        """Return the record for ``student_id``, or ``None`` if absent.

        Args:
            student_id: Primary key to look up.

        Returns:
            The matching record, or ``None``.
        """
        return next((r for r in self._read() if str(r.get("id")) == str(student_id)), None)

    def exists(self, student_id: str) -> bool:
        """Return ``True`` if a record with ``student_id`` exists."""
        return self.get(student_id) is not None

    def count(self) -> int:
        """Return the number of enrolled students."""
        return len(self._read())

    def add(self, student: Dict, *, overwrite: bool = False, now: Optional[datetime] = None) -> Dict:
        """Insert or update a student record.

        Args:
            student: A mapping containing at least the :data:`REQUIRED_FIELDS`.
            overwrite: Replace an existing record with the same id when ``True``;
                otherwise a duplicate id raises.
            now: Timestamp source for ``capture_date`` (injectable for tests).

        Returns:
            The stored record (with ``capture_date`` populated).

        Raises:
            StudentError: If required fields are missing, or the id already
                exists and ``overwrite`` is ``False``.
        """
        missing = [f for f in REQUIRED_FIELDS if not str(student.get(f, "")).strip()]
        if missing:
            raise StudentError(f"Student record missing required field(s): {', '.join(missing)}")

        record = {k: student[k] for k in REQUIRED_FIELDS}
        for field in OPTIONAL_FIELDS:
            if field in student and student[field] is not None:
                record[field] = student[field]
        record.setdefault("capture_date", (now or datetime.now()).strftime(self._date_format))

        records = self._read()
        index = next((i for i, r in enumerate(records) if str(r.get("id")) == str(record["id"])), None)
        if index is not None:
            if not overwrite:
                raise StudentError(f"Student id '{record['id']}' already exists")
            records[index] = record
        else:
            records.append(record)
        self._write(records)
        logger.info("Stored student %s (%s)", record["id"], record["name"])
        return record

    def remove(self, student_id: str) -> bool:
        """Delete the record for ``student_id``.

        Args:
            student_id: Primary key to remove.

        Returns:
            ``True`` if a record was removed, ``False`` if none matched.
        """
        records = self._read()
        remaining = [r for r in records if str(r.get("id")) != str(student_id)]
        if len(remaining) == len(records):
            return False
        self._write(remaining)
        logger.info("Removed student %s", student_id)
        return True
