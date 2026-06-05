"""Tests for ReportExporter — CSV columns, date formatting, aggregation."""

from __future__ import annotations

import csv
from datetime import datetime

import pytest

from src.attendance.logger import AttendanceRecord
from src.attendance.reporter import ReportExporter

SESSION_COLUMNS = ["Student_ID", "Name", "Roll_No", "Department", "Time_In", "Status"]
DAY = datetime(2026, 6, 5)


@pytest.fixture
def exporter(sample_students, tmp_path):
    return ReportExporter(students=sample_students, attendance_dir=tmp_path)


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        return next(reader), list(reader)


def test_session_csv_columns_and_rows(exporter, sample_students):
    records = [
        AttendanceRecord("alice", "Present", datetime(2026, 6, 5, 9, 1)),
        {"student_id": "bob", "status": "Late", "time_in": datetime(2026, 6, 5, 9, 30)},
    ]
    path = exporter.export_session("sess1", records, date=DAY, all_students=sample_students)
    header, rows = _read(path)
    assert header == SESSION_COLUMNS
    assert len(rows) == 3  # alice present, bob late, carol absent


def test_session_csv_includes_absent(exporter, sample_students):
    path = exporter.export_session("sess1", [], date=DAY, all_students=sample_students)
    _header, rows = _read(path)
    statuses = {row[0]: row[5] for row in rows}
    assert statuses == {"alice": "Absent", "bob": "Absent", "carol": "Absent"}


def test_time_formatting(exporter, sample_students):
    records = [AttendanceRecord("alice", "Present", datetime(2026, 6, 5, 9, 1))]
    path = exporter.export_session("sess1", records, date=DAY, all_students=sample_students)
    _header, rows = _read(path)
    by_id = {row[0]: row for row in rows}
    assert by_id["alice"][4] == "09:01 AM"   # Time_In formatted
    assert by_id["carol"][4] == "--:--"      # absent placeholder


def test_rows_sorted_by_student_id(exporter, sample_students):
    _header, rows = _read(exporter.export_session("s", [], date=DAY, all_students=sample_students))
    ids = [row[0] for row in rows]
    assert ids == sorted(ids)


def test_path_layout(exporter, sample_students, tmp_path):
    path = exporter.export_session("sess-x", [], date=DAY, all_students=sample_students)
    assert path.parent.name == "2026-06-05"
    assert path.name == "sess-x.csv"


def test_export_summary_aggregates(exporter, sample_students):
    # Two sessions on the same month: alice present both, bob late then absent, carol absent both.
    exporter.export_session("s1", [
        AttendanceRecord("alice", "Present", datetime(2026, 6, 5, 9, 0)),
        AttendanceRecord("bob", "Late", datetime(2026, 6, 5, 9, 30)),
    ], date=datetime(2026, 6, 5), all_students=sample_students)
    exporter.export_session("s2", [
        AttendanceRecord("alice", "Present", datetime(2026, 6, 6, 9, 0)),
    ], date=datetime(2026, 6, 6), all_students=sample_students)

    summary_path = exporter.export_summary(month=datetime(2026, 6, 1))
    assert summary_path.name == "summary_2026-06.csv"
    with summary_path.open(newline="", encoding="utf-8") as handle:
        rows = {r["Student_ID"]: r for r in csv.DictReader(handle)}
    assert rows["alice"]["Sessions_Present"] == "2"
    assert rows["alice"]["Total_Sessions"] == "2"
    assert rows["alice"]["Attendance_Rate"] == "100.0%"
    assert rows["bob"]["Sessions_Late"] == "1"
    assert rows["bob"]["Sessions_Absent"] == "1"
    assert rows["carol"]["Attendance_Rate"] == "0.0%"


def test_export_summary_empty_month(exporter):
    path = exporter.export_summary(month=datetime(2099, 1, 1))
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == []
