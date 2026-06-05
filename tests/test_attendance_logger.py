"""Tests for AttendanceLogger — duplicate prevention, cooldown, Late logic."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta

import pytest

from src.attendance.logger import (
    AttendanceLogger,
    REASON_DUPLICATE,
    REASON_MARKED,
    REASON_UNKNOWN_STUDENT,
)

START = datetime(2026, 1, 1, 9, 0, 0)


@pytest.fixture
def logger(temp_config, sample_students):
    return AttendanceLogger(temp_config, students=sample_students, session_start=START, session_id="S-TEST")


def test_first_mark_present(logger):
    result = logger.mark("alice", confidence=0.9, now=START)
    assert result.accepted is True
    assert result.reason == REASON_MARKED
    assert result.status == "Present"


def test_duplicate_within_cooldown_rejected(logger):
    logger.mark("alice", now=START)
    dup = logger.mark("alice", now=START + timedelta(seconds=5))
    assert dup.accepted is False
    assert dup.reason == REASON_DUPLICATE


def test_accepted_again_after_cooldown(logger):
    cooldown = logger.cooldown_seconds
    logger.mark("alice", now=START)
    later = logger.mark("alice", now=START + timedelta(seconds=cooldown + 1))
    assert later.accepted is True


def test_late_classification(logger):
    late_after = logger.late_threshold_minutes
    result = logger.mark("bob", now=START + timedelta(minutes=late_after + 5))
    assert result.accepted is True
    assert result.status == "Late"


def test_on_time_boundary_is_present(logger):
    late_after = logger.late_threshold_minutes
    result = logger.mark("bob", now=START + timedelta(minutes=late_after))
    assert result.status == "Present"


def test_unknown_student_rejected(logger):
    result = logger.mark("ghost", now=START)
    assert result.accepted is False
    assert result.reason == REASON_UNKNOWN_STUDENT


def test_duplicate_guard_disabled(temp_config_no_guard, sample_students):
    logger = AttendanceLogger(temp_config_no_guard, students=sample_students, session_start=START)
    assert logger.mark("alice", now=START).accepted is True
    assert logger.mark("alice", now=START + timedelta(seconds=1)).accepted is True


def test_counts(logger):
    logger.mark("alice", now=START)
    logger.mark("bob", now=START + timedelta(minutes=30))  # Late
    counts = logger.counts(total_enrolled=3)
    assert counts == {"present": 1, "late": 1, "absent": 1, "total": 3}


def test_present_ids_and_records(logger):
    logger.mark("alice", now=START)
    assert logger.present_ids == ["alice"]
    assert logger.records[0].student_id == "alice"


def test_log_unknown_writes_csv(logger, temp_config):
    logger.log_unknown(confidence=0.4, now=START)
    logger.log_unknown(confidence=0.3, now=START + timedelta(seconds=1))
    path = temp_config.get_path("paths.unknowns_csv")
    assert path.exists()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["Session_ID"] == "S-TEST"
    assert logger.unknown_count == 2


@pytest.fixture
def temp_config_no_guard(config_override):
    return config_override(**{"attendance.duplicate_guard": False})
