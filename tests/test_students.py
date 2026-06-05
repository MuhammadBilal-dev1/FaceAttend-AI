"""Tests for StudentRepository — CRUD, validation, and persistence."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.dataset.students import StudentError, StudentRepository


@pytest.fixture
def repo(tmp_path):
    return StudentRepository(path=tmp_path / "students.json")


def _record(student_id="S1"):
    return {"id": student_id, "name": "Alice", "roll_no": "R1", "department": "CS"}


def test_add_and_get(repo):
    stored = repo.add(_record())
    assert stored["id"] == "S1"
    assert "capture_date" in stored
    assert repo.get("S1")["name"] == "Alice"


def test_exists_and_count(repo):
    assert repo.exists("S1") is False
    repo.add(_record())
    assert repo.exists("S1") is True
    assert repo.count() == 1


def test_capture_date_injected(repo):
    stored = repo.add(_record(), now=datetime(2026, 1, 2))
    assert stored["capture_date"] == "2026-01-02"


def test_optional_fields_preserved(repo):
    stored = repo.add({**_record(), "email": "a@b.edu", "year": "2"})
    assert stored["email"] == "a@b.edu"
    assert stored["year"] == "2"


def test_duplicate_raises(repo):
    repo.add(_record())
    with pytest.raises(StudentError):
        repo.add(_record())


def test_overwrite_allows_duplicate(repo):
    repo.add(_record())
    updated = repo.add({**_record(), "name": "Alice 2"}, overwrite=True)
    assert updated["name"] == "Alice 2"
    assert repo.count() == 1


def test_missing_required_field_raises(repo):
    with pytest.raises(StudentError):
        repo.add({"id": "S2", "name": "NoRoll"})


def test_remove(repo):
    repo.add(_record())
    assert repo.remove("S1") is True
    assert repo.remove("S1") is False
    assert repo.count() == 0


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "students.json"
    StudentRepository(path=path).add(_record())
    assert StudentRepository(path=path).get("S1")["name"] == "Alice"


def test_read_missing_file_returns_empty(tmp_path):
    assert StudentRepository(path=tmp_path / "absent.json").all() == []


def test_corrupt_file_raises(tmp_path):
    path = tmp_path / "students.json"
    path.write_text("{ not valid json", encoding="utf-8")
    with pytest.raises(StudentError):
        StudentRepository(path=path).all()


def test_non_list_file_raises(tmp_path):
    path = tmp_path / "students.json"
    path.write_text('{"id": "S1"}', encoding="utf-8")
    with pytest.raises(StudentError):
        StudentRepository(path=path).all()
