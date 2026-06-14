"""Integration tests for the Flask app: JSON API and server-rendered UI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import cv2
import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STUDENT = {"id": "alice", "name": "Alice Adams", "roll_no": "CS-001", "department": "Computer Science"}


class _FakeCascade:
    """A deterministic Haar-cascade stand-in for video-feed tests."""

    def empty(self) -> bool:
        """Return ``False`` so the feed accepts this fake cascade."""
        return False

    def detectMultiScale(  # noqa: N802 - mirrors cv2 API
        self, *args: Any, **kwargs: Any
    ) -> List[Tuple[int, int, int, int]]:
        """Return one stable face box."""
        return [(20, 20, 160, 160)]


class _FakeLBPH:
    """A deterministic LBPH recogniser stand-in for video-feed tests."""

    def read(self, path: str) -> None:
        """Accept any path; the fake model file existence is tested elsewhere."""

    def predict(self, face: Any) -> Tuple[int, float]:
        """Return label 0 with an accepted LBPH distance."""
        return 0, 50.0


def _seed_raw_faces(app):
    """Copy the synthetic subject fixtures into the app's raw_faces dir."""
    svc = app.extensions["faceattend"]
    raw_dir = svc.config.get_path("paths.raw_faces_dir")
    for kind in ("alice", "bob"):
        dest = raw_dir / kind
        dest.mkdir(parents=True, exist_ok=True)
        for png in (FIXTURES / "subjects" / kind).glob("*.png"):
            shutil.copy(png, dest / png.name)


# -- Health -------------------------------------------------------------------

def test_health(client):
    body = client.get("/api/v1/health").get_json()
    assert body["status"] == "ok"
    assert body["has_model"] is False
    assert body["students_enrolled"] == 0


# -- Students -----------------------------------------------------------------

def test_student_crud(client):
    assert client.post("/api/v1/students", json=STUDENT).status_code == 201
    listing = client.get("/api/v1/students").get_json()["students"]
    assert len(listing) == 1
    assert client.get("/api/v1/students/alice").get_json()["name"] == "Alice Adams"
    assert client.delete("/api/v1/students/alice").status_code == 200
    assert client.get("/api/v1/students/alice").status_code == 404


def test_student_validation_errors(client):
    assert client.post("/api/v1/students", json={"name": "x"}).status_code == 400  # missing fields
    client.post("/api/v1/students", json=STUDENT)
    assert client.post("/api/v1/students", json=STUDENT).status_code == 400         # duplicate
    assert client.delete("/api/v1/students/ghost").status_code == 404


def test_capture_endpoint_saves_faces(auth_client, app, fake_camera_factory, monkeypatch):
    fake_camera_factory(monkeypatch, max_reads=500)
    response = auth_client.get("/api/v1/capture?student_id=alice")
    assert response.status_code == 200
    body = response.get_json()
    assert body["complete"] is True
    assert body["captured"] == body["target"]
    raw_dir = app.extensions["faceattend"].config.get_path("paths.raw_faces_dir")
    assert len(list((raw_dir / "alice").glob("*.png"))) == body["target"]


def test_capture_endpoint_reports_camera_busy(auth_client, app, fake_camera_factory, monkeypatch):
    from src.utils.camera import camera_handle

    fake_camera_factory(monkeypatch, max_reads=500)
    svc = app.extensions["faceattend"]
    svc.config._data["ui"]["registration_capture"]["camera_lock_timeout_seconds"] = 0.01
    with camera_handle(svc.config):
        response = auth_client.get("/api/v1/capture?student_id=alice")
    assert response.status_code == 409
    assert response.get_json()["error"] == "CameraBusy"


def test_non_object_json_body_returns_400_not_500(client):
    # A top-level JSON array must be tolerated as an empty body, not crash.
    assert client.post("/api/v1/students", json=[1, 2, 3]).status_code == 400
    client.post("/api/v1/students", json=STUDENT)
    client.post("/api/v1/sessions", json={"name": "S"})
    assert client.post("/api/v1/sessions/current/mark", json=[1]).status_code == 400


# -- Training -----------------------------------------------------------------

def test_training_status_untrained(client):
    assert client.get("/api/v1/training").get_json() == {"trained": False}


def test_training_no_data_returns_400(client):
    assert client.post("/api/v1/training/run").status_code == 400


def test_training_success(client, app):
    _seed_raw_faces(app)
    response = client.post("/api/v1/training/run")
    assert response.status_code == 200
    manifest = response.get_json()["manifest"]
    assert manifest["num_subjects"] == 2
    assert client.get("/api/v1/health").get_json()["has_model"] is True
    assert client.get("/api/v1/training").get_json()["trained"] is True


# -- Sessions -----------------------------------------------------------------

def test_session_lifecycle(client):
    client.post("/api/v1/students", json=STUDENT)
    start = client.post("/api/v1/sessions", json={"name": "CS-401"})
    assert start.status_code == 201
    assert client.post("/api/v1/sessions", json={"name": "again"}).status_code == 409  # already active

    current = client.get("/api/v1/sessions/current").get_json()
    assert current["active"] is True

    marked = client.post("/api/v1/sessions/current/mark", json={"student_id": "alice"})
    assert marked.get_json()["accepted"] is True
    assert client.post("/api/v1/sessions/current/mark", json={}).status_code == 400  # missing id

    end = client.post("/api/v1/sessions/current/end")
    assert end.status_code == 200
    assert end.get_json()["counts"]["present"] == 1


def test_session_inactive_paths(client):
    assert client.get("/api/v1/sessions/current").get_json() == {"active": False}
    assert client.post("/api/v1/sessions/current/mark", json={"student_id": "alice"}).status_code == 409
    assert client.post("/api/v1/sessions/current/end").status_code == 409


# -- Reports ------------------------------------------------------------------

def test_summary_download(client):
    response = client.get("/api/v1/reports/summary")
    assert response.status_code == 200
    assert b"Student_ID" in response.data


def test_summary_bad_month(client):
    assert client.get("/api/v1/reports/summary?month=2026-13-99").status_code == 400


def test_session_download_not_found(client):
    assert client.get("/api/v1/reports/session/2099-01-01/nope").status_code == 404


# -- UI -----------------------------------------------------------------------

def test_login_page_renders(client):
    response = client.get("/login")
    assert response.status_code == 200
    assert b"FaceAttend" in response.data


def test_protected_route_redirects_when_unauthenticated(client):
    assert client.get("/dashboard").status_code == 302


@pytest.mark.parametrize("path", ["/", "/dashboard", "/register", "/attendance", "/reports", "/settings"])
def test_authenticated_pages_render(auth_client, path):
    response = auth_client.get(path)
    assert response.status_code == 200
    assert b"<!DOCTYPE html>" in response.data or b"<!doctype html>" in response.data
    assert b"FaceAttend" in response.data


def test_live_attendance_template_uses_video_feed(auth_client):
    response = auth_client.get("/attendance")
    assert response.status_code == 200
    assert b"/video_feed" in response.data


def test_video_feed_camera_unavailable_returns_frame(auth_client, fake_camera_factory, monkeypatch):
    fake_camera_factory(monkeypatch, opened=False)
    response = auth_client.get("/video_feed")
    try:
        chunk = next(response.response)
    finally:
        response.close()
    assert response.status_code == 200
    assert b"--frame" in chunk
    assert b"Content-Type: image/jpeg" in chunk


def test_video_feed_marks_recognised_student_once(
    auth_client, app, fake_camera_factory, face_image, monkeypatch
):
    svc = app.extensions["faceattend"]
    svc.students.add(STUDENT)
    svc.refresh_roster()
    svc.sessions.start_session("CS-401")

    model_path = svc.config.get_path("paths.trained_model_dir") / "face_model_test.yml"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("fake lbph model", encoding="utf-8")
    model_path.with_suffix(".labels.json").write_text(
        json.dumps({"label_names": {"0": "alice"}}),
        encoding="utf-8",
    )
    svc.model_store.write_manifest({"model_file": model_path.name, "label_names": {"0": "alice"}})

    monkeypatch.setattr(cv2, "CascadeClassifier", lambda path: _FakeCascade())
    monkeypatch.setattr(
        cv2,
        "face",
        SimpleNamespace(LBPHFaceRecognizer_create=lambda **kwargs: _FakeLBPH()),
        raising=False,
    )
    camera = fake_camera_factory(monkeypatch, frame=face_image, max_reads=2)

    response = auth_client.get("/video_feed")
    try:
        first = next(response.response)
        second = next(response.response)
    finally:
        response.close()

    assert b"--frame" in first
    assert b"--frame" in second
    assert svc.sessions.current is not None
    assert [record.student_id for record in svc.sessions.current.attendance.records] == ["alice"]
    assert camera.released is True


def test_ui_register_creates_student(auth_client, app):
    response = auth_client.post("/register", data={
        "name": "Dana Doe", "student_id": "CS-9", "department": "cs",
        "email": "dana@uni.edu", "year": "2",
    })
    assert response.status_code == 302
    assert app.extensions["faceattend"].students.exists("CS-9")


def test_ui_session_start_and_end(auth_client):
    assert auth_client.post("/attendance/start", data={"name": "CS-401"}).status_code == 302
    assert auth_client.get("/attendance").status_code == 200
    assert auth_client.post("/attendance/end").status_code == 302


def test_logout(auth_client):
    assert auth_client.get("/logout").status_code == 302
    # After logout, protected pages redirect again.
    assert auth_client.get("/dashboard").status_code == 302


@pytest.mark.parametrize("evil", ["https://evil.example.com", "//evil.example.com/x", "http:/\\evil"])
def test_login_blocks_open_redirect(client, evil):
    response = client.post(f"/login?next={evil}", data={"email": "a@b.com", "password": "x"})
    assert response.status_code == 302
    assert "evil.example.com" not in response.headers["Location"]


def test_login_honours_safe_next(client):
    response = client.post("/login?next=/reports", data={"email": "a@b.com", "password": "x"})
    assert response.headers["Location"].endswith("/reports")
