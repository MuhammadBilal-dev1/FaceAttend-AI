"""Flask application factory and shared service container for FaceAttend.

``create_app`` builds the Flask app, wires the API and UI blueprints, and
attaches a :class:`Services` container holding the long-lived backend objects
(student store, recogniser, session manager, reporter). Blueprints reach these
via :func:`services` / ``current_app``.
"""

from __future__ import annotations

import os
from typing import Optional

from flask import Flask, current_app

from src.attendance.reporter import ReportExporter
from src.attendance.session import SessionManager
from src.core.model_store import ModelStore
from src.core.recogniser import FaceRecogniser, FaceRecogniserError
from src.dataset.students import StudentRepository
from src.utils.config import Config, get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_EXTENSION_KEY = "faceattend"
_SECRET_ENV_VAR = "FACEATTEND_SECRET_KEY"


class Services:
    """Long-lived backend objects shared across requests.

    Args:
        config: Configuration source. Defaults to the shared instance.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        self.students = StudentRepository(config=self.config)
        self.model_store = ModelStore(self.config)
        self.reporter = ReportExporter(config=self.config, students=self.students.all())
        self.recogniser: Optional[FaceRecogniser] = None
        self.sessions = SessionManager(config=self.config, students=self.students.all())
        self.reload_model()

    @property
    def has_model(self) -> bool:
        """Whether a trained recogniser is currently loaded."""
        return self.recogniser is not None and self.recogniser.is_trained

    def reload_model(self) -> bool:
        """(Re)load the latest trained model into the recogniser, if any.

        Returns:
            ``True`` if a model is now loaded, ``False`` otherwise.
        """
        path = self.model_store.latest_model_path()
        if path is None:
            self.recogniser = None
            self.sessions.recogniser = None
            return False
        try:
            recogniser = FaceRecogniser(self.config)
            recogniser.load(path)
        except FaceRecogniserError as exc:
            logger.error("Could not load model %s: %s", path, exc)
            self.recogniser = None
            self.sessions.recogniser = None
            return False
        self.recogniser = recogniser
        self.sessions.recogniser = recogniser
        logger.info("Loaded recognition model with %d subject(s)", recogniser.num_subjects)
        return True

    def refresh_roster(self) -> None:
        """Re-read the roster from disk into the reporter and session manager."""
        roster = self.students.all()
        self.reporter = ReportExporter(config=self.config, students=roster)
        if not self.sessions.is_active:
            self.sessions.set_roster(roster)


def services() -> Services:
    """Return the :class:`Services` container bound to the current app."""
    return current_app.extensions[_EXTENSION_KEY]


def create_app(config: Optional[Config] = None) -> Flask:
    """Build and configure the FaceAttend Flask application.

    Args:
        config: Configuration source. Defaults to the shared instance.

    Returns:
        A configured :class:`flask.Flask` application.
    """
    cfg = config or get_config()
    app = Flask(
        __name__,
        template_folder="ui/templates",
        static_folder="ui/static",
    )
    app.secret_key = os.environ.get(_SECRET_ENV_VAR) or cfg.get_str("app.secret_key", "dev-only-change-me")
    app.config["FACEATTEND_CONFIG"] = cfg

    app.extensions[_EXTENSION_KEY] = Services(cfg)

    # Register blueprints (imported here to avoid import cycles).
    from src.api.routes import api_bp
    from src.ui.views import ui_bp

    app.register_blueprint(api_bp, url_prefix=cfg.get_str("api.prefix", "/api/v1"))
    app.register_blueprint(ui_bp)

    logger.info("FaceAttend app created (model loaded: %s)", app.extensions[_EXTENSION_KEY].has_model)
    return app
