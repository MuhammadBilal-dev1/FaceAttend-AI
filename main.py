#!/usr/bin/env python3
"""FaceAttend application entry point.

Builds the Flask app via the application factory and serves it using the host,
port, and debug settings from ``config.yaml``. Run with::

    python main.py

All other behaviour (training, capture, verification) lives in ``scripts/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when run as `python main.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.app import create_app  # noqa: E402
from src.utils.config import get_config  # noqa: E402
from src.utils.logger import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    """Configure logging and run the development server."""
    config = get_config()
    configure_logging(config)
    app = create_app(config)
    host = config.get_str("app.host", "127.0.0.1")
    port = config.get_int("app.port", 5000)
    debug = config.get_bool("app.debug", False)
    logger.info("Starting FaceAttend on http://%s:%d (debug=%s)", host, port, debug)
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
