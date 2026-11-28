"""Small filesystem helpers shared by services and routes."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def remove_file_quietly(path: str | os.PathLike[str]) -> bool:
    """Delete *path*; a missing file is fine. Returns True if something was deleted."""
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("Could not delete '%s': %s", path, exc)
        return False