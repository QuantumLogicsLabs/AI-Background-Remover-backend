"""
Locate the AI package and make it importable.

The AI repo is checked out next to (or inside) the backend under one of a few
folder names. Every service that imports ``inference`` calls
``ensure_ai_on_path()`` first, so the lookup rules live in one place.
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_CANDIDATE_NAMES = ("AI", "AI-Background-Remover-AI")


def _candidates() -> list[Path]:
    roots = (_BACKEND_DIR.parent, _BACKEND_DIR)
    return [root / name for root in roots for name in _CANDIDATE_NAMES]


def ensure_ai_on_path() -> Path | None:
    """Add the first existing AI folder to sys.path and return it (None if absent)."""
    for candidate in _candidates():
        if candidate.exists():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    return None