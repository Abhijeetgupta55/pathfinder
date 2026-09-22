"""Project path resolution.

Paths in configs (map files, output directories) are written relative to the
project root so that a config means the same thing whatever directory a run is
launched from.
"""

from __future__ import annotations

from pathlib import Path

#: The project root: two levels above this file (``<root>/src/mapf/paths.py``).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | Path) -> Path:
    """Resolve ``path`` against the project root, leaving absolute paths alone."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate
