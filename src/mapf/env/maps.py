"""ASCII map files.

Format: one line per grid row, ``.`` for a free cell and ``#`` for an obstacle.
Blank lines and lines beginning with ``#`` *followed by a space* are not special
-- the format has no comment syntax, so that a stray ``#`` can never be silently
reinterpreted as anything other than an obstacle.  All rows must be the same
width.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FREE_CHAR = "."
OBSTACLE_CHAR = "#"

#: Cell values, matching pogema's ``GridConfig.FREE`` / ``OBSTACLE``.
FREE = 0
OBSTACLE = 1


class MapError(ValueError):
    """Raised when a map file is malformed."""


def parse_ascii_map(text: str, source: str = "<string>") -> np.ndarray:
    """Parse ASCII map ``text`` into an ``(H, W)`` int array of 0/1.

    Args:
        text: The raw map text.
        source: Name used in error messages.

    Returns:
        A 2-D ``numpy`` array where 1 marks an obstacle.

    Raises:
        MapError: on empty input, ragged rows, or unrecognised characters.
    """
    lines = [line.rstrip("\r") for line in text.split("\n")]
    # Trailing newline at end of file is conventional; drop only empty tail lines.
    while lines and not lines[-1]:
        lines.pop()

    if not lines:
        raise MapError(f"{source}: map is empty")

    width = len(lines[0])
    if width == 0:
        raise MapError(f"{source}: first row is empty")

    grid = np.zeros((len(lines), width), dtype=np.int64)
    for row_idx, line in enumerate(lines):
        if len(line) != width:
            raise MapError(
                f"{source}: row {row_idx} has width {len(line)}, expected {width} "
                "(all rows must be the same width)"
            )
        for col_idx, char in enumerate(line):
            if char == FREE_CHAR:
                grid[row_idx, col_idx] = FREE
            elif char == OBSTACLE_CHAR:
                grid[row_idx, col_idx] = OBSTACLE
            else:
                raise MapError(
                    f"{source}: unrecognised character {char!r} at row {row_idx}, "
                    f"column {col_idx} (expected {FREE_CHAR!r} or {OBSTACLE_CHAR!r})"
                )

    if not (grid == FREE).any():
        raise MapError(f"{source}: map has no free cells")

    return grid


def load_ascii_map(path: str | Path) -> np.ndarray:
    """Load an ASCII map file into an ``(H, W)`` int array of 0/1."""
    path = Path(path)
    if not path.is_file():
        raise MapError(f"map file not found: {path}")
    return parse_ascii_map(path.read_text(encoding="utf-8"), source=str(path))


def grid_to_ascii(grid: np.ndarray) -> str:
    """Render a 0/1 grid back to ASCII map text (inverse of :func:`parse_ascii_map`)."""
    return "\n".join(
        "".join(OBSTACLE_CHAR if cell else FREE_CHAR for cell in row) for row in grid
    )
