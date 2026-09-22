"""Tests for ASCII map parsing and the bundled warehouse map."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from mapf.env.maps import MapError, grid_to_ascii, load_ascii_map, parse_ascii_map
from mapf.paths import PROJECT_ROOT

WAREHOUSE = PROJECT_ROOT / "maps" / "warehouse_30x30.map"


def test_parses_free_and_obstacle_cells():
    grid = parse_ascii_map(".#\n#.")
    assert grid.tolist() == [[0, 1], [1, 0]]


def test_trailing_newline_is_ignored():
    assert parse_ascii_map(".#\n#.\n").shape == (2, 2)


def test_ascii_round_trips():
    grid = parse_ascii_map("..#.\n.##.\n....")
    assert grid_to_ascii(grid) == "..#.\n.##.\n...."


def test_ragged_rows_raise():
    with pytest.raises(MapError, match="row 1 has width 3, expected 4"):
        parse_ascii_map("....\n...")


def test_unknown_character_raises():
    with pytest.raises(MapError, match=r"unrecognised character 'X'"):
        parse_ascii_map("..\n.X")


def test_empty_map_raises():
    with pytest.raises(MapError, match="map is empty"):
        parse_ascii_map("\n\n")


def test_fully_blocked_map_raises():
    with pytest.raises(MapError, match="no free cells"):
        parse_ascii_map("##\n##")


def test_missing_file_raises():
    with pytest.raises(MapError, match="map file not found"):
        load_ascii_map(PROJECT_ROOT / "maps" / "does_not_exist.map")


# --- the bundled warehouse map ---------------------------------------------


def test_warehouse_map_is_30x30():
    grid = load_ascii_map(WAREHOUSE)
    assert grid.shape == (30, 30)


def test_warehouse_map_has_shelves_and_aisles():
    grid = load_ascii_map(WAREHOUSE)
    obstacles = int(grid.sum())
    assert obstacles == 320, "four bands of four 4x5 shelf blocks"
    assert 0.3 < obstacles / grid.size < 0.4


def test_warehouse_free_space_is_fully_connected():
    """Every free cell must be reachable, or some agents would have no path."""
    grid = load_ascii_map(WAREHOUSE)
    free = [tuple(cell) for cell in np.argwhere(grid == 0)]
    start = free[0]

    seen = {start}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (row + d_row, col + d_col)
            if (
                0 <= nxt[0] < grid.shape[0]
                and 0 <= nxt[1] < grid.shape[1]
                and grid[nxt] == 0
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append(nxt)

    assert len(seen) == len(free)


def test_warehouse_perimeter_is_a_clear_travel_lane():
    grid = load_ascii_map(WAREHOUSE)
    assert grid[0].sum() == 0 and grid[-1].sum() == 0
    assert grid[:, 0].sum() == 0 and grid[:, -1].sum() == 0
