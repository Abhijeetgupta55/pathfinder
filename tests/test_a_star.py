"""A* tests against tiny instances whose optimum is verifiable by inspection."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from mapf.env.maps import parse_ascii_map
from mapf.planners.a_star import (
    NEIGHBOUR_DELTAS,
    AStarPlanner,
    PathNotFoundError,
    manhattan,
)


@pytest.fixture
def planner() -> AStarPlanner:
    return AStarPlanner()


def bfs_distance(grid: np.ndarray, start, goal) -> int | None:
    """Ground-truth shortest distance, computed by breadth-first search."""
    height, width = grid.shape
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        (row, col), dist = queue.popleft()
        if (row, col) == goal:
            return dist
        for d_row, d_col in NEIGHBOUR_DELTAS:
            nxt = (row + d_row, col + d_col)
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and grid[nxt] == 0
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def assert_valid_path(grid: np.ndarray, path, start, goal) -> None:
    """The path starts and ends where it should and only takes legal unit steps."""
    assert path[0] == start
    assert path[-1] == goal
    for cell in path:
        assert grid[cell] == 0, f"path passes through obstacle at {cell}"
    for before, after in zip(path, path[1:]):
        delta = (after[0] - before[0], after[1] - before[1])
        assert delta in NEIGHBOUR_DELTAS, f"illegal step {before} -> {after}"
    assert len(set(path)) == len(path), "optimal path must not revisit a cell"


# --- hand-checked optima on the 5x5 grid ------------------------------------
#
#     col 01234
#  row 0 .....
#      1 .###.
#      2 .....
#      3 .###.
#      4 .....


@pytest.mark.parametrize(
    "start, goal, expected_cost, why",
    [
        ((0, 0), (0, 4), 4, "straight along the open top row"),
        ((0, 0), (4, 0), 4, "straight down the open left column"),
        ((0, 0), (4, 4), 8, "down column 0 then along row 4; Manhattan is tight"),
        ((0, 1), (2, 1), 4, "shelf at (1,1) forces a detour via column 0"),
        ((0, 2), (2, 2), 6, "centre column is walled; detour via column 0 or 4"),
        ((0, 0), (2, 4), 6, "down column 0 to row 2, then across row 2"),
        ((2, 2), (2, 2), 0, "already at the goal"),
    ],
)
def test_hand_checked_optimal_costs(planner, grid_5x5, start, goal, expected_cost, why):
    result = planner.plan(grid_5x5, start, goal)
    assert result.cost == expected_cost, why
    assert_valid_path(grid_5x5, result.path, start, goal)


def test_start_equals_goal_returns_single_cell_path(planner, grid_5x5):
    result = planner.plan(grid_5x5, (0, 0), (0, 0))
    assert result.path == ((0, 0),)
    assert result.cost == 0


def test_detour_path_is_exactly_the_expected_cells(planner, grid_5x5):
    """The (0,1) -> (2,1) detour has a unique optimal route, so pin it exactly."""
    result = planner.plan(grid_5x5, (0, 1), (2, 1))
    assert result.path == ((0, 1), (0, 0), (1, 0), (2, 0), (2, 1))


# --- error handling ---------------------------------------------------------


def test_unreachable_goal_raises(planner):
    grid = parse_ascii_map(".#.\n.#.\n.#.", source="split")
    with pytest.raises(PathNotFoundError, match="no path"):
        planner.plan(grid, (0, 0), (0, 2))


def test_start_on_obstacle_raises(planner, grid_5x5):
    with pytest.raises(ValueError, match="start .* lies on an obstacle"):
        planner.plan(grid_5x5, (1, 1), (0, 0))


def test_goal_on_obstacle_raises(planner, grid_5x5):
    with pytest.raises(ValueError, match="goal .* lies on an obstacle"):
        planner.plan(grid_5x5, (0, 0), (1, 1))


def test_out_of_bounds_raises(planner, grid_5x5):
    with pytest.raises(ValueError, match="outside the 5x5 grid"):
        planner.plan(grid_5x5, (0, 0), (0, 5))


def test_plan_all_rejects_mismatched_lengths(planner, grid_5x5):
    with pytest.raises(ValueError, match="2 starts but 1 goals"):
        planner.plan_all(grid_5x5, ((0, 0), (0, 1)), ((0, 2),))


# --- properties -------------------------------------------------------------


def test_heuristic_is_manhattan():
    assert manhattan((0, 0), (3, 4)) == 7
    assert manhattan((3, 4), (0, 0)) == 7
    assert manhattan((2, 2), (2, 2)) == 0


@pytest.mark.parametrize("seed", range(8))
def test_matches_bfs_optimum_on_random_grids(planner, seed):
    """A* with an admissible heuristic must return a true shortest path."""
    rng = np.random.default_rng(seed)
    grid = rng.binomial(1, 0.25, (12, 12)).astype(np.int64)
    grid[0, 0] = 0
    grid[11, 11] = 0
    start, goal = (0, 0), (11, 11)

    expected = bfs_distance(grid, start, goal)
    if expected is None:
        with pytest.raises(PathNotFoundError):
            planner.plan(grid, start, goal)
        return

    result = planner.plan(grid, start, goal)
    assert result.cost == expected
    assert_valid_path(grid, result.path, start, goal)


def test_expansion_is_deterministic(planner, grid_5x5):
    """Repeated planning returns an identical path and expansion count."""
    first = planner.plan(grid_5x5, (0, 0), (4, 4))
    for _ in range(5):
        again = planner.plan(grid_5x5, (0, 0), (4, 4))
        assert again.path == first.path
        assert again.expanded == first.expanded
