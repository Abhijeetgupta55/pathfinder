"""Single-agent A* on a 4-connected grid.

Implements A* as described in:

    P. E. Hart, N. J. Nilsson and B. Raphael, "A Formal Basis for the Heuristic
    Determination of Minimum Cost Paths", IEEE Transactions on Systems Science
    and Cybernetics, 4(2):100-107, 1968.  Sections 3 (the algorithm) and 4
    (admissibility, which the Manhattan heuristic satisfies on a 4-connected
    unit-cost grid).

Each agent is planned independently against the static obstacles only; other
agents are invisible to the planner.  On a shared map this necessarily produces
conflicting plans, which is the intended phase-1 baseline.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from mapf.env.maps import FREE

#: A map-local ``(row, col)`` grid cell.
Position = tuple[int, int]

#: Neighbour displacements, in a fixed order so expansion is deterministic.
#: Matches the non-"stay" entries of ``mapf.env.scenario.MOVES``.
NEIGHBOUR_DELTAS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


class PathNotFoundError(RuntimeError):
    """Raised when no path exists between a start and a goal."""


@dataclass(frozen=True)
class PlanResult:
    """A single agent's plan."""

    path: tuple[Position, ...]
    expanded: int

    @property
    def cost(self) -> int:
        """Number of moves in the path (0 for a start that is already the goal)."""
        return len(self.path) - 1


def manhattan(a: Position, b: Position) -> int:
    """L1 distance, the admissible heuristic for a 4-connected unit-cost grid."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class AStarPlanner:
    """Plans one agent at a time, ignoring all other agents.

    The open list is ordered by ``(f, h, row, col)``.  Including the full cell in
    the key makes expansion order a total function of the grid, start and goal --
    never of dictionary or insertion order -- so repeated runs are identical.
    """

    name = "a_star"

    def plan(self, obstacles: np.ndarray, start: Position, goal: Position) -> PlanResult:
        """Find a shortest path from ``start`` to ``goal``.

        Args:
            obstacles: ``(H, W)`` array where nonzero marks an obstacle.
            start: Map-local start cell.
            goal: Map-local goal cell.

        Returns:
            A :class:`PlanResult` whose ``path`` includes both ``start`` and ``goal``.

        Raises:
            ValueError: if a cell is out of bounds or blocked.
            PathNotFoundError: if the goal is unreachable.
        """
        height, width = obstacles.shape
        self._check_cell(obstacles, start, "start", height, width)
        self._check_cell(obstacles, goal, "goal", height, width)

        if start == goal:
            return PlanResult(path=(start,), expanded=0)

        g_score: dict[Position, int] = {start: 0}
        came_from: dict[Position, Position] = {}
        closed: set[Position] = set()
        open_heap: list[tuple[int, int, int, int]] = []
        h_start = manhattan(start, goal)
        heapq.heappush(open_heap, (h_start, h_start, start[0], start[1]))
        expanded = 0

        while open_heap:
            _, _, row, col = heapq.heappop(open_heap)
            current = (row, col)
            if current in closed:
                continue
            closed.add(current)
            expanded += 1

            if current == goal:
                return PlanResult(path=self._reconstruct(came_from, goal), expanded=expanded)

            tentative_g = g_score[current] + 1
            for d_row, d_col in NEIGHBOUR_DELTAS:
                neighbour = (row + d_row, col + d_col)
                n_row, n_col = neighbour
                if not (0 <= n_row < height and 0 <= n_col < width):
                    continue
                if obstacles[n_row, n_col] != FREE:
                    continue
                if neighbour in closed:
                    continue
                if tentative_g < g_score.get(neighbour, np.iinfo(np.int64).max):
                    g_score[neighbour] = tentative_g
                    came_from[neighbour] = current
                    h = manhattan(neighbour, goal)
                    heapq.heappush(open_heap, (tentative_g + h, h, n_row, n_col))

        raise PathNotFoundError(f"no path from {start} to {goal}")

    def plan_all(
        self,
        obstacles: np.ndarray,
        starts: tuple[Position, ...],
        goals: tuple[Position, ...],
    ) -> tuple[PlanResult, ...]:
        """Plan every agent independently, in agent-index order."""
        if len(starts) != len(goals):
            raise ValueError(f"{len(starts)} starts but {len(goals)} goals")
        return tuple(
            self.plan(obstacles, start, goal) for start, goal in zip(starts, goals)
        )

    @staticmethod
    def _check_cell(
        obstacles: np.ndarray, cell: Position, label: str, height: int, width: int
    ) -> None:
        row, col = cell
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError(f"{label} {cell} is outside the {height}x{width} grid")
        if obstacles[row, col] != FREE:
            raise ValueError(f"{label} {cell} lies on an obstacle")

    @staticmethod
    def _reconstruct(came_from: dict[Position, Position], goal: Position) -> tuple[Position, ...]:
        path = [goal]
        node = goal
        while node in came_from:
            node = came_from[node]
            path.append(node)
        path.reverse()
        return tuple(path)
