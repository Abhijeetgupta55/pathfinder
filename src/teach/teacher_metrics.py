"""Cost metrics computed in our own code, from the paths.

Deliberately not read off pogema. The sum-of-costs convention used here --
summing, over robots, the step at which each one last arrives at its goal -- is
applied identically to the achieved plan and to its lower bound, so the ratio
means something. Mixing pogema's SoC with our own bound would compare two
different conventions.

The lower bound is the sum of each robot's own shortest-path length with every
other robot removed. It is a true lower bound on sum of costs for classical
MAPF, and it is loose: no robot can finish sooner than its own shortest path,
but several usually cannot all take theirs at once.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from teach.plan_check import Path, Position

_NEIGHBOURS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def arrival_step(path: Path, goal: Position) -> int:
    """The step from which a robot is on its goal and never leaves again.

    A robot that starts on its goal arrives at 0. A robot that reaches its goal
    and later steps off has not arrived until its final, permanent stay.
    """
    goal = tuple(goal)
    last_off_goal = -1
    for time, cell in enumerate(path):
        if tuple(cell) != goal:
            last_off_goal = time
    return last_off_goal + 1


def sum_of_costs(paths: Sequence[Path], goals: Sequence[Position]) -> int:
    """Sum over robots of the step each one permanently reached its goal."""
    if len(paths) != len(goals):
        raise ValueError(f"{len(paths)} paths but {len(goals)} goals")
    return sum(arrival_step(p, g) for p, g in zip(paths, goals))


def makespan(paths: Sequence[Path], goals: Sequence[Position]) -> int:
    """The step by which the last robot permanently reached its goal."""
    if not paths:
        raise ValueError("cannot take a makespan over zero robots")
    return max(arrival_step(p, g) for p, g in zip(paths, goals))


def shortest_path_length(
    free: np.ndarray, start: Position, goal: Position
) -> int | None:
    """Breadth-first distance ignoring every other robot, or None if unreachable."""
    grid = np.asarray(free, dtype=bool)
    height, width = grid.shape
    start, goal = tuple(start), tuple(goal)
    if start == goal:
        return 0
    seen = {start}
    queue: deque[tuple[Position, int]] = deque([(start, 0)])
    while queue:
        (row, col), dist = queue.popleft()
        for d_row, d_col in _NEIGHBOURS:
            nxt = (row + d_row, col + d_col)
            if not (0 <= nxt[0] < height and 0 <= nxt[1] < width):
                continue
            if not grid[nxt] or nxt in seen:
                continue
            if nxt == goal:
                return dist + 1
            seen.add(nxt)
            queue.append((nxt, dist + 1))
    return None


def lower_bound_sum_of_costs(
    free: np.ndarray, starts: Sequence[Position], goals: Sequence[Position]
) -> int:
    """Sum of each robot's own shortest-path length, ignoring the others.

    Raises:
        ValueError: if any robot's goal is unreachable even alone, which means
            the instance itself is broken rather than merely hard.
    """
    total = 0
    for index, (start, goal) in enumerate(zip(starts, goals)):
        dist = shortest_path_length(free, start, goal)
        if dist is None:
            raise ValueError(
                f"robot {index}: goal {tuple(goal)} unreachable from {tuple(start)} "
                "even with no other robots"
            )
        total += dist
    return total


def paths_from_actions(
    starts: Sequence[Position], actions_per_robot: Sequence[Sequence[int]]
) -> list[list[Position]]:
    """Rebuild paths by integrating actions from the start cells.

    Mirrors ``ObservationGenerator.get_agent_paths`` in MAPF-GPT, which is how
    the dataset builder reconstructs what actually happened.
    """
    from teach.teacher_base import MOVES

    paths: list[list[Position]] = []
    for start, actions in zip(starts, actions_per_robot):
        row, col = int(start[0]), int(start[1])
        path: list[Position] = [(row, col)]
        for action in actions:
            d_row, d_col = MOVES[int(action)]
            row, col = row + d_row, col + d_col
            path.append((row, col))
        paths.append(path)
    return paths


@dataclass(frozen=True)
class EpisodeCosts:
    """What one episode cost, by our own accounting."""

    solved: bool
    sum_of_costs: int
    makespan: int
    lower_bound: int

    @property
    def ratio(self) -> float | None:
        """SoC over its lower bound; None when the bound is zero."""
        if self.lower_bound == 0:
            return None
        return self.sum_of_costs / self.lower_bound
