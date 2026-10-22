"""Independent validity checker for multi-robot plans.

Deliberately written from the problem definition rather than from any solver's
internals, so that a bug shared with a solver cannot hide here. Nothing in this
module imports LaCAM, EECBS, PIBT or pogema.

What counts as a valid plan, for classical MAPF on a 4-connected grid:

- every robot's path starts at its start cell;
- every step is a wait or a move to a 4-neighbour, and never onto an obstacle
  or off the grid;
- no two robots occupy the same cell at the same time (vertex conflict);
- no two robots exchange cells in one step (swap / edge conflict);
- every robot is on its goal at the end.

Robots that reach the end of their path stay on their final cell forever, so a
short path is padded by holding position. That is what makes "following" legal:
robot B may move into the cell robot A is leaving in the same step, because the
cells are compared after the step, not during it. Chains of followers are fine.

Conflict definitions follow the standard formulation in Stern et al., "Multi-Agent
Pathfinding: Definitions, Variants, and Benchmarks", SoCS 2019, section 3 (vertex
and swapping conflicts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

#: A map-local ``(row, col)`` cell.
Position = tuple[int, int]

#: One robot's path: its cell at each time step, starting at t = 0.
Path = Sequence[Position]

#: The four grid moves plus waiting.
_STEP_DELTAS: frozenset[Position] = frozenset(
    {(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)}
)


@dataclass(frozen=True)
class Violation:
    """One rule broken, located precisely enough to reproduce it."""

    kind: str
    robot: int
    time: int
    detail: str
    other_robot: int | None = None

    def __str__(self) -> str:
        who = f"robot {self.robot}"
        if self.other_robot is not None:
            who += f" and robot {self.other_robot}"
        return f"[{self.kind}] t={self.time} {who}: {self.detail}"


def position_at(path: Path, time: int) -> Position:
    """Where a robot is at ``time``, holding its last cell once the path ends."""
    if not path:
        raise ValueError("path is empty")
    if time < 0:
        raise ValueError(f"time must be >= 0, got {time}")
    return tuple(path[min(time, len(path) - 1)])  # type: ignore[return-value]


def plan_horizon(paths: Sequence[Path]) -> int:
    """The last time step at which anything can still move."""
    return max((len(p) for p in paths), default=1) - 1


def check_plan(
    free: np.ndarray,
    starts: Sequence[Position],
    goals: Sequence[Position],
    paths: Sequence[Path],
) -> list[Violation]:
    """Check a complete plan and return every violation found.

    Args:
        free: ``(H, W)`` boolean-ish array, truthy where a robot may stand.
        starts: Each robot's start cell.
        goals: Each robot's goal cell.
        paths: Each robot's path as a sequence of cells from t = 0.

    Returns:
        All violations, ordered by time then robot. Empty means the plan is valid.

    Raises:
        ValueError: if the inputs are not self-consistent (differing robot
            counts, an empty path), which is a caller bug rather than a plan
            defect and must not be reported as a mere violation.
    """
    grid = np.asarray(free)
    if grid.ndim != 2:
        raise ValueError(f"free must be 2-D, got shape {grid.shape}")
    if not (len(starts) == len(goals) == len(paths)):
        raise ValueError(
            f"mismatched robot counts: {len(starts)} starts, {len(goals)} goals, "
            f"{len(paths)} paths"
        )
    for robot, path in enumerate(paths):
        if len(path) == 0:
            raise ValueError(f"robot {robot} has an empty path")

    violations: list[Violation] = []
    violations.extend(_check_starts(starts, paths))
    violations.extend(_check_steps(grid, paths))
    violations.extend(_check_conflicts(paths))
    violations.extend(_check_goals(goals, paths))
    violations.sort(key=lambda v: (v.time, v.robot, v.kind))
    return violations


def _check_starts(starts: Sequence[Position], paths: Sequence[Path]) -> Iterable[Violation]:
    for robot, (start, path) in enumerate(zip(starts, paths)):
        actual = tuple(path[0])
        if actual != tuple(start):
            yield Violation(
                kind="wrong_start", robot=robot, time=0,
                detail=f"path begins at {actual}, expected start {tuple(start)}",
            )


def _check_steps(grid: np.ndarray, paths: Sequence[Path]) -> Iterable[Violation]:
    height, width = grid.shape
    for robot, path in enumerate(paths):
        for time, cell in enumerate(path):
            row, col = cell
            if not (0 <= row < height and 0 <= col < width):
                yield Violation(
                    kind="off_grid", robot=robot, time=time,
                    detail=f"{tuple(cell)} is outside the {height}x{width} grid",
                )
                continue
            if not grid[row, col]:
                yield Violation(
                    kind="obstacle", robot=robot, time=time,
                    detail=f"{tuple(cell)} is not a free cell",
                )
        for time in range(1, len(path)):
            before, after = tuple(path[time - 1]), tuple(path[time])
            delta = (after[0] - before[0], after[1] - before[1])
            if delta not in _STEP_DELTAS:
                yield Violation(
                    kind="teleport", robot=robot, time=time,
                    detail=f"{before} -> {after} is not a wait or 4-neighbour move",
                )


def _check_conflicts(paths: Sequence[Path]) -> Iterable[Violation]:
    horizon = plan_horizon(paths)
    num_robots = len(paths)

    for time in range(horizon + 1):
        occupied: dict[Position, int] = {}
        for robot in range(num_robots):
            cell = position_at(paths[robot], time)
            if cell in occupied:
                yield Violation(
                    kind="vertex_conflict", robot=occupied[cell], time=time,
                    other_robot=robot, detail=f"both occupy {cell}",
                )
            else:
                occupied[cell] = robot

    for time in range(1, horizon + 1):
        previous = [position_at(paths[r], time - 1) for r in range(num_robots)]
        current = [position_at(paths[r], time) for r in range(num_robots)]
        where_before = {cell: robot for robot, cell in enumerate(previous)}
        for robot in range(num_robots):
            if previous[robot] == current[robot]:
                continue  # a robot that stayed put cannot traverse an edge
            other = where_before.get(current[robot])
            if other is None or other == robot:
                continue
            if current[other] == previous[robot] and other > robot:
                yield Violation(
                    kind="swap_conflict", robot=robot, time=time, other_robot=other,
                    detail=(f"{previous[robot]} <-> {previous[other]} exchanged "
                            "in one step"),
                )


def _check_goals(goals: Sequence[Position], paths: Sequence[Path]) -> Iterable[Violation]:
    horizon = plan_horizon(paths)
    for robot, (goal, path) in enumerate(zip(goals, paths)):
        final = position_at(path, horizon)
        if final != tuple(goal):
            yield Violation(
                kind="not_at_goal", robot=robot, time=horizon,
                detail=f"ends at {final}, goal is {tuple(goal)}",
            )


def assert_valid(
    free: np.ndarray,
    starts: Sequence[Position],
    goals: Sequence[Position],
    paths: Sequence[Path],
    context: str = "",
) -> None:
    """Raise if the plan is invalid.

    Raises:
        PlanInvalid: listing up to the first ten violations.
    """
    violations = check_plan(free, starts, goals, paths)
    if violations:
        shown = "\n  ".join(str(v) for v in violations[:10])
        more = f"\n  ... and {len(violations) - 10} more" if len(violations) > 10 else ""
        where = f" for {context}" if context else ""
        raise PlanInvalid(f"{len(violations)} plan violation(s){where}:\n  {shown}{more}")


class PlanInvalid(ValueError):
    """Raised when a plan breaks the rules of the problem."""
