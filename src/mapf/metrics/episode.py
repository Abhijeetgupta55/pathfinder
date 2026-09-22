"""Whole-episode metrics.

All functions take ``positions``: a list over time steps of the agent positions
at that step, where ``positions[0]`` is the starting configuration and
``positions[t][i]`` is agent ``i``'s cell at step ``t``.  The episode horizon is
``len(positions) - 1``.
"""

from __future__ import annotations

from typing import Sequence

#: A map-local ``(row, col)`` grid cell.
Position = tuple[int, int]

#: Agent positions at one time step.
Configuration = Sequence[Position]


def _check_shape(positions: Sequence[Configuration], goals: Sequence[Position]) -> None:
    if not positions:
        raise ValueError("positions must contain at least the initial configuration")
    for step, configuration in enumerate(positions):
        if len(configuration) != len(goals):
            raise ValueError(
                f"step {step} has {len(configuration)} agents but {len(goals)} goals"
            )


def arrival_times(
    positions: Sequence[Configuration], goals: Sequence[Position]
) -> list[int | None]:
    """The step from which each agent is on its goal and never leaves again.

    An agent that touches its goal and then moves off has not arrived at that
    moment; the time reported is the start of its final, permanent stay.  This is
    the standard MAPF convention and the basis of sum-of-costs and makespan.

    Returns:
        ``times[i]`` is agent ``i``'s arrival step, or ``None`` if it is not on
        its goal at the end of the episode.
    """
    _check_shape(positions, goals)

    horizon = len(positions) - 1
    times: list[int | None] = []
    for agent_idx, goal in enumerate(goals):
        if positions[horizon][agent_idx] != goal:
            times.append(None)
            continue
        step = horizon
        while step > 0 and positions[step - 1][agent_idx] == goal:
            step -= 1
        times.append(step)
    return times


def collective_success_rate(
    positions: Sequence[Configuration], goals: Sequence[Position]
) -> float:
    """1.0 if every agent finished on its goal, else 0.0.

    This is the episode-level "success" of the phase-1 spec: the run counts only
    if *all* agents reached their goals within the step limit.
    """
    return 1.0 if all(t is not None for t in arrival_times(positions, goals)) else 0.0


def individual_success_rate(
    positions: Sequence[Configuration], goals: Sequence[Position]
) -> float:
    """Fraction of agents that finished on their goal."""
    times = arrival_times(positions, goals)
    if not times:
        raise ValueError("cannot compute a success rate over zero agents")
    return sum(1 for t in times if t is not None) / len(times)


def sum_of_costs(
    positions: Sequence[Configuration], goals: Sequence[Position]
) -> int:
    """Sum over agents of the step each one permanently reached its goal.

    An agent that never arrives is charged the full horizon, which is the usual
    lower-bound convention for a truncated episode.
    """
    horizon = len(positions) - 1
    return sum(
        horizon if t is None else t for t in arrival_times(positions, goals)
    )


def makespan(positions: Sequence[Configuration], goals: Sequence[Position]) -> int:
    """The step by which the last agent permanently reached its goal.

    An agent that never arrives contributes the full horizon.
    """
    times = arrival_times(positions, goals)
    if not times:
        raise ValueError("cannot compute makespan over zero agents")
    horizon = len(positions) - 1
    return max(horizon if t is None else t for t in times)


def count_stuck_agents(
    positions: Sequence[Configuration],
    goals: Sequence[Position],
    threshold: int,
) -> int:
    """Number of agents that stood still for ``threshold`` consecutive steps.

    Standing on the goal does not count: an agent that has finished is parked,
    not stuck.  An agent is counted at most once however often it stalls.

    Args:
        positions: Per-step agent configurations.
        goals: Per-agent goal cells.
        threshold: Consecutive unchanged steps that constitute being stuck.

    Raises:
        ValueError: if ``threshold`` is not at least 1.
    """
    _check_shape(positions, goals)
    if threshold < 1:
        raise ValueError(f"threshold must be >= 1, got {threshold}")

    stuck = 0
    for agent_idx, goal in enumerate(goals):
        run = 0
        for step in range(1, len(positions)):
            here = positions[step][agent_idx]
            unchanged = here == positions[step - 1][agent_idx]
            if unchanged and here != goal:
                run += 1
                if run >= threshold:
                    stuck += 1
                    break
            else:
                run = 0
    return stuck
