"""Conflict detection between agents' *intended* moves.

pogema never lets two agents occupy one cell: every ``collision_system`` it
offers cancels the offending move instead (see ``pogema.envs.Pogema.move_agents``
and ``pogema.grid.Grid.move``).  A collision is therefore recorded here as an
*attempted* conflict -- what the independently planned moves asked for, before
the environment refused it.  The planner is never altered to avoid these; they
are counted, and the resulting blocking is what leaves agents stuck.

Both functions return pairs ``(i, j)`` with ``i < j``, sorted, so that the
recorded trace is a deterministic function of the episode.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

#: A map-local ``(row, col)`` grid cell.
Position = tuple[int, int]

#: An unordered pair of agent indices, stored with the lower index first.
Conflict = tuple[int, int]


def find_vertex_collisions(intended: Sequence[Position]) -> list[Conflict]:
    """Pairs of agents that intend to occupy the same cell on the next step.

    An agent parked on its goal still counts: another agent trying to enter that
    cell is in conflict with it, and that conflict is why it will be blocked.

    Args:
        intended: ``intended[i]`` is where agent ``i`` is trying to be next.

    Returns:
        Sorted ``(i, j)`` pairs with ``i < j``.
    """
    by_cell: dict[Position, list[int]] = defaultdict(list)
    for agent_idx, cell in enumerate(intended):
        by_cell[cell].append(agent_idx)

    conflicts: list[Conflict] = []
    for agents in by_cell.values():
        if len(agents) < 2:
            continue
        for offset, first in enumerate(agents):
            for second in agents[offset + 1:]:
                conflicts.append((first, second))
    return sorted(conflicts)


def find_edge_collisions(
    current: Sequence[Position], intended: Sequence[Position]
) -> list[Conflict]:
    """Pairs of agents that intend to swap cells (traverse the same edge head-on).

    Args:
        current: ``current[i]`` is agent ``i``'s position now.
        intended: ``intended[i]`` is where agent ``i`` is trying to be next.

    Returns:
        Sorted ``(i, j)`` pairs with ``i < j``.

    Raises:
        ValueError: if the two sequences have different lengths.
    """
    if len(current) != len(intended):
        raise ValueError(
            f"{len(current)} current positions but {len(intended)} intended positions"
        )

    occupant_of: dict[Position, int] = {cell: idx for idx, cell in enumerate(current)}

    conflicts: list[Conflict] = []
    for agent_idx, (here, there) in enumerate(zip(current, intended)):
        if here == there:
            continue  # a stationary agent cannot traverse an edge
        other = occupant_of.get(there)
        if other is None or other == agent_idx:
            continue
        if intended[other] == here:
            pair = (agent_idx, other) if agent_idx < other else (other, agent_idx)
            if pair not in conflicts:
                conflicts.append(pair)
    return sorted(conflicts)
