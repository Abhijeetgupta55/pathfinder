"""Construction of a pogema episode, in map-local coordinates.

This is the only module that touches pogema's padded coordinate space.  pogema
surrounds every grid with an artificial border of width ``obs_radius`` and shifts
all positions by that amount; ``ignore_borders=True`` on each accessor undoes it.
Everything this module returns is already map-local, so no other module needs to
know the padding exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pogema import GridConfig, pogema_v0

from mapf.config import ExperimentConfig
from mapf.env.maps import FREE, load_ascii_map
from mapf.paths import resolve

#: A map-local ``(row, col)`` grid cell.
Position = tuple[int, int]

#: ``MOVES[action] == (d_row, d_col)``; index 0 is "stay".  Mirrors
#: ``pogema.utils.CommonSettings.MOVES`` and is asserted against it at build time.
MOVES: tuple[Position, ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

#: Reverse lookup used to turn an intended displacement into a pogema action.
ACTION_BY_DELTA: dict[Position, int] = {delta: idx for idx, delta in enumerate(MOVES)}

STAY_ACTION = 0


class ScenarioError(RuntimeError):
    """Raised when pogema hands back a scenario that violates our assumptions."""


@dataclass(frozen=True)
class Scenario:
    """A reset pogema episode plus its static layout in map-local coordinates."""

    env: Any
    obstacles: np.ndarray
    starts: tuple[Position, ...]
    goals: tuple[Position, ...]

    @property
    def height(self) -> int:
        return int(self.obstacles.shape[0])

    @property
    def width(self) -> int:
        return int(self.obstacles.shape[1])

    @property
    def num_agents(self) -> int:
        return len(self.starts)

    def agent_positions(self) -> tuple[Position, ...]:
        """Current agent positions, map-local."""
        return _as_positions(self.env.get_agents_xy(ignore_borders=True))

    def obstacle_cells(self) -> list[list[int]]:
        """Obstacle coordinates as ``[[row, col], ...]``, row-major."""
        rows, cols = np.nonzero(self.obstacles)
        return [[int(r), int(c)] for r, c in zip(rows, cols)]


def _as_positions(raw: object) -> tuple[Position, ...]:
    return tuple((int(r), int(c)) for r, c in raw)  # type: ignore[union-attr]


def _build_grid_config(cfg: ExperimentConfig) -> GridConfig:
    env_cfg = cfg.env
    common: dict[str, Any] = {
        "num_agents": env_cfg.num_agents,
        "max_episode_steps": env_cfg.max_episode_steps,
        "collision_system": env_cfg.collision_system,
        "on_target": env_cfg.on_target,
        "obs_radius": env_cfg.obs_radius,
        "seed": cfg.seed,
        "map_name": env_cfg.map_name,
    }

    if env_cfg.map_kind == "ascii":
        assert env_cfg.map_file is not None  # guaranteed by config validation
        grid = load_ascii_map(resolve(env_cfg.map_file))
        # pogema accepts the grid as a nested list of ints.
        return GridConfig(map=grid.tolist(), **common)

    assert env_cfg.size is not None and env_cfg.density is not None
    return GridConfig(size=env_cfg.size, density=env_cfg.density, **common)


def _validate(scenario_obstacles: np.ndarray, starts: tuple[Position, ...],
              goals: tuple[Position, ...], num_agents: int) -> None:
    if len(starts) != num_agents or len(goals) != num_agents:
        raise ScenarioError(
            f"pogema placed {len(starts)} starts and {len(goals)} goals, "
            f"expected {num_agents} of each"
        )
    height, width = scenario_obstacles.shape
    for label, cells in (("start", starts), ("goal", goals)):
        for agent_idx, (row, col) in enumerate(cells):
            if not (0 <= row < height and 0 <= col < width):
                raise ScenarioError(
                    f"agent {agent_idx} {label} {(row, col)} is outside the "
                    f"{height}x{width} grid"
                )
            if scenario_obstacles[row, col] != FREE:
                raise ScenarioError(
                    f"agent {agent_idx} {label} {(row, col)} lies on an obstacle"
                )
        if len(set(cells)) != len(cells):
            raise ScenarioError(f"duplicate {label} positions in scenario")


def build_scenario(cfg: ExperimentConfig) -> Scenario:
    """Create and reset a pogema episode described by ``cfg``.

    Returns:
        A :class:`Scenario` whose obstacles, starts and goals are map-local.

    Raises:
        ScenarioError: if pogema's placement violates the invariants we rely on.
    """
    grid_config = _build_grid_config(cfg)
    if tuple(tuple(move) for move in grid_config.MOVES) != MOVES:
        raise ScenarioError(
            f"pogema MOVES changed: expected {MOVES}, got {grid_config.MOVES}. "
            "Action encoding in mapf.env.scenario must be updated."
        )

    env = pogema_v0(grid_config)
    env.reset()

    obstacles = np.asarray(env.get_obstacles(ignore_borders=True)).astype(np.int64)
    starts = _as_positions(env.get_agents_xy(ignore_borders=True))
    goals = _as_positions(env.get_targets_xy(ignore_borders=True))

    _validate(obstacles, starts, goals, cfg.env.num_agents)

    return Scenario(env=env, obstacles=obstacles, starts=starts, goals=goals)


def action_for_move(current: Position, intended: Position) -> int:
    """Return the pogema action that moves an agent from ``current`` to ``intended``.

    Raises:
        ValueError: if the displacement is not a single 4-connected step or a stay.
    """
    delta = (intended[0] - current[0], intended[1] - current[1])
    try:
        return ACTION_BY_DELTA[delta]
    except KeyError:
        raise ValueError(
            f"{current} -> {intended} is not a legal single step (delta {delta})"
        ) from None
