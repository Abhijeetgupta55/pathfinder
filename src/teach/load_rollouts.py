"""Turn a logged evaluation record back into grid, starts, goals and paths.

Everything downstream of an evaluation -- failure classification, stuck-cell
heatmaps, per-robot accounting -- needs four things that the result file does
*not* contain outright:

* the **grid**, which lives in the map library, not the record;
* the **goals**, which pogema derives from ``(map, num_agents, seed)`` and never
  writes into the metrics;
* the **paths**, which have to be integrated from the logged actions;
* agreement between the record and the rebuilt instance, so an analysis is not
  quietly describing a different puzzle than the one that ran.

Two traps this module exists to close:

1. ``init_positions`` is logged in pogema's **padded** frame -- the environment
   pads the grid by ``obs_radius`` on every side and offsets every coordinate by
   that much. ``instantiate`` reports **map-local** coordinates
   (``ignore_borders=True``). Comparing the two without the offset silently
   produces starts that are 5 cells off in both axes.
2. Only episodes run under ``create_logging_env`` (``run_eval.py --log-actions``)
   carry ``made_actions``. Without it there is nothing to integrate, and this
   module raises rather than inventing a path.

Coordinates returned here are map-local ``(row, col)``, matching
``src/teach/instances.py`` and the plan checker. Actions follow POGEMA's
encoding: 0 wait, 1 up(-1,0), 2 down(+1,0), 3 left(0,-1), 4 right(0,+1).

    from teach.load_rollouts import load_maps, load_episodes
    maps = load_maps()
    for episode in load_episodes("results/stage5b/eval_student-PIBT-sampled/02-mazes.json", maps):
        print(episode.map_name, episode.solved, episode.stuck_robots())
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import yaml

from teach.instances import instantiate
from teach.plan_check import Path as PlanPath, Position
from teach.teacher_metrics import paths_from_actions

#: Obstacle padding pogema adds on every side; also the observation radius.
OBS_RADIUS = 5

WAIT = 0

#: The environment settings every evaluation set in this study shares. Kept
#: here so a rebuild matches the run; `configs/eval/subset/*.yaml` is the source.
EVAL_ENVIRONMENT: dict[str, Any] = {
    "on_target": "nothing",
    "max_episode_steps": 128,
    "observation_type": "MAPF",
    "collision_system": "soft",
    "obs_radius": OBS_RADIUS,
}


class RolloutError(RuntimeError):
    """Raised when a record cannot be turned into a usable episode."""


@dataclass(frozen=True)
class Episode:
    """One evaluated episode, fully reconstructed in map-local coordinates."""

    map_name: str
    num_agents: int
    seed: int
    algorithm: str
    grid: str
    free: np.ndarray
    starts: tuple[Position, ...]
    goals: tuple[Position, ...]
    actions: tuple[tuple[int, ...], ...]
    paths: tuple[PlanPath, ...]
    metrics: Mapping[str, Any]

    @property
    def solved(self) -> bool:
        """Whether every robot finished on its goal (pogema's CSR for the episode)."""
        return float(self.metrics.get("CSR", 0.0)) >= 1.0

    @property
    def steps(self) -> int:
        return len(self.paths[0]) - 1

    def arrived(self) -> tuple[bool, ...]:
        """Per robot: is it on its goal at the final step?

        With ``on_target: nothing`` a robot that reaches its goal keeps acting
        and may step off again, so this is the end-of-episode state, not "ever
        touched the goal".
        """
        return tuple(tuple(path[-1]) == tuple(goal)
                     for path, goal in zip(self.paths, self.goals))

    def stuck_robots(self, window: int = 20) -> tuple[bool, ...]:
        """Per robot: motionless for the last ``window`` steps and not on its goal.

        pogema's soft collision system turns a refused move into a wait in
        place, so a jammed robot appears as a run of identical cells rather than
        as any kind of error.
        """
        flags: list[bool] = []
        for path, goal in zip(self.paths, self.goals):
            tail = path[-(window + 1):]
            unmoved = len(tail) >= 2 and all(tuple(c) == tuple(tail[0]) for c in tail)
            flags.append(bool(unmoved and tuple(path[-1]) != tuple(goal)))
        return tuple(flags)


def load_maps(path: Path | str | None = None) -> dict[str, str]:
    """The evaluation map grids, keyed by map name.

    Defaults to ``results/maps/eval_maps.yaml``, which is committed precisely
    because ``third_party/`` is not: a clone of this repository can reconstruct
    every evaluated episode without building MAPF-GPT.
    """
    if path is None:
        path = Path(__file__).resolve().parents[2] / "results" / "maps" / "eval_maps.yaml"
    path = Path(path)
    if not path.is_file():
        raise RolloutError(f"map library not found at {path}")
    maps = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not maps:
        raise RolloutError(f"{path} contains no maps")
    return maps


def free_cells(grid: str) -> np.ndarray:
    """Boolean array, True where a robot may stand. Map-local, unpadded."""
    rows = grid.split()
    return np.array([[char != "#" for char in row] for row in rows], dtype=bool)


def to_map_local(padded: Sequence[Sequence[int]]) -> tuple[Position, ...]:
    """Strip pogema's ``obs_radius`` padding off logged coordinates."""
    return tuple((int(r) - OBS_RADIUS, int(c) - OBS_RADIUS) for r, c in padded)


def load_episode(
    record: Mapping[str, Any],
    maps: Mapping[str, str],
    environment: Mapping[str, Any] | None = None,
) -> Episode:
    """Rebuild one episode from one evaluation record.

    Raises:
        RolloutError: if the record has no logged actions, if its map is not in
            ``maps``, or if the rebuilt starts disagree with the logged ones --
            which would mean the analysis and the run are looking at different
            puzzles.
    """
    metrics = record["metrics"]
    grid_search = record["env_grid_search"]
    map_name = grid_search["map_name"]
    num_agents = int(grid_search["num_agents"])
    seed = int(grid_search["seed"])

    logged_actions = metrics.get("made_actions")
    logged_starts = metrics.get("init_positions")
    if not logged_actions or not logged_starts:
        raise RolloutError(
            f"{map_name} {num_agents}a seed {seed}: no logged actions. Re-run the "
            "evaluation with `--log-actions`; without it only aggregate metrics "
            "were recorded."
        )
    if map_name not in maps:
        raise RolloutError(f"map {map_name!r} is not in the map library")

    grid = maps[map_name]
    layout = instantiate(grid, num_agents, seed, dict(environment or EVAL_ENVIRONMENT))

    starts = to_map_local(logged_starts)
    if starts != layout.starts:
        raise RolloutError(
            f"{map_name} {num_agents}a seed {seed}: rebuilt starts differ from the "
            f"logged ones. First mismatch at robot "
            f"{next(i for i, (a, b) in enumerate(zip(starts, layout.starts)) if a != b)}. "
            "The environment settings used for the rebuild do not match the run."
        )

    actions = tuple(tuple(int(a) for a in row) for row in logged_actions)
    paths = tuple(paths_from_actions(list(starts), [list(row) for row in actions]))
    return Episode(
        map_name=map_name,
        num_agents=num_agents,
        seed=seed,
        algorithm=record["algorithm"],
        grid=grid,
        free=free_cells(grid),
        starts=starts,
        goals=layout.goals,
        actions=actions,
        paths=paths,
        metrics=metrics,
    )


def load_episodes(
    results_path: Path | str,
    maps: Mapping[str, str] | None = None,
    environment: Mapping[str, Any] | None = None,
) -> Iterator[Episode]:
    """Every episode in one evaluation-set result file, in file order."""
    results_path = Path(results_path)
    if not results_path.is_file():
        raise RolloutError(f"no result file at {results_path}")
    records = json.loads(results_path.read_text(encoding="utf-8"))
    library = load_maps() if maps is None else maps
    for record in records:
        yield load_episode(record, library, environment)
