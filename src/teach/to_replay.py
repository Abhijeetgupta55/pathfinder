"""Convert teacher results into the src/mapf JSON trace format, for the viewer.

    python src/teach/to_replay.py --results runs/stage1/pilot_LaCAM/LaCAM.json \
        --puzzle-set runs/phase1/pilot --out results/replays --limit 2

Two conversions matter here.

**Padding.** Everything a teacher sees is in pogema's padded frame, offset by
``obs_radius`` on every side. The viewer expects map-local coordinates, so the
offset is subtracted and the padding ring dropped.

**Collisions.** The viewer's trace records *attempted* conflicts, because pogema
never lets two robots occupy a cell: its soft collision system rewrites a refused
move to a wait. So the conflicts written here are those between the moves the
planner asked for, recovered from ``planned_actions``, while the positions are
the ones that actually happened, recovered from ``made_actions``. For a valid
teacher plan the two agree and no conflicts appear; for the independent-A*
baseline they diverge, which is the jamming the viewer is meant to show.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _path in (_repo_root() / "src",):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from mapf.metrics.collisions import find_edge_collisions, find_vertex_collisions  # noqa: E402
from mapf.trace.writer import TRACE_SCHEMA_VERSION, build_trace, write_trace  # noqa: E402
from teach.teacher_metrics import paths_from_actions  # noqa: E402

Position = tuple[int, int]


class ReplayError(ValueError):
    """Raised when a result record cannot be turned into a trace."""


def strip_padding(cell: Position, obs_radius: int) -> Position:
    return (cell[0] - obs_radius, cell[1] - obs_radius)


def map_to_obstacles(grid_text: str) -> tuple[list[list[int]], int, int]:
    """Obstacle cells of a map, plus its dimensions, in map-local coordinates."""
    rows = grid_text.split()
    height, width = len(rows), len(rows[0])
    obstacles = [
        [r, c] for r, row in enumerate(rows) for c, char in enumerate(row)
        if char == "#"
    ]
    return obstacles, height, width


def record_to_trace(
    record: dict[str, Any],
    grid_text: str,
    obs_radius: int,
    environment: dict[str, Any],
    git_commit: str,
    git_dirty: bool,
) -> dict[str, Any]:
    """Build one viewer trace from one teacher result record."""
    metrics = record["metrics"]
    grid_search = record["env_grid_search"]

    init = metrics.get("init_positions")
    logged = metrics.get("made_actions")
    if not init or not logged:
        raise ReplayError(
            f"{grid_search} has no logged actions; the env must be built with "
            "create_logging_env"
        )

    padded_starts = [tuple(int(v) for v in p) for p in init]
    executed = paths_from_actions(padded_starts, logged)
    planned_actions = metrics.get("planned_actions") or []
    planned = (paths_from_actions(padded_starts, planned_actions)
               if planned_actions else executed)

    obstacles, height, width = map_to_obstacles(grid_text)
    num_agents = len(executed)
    horizon = len(executed[0]) - 1

    local_executed = [
        [strip_padding(cell, obs_radius) for cell in path] for path in executed
    ]
    local_planned = [
        [strip_padding(cell, obs_radius) for cell in path] for path in planned
    ]

    steps: list[dict[str, Any]] = [
        {"t": 0,
         "positions": [list(path[0]) for path in local_executed],
         "collisions": []}
    ]
    for time in range(1, horizon + 1):
        current = [path[time - 1] for path in local_executed]
        intended = [
            path[time] if time < len(path) else path[-1] for path in local_planned
        ]
        conflicts = sorted(
            set(find_vertex_collisions(intended))
            | set(find_edge_collisions(current, intended))
        )
        steps.append({
            "t": time,
            "positions": [list(path[time]) for path in local_executed],
            "collisions": [list(pair) for pair in conflicts],
        })

    goals = [list(path[-1]) for path in local_executed]

    meta = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "map_name": grid_search["map_name"],
        "height": height,
        "width": width,
        "num_agents": num_agents,
        "seed": int(grid_search["seed"]),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "planner": metrics.get("teacher", "unknown"),
        "collision_system": environment["collision_system"],
        "on_target": environment["on_target"],
        "max_episode_steps": int(environment["max_episode_steps"]),
    }
    trace_metrics = {
        "solved_by_teacher": bool(metrics.get("solved_by_teacher")),
        "CSR": metrics.get("CSR"),
        "ISR": metrics.get("ISR"),
        "SoC": metrics.get("SoC"),
        "makespan": metrics.get("makespan"),
        "total_attempted_collisions": sum(len(s["collisions"]) for s in steps),
    }
    return build_trace(meta=meta, obstacles=obstacles, goals=goals,
                       steps=steps, metrics=trace_metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--puzzle-set", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--select", nargs="*", default=None,
                        help="specific map names to export")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from teach.provenance import git_state

    records = json.loads(args.results.read_text(encoding="utf-8"))
    maps = yaml.safe_load((args.puzzle_set / "maps.yaml").read_text(encoding="utf-8"))
    evaluation_config = yaml.safe_load(
        (args.puzzle_set / "instances.yaml").read_text(encoding="utf-8")
    )
    environment = evaluation_config["environment"]
    obs_radius = int(environment["obs_radius"])

    state = git_state(_repo_root())
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen: list[dict[str, Any]] = []
    for record in records:
        name = record["env_grid_search"]["map_name"]
        if args.select and name not in args.select:
            continue
        chosen.append(record)
        if len(chosen) >= args.limit:
            break

    if not chosen:
        raise ReplayError("no records selected")

    written = []
    for record in chosen:
        grid_search = record["env_grid_search"]
        teacher = record["metrics"].get("teacher", "unknown")
        trace = record_to_trace(
            record, maps[grid_search["map_name"]], obs_radius, environment,
            state.commit, state.dirty,
        )
        name = (f"{teacher}_{grid_search['map_name']}_"
                f"{grid_search['num_agents']}a_seed{grid_search['seed']}.json")
        path = write_trace(trace, out_dir / name)
        written.append((path, trace["metrics"]["total_attempted_collisions"]))

    for path, conflicts in written:
        print(f"wrote {path}  (attempted collisions: {conflicts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
