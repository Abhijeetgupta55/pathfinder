"""Instances built on the shared puzzle set, and the checks they must pass.

An instance is one ``(map, num_agents, seed)`` triple. pogema derives the start
and goal layout from the seed, so an instance is fully reproducible from those
three values -- which is what lets every teacher be run on byte-identical inputs.

Instance configs are pogema-toolbox evaluation YAML with ``grid_search`` over
map_name, num_agents and seed. The cross product is deliberate: a single shared
seed list means the set is described by the config alone, with no per-instance
exceptions to keep in step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from teach.puzzles import MapSpec, PuzzleSetConfig, PuzzleError

#: A map-local ``(row, col)`` cell.
Position = tuple[int, int]


@dataclass(frozen=True)
class InstanceSpec:
    """The identity of one instance."""

    map_name: str
    num_agents: int
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {"map_name": self.map_name, "num_agents": self.num_agents, "seed": self.seed}


@dataclass(frozen=True)
class InstanceLayout:
    """Where the robots start and where they must end up."""

    starts: tuple[Position, ...]
    goals: tuple[Position, ...]


def instantiate(
    grid: str, num_agents: int, seed: int, environment: Mapping[str, Any]
) -> InstanceLayout:
    """Build one instance in pogema and read back its layout.

    Coordinates are map-local: pogema pads the grid by ``obs_radius`` and offsets
    every position by that amount, and ``ignore_borders=True`` undoes it.

    Args:
        grid: Map text, ``.`` free and ``#`` obstacle.
        num_agents: Robot count.
        seed: Instance seed; drives start and goal placement.
        environment: Fixed environment settings shared by every teacher.
    """
    from pogema import pogema_v0
    from pogema_toolbox.create_env import Environment

    env_cfg = Environment(
        map=grid,
        num_agents=num_agents,
        seed=seed,
        with_animation=False,
        **dict(environment),
    )
    env = pogema_v0(env_cfg)
    env.reset()
    starts = tuple((int(r), int(c)) for r, c in env.get_agents_xy(ignore_borders=True))
    goals = tuple((int(r), int(c)) for r, c in env.get_targets_xy(ignore_borders=True))
    return InstanceLayout(starts=starts, goals=goals)


def layout_violations(layout: InstanceLayout, num_agents: int) -> list[str]:
    """Everything wrong with a layout, as human-readable strings.

    A start that equals its own goal is included: ``LacamInference`` silently
    relocates such a goal up to two cells away, so the teacher would be solving a
    different problem than the one we posed and our plan checker would then flag
    the robot as not finishing on its goal.
    """
    problems: list[str] = []
    if len(layout.starts) != num_agents:
        problems.append(f"expected {num_agents} starts, got {len(layout.starts)}")
    if len(layout.goals) != num_agents:
        problems.append(f"expected {num_agents} goals, got {len(layout.goals)}")
    if len(set(layout.starts)) != len(layout.starts):
        problems.append("duplicate start positions")
    if len(set(layout.goals)) != len(layout.goals):
        problems.append("duplicate goal positions")
    for index, (start, goal) in enumerate(zip(layout.starts, layout.goals)):
        if start == goal:
            problems.append(f"robot {index} starts on its goal at {start}")
    return problems


def iter_instances(
    config: PuzzleSetConfig, maps: Sequence[MapSpec]
) -> Iterable[InstanceSpec]:
    """Every instance the config describes, in a fixed order."""
    for map_spec in maps:
        for num_agents in config.num_agents:
            for seed in config.seeds_by_robot_count[num_agents]:
                yield InstanceSpec(map_spec.name, num_agents, seed)


def environment_settings(config: PuzzleSetConfig) -> dict[str, Any]:
    """The fixed environment kwargs, as pogema expects them."""
    env = config.environment
    return {
        "on_target": env.on_target,
        "collision_system": env.collision_system,
        "observation_type": env.observation_type,
        "obs_radius": env.obs_radius,
        "max_episode_steps": env.max_episode_steps,
    }


def check_map(
    config: PuzzleSetConfig, map_spec: MapSpec
) -> list[str]:
    """Validate every instance that would be built on one map.

    Returns:
        The violations found, empty if the map is usable. A map with any
        violation is rejected and another drawn, rather than crashing the build:
        a single awkward layout should not stop a puzzle set being made.
    """
    settings = environment_settings(config)
    problems: list[str] = []
    for num_agents in config.num_agents:
        for seed in config.seeds_by_robot_count[num_agents]:
            try:
                layout = instantiate(map_spec.grid, num_agents, seed, settings)
            except Exception as exc:  # pogema raises when it cannot place robots
                problems.append(
                    f"{num_agents} agents / seed {seed}: cannot build ({type(exc).__name__}: {exc})"
                )
                continue
            for problem in layout_violations(layout, num_agents):
                problems.append(f"{num_agents} agents / seed {seed}: {problem}")
    return problems


def build_evaluation_config(
    config: PuzzleSetConfig,
    maps: Sequence[MapSpec],
    num_agents: int | None = None,
) -> dict[str, Any]:
    """The pogema-toolbox evaluation YAML for this puzzle set.

    The toolbox builds instances as the cross product of its grid_search fields,
    which cannot express "a different seed for each robot count". So when robot
    counts have distinct seeds, one config is emitted **per robot count**, each
    with a single-valued ``num_agents`` and its own seed list. Passing
    ``num_agents`` selects which one to build.

    ``algorithms`` is left empty on purpose: the runner injects exactly one
    teacher, so the same instance config drives all of them without edits.
    """
    if not maps:
        raise PuzzleError("cannot build an evaluation config with no maps")

    if num_agents is None:
        if len(config.num_agents) > 1 and not config.is_nested:
            raise PuzzleError(
                "this puzzle set gives each robot count its own seed, so there is "
                "no single evaluation config; pass num_agents to build one per count"
            )
        counts = list(config.num_agents)
        seeds = list(config.seeds_by_robot_count[counts[0]])
    else:
        if num_agents not in config.seeds_by_robot_count:
            raise PuzzleError(f"robot count {num_agents} is not in this puzzle set")
        counts = [num_agents]
        seeds = list(config.seeds_by_robot_count[num_agents])

    env = config.environment
    return {
        "environment": {
            "name": "Environment",
            "with_animation": False,
            "on_target": env.on_target,
            "collision_system": env.collision_system,
            "observation_type": env.observation_type,
            "obs_radius": env.obs_radius,
            "max_episode_steps": env.max_episode_steps,
            "num_agents": {"grid_search": counts},
            "seed": {"grid_search": seeds},
            "map_name": {"grid_search": [m.name for m in maps]},
        },
        "algorithms": {},
    }


def summarise_counts(
    config: PuzzleSetConfig, maps: Sequence[MapSpec]
) -> dict[str, Any]:
    """Instance counts per map kind and robot count, for the Gate 1 report."""
    by_kind: dict[str, int] = {}
    for map_spec in maps:
        by_kind[map_spec.kind] = by_kind.get(map_spec.kind, 0) + 1

    table = {
        kind: {
            n: count * len(config.seeds_by_robot_count[n]) for n in config.num_agents
        }
        for kind, count in by_kind.items()
    }
    return {
        "maps_per_kind": by_kind,
        "instances_per_kind_and_agents": table,
        "total_maps": len(maps),
        "total_instances": sum(
            sum(row.values()) for row in table.values()
        ),
    }
