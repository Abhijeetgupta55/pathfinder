"""The shared puzzle set every teacher is run on.

Maps come from the same pogema-toolbox generators MAPF-GPT uses in
``finetuning/scenario_generators.py``, with one deliberate difference: that file
passes ``height_min=size_max``, so its height is pinned to the maximum while only
width varies. We vary both, which is what MAPF-GPT's own ``eval_configs`` maps do
(random: every size in both dimensions; mazes: 17/19/21 in both, because
``MazeGenerator`` rounds each dimension up to odd).

Map seeds are drawn from a reserved range declared in the config so they cannot
collide with the seeds behind MAPF-GPT's validation maps.

Maps are capped at 21x21. This is not a style choice: ``tokenizer/encoder.cpp``
builds its coordinate vocabulary as ``-cost2go_value_limit .. +cost2go_value_limit``
(-20..20) plus three sentinels, and looks goal offsets up with ``int_vocab.at()``,
which throws ``std::out_of_range`` off-vocabulary. The largest offset on an NxN map
is N-1, so 21 is the last size that fits. Inference clamps instead
(``gpt/observation_generator.cpp``), so a too-large map would not crash there -- it
would silently train on a wrong goal. We assert rather than work around.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import yaml

#: Hard cap from the dataset encoder's coordinate vocabulary. See module docstring.
MAX_MAP_SIDE = 21

#: The only characters pogema and MAPF-GPT's tokenizer both accept in a map.
FREE_CHAR = "."
OBSTACLE_CHAR = "#"

MapKind = Literal["maze", "random"]


class PuzzleError(ValueError):
    """Raised when a puzzle set cannot be built as configured."""


@dataclass(frozen=True)
class MapKindConfig:
    """How many maps of one kind to make, and from which reserved seeds."""

    count: int
    size_min: int
    size_max: int
    map_seed_start: int
    #: Only meaningful for mazes; ignored for random maps.
    wall_components_min: int = 4
    wall_components_max: int = 8


@dataclass(frozen=True)
class EnvironmentConfig:
    """Environment settings held fixed across every teacher."""

    on_target: str
    collision_system: str
    observation_type: str
    obs_radius: int
    max_episode_steps: int


@dataclass(frozen=True)
class PuzzleSetConfig:
    """A complete, validated description of a puzzle set."""

    name: str
    kinds: dict[MapKind, MapKindConfig]
    num_agents: tuple[int, ...]
    #: Instance seeds per robot count. Giving each robot count its own seed is
    #: what breaks nesting: pogema places robots by shuffling the free cells
    #: with the instance seed and taking the first N, so a shared seed makes the
    #: 16-robot instance literally the first 16 robots of the 32-robot one.
    seeds_by_robot_count: dict[int, tuple[int, ...]]
    environment: EnvironmentConfig
    #: How many extra map seeds may be drawn when a candidate map is rejected.
    max_regenerations: int

    @property
    def num_maps(self) -> int:
        return sum(k.count for k in self.kinds.values())

    @property
    def num_instances(self) -> int:
        return self.num_maps * sum(
            len(self.seeds_by_robot_count[n]) for n in self.num_agents
        )

    @property
    def is_nested(self) -> bool:
        """True when robot counts share seeds, so smaller sets are prefixes."""
        seeds = [tuple(self.seeds_by_robot_count[n]) for n in self.num_agents]
        return len(set(seeds)) == 1 and len(seeds) > 1


@dataclass(frozen=True)
class MapSpec:
    """One generated map and the seed it came from."""

    name: str
    kind: MapKind
    map_seed: int
    grid: str
    height: int
    width: int

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("grid")
        return payload


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

_MISSING = object()


def _take(section: dict[str, Any], key: str, expected: type | tuple[type, ...],
          where: str, default: Any = _MISSING) -> Any:
    if key not in section:
        if default is _MISSING:
            raise PuzzleError(f"{where}: missing required key '{key}'")
        return default
    value = section.pop(key)
    if expected is not bool and isinstance(value, bool):
        raise PuzzleError(f"{where}.{key}: expected {expected}, got bool")
    if not isinstance(value, expected):
        name = (expected.__name__ if isinstance(expected, type)
                else "/".join(t.__name__ for t in expected))
        raise PuzzleError(f"{where}.{key}: expected {name}, got {type(value).__name__}")
    return value


def _reject_extra(section: dict[str, Any], where: str) -> None:
    if section:
        raise PuzzleError(f"{where}: unknown key(s) {sorted(section)}")


def parse_config(data: Mapping[str, Any]) -> PuzzleSetConfig:
    """Validate a raw puzzle-set mapping. Unknown or missing keys raise."""
    remaining = dict(data)
    name = _take(remaining, "name", str, "config")

    maps_section = dict(_take(remaining, "maps", dict, "config"))
    if not maps_section:
        raise PuzzleError("config.maps: at least one map kind is required")

    kinds: dict[MapKind, MapKindConfig] = {}
    for kind in list(maps_section):
        if kind not in ("maze", "random"):
            raise PuzzleError(f"config.maps: unknown map kind {kind!r}")
        spec = dict(maps_section.pop(kind))
        where = f"maps.{kind}"
        kind_cfg = MapKindConfig(
            count=_take(spec, "count", int, where),
            size_min=_take(spec, "size_min", int, where),
            size_max=_take(spec, "size_max", int, where),
            map_seed_start=_take(spec, "map_seed_start", int, where),
            wall_components_min=_take(spec, "wall_components_min", int, where, 4),
            wall_components_max=_take(spec, "wall_components_max", int, where, 8),
        )
        _reject_extra(spec, where)
        if kind_cfg.count < 1:
            raise PuzzleError(f"{where}.count: must be >= 1, got {kind_cfg.count}")
        if not 2 <= kind_cfg.size_min <= kind_cfg.size_max <= MAX_MAP_SIDE:
            raise PuzzleError(
                f"{where}: need 2 <= size_min <= size_max <= {MAX_MAP_SIDE}, got "
                f"{kind_cfg.size_min}..{kind_cfg.size_max}"
            )
        kinds[kind] = kind_cfg

    instances = dict(_take(remaining, "instances", dict, "config"))
    num_agents = tuple(_take(instances, "num_agents", list, "instances"))
    shared_seeds = _take(instances, "instance_seeds", list, "instances", None)
    per_count = _take(instances, "seeds_by_robot_count", dict, "instances", None)
    max_regenerations = _take(instances, "max_regenerations", int, "instances", 200)
    _reject_extra(instances, "instances")
    if not num_agents or not all(isinstance(n, int) and n > 0 for n in num_agents):
        raise PuzzleError(f"instances.num_agents: expected positive ints, got {num_agents}")

    if (shared_seeds is None) == (per_count is None):
        raise PuzzleError(
            "instances: give exactly one of 'instance_seeds' (shared across robot "
            "counts, which makes instances nested) or 'seeds_by_robot_count' "
            "(one seed list per robot count, which does not)"
        )

    if shared_seeds is not None:
        if not shared_seeds or not all(
            isinstance(s, int) and s >= 0 for s in shared_seeds
        ):
            raise PuzzleError(
                f"instances.instance_seeds: expected non-negative ints, got {shared_seeds}"
            )
        seeds_by_robot_count = {n: tuple(shared_seeds) for n in num_agents}
    else:
        seeds_by_robot_count = {}
        for count in num_agents:
            if count not in per_count:
                raise PuzzleError(
                    f"instances.seeds_by_robot_count: missing robot count {count}"
                )
            values = per_count[count]
            if not isinstance(values, list) or not values or not all(
                isinstance(s, int) and s >= 0 for s in values
            ):
                raise PuzzleError(
                    f"instances.seeds_by_robot_count[{count}]: expected a non-empty "
                    f"list of non-negative ints, got {values}"
                )
            seeds_by_robot_count[count] = tuple(values)
        extra = set(per_count) - set(num_agents)
        if extra:
            raise PuzzleError(
                f"instances.seeds_by_robot_count: robot count(s) {sorted(extra)} "
                "are not in num_agents"
            )
        if len({tuple(v) for v in seeds_by_robot_count.values()}) == 1 and len(num_agents) > 1:
            raise PuzzleError(
                "instances.seeds_by_robot_count: every robot count was given the "
                "same seeds, which makes the instances nested; use distinct seeds "
                "or declare instance_seeds instead"
            )

    env = dict(_take(remaining, "environment", dict, "config"))
    environment = EnvironmentConfig(
        on_target=_take(env, "on_target", str, "environment"),
        collision_system=_take(env, "collision_system", str, "environment"),
        observation_type=_take(env, "observation_type", str, "environment"),
        obs_radius=_take(env, "obs_radius", int, "environment"),
        max_episode_steps=_take(env, "max_episode_steps", int, "environment"),
    )
    _reject_extra(env, "environment")
    _reject_extra(remaining, "config")

    _check_seed_ranges(kinds)
    return PuzzleSetConfig(
        name=name,
        kinds=kinds,
        num_agents=num_agents,
        seeds_by_robot_count=seeds_by_robot_count,
        environment=environment,
        max_regenerations=max_regenerations,
    )


def _check_seed_ranges(kinds: Mapping[MapKind, MapKindConfig]) -> None:
    """Reserved seed ranges must not overlap, or two kinds could share a map."""
    spans = [
        (cfg.map_seed_start, cfg.map_seed_start + cfg.count + 1000, kind)
        for kind, cfg in kinds.items()
    ]
    spans.sort()
    for (start_a, end_a, kind_a), (start_b, _, kind_b) in zip(spans, spans[1:]):
        if start_b < end_a:
            raise PuzzleError(
                f"reserved map seed ranges overlap: {kind_a} starts at {start_a} and "
                f"{kind_b} at {start_b}; leave room for regeneration"
            )


def load_config(path: str | Path) -> PuzzleSetConfig:
    """Load and validate a puzzle-set YAML."""
    path = Path(path)
    if not path.is_file():
        raise PuzzleError(f"puzzle config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        raise PuzzleError(f"puzzle config is empty: {path}")
    return parse_config(data)


# --------------------------------------------------------------------------
# map generation
# --------------------------------------------------------------------------


def normalise_map(grid: str) -> str:
    """Whitespace-normalised map text: rows joined by single newlines.

    Used for comparing maps across sources, where indentation and trailing
    whitespace differ but the map does not.
    """
    return "\n".join(line.strip() for line in grid.split() if line.strip())


def map_hash(grid: str) -> str:
    """Stable hash of a map's normalised text."""
    return hashlib.sha256(normalise_map(grid).encode("utf-8")).hexdigest()


def map_dimensions(grid: str) -> tuple[int, int]:
    """``(height, width)`` of a map, raising if rows are ragged or chars unknown."""
    rows = normalise_map(grid).split("\n")
    if not rows:
        raise PuzzleError("map is empty")
    width = len(rows[0])
    for index, row in enumerate(rows):
        if len(row) != width:
            raise PuzzleError(
                f"ragged map: row {index} has width {len(row)}, expected {width}"
            )
        bad = set(row) - {FREE_CHAR, OBSTACLE_CHAR}
        if bad:
            raise PuzzleError(f"map row {index} has unsupported character(s) {sorted(bad)}")
    return len(rows), width


def _generate_one(kind: MapKind, cfg: MapKindConfig, map_seed: int) -> str:
    """Generate a single map of ``kind`` from ``map_seed``."""
    if kind == "maze":
        from pogema_toolbox.generators.maze_generator import (
            MazeGenerator,
            MazeRangeSettings,
        )

        settings = MazeRangeSettings(
            width_min=cfg.size_min, width_max=cfg.size_max,
            height_min=cfg.size_min, height_max=cfg.size_max,
            wall_components_min=cfg.wall_components_min,
            wall_components_max=cfg.wall_components_max,
        )
        return MazeGenerator.generate_maze(**settings.sample(seed=map_seed))

    from pogema_toolbox.generators.random_generator import MapRangeSettings, generate_map

    settings = MapRangeSettings(
        width_min=cfg.size_min, width_max=cfg.size_max,
        height_min=cfg.size_min, height_max=cfg.size_max,
    )
    return generate_map(settings.sample(map_seed))


def candidate_seeds(cfg: MapKindConfig, max_regenerations: int) -> Iterator[int]:
    """Reserved map seeds, in order, including room for rejected candidates."""
    for offset in range(cfg.count + max_regenerations):
        yield cfg.map_seed_start + offset


def generate_maps(
    config: PuzzleSetConfig,
    forbidden_hashes: Sequence[str] = (),
    validator: Callable[[MapSpec], list[str]] | None = None,
) -> tuple[list[MapSpec], list[tuple[int, str]]]:
    """Generate the configured maps, skipping any that are unusable.

    A candidate is rejected (and the next reserved seed drawn) when it exceeds
    the size cap, duplicates a map already in the set, duplicates one of
    ``forbidden_hashes`` -- the maps MAPF-GPT evaluates on, which must stay
    disjoint from anything we train a teacher on -- or fails ``validator``.

    Args:
        config: The puzzle set to build.
        forbidden_hashes: Map hashes that must not appear in the set.
        validator: Optional per-map check returning violations. Used to reject a
            map whose instances would be degenerate (a robot starting on its own
            goal, say) by drawing another seed rather than crashing the build.

    Returns:
        The accepted maps, and a list of ``(seed, reason)`` for rejected ones.
    """
    forbidden = set(forbidden_hashes)
    accepted: list[MapSpec] = []
    rejected: list[tuple[int, str]] = []
    seen: set[str] = set()

    for kind, kind_cfg in config.kinds.items():
        taken = 0
        for map_seed in candidate_seeds(kind_cfg, config.max_regenerations):
            if taken == kind_cfg.count:
                break
            grid = normalise_map(_generate_one(kind, kind_cfg, map_seed))
            height, width = map_dimensions(grid)

            if height > MAX_MAP_SIDE or width > MAX_MAP_SIDE:
                raise PuzzleError(
                    f"{kind} map from seed {map_seed} is {height}x{width}, over the "
                    f"{MAX_MAP_SIDE}x{MAX_MAP_SIDE} cap the dataset encoder requires"
                )

            digest = map_hash(grid)
            if digest in forbidden:
                rejected.append((map_seed, "collides with a MAPF-GPT eval map"))
                continue
            if digest in seen:
                rejected.append((map_seed, "duplicate of an earlier generated map"))
                continue

            candidate = MapSpec(
                name=f"teach-{kind}-seed-{map_seed}",
                kind=kind,
                map_seed=map_seed,
                grid=grid,
                height=height,
                width=width,
            )
            if validator is not None:
                problems = validator(candidate)
                if problems:
                    rejected.append((map_seed, "; ".join(problems[:3])))
                    continue

            seen.add(digest)
            accepted.append(candidate)
            taken += 1

        if taken != kind_cfg.count:
            raise PuzzleError(
                f"only produced {taken} of {kind_cfg.count} {kind} maps within "
                f"{config.max_regenerations} regenerations; widen the reserved range"
            )

    return accepted, rejected


def load_forbidden_hashes(eval_configs_dir: Path) -> dict[str, str]:
    """Hash every map MAPF-GPT evaluates on, so we never reuse one.

    Returns:
        Mapping of hash to the map name it came from.
    """
    if not eval_configs_dir.is_dir():
        raise PuzzleError(f"eval_configs directory not found: {eval_configs_dir}")
    hashes: dict[str, str] = {}
    for maps_file in sorted(eval_configs_dir.rglob("maps.yaml")):
        maps = yaml.safe_load(maps_file.read_text(encoding="utf-8"))
        for name, grid in maps.items():
            hashes[map_hash(grid)] = f"{maps_file.parent.name}/{name}"
    if not hashes:
        raise PuzzleError(f"no maps found under {eval_configs_dir}")
    return hashes
