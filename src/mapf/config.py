"""Strict loading of YAML experiment configs.

All experiment parameters come from YAML.  Loading is deliberately unforgiving:
unknown keys, missing keys and wrong types all raise :class:`ConfigError`.  A
typo in a config must never silently fall back to a default, because the default
would quietly change the numbers the experiment reports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_MAP_KINDS = ("ascii", "random")
SUPPORTED_COLLISION_SYSTEMS = ("priority", "block_both", "soft")
SUPPORTED_PLANNERS = ("a_star",)

#: Phase 1 pins ``on_target`` to ``nothing``: agents stay parked on their goal and
#: keep blocking traffic (the standard MAPF "stay at target" convention).  Under
#: pogema's ``finish`` mode agents are deleted from the grid on arrival, which
#: would make conflicts recorded against their stale positions fictitious.
SUPPORTED_ON_TARGET = ("nothing",)


class ConfigError(ValueError):
    """Raised when an experiment config is missing, malformed, or unknown."""


_MISSING = object()


def _typename(value: Any) -> str:
    return type(value).__name__


def _take(section: dict[str, Any], key: str, expected: type | tuple[type, ...],
          where: str, default: Any = _MISSING) -> Any:
    """Pop ``key`` from ``section``, type-checking it. Raises if required and absent."""
    if key not in section:
        if default is _MISSING:
            raise ConfigError(f"{where}: missing required key '{key}'")
        return default
    value = section.pop(key)
    # bool is a subclass of int; never let one stand in for the other.
    if expected is not bool and isinstance(value, bool):
        raise ConfigError(f"{where}.{key}: expected {expected}, got bool")
    if not isinstance(value, expected):
        expected_name = (
            expected.__name__
            if isinstance(expected, type)
            else "/".join(t.__name__ for t in expected)
        )
        raise ConfigError(f"{where}.{key}: expected {expected_name}, got {_typename(value)}")
    return value


def _reject_extra(section: dict[str, Any], where: str) -> None:
    if section:
        raise ConfigError(f"{where}: unknown key(s) {sorted(section)}")


def _require_choice(value: Any, choices: tuple[str, ...], where: str) -> str:
    if value not in choices:
        raise ConfigError(f"{where}: expected one of {list(choices)}, got {value!r}")
    return value


def _require_positive(value: int, where: str) -> int:
    if value < 1:
        raise ConfigError(f"{where}: must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class EnvConfig:
    """Environment and scenario parameters."""

    map_kind: str
    num_agents: int
    max_episode_steps: int
    collision_system: str
    on_target: str
    obs_radius: int
    map_file: str | None
    size: int | None
    density: float | None

    @property
    def map_name(self) -> str:
        """Stable identifier for the map, recorded in the trace meta block."""
        if self.map_kind == "ascii":
            assert self.map_file is not None  # guaranteed by _parse_env
            return Path(self.map_file).stem
        return f"random_{self.size}x{self.size}_d{self.density:g}"


@dataclass(frozen=True)
class PlannerConfig:
    """Which planner to run."""

    name: str


@dataclass(frozen=True)
class MetricsConfig:
    """Parameters of derived metrics."""

    stuck_threshold: int


@dataclass(frozen=True)
class ExperimentConfig:
    """A complete, validated experiment description."""

    name: str
    seed: int
    env: EnvConfig
    planner: PlannerConfig
    metrics: MetricsConfig
    output_dir: str
    source_path: Path

    def as_dict(self) -> dict[str, Any]:
        """Round-trippable plain-data form, written into the run directory."""
        return {
            "name": self.name,
            "seed": self.seed,
            # Keys that do not apply to this map_kind are omitted, not written as
            # null, so the dumped config reloads through this same strict parser.
            "env": {k: v for k, v in asdict(self.env).items() if v is not None},
            "planner": asdict(self.planner),
            "metrics": asdict(self.metrics),
            "output": {"dir": self.output_dir},
        }


def _parse_env(section: dict[str, Any]) -> EnvConfig:
    where = "env"
    map_kind = _require_choice(
        _take(section, "map_kind", str, where), SUPPORTED_MAP_KINDS, f"{where}.map_kind"
    )

    map_file: str | None = None
    size: int | None = None
    density: float | None = None

    if map_kind == "ascii":
        map_file = _take(section, "map_file", str, where)
        for forbidden in ("size", "density"):
            if forbidden in section:
                raise ConfigError(
                    f"{where}.{forbidden}: not allowed when map_kind is 'ascii' "
                    "(the map file determines the grid)"
                )
    else:
        size = _require_positive(_take(section, "size", int, where), f"{where}.size")
        if size < 2:
            raise ConfigError(f"{where}.size: must be >= 2, got {size}")
        density = float(_take(section, "density", (int, float), where))
        if not 0.0 <= density <= 1.0:
            raise ConfigError(f"{where}.density: must be in [0, 1], got {density}")
        if "map_file" in section:
            raise ConfigError(
                f"{where}.map_file: not allowed when map_kind is 'random'"
            )

    env = EnvConfig(
        map_kind=map_kind,
        num_agents=_require_positive(
            _take(section, "num_agents", int, where), f"{where}.num_agents"
        ),
        max_episode_steps=_require_positive(
            _take(section, "max_episode_steps", int, where), f"{where}.max_episode_steps"
        ),
        collision_system=_require_choice(
            _take(section, "collision_system", str, where),
            SUPPORTED_COLLISION_SYSTEMS,
            f"{where}.collision_system",
        ),
        on_target=_require_choice(
            _take(section, "on_target", str, where),
            SUPPORTED_ON_TARGET,
            f"{where}.on_target",
        ),
        obs_radius=_require_positive(
            _take(section, "obs_radius", int, where), f"{where}.obs_radius"
        ),
        map_file=map_file,
        size=size,
        density=density,
    )
    _reject_extra(section, where)
    return env


def parse_config(data: dict[str, Any], source_path: Path) -> ExperimentConfig:
    """Validate a raw config mapping into an :class:`ExperimentConfig`."""
    if not isinstance(data, dict):
        raise ConfigError(f"{source_path}: top level must be a mapping, got {_typename(data)}")

    remaining = dict(data)
    name = _take(remaining, "name", str, "config")
    seed = _take(remaining, "seed", int, "config")
    if seed < 0:
        raise ConfigError(f"config.seed: must be >= 0, got {seed}")

    env_section = _take(remaining, "env", dict, "config")
    planner_section = _take(remaining, "planner", dict, "config")
    metrics_section = _take(remaining, "metrics", dict, "config")
    output_section = _take(remaining, "output", dict, "config")
    _reject_extra(remaining, "config")

    env = _parse_env(dict(env_section))

    planner_remaining = dict(planner_section)
    planner = PlannerConfig(
        name=_require_choice(
            _take(planner_remaining, "name", str, "planner"),
            SUPPORTED_PLANNERS,
            "planner.name",
        )
    )
    _reject_extra(planner_remaining, "planner")

    metrics_remaining = dict(metrics_section)
    metrics = MetricsConfig(
        stuck_threshold=_require_positive(
            _take(metrics_remaining, "stuck_threshold", int, "metrics"),
            "metrics.stuck_threshold",
        )
    )
    _reject_extra(metrics_remaining, "metrics")

    output_remaining = dict(output_section)
    output_dir = _take(output_remaining, "dir", str, "output")
    _reject_extra(output_remaining, "output")

    return ExperimentConfig(
        name=name,
        seed=seed,
        env=env,
        planner=planner,
        metrics=metrics,
        output_dir=output_dir,
        source_path=source_path,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config from ``path``."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ConfigError(f"config file is empty: {path}")
    return parse_config(data, source_path=path)
