"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from mapf.config import EnvConfig, ExperimentConfig, MetricsConfig, PlannerConfig
from mapf.env.maps import parse_ascii_map
from mapf.gitinfo import GitInfo
from mapf.paths import PROJECT_ROOT

#: A 5x5 grid whose optimal paths are checkable by eye: two full-width shelf
#: rows leave only column 0 and column 4 connecting the three open rows.
#:
#:     col 01234
#:  row 0 .....
#:      1 .###.
#:      2 .....
#:      3 .###.
#:      4 .....
HAND_CHECKED_5X5 = """\
.....
.###.
.....
.###.
....."""


@pytest.fixture
def grid_5x5() -> np.ndarray:
    return parse_ascii_map(HAND_CHECKED_5X5, source="grid_5x5")


@pytest.fixture
def fake_git() -> GitInfo:
    return GitInfo(commit="0" * 40, dirty=False)


@pytest.fixture
def config_factory():
    """Factory fixture for building experiment configs without YAML."""
    return make_config


def make_config(
    *,
    name: str = "test",
    seed: int = 42,
    map_kind: str = "ascii",
    map_file: str | None = "maps/warehouse_30x30.map",
    size: int | None = None,
    density: float | None = None,
    num_agents: int = 4,
    max_episode_steps: int = 64,
    collision_system: str = "priority",
    stuck_threshold: int = 10,
) -> ExperimentConfig:
    """Build an :class:`ExperimentConfig` directly, bypassing YAML."""
    return ExperimentConfig(
        name=name,
        seed=seed,
        env=EnvConfig(
            map_kind=map_kind,
            num_agents=num_agents,
            max_episode_steps=max_episode_steps,
            collision_system=collision_system,
            on_target="nothing",
            obs_radius=5,
            map_file=map_file,
            size=size,
            density=density,
        ),
        planner=PlannerConfig(name="a_star"),
        metrics=MetricsConfig(stuck_threshold=stuck_threshold),
        output_dir="runs",
        source_path=PROJECT_ROOT / "configs" / "test.yaml",
    )
