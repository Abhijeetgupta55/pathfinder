"""Tests that config loading is strict."""

from __future__ import annotations

import textwrap

import pytest
import yaml

from mapf.config import ConfigError, load_config, parse_config
from mapf.paths import PROJECT_ROOT

VALID = """
name: unit_test
seed: 1
env:
  map_kind: ascii
  map_file: maps/warehouse_30x30.map
  num_agents: 4
  max_episode_steps: 32
  collision_system: priority
  on_target: nothing
  obs_radius: 5
planner:
  name: a_star
metrics:
  stuck_threshold: 5
output:
  dir: runs
"""


def load_text(text: str, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return load_config(path)


def test_valid_config_loads(tmp_path):
    cfg = load_text(VALID, tmp_path)
    assert cfg.name == "unit_test"
    assert cfg.seed == 1
    assert cfg.env.num_agents == 4
    assert cfg.env.map_name == "warehouse_30x30"
    assert cfg.planner.name == "a_star"
    assert cfg.metrics.stuck_threshold == 5


def test_random_map_config_derives_its_name():
    cfg = parse_config(
        {
            "name": "r",
            "seed": 0,
            "env": {
                "map_kind": "random",
                "size": 16,
                "density": 0.2,
                "num_agents": 2,
                "max_episode_steps": 16,
                "collision_system": "priority",
                "on_target": "nothing",
                "obs_radius": 5,
            },
            "planner": {"name": "a_star"},
            "metrics": {"stuck_threshold": 3},
            "output": {"dir": "runs"},
        },
        source_path=PROJECT_ROOT / "x.yaml",
    )
    assert cfg.env.map_name == "random_16x16_d0.2"


def test_unknown_top_level_key_raises(tmp_path):
    with pytest.raises(ConfigError, match=r"unknown key\(s\) \['learning_rate'\]"):
        load_text(VALID + "learning_rate: 0.1\n", tmp_path)


def test_unknown_env_key_raises(tmp_path):
    text = VALID.replace("  obs_radius: 5", "  obs_radius: 5\n  typo: 3")
    with pytest.raises(ConfigError, match=r"env: unknown key\(s\) \['typo'\]"):
        load_text(text, tmp_path)


def test_missing_key_raises(tmp_path):
    text = VALID.replace("  num_agents: 4\n", "")
    with pytest.raises(ConfigError, match="missing required key 'num_agents'"):
        load_text(text, tmp_path)


def test_wrong_type_raises(tmp_path):
    text = VALID.replace("  num_agents: 4", "  num_agents: many")
    with pytest.raises(ConfigError, match="env.num_agents: expected int, got str"):
        load_text(text, tmp_path)


def test_bool_is_not_accepted_as_an_int(tmp_path):
    text = VALID.replace("  num_agents: 4", "  num_agents: true")
    with pytest.raises(ConfigError, match="got bool"):
        load_text(text, tmp_path)


def test_unsupported_on_target_raises(tmp_path):
    """Phase 1 only supports agents that stay parked on their goals."""
    text = VALID.replace("on_target: nothing", "on_target: finish")
    with pytest.raises(ConfigError, match=r"env.on_target: expected one of \['nothing'\]"):
        load_text(text, tmp_path)


def test_unknown_planner_raises(tmp_path):
    text = VALID.replace("name: a_star", "name: cbs")
    with pytest.raises(ConfigError, match="planner.name"):
        load_text(text, tmp_path)


def test_size_is_rejected_for_an_ascii_map(tmp_path):
    text = VALID.replace("  map_kind: ascii", "  map_kind: ascii\n  size: 10")
    with pytest.raises(ConfigError, match="not allowed when map_kind is 'ascii'"):
        load_text(text, tmp_path)


def test_map_file_is_rejected_for_a_random_map(tmp_path):
    text = VALID.replace(
        "  map_kind: ascii\n  map_file: maps/warehouse_30x30.map",
        "  map_kind: random\n  size: 10\n  density: 0.1\n  map_file: maps/x.map",
    )
    with pytest.raises(ConfigError, match="not allowed when map_kind is 'random'"):
        load_text(text, tmp_path)


def test_negative_agent_count_raises(tmp_path):
    text = VALID.replace("  num_agents: 4", "  num_agents: 0")
    with pytest.raises(ConfigError, match="env.num_agents: must be >= 1"):
        load_text(text, tmp_path)


def test_missing_file_raises():
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(PROJECT_ROOT / "configs" / "nope.yaml")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="config file is empty"):
        load_config(path)


@pytest.mark.parametrize(
    "config_name",
    ["phase1_astar", "phase1_open_4agents", "phase1_warehouse_64agents"],
)
def test_bundled_configs_are_valid(config_name):
    cfg = load_config(PROJECT_ROOT / "configs" / f"{config_name}.yaml")
    assert cfg.name == config_name


def test_as_dict_round_trips_through_yaml():
    cfg = load_config(PROJECT_ROOT / "configs" / "phase1_astar.yaml")
    reloaded = parse_config(
        yaml.safe_load(yaml.safe_dump(cfg.as_dict())), source_path=cfg.source_path
    )
    assert reloaded.as_dict() == cfg.as_dict()
