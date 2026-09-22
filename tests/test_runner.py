"""End-to-end episode tests, including reproducibility."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mapf.config import load_config
from mapf.env.scenario import action_for_move, build_scenario
from mapf.paths import PROJECT_ROOT
from mapf.run import make_run_dir, write_run
from mapf.runner import run_episode
from mapf.trace.writer import dump_trace, read_trace, validate_trace


def test_episode_produces_a_valid_trace(fake_git, config_factory):
    cfg = config_factory(num_agents=4, max_episode_steps=64)
    result = run_episode(cfg, fake_git)
    validate_trace(result.trace)
    assert result.trace["meta"]["num_agents"] == 4
    assert result.trace["steps"][0]["positions"] == [
        list(p) for p in result.scenario.starts
    ]


def test_trace_positions_only_ever_take_legal_steps(fake_git, config_factory):
    """Consecutive positions differ by at most one 4-connected move."""
    cfg = config_factory(num_agents=8, max_episode_steps=64)
    result = run_episode(cfg, fake_git)
    steps = result.trace["steps"]
    for before, after in zip(steps, steps[1:]):
        for agent_idx, (was, now) in enumerate(
            zip(before["positions"], after["positions"])
        ):
            delta = abs(was[0] - now[0]) + abs(was[1] - now[1])
            assert delta <= 1, f"agent {agent_idx} teleported {was} -> {now}"


def test_agents_never_occupy_the_same_cell(fake_git, config_factory):
    """pogema forbids overlap; if this ever fails our collision model is wrong."""
    cfg = config_factory(num_agents=32, max_episode_steps=64)
    result = run_episode(cfg, fake_git)
    for step in result.trace["steps"]:
        cells = [tuple(p) for p in step["positions"]]
        assert len(set(cells)) == len(cells), f"overlap at t={step['t']}"


def test_agents_never_stand_on_obstacles(fake_git, config_factory):
    cfg = config_factory(num_agents=16, max_episode_steps=64)
    result = run_episode(cfg, fake_git)
    obstacles = {tuple(cell) for cell in result.trace["obstacles"]}
    for step in result.trace["steps"]:
        for position in step["positions"]:
            assert tuple(position) not in obstacles


def test_trace_metrics_exclude_wall_clock_timings(fake_git, config_factory):
    cfg = config_factory(num_agents=4)
    result = run_episode(cfg, fake_git)
    assert "planning_time_sec" not in result.trace["metrics"]
    assert "planning_time_sec" in result.metrics
    assert result.metrics["planning_time_sec"] >= 0.0


def test_lower_bounds_do_not_exceed_achieved_costs(fake_git, config_factory):
    """Independent A* costs are a relaxation, so they bound the real episode."""
    cfg = config_factory(num_agents=16, max_episode_steps=128)
    metrics = run_episode(cfg, fake_git).metrics
    assert metrics["lower_bound_sum_of_costs"] <= metrics["sum_of_costs"]
    assert metrics["lower_bound_makespan"] <= metrics["makespan"]


# --- reproducibility --------------------------------------------------------


def test_same_seed_produces_byte_identical_traces(fake_git, config_factory):
    cfg = config_factory(num_agents=32, max_episode_steps=128, seed=42)
    first = dump_trace(run_episode(cfg, fake_git).trace)
    second = dump_trace(run_episode(cfg, fake_git).trace)
    assert first == second


def test_same_seed_produces_byte_identical_files(tmp_path, fake_git, config_factory):
    cfg = config_factory(num_agents=16, max_episode_steps=128, seed=42)
    written = []
    for index in range(2):
        result = run_episode(cfg, fake_git)
        run_dir = make_run_dir(
            tmp_path, f"{cfg.name}_{index}", datetime.now(timezone.utc)
        )
        write_run(cfg, result, run_dir)
        written.append((run_dir / "trace.json").read_bytes())
    assert written[0] == written[1]


def test_different_seeds_produce_different_scenarios(fake_git, config_factory):
    one = run_episode(config_factory(num_agents=16, seed=1), fake_git)
    two = run_episode(config_factory(num_agents=16, seed=2), fake_git)
    assert one.scenario.starts != two.scenario.starts


# --- the scenario wrapper ---------------------------------------------------


def test_scenario_coordinates_are_map_local(config_factory):
    """pogema's internal border padding must not leak out of mapf.env.scenario."""
    cfg = config_factory(num_agents=4)
    scenario = build_scenario(cfg)
    assert scenario.obstacles.shape == (30, 30)
    for row, col in scenario.starts + scenario.goals:
        assert 0 <= row < 30 and 0 <= col < 30


def test_scenario_starts_and_goals_are_on_free_cells(config_factory):
    scenario = build_scenario(config_factory(num_agents=32))
    for cell in scenario.starts + scenario.goals:
        assert scenario.obstacles[cell] == 0


def test_action_encoding_matches_pogema_moves():
    assert action_for_move((3, 3), (3, 3)) == 0
    assert action_for_move((3, 3), (2, 3)) == 1  # up
    assert action_for_move((3, 3), (4, 3)) == 2  # down
    assert action_for_move((3, 3), (3, 2)) == 3  # left
    assert action_for_move((3, 3), (3, 4)) == 4  # right


def test_action_for_illegal_move_raises():
    with pytest.raises(ValueError, match="not a legal single step"):
        action_for_move((0, 0), (2, 2))


# --- the bundled scenarios --------------------------------------------------


def test_open_map_with_four_agents_is_essentially_conflict_free(fake_git):
    cfg = load_config(PROJECT_ROOT / "configs" / "phase1_open_4agents.yaml")
    metrics = run_episode(cfg, fake_git).metrics
    assert metrics["success"] == 1.0
    assert metrics["total_collisions"] <= 1
    assert metrics["stuck_agents"] == 0


def test_warehouse_with_sixtyfour_agents_is_congested(fake_git):
    cfg = load_config(PROJECT_ROOT / "configs" / "phase1_warehouse_64agents.yaml")
    metrics = run_episode(cfg, fake_git).metrics
    assert metrics["total_collisions"] > 50, "narrow aisles must produce conflicts"
    assert metrics["stuck_agents"] > 0, "blocked agents must stall"


def test_run_directory_contains_config_trace_and_metrics(tmp_path, fake_git, config_factory):
    cfg = config_factory(num_agents=4, max_episode_steps=32)
    result = run_episode(cfg, fake_git)
    run_dir = make_run_dir(tmp_path, cfg.name, datetime.now(timezone.utc))
    write_run(cfg, result, run_dir)

    assert {p.name for p in run_dir.iterdir()} == {
        "config.yaml",
        "trace.json",
        "metrics.json",
    }
    read_trace(run_dir / "trace.json")
