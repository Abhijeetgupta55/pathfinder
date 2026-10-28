"""Tests for turning logged evaluation records back into episodes.

The point of ``teach.load_rollouts`` is that an analysis cannot quietly describe
a different puzzle than the one that ran, so most of these tests are about what
it refuses to do.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from teach.load_rollouts import (
    OBS_RADIUS,
    Episode,
    RolloutError,
    free_cells,
    load_episode,
    load_episodes,
    load_maps,
    to_map_local,
)

#: A 5x5 corridor map: only row 2 connects the left and right halves.
GRID = """
.....
.###.
.....
.###.
.....
"""

MAPS = {"test-map": GRID}


def record(
    actions: list[list[int]] | None,
    starts: list[list[int]] | None,
    *,
    num_agents: int = 2,
    seed: int = 0,
    metrics: dict | None = None,
) -> dict:
    payload = {"ISR": 1.0, "CSR": 1.0, "ep_length": 1}
    payload.update(metrics or {})
    if actions is not None:
        payload["made_actions"] = actions
    if starts is not None:
        payload["init_positions"] = starts
    return {
        "algorithm": "student-test",
        "env_grid_search": {"map_name": "test-map", "num_agents": num_agents, "seed": seed},
        "metrics": payload,
    }


def test_free_cells_marks_obstacles():
    free = free_cells(GRID)
    assert free.shape == (5, 5)
    assert free[0].all()
    assert not free[1, 1] and not free[1, 3]
    assert free[1, 0] and free[1, 4]


def test_to_map_local_strips_the_padding():
    assert to_map_local([[7, 7], [5, 9]]) == ((2, 2), (0, 4))
    assert OBS_RADIUS == 5


def test_missing_actions_raises_rather_than_inventing_a_path():
    with pytest.raises(RolloutError, match="no logged actions"):
        load_episode(record(None, [[5, 5]]), MAPS)


def test_missing_starts_raises():
    with pytest.raises(RolloutError, match="no logged actions"):
        load_episode(record([[0]], None), MAPS)


def test_unknown_map_raises():
    bad = record([[0]], [[5, 5]])
    bad["env_grid_search"]["map_name"] = "not-a-map"
    with pytest.raises(RolloutError, match="not in the map library"):
        load_episode(bad, MAPS)


def test_mismatched_starts_raise():
    """A start that is not where the instance puts it must stop the analysis.

    The rebuilt layout comes from pogema's own generator, so disagreement means
    the environment settings used to rebuild differ from the ones that ran.
    """
    with pytest.raises(RolloutError, match="rebuilt starts differ"):
        # (99, 99) in the padded frame is nowhere on a 5x5 map.
        load_episode(record([[0], [0]], [[99, 99], [99, 98]]), MAPS)


def test_round_trips_a_real_instance():
    """Rebuild one instance, log its own starts back, and reconstruct it."""
    from teach.load_rollouts import EVAL_ENVIRONMENT
    from teach.instances import instantiate

    layout = instantiate(GRID, num_agents=2, seed=3, environment=dict(EVAL_ENVIRONMENT))
    padded = [[r + OBS_RADIUS, c + OBS_RADIUS] for r, c in layout.starts]
    # Both robots wait for three steps: paths stay on the start cells.
    episode = load_episode(record([[0, 0, 0], [0, 0, 0]], padded, seed=3), MAPS)

    assert isinstance(episode, Episode)
    assert episode.starts == layout.starts
    assert episode.goals == layout.goals
    assert episode.steps == 3
    assert all(len(p) == 4 for p in episode.paths)
    assert all(tuple(p[0]) == tuple(p[-1]) for p in episode.paths)
    assert episode.free.shape == (5, 5)


def test_paths_follow_pogema_move_encoding():
    """2 is down (+1,0) and 4 is right (0,+1); row 2 is the open corridor."""
    from teach.load_rollouts import EVAL_ENVIRONMENT
    from teach.instances import instantiate

    layout = instantiate(GRID, num_agents=1, seed=11, environment=dict(EVAL_ENVIRONMENT))
    start = layout.starts[0]
    padded = [[start[0] + OBS_RADIUS, start[1] + OBS_RADIUS]]
    episode = load_episode(record([[2, 4]], padded, num_agents=1, seed=11), MAPS)

    row, col = start
    assert tuple(episode.paths[0][1]) == (row + 1, col)
    assert tuple(episode.paths[0][2]) == (row + 1, col + 1)


def test_stuck_robots_excludes_a_robot_parked_on_its_goal():
    """Motionless on the goal is finished, not stuck."""
    from teach.load_rollouts import EVAL_ENVIRONMENT
    from teach.instances import instantiate

    layout = instantiate(GRID, num_agents=2, seed=5, environment=dict(EVAL_ENVIRONMENT))
    padded = [[r + OBS_RADIUS, c + OBS_RADIUS] for r, c in layout.starts]
    episode = load_episode(record([[0, 0], [0, 0]], padded, seed=5), MAPS)

    # Neither robot starts on its goal (instances.layout_violations rejects that),
    # so both standing still for the whole episode are stuck.
    assert episode.stuck_robots(window=2) == (True, True)
    assert episode.arrived() == (False, False)

    # Pretend the goals are the start cells: then nobody is stuck.
    parked = Episode(**{**episode.__dict__, "goals": episode.starts})
    assert parked.stuck_robots(window=2) == (False, False)
    assert parked.arrived() == (True, True)


def test_load_episodes_rejects_a_missing_file(tmp_path):
    with pytest.raises(RolloutError, match="no result file"):
        list(load_episodes(tmp_path / "nope.json"))


def test_load_episodes_reads_a_file(tmp_path):
    from teach.load_rollouts import EVAL_ENVIRONMENT
    from teach.instances import instantiate

    layout = instantiate(GRID, num_agents=2, seed=7, environment=dict(EVAL_ENVIRONMENT))
    padded = [[r + OBS_RADIUS, c + OBS_RADIUS] for r, c in layout.starts]
    path = tmp_path / "set.json"
    path.write_text(json.dumps([record([[0], [0]], padded, seed=7)] * 2), encoding="utf-8")

    episodes = list(load_episodes(path, MAPS))
    assert len(episodes) == 2
    assert all(e.goals == layout.goals for e in episodes)


def test_committed_map_library_covers_the_evaluation_sets():
    """The committed map file must answer every map the subsets reference."""
    import yaml
    from pathlib import Path

    from teach.load_rollouts import load_maps as _load

    maps = _load()
    root = Path(__file__).resolve().parents[1] / "configs" / "eval" / "subset"
    referenced: set[str] = set()
    for config in sorted(root.glob("*.yaml")):
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        referenced.update(data["environment"]["map_name"]["grid_search"])
    assert referenced
    assert not referenced - set(maps)


def test_committed_logged_runs_reconstruct():
    """Every logged Stage 5 episode in results/ must rebuild without error."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results" / "stage5"
    paths = sorted(root.glob("eval_student-*-sampled/0*.json"))
    if not paths:
        pytest.skip("logged Stage 5 results are not present")
    maps = load_maps()
    total = 0
    for path in paths:
        for episode in load_episodes(path, maps):
            assert len(episode.paths) == episode.num_agents
            assert len(episode.goals) == episode.num_agents
            total += 1
    assert total == 6 * 48, total
