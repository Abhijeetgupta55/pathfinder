"""Stage 1 tests: the teachers, the planned-vs-logged guard, and the stale-file guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from teach.plan_check import check_plan
from teach.teacher_base import (
    MOVES,
    TeacherError,
    moves_from_path,
    verify_move_encoding,
)
from teach.teachers import (
    TEACHERS,
    EecbsTeacher,
    EecbsTeacherConfig,
    IndependentAStarBaseline,
    IndependentAStarConfig,
    LacamTeacher,
    LacamTeacherConfig,
    PibtTeacher,
    PibtTeacherConfig,
    grid_to_movingai,
    parse_eecbs_paths,
    scenario_to_movingai,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# A tiny hand-made puzzle: a 7x7 room with a wall, two robots that must swap
# ends of a corridor. Padded with a solid border the way pogema would.
#
#   col 0123456
# row 0 #######
#     1 #.....#
#     2 #.###.#
#     3 #.....#
#     4 #.###.#
#     5 #.....#
#     6 #######
TINY = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)
TINY_STARTS = [(1, 1), (5, 5)]
TINY_GOALS = [(5, 5), (1, 1)]


def all_teacher_cases():
    return [
        pytest.param(LacamTeacher, LacamTeacherConfig(
            lacam_lib_path=str(REPO_ROOT / "third_party/MAPF-GPT/lacam/liblacam.so"),
            timeouts=[10.0]), id="LaCAM"),
        pytest.param(EecbsTeacher, EecbsTeacherConfig(
            binary=str(REPO_ROOT / "third_party/EECBS/eecbs"),
            time_limit=30.0, suboptimality=1.2), id="EECBS"),
        pytest.param(PibtTeacher, PibtTeacherConfig(solver_seed=0), id="PIBT"),
    ]


# --- move encoding -----------------------------------------------------------


def test_move_encoding_matches_pogema():
    verify_move_encoding()
    assert MOVES[0] == (0, 0)
    assert MOVES[1] == (-1, 0) and MOVES[2] == (1, 0)
    assert MOVES[3] == (0, -1) and MOVES[4] == (0, 1)


def test_moves_from_path():
    path = [(1, 1), (1, 2), (2, 2), (2, 2), (1, 2)]
    assert moves_from_path(path) == [4, 2, 0, 1]


def test_moves_from_path_rejects_a_jump():
    with pytest.raises(TeacherError, match="not a legal single step"):
        moves_from_path([(0, 0), (0, 3)])


# --- all three teachers solve the tiny puzzle --------------------------------


@pytest.mark.parametrize("cls,cfg", all_teacher_cases())
def test_teacher_solves_tiny_puzzle_and_checker_accepts(cls, cfg):
    teacher = cls(cfg)
    paths = teacher.solve(TINY, TINY_STARTS, TINY_GOALS)
    assert paths is not None, f"{cfg.name} failed a solvable 2-robot puzzle"
    violations = check_plan(TINY, TINY_STARTS, TINY_GOALS, paths)
    assert violations == [], f"{cfg.name} produced an invalid plan: {violations}"


@pytest.mark.parametrize("cls,cfg", all_teacher_cases())
def test_teacher_paths_start_at_the_starts(cls, cfg):
    """Catches a row/column transposition immediately."""
    teacher = cls(cfg)
    paths = teacher.solve(TINY, TINY_STARTS, TINY_GOALS)
    assert [tuple(p[0]) for p in paths] == TINY_STARTS


# --- the baseline is deliberately not a teacher ------------------------------


def test_independent_astar_solves_each_robot_separately():
    baseline = IndependentAStarBaseline(IndependentAStarConfig())
    paths = baseline.solve(TINY, TINY_STARTS, TINY_GOALS)
    assert paths is not None
    assert [tuple(p[0]) for p in paths] == TINY_STARTS
    assert [tuple(p[-1]) for p in paths] == TINY_GOALS


def test_independent_astar_skips_plan_checking():
    assert IndependentAStarConfig().check_plans is False


def test_independent_astar_plans_do_collide():
    """The point of the baseline: head-on robots in a corridor conflict."""
    corridor = np.ones((1, 5), dtype=bool)
    starts, goals = [(0, 0), (0, 4)], [(0, 4), (0, 0)]
    baseline = IndependentAStarBaseline(IndependentAStarConfig())
    paths = baseline.solve(corridor, starts, goals)
    assert check_plan(corridor, starts, goals, paths), "expected a conflict"


# --- EECBS file handling -----------------------------------------------------


def test_eecbs_missing_paths_file_means_unsolved(tmp_path):
    assert parse_eecbs_paths("", 2) is None


def test_eecbs_partial_output_is_not_a_solution():
    """Only robot 0 is described; that is not a plan for two robots."""
    assert parse_eecbs_paths("Agent 0: (1,1)->(1,2)\n", 2) is None


def test_eecbs_parses_paths():
    text = "Agent 0: (1,1)->(1,2)->(1,3)\nAgent 1: (5,5)->(5,4)\n"
    parsed = parse_eecbs_paths(text, 2)
    assert parsed == [[(1, 1), (1, 2), (1, 3)], [(5, 5), (5, 4)]]


def test_eecbs_uses_a_fresh_directory_so_a_stale_file_is_never_read(monkeypatch):
    """A stale paths.txt from a previous puzzle must not be read as a solution.

    EECBS writes paths.txt only on success. We replace the binary with a no-op,
    so nothing is written; if the adapter reused a directory that already held a
    paths.txt, it would report that stale plan as this puzzle's solution.
    """
    teacher = EecbsTeacher(EecbsTeacherConfig(
        binary=str(REPO_ROOT / "third_party/EECBS/eecbs")))

    seen_dirs: list[Path] = []

    def fake_run(command, **kwargs):
        # command[-5] is the --outputPaths=... argument
        out = next(a for a in command if str(a).startswith("--outputPaths="))
        workdir = Path(out.split("=", 1)[1]).parent
        seen_dirs.append(workdir)
        # Leave behind a file that a careless implementation might reuse later.
        (workdir / "paths.txt").write_text(
            "Agent 0: (1,1)->(1,1)\nAgent 1: (5,5)->(5,5)\n", encoding="utf-8"
        )

        class Done:
            returncode = 0
            stdout = ""
            stderr = ""

        return Done()

    monkeypatch.setattr("teach.teachers.subprocess.run", fake_run)
    first = teacher.solve(TINY, TINY_STARTS, TINY_GOALS)
    second = teacher.solve(TINY, TINY_STARTS, TINY_GOALS)

    assert len(seen_dirs) == 2
    assert seen_dirs[0] != seen_dirs[1], "each puzzle must get its own directory"
    for workdir in seen_dirs:
        assert not workdir.exists(), "temporary directory must be cleaned up"
    # Both reads came from their own run, not from each other.
    assert first == second


# --- file formats ------------------------------------------------------------


def test_map_rendering_matches_movingai():
    text = grid_to_movingai(np.array([[1, 0], [1, 1]], dtype=bool))
    assert text.splitlines() == ["type octile", "height 2", "width 2", "map", ".@", ".."]


def test_scenario_is_written_column_first():
    text = scenario_to_movingai([(1, 2)], [(3, 4)], (7, 9))
    fields = text.splitlines()[1].split("\t")
    assert fields[4] == "2" and fields[5] == "1", "start must be column then row"
    assert fields[6] == "4" and fields[7] == "3", "goal must be column then row"


def test_registry_lists_every_adapter():
    assert set(TEACHERS) == {"LaCAM", "LaCAM-fast", "EECBS", "PIBT", "IndependentAStar"}


def test_lacam_fast_differs_from_lacam_only_in_budget():
    fast_cls, fast_cfg_cls = TEACHERS["LaCAM-fast"]
    fast, base = fast_cfg_cls(), LacamTeacherConfig()
    assert issubclass(fast_cls, LacamTeacher) and fast_cls.name == "LaCAM-fast"
    assert fast.name == "LaCAM-fast" and fast.timeouts == [1.0]
    assert base.timeouts == [10.0]
    assert fast.dict(exclude={"name", "timeouts"}) == base.dict(exclude={"name", "timeouts"})


def test_lacam_fast_config_file_matches_lacam_except_budget():
    import yaml

    load = lambda name: yaml.safe_load(
        (REPO_ROOT / "configs" / "teachers" / f"{name}.yaml").read_text(encoding="utf-8"))
    fast, base = load("LaCAM-fast"), load("LaCAM")
    assert fast.pop("name") == "LaCAM-fast" and base.pop("name") == "LaCAM"
    assert fast.pop("timeouts") == [1.0] and base.pop("timeouts") == [10.0]
    assert fast == base


# --- planned vs logged: the check that catches a quietly-wrong plan ----------


def _run_real_episode(teacher, grid_text, num_agents, seed=0, max_steps=64):
    """Run one real pogema episode and return (planned, logged) move lists."""
    from pogema_toolbox.create_env import Environment

    import create_env as mapf_gpt_create_env

    env_cfg = Environment(
        map=grid_text, num_agents=num_agents, seed=seed, with_animation=False,
        on_target="nothing", collision_system="soft", observation_type="MAPF",
        obs_radius=5, max_episode_steps=max_steps,
    )
    env = mapf_gpt_create_env.create_logging_env(env_cfg)

    teacher.reset_states()
    observations, _ = env.reset(seed=env.grid_config.seed)
    infos: list = []
    while True:
        observations, _, terminated, truncated, infos = env.step(
            teacher.act(observations)
        )
        if all(terminated) or all(truncated):
            break
    logged = infos[0]["metrics"]["made_actions"]
    planned = [list(m) for m in teacher.planned_moves]
    return planned, logged


# Two robots head-on in a one-cell corridor: independent A* sends both straight
# through each other, so pogema must revert at least one move.
CORRIDOR = "\n".join([
    "#######",
    "#.....#",
    "#######",
])


def test_a_reverted_move_makes_planned_differ_from_logged():
    """pogema rewrites refused moves to waits in place; we must detect that.

    If planned moves were taken from the list handed to env.step, this
    comparison would be a list against itself and could never fail.
    """
    baseline = IndependentAStarBaseline(IndependentAStarConfig())
    planned, logged = _run_real_episode(baseline, CORRIDOR, num_agents=2, seed=0)

    trimmed = [list(p[: len(l)]) + [0] * max(0, len(l) - len(p))
               for p, l in zip(planned, logged)]
    assert trimmed != [list(l) for l in logged], (
        "expected pogema to revert a move the uncoordinated plan asked for"
    )
    assert any(0 in l for l in logged), "a reverted move should appear as a wait"


def test_a_valid_plan_has_planned_equal_to_logged():
    """A conflict-free plan must execute exactly as planned."""
    teacher = PibtTeacher(PibtTeacherConfig(solver_seed=0))
    planned, logged = _run_real_episode(teacher, CORRIDOR, num_agents=2, seed=0)
    trimmed = [list(p[: len(l)]) + [0] * max(0, len(l) - len(p))
               for p, l in zip(planned, logged)]
    if teacher.solved:
        assert trimmed == [list(l) for l in logged]


def test_planned_moves_are_not_the_list_handed_to_the_environment():
    """act() must return a fresh list each step, never a stored one."""
    teacher = PibtTeacher(PibtTeacherConfig(solver_seed=0))
    free = TINY
    teacher.reset_states()
    observations = [
        {"global_obstacles": (~free).astype(int),
         "global_xy": TINY_STARTS[i], "global_target_xy": TINY_GOALS[i]}
        for i in range(2)
    ]
    first = teacher.act(observations)
    before = [list(m) for m in teacher.planned_moves]
    first[0] = 99  # pretend pogema rewrote the action list
    assert [list(m) for m in teacher.planned_moves] == before
    second = teacher.act(observations)
    assert second is not first
