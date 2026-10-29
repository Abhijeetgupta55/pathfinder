"""Synthetic tests: unexplained-move labels on hand-built observations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from teach.run_unexplained import load_config, load_summaries
from teach.teachability import COST2GO_TOKENS, SLOT_TOKENS, WAIT, WAIT_ON_GOAL
from teach.teachability_v2 import nearest_distance
from teach.unexplained import (
    DETOUR,
    GOAL_WAIT,
    NEIGHBOUR_INDEX,
    PROGRESS,
    WAIT_OFF_GOAL,
    UnexplainedError,
    classify_moves,
    summarise,
    training_lessons,
    unexplained_mask,
    window_index,
)

UP, DOWN, LEFT, RIGHT = 1, 2, 3, 4

#: Encoder vocabulary (encoder.cpp, value limit 20): value v -> v + 20 for
#: -20..20, then -80 (wall), -40, +40, then six action letters and sixteen
#: next-action strings, then '!' padding.
WALL = 41
PAD = 44 + 6 + 16


def tok(value: int) -> int:
    assert -20 <= value <= 20
    return value + 20


def obs(
    goal: tuple[int, int] = (3, 0),
    steps: dict[int, int] | None = None,
    neighbour: tuple[int, int] | None = None,
) -> np.ndarray:
    """One observation. ``steps`` maps action -> relative cost-to-go of the cell
    it enters (default: up and left are closer, down and right farther)."""
    row = np.full(256, PAD, dtype=np.int8)
    row[:COST2GO_TOKENS] = tok(2)
    row[window_index(0, 0)] = tok(0)
    for action, value in ({UP: -1, LEFT: -1, DOWN: 1, RIGHT: 1} | (steps or {})).items():
        row[NEIGHBOUR_INDEX[action]] = value if value == WALL else tok(value)
    ego = COST2GO_TOKENS
    row[ego:ego + 4] = [tok(0), tok(0), tok(goal[0]), tok(goal[1])]
    if neighbour is not None:
        other = COST2GO_TOKENS + SLOT_TOKENS
        row[other:other + 4] = [tok(neighbour[0]), tok(neighbour[1]), tok(0), tok(0)]
    return row


def kinds_of(rows: list[np.ndarray], actions: list[int]) -> list[int]:
    return classify_moves(np.asarray(rows, dtype=np.int8), actions).tolist()


# --- geometry ----------------------------------------------------------------


def test_window_centre_is_token_60():
    assert window_index(0, 0) == 60


def test_neighbour_cells_follow_pogema_moves():
    # up = row - 1, down = row + 1, left = col - 1, right = col + 1 (CLAUDE.md)
    assert NEIGHBOUR_INDEX == {UP: 49, DOWN: 71, LEFT: 59, RIGHT: 61}


def test_nearest_distance_reads_slot_one():
    rows = np.asarray([obs(neighbour=(1, 1)), obs(neighbour=(0, -3)), obs()],
                      dtype=np.int8)
    assert nearest_distance(rows).tolist() == [2, 3, -1]


# --- classification ----------------------------------------------------------


def test_step_towards_goal_is_progress():
    assert kinds_of([obs(), obs()], [UP, LEFT]) == [PROGRESS, PROGRESS]


def test_step_away_from_goal_is_detour():
    assert kinds_of([obs(), obs()], [DOWN, RIGHT]) == [DETOUR, DETOUR]


def test_wait_off_goal_is_a_wait():
    assert kinds_of([obs()], [WAIT]) == [WAIT_OFF_GOAL]


def test_wait_on_goal_is_explained_whichever_label_it_has():
    on_goal = obs(goal=(0, 0), steps={UP: 1, LEFT: 1})
    assert kinds_of([on_goal, on_goal], [WAIT, WAIT_ON_GOAL]) == [GOAL_WAIT, GOAL_WAIT]


def test_stepping_off_the_goal_is_a_detour():
    on_goal = obs(goal=(0, 0), steps={UP: 1, LEFT: 1})
    assert kinds_of([on_goal], [UP]) == [DETOUR]


def test_wait_on_goal_label_off_goal_raises():
    with pytest.raises(UnexplainedError, match="not on its goal"):
        kinds_of([obs()], [WAIT_ON_GOAL])


def test_move_into_a_wall_raises():
    with pytest.raises(UnexplainedError, match="relative cost-to-go"):
        kinds_of([obs(steps={UP: WALL})], [UP])


def test_unknown_action_raises():
    with pytest.raises(UnexplainedError, match="unknown action"):
        kinds_of([obs()], [6])


def test_length_mismatch_raises():
    with pytest.raises(UnexplainedError, match="actions"):
        classify_moves(np.asarray([obs()], dtype=np.int8), [WAIT, WAIT])


# --- unexplained -------------------------------------------------------------


@pytest.mark.parametrize("neighbour, expected", [
    (None, True),        # alone in the window
    ((0, 3), True),      # nearest robot 3 cells away
    ((1, 1), False),     # 2 cells away: the robot can see why
    ((0, 1), False),     # adjacent
])
def test_wait_is_unexplained_only_without_a_robot_within_two(neighbour, expected):
    rows = np.asarray([obs(neighbour=neighbour)], dtype=np.int8)
    kinds = classify_moves(rows, [WAIT])
    assert unexplained_mask(kinds, nearest_distance(rows), 2).tolist() == [expected]


def test_progress_and_goal_waits_are_never_unexplained():
    rows = np.asarray([obs(), obs(goal=(0, 0), steps={UP: 1, LEFT: 1})], dtype=np.int8)
    kinds = classify_moves(rows, [UP, WAIT])
    assert unexplained_mask(kinds, nearest_distance(rows), 2).tolist() == [False, False]


def test_negative_threshold_raises():
    with pytest.raises(UnexplainedError):
        unexplained_mask(np.array([WAIT_OFF_GOAL]), np.array([-1]), -1)


# --- summary -----------------------------------------------------------------


def small_summary(seed: int = 0, maps: list[str] | None = None):
    kinds = np.array([PROGRESS, WAIT_OFF_GOAL, DETOUR, WAIT_OFF_GOAL, GOAL_WAIT, PROGRESS])
    distances = np.array([-1, -1, 4, 1, -1, 2])
    unexplained = unexplained_mask(kinds, distances, 2)
    alone = ~((distances >= 0) & (distances <= 2))
    maps = maps or ["a", "a", "a", "b", "b", "b"]
    return summarise("T", kinds, unexplained, alone, maps, 500, seed)


def test_summary_shares_are_hand_counted():
    summary = small_summary()
    assert summary.counts["unexplained"] == 2          # lesson 1 (wait) and 2 (detour)
    assert summary.shares["wait"] == pytest.approx(2 / 6)
    assert summary.shares["detour"] == pytest.approx(1 / 6)
    assert summary.shares["unexplained"] == pytest.approx(2 / 6)
    # Four lessons have nobody within two cells; two of them are unexplained.
    assert summary.shares["unexplained_rate_alone"] == pytest.approx(2 / 4)


def test_summary_interval_is_seeded_and_brackets_the_estimate():
    first, second = small_summary(seed=3), small_summary(seed=3)
    assert first.intervals == second.intervals
    low, high = first.intervals["unexplained"]
    assert low <= first.shares["unexplained"] <= high


def test_single_map_has_no_interval():
    summary = small_summary(maps=["a"] * 6)
    assert summary.intervals["unexplained"] is None


def test_summary_rejects_no_lessons():
    with pytest.raises(UnexplainedError):
        summarise("T", np.array([], dtype=np.int64), np.array([], dtype=bool),
                  np.array([], dtype=bool), [], 10, 0)


# --- training lessons --------------------------------------------------------


def test_training_lessons_keep_train_maps_and_credit_the_first_copy():
    a, b, c = obs(goal=(3, 0)), obs(goal=(0, 3)), obs(goal=(2, 2))
    tokens = np.asarray([a, a, b, c], dtype=np.int8)
    maps = ["m1", "m2", "m2", "held_out"]
    kept, actions, kept_maps = training_lessons(tokens, [UP, UP, LEFT, UP], maps,
                                                ["m1", "m2"], 0, 2)
    assert len(kept) == 2                     # a's duplicate and c are gone
    by_goal = {int(row[COST2GO_TOKENS + 3]): name for row, name in zip(kept, kept_maps)}
    assert by_goal == {tok(0): "m1", tok(3): "m2"}   # a credited to m1, its first copy


def test_training_lessons_refuse_a_count_the_filter_cannot_supply():
    tokens = np.asarray([obs(), obs(goal=(0, 3))], dtype=np.int8)
    with pytest.raises(UnexplainedError, match="fewer than 3"):
        training_lessons(tokens, [UP, LEFT], ["m1", "m1"], ["m1"], 0, 3)


def test_training_lessons_need_a_training_map():
    with pytest.raises(UnexplainedError, match="training map"):
        training_lessons(np.asarray([obs()], dtype=np.int8), [UP], ["m1"], ["m9"], 0, 1)


# --- config ------------------------------------------------------------------


GOOD_CONFIG = """\
lessons_dir: runs/stage3/lessons
teachers: [LaCAM, EECBS, PIBT]
near_threshold: 2
sensitivity_thresholds: [1, 2, 3, 5]
lessons_summaries: [results/stage3/lessons_summary.json]
filter_seed: 0
train_lessons: 262144
bootstrap_iterations: 100
seed: 0
out_dir: runs/unexplained
"""


def write_summary(path: Path, teachers: list[str], train_maps: list[str]) -> Path:
    path.write_text(json.dumps({
        "train_map_names": train_maps,
        "teachers": {t: {"train_lessons": 262144} for t in teachers},
    }), encoding="utf-8")
    return path


def test_summaries_merge_teachers_that_share_a_split(tmp_path):
    first = write_summary(tmp_path / "a.json", ["LaCAM", "PIBT"], ["m1", "m2"])
    second = write_summary(tmp_path / "b.json", ["LaCAM-fast"], ["m1", "m2"])
    teachers, train_maps = load_summaries([first, second])
    assert sorted(teachers) == ["LaCAM", "LaCAM-fast", "PIBT"]
    assert train_maps == ["m1", "m2"]


def test_summaries_with_a_different_split_raise(tmp_path):
    first = write_summary(tmp_path / "a.json", ["LaCAM"], ["m1", "m2"])
    second = write_summary(tmp_path / "b.json", ["LaCAM-fast"], ["m1", "m3"])
    with pytest.raises(UnexplainedError, match="same split"):
        load_summaries([first, second])


def test_a_teacher_in_two_summaries_raises(tmp_path):
    first = write_summary(tmp_path / "a.json", ["LaCAM"], ["m1"])
    second = write_summary(tmp_path / "b.json", ["LaCAM"], ["m1"])
    with pytest.raises(UnexplainedError, match="more than one"):
        load_summaries([first, second])


def test_repository_config_loads():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "analysis" / "unexplained.yaml")
    assert config["near_threshold"] == 2


@pytest.mark.parametrize("text, message", [
    (GOOD_CONFIG + "extra: 1\n", "unknown keys"),
    (GOOD_CONFIG.replace("seed: 0\n", ""), "missing keys"),
    (GOOD_CONFIG.replace("near_threshold: 2", "near_threshold: -1"), "near_threshold"),
    (GOOD_CONFIG.replace("near_threshold: 2", "near_threshold: true"), "near_threshold"),
    (GOOD_CONFIG.replace("[LaCAM, EECBS, PIBT]", "[]"), "teachers"),
    (GOOD_CONFIG.replace("[1, 2, 3, 5]", "[1, -2]"), "sensitivity_thresholds"),
    (GOOD_CONFIG.replace("[1, 2, 3, 5]", "[]"), "sensitivity_thresholds"),
    (GOOD_CONFIG.replace("train_lessons: 262144", "train_lessons: 0"), "train_lessons"),
    (GOOD_CONFIG.replace("[results/stage3/lessons_summary.json]", "[]"), "lessons_summaries"),
])
def test_bad_config_raises(tmp_path, text, message):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(UnexplainedError, match=message):
        load_config(path)
