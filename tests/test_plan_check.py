"""Hand-made plans the checker must accept or reject."""

from __future__ import annotations

import numpy as np
import pytest

from teach.plan_check import (
    PlanInvalid,
    assert_valid,
    check_plan,
    plan_horizon,
    position_at,
)

# A 5x5 room with a wall down the middle row except at the ends.
#
#   col 01234
# row 0 .....
#     1 .....
#     2 .###.
#     3 .....
#     4 .....
WALLED = np.array(
    [
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ],
    dtype=bool,
)

OPEN = np.ones((5, 5), dtype=bool)


def kinds(violations):
    return sorted({v.kind for v in violations})


# --- valid plans -------------------------------------------------------------


def test_simple_valid_plan():
    starts, goals = [(0, 0), (4, 4)], [(0, 2), (4, 2)]
    paths = [[(0, 0), (0, 1), (0, 2)], [(4, 4), (4, 3), (4, 2)]]
    assert check_plan(OPEN, starts, goals, paths) == []


def test_following_is_valid():
    """B moves into the cell A vacates in the same step. This is legal."""
    starts, goals = [(0, 1), (0, 0)], [(0, 2), (0, 1)]
    paths = [[(0, 1), (0, 2)], [(0, 0), (0, 1)]]
    assert check_plan(OPEN, starts, goals, paths) == []


def test_a_chain_of_three_followers_is_valid():
    starts, goals = [(0, 2), (0, 1), (0, 0)], [(0, 3), (0, 2), (0, 1)]
    paths = [[(0, 2), (0, 3)], [(0, 1), (0, 2)], [(0, 0), (0, 1)]]
    assert check_plan(OPEN, starts, goals, paths) == []


def test_waiting_is_valid():
    starts, goals = [(0, 0)], [(0, 1)]
    paths = [[(0, 0), (0, 0), (0, 0), (0, 1)]]
    assert check_plan(OPEN, starts, goals, paths) == []


def test_short_paths_are_padded_by_holding_position():
    """A robot that finishes early stays on its goal while others move."""
    starts, goals = [(0, 0), (4, 0)], [(0, 1), (4, 4)]
    paths = [[(0, 0), (0, 1)], [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]]
    assert check_plan(OPEN, starts, goals, paths) == []


def test_robot_already_on_its_goal():
    assert check_plan(OPEN, [(2, 0)], [(2, 0)], [[(2, 0)]]) == []


def test_valid_detour_around_a_wall():
    starts, goals = [(1, 2)], [(3, 2)]
    paths = [[(1, 2), (1, 1), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]]
    assert check_plan(WALLED, starts, goals, paths) == []


# --- the six required invalid plans -----------------------------------------


def test_vertex_conflict_is_invalid():
    starts, goals = [(0, 0), (0, 2)], [(0, 1), (0, 1)]
    paths = [[(0, 0), (0, 1)], [(0, 2), (0, 1)]]
    violations = check_plan(OPEN, starts, goals, paths)
    assert "vertex_conflict" in kinds(violations)
    conflict = next(v for v in violations if v.kind == "vertex_conflict")
    assert conflict.time == 1
    assert {conflict.robot, conflict.other_robot} == {0, 1}


def test_swap_conflict_is_invalid():
    starts, goals = [(0, 0), (0, 1)], [(0, 1), (0, 0)]
    paths = [[(0, 0), (0, 1)], [(0, 1), (0, 0)]]
    violations = check_plan(OPEN, starts, goals, paths)
    assert "swap_conflict" in kinds(violations)
    swap = next(v for v in violations if v.kind == "swap_conflict")
    assert swap.time == 1
    assert {swap.robot, swap.other_robot} == {0, 1}


def test_a_swap_is_reported_once_not_twice():
    paths = [[(0, 0), (0, 1)], [(0, 1), (0, 0)]]
    swaps = [v for v in check_plan(OPEN, [(0, 0), (0, 1)], [(0, 1), (0, 0)], paths)
             if v.kind == "swap_conflict"]
    assert len(swaps) == 1


def test_walking_into_a_wall_is_invalid():
    starts, goals = [(1, 2)], [(3, 2)]
    paths = [[(1, 2), (2, 2), (3, 2)]]
    violations = check_plan(WALLED, starts, goals, paths)
    assert "obstacle" in kinds(violations)
    assert next(v for v in violations if v.kind == "obstacle").time == 1


def test_teleport_is_invalid():
    starts, goals = [(0, 0)], [(0, 3)]
    paths = [[(0, 0), (0, 3)]]
    violations = check_plan(OPEN, starts, goals, paths)
    assert "teleport" in kinds(violations)


def test_diagonal_move_is_a_teleport():
    violations = check_plan(OPEN, [(0, 0)], [(1, 1)], [[(0, 0), (1, 1)]])
    assert "teleport" in kinds(violations)


def test_wrong_start_is_invalid():
    violations = check_plan(OPEN, [(0, 0)], [(0, 2)], [[(0, 1), (0, 2)]])
    assert "wrong_start" in kinds(violations)


def test_not_at_goal_is_invalid():
    violations = check_plan(OPEN, [(0, 0)], [(0, 4)], [[(0, 0), (0, 1)]])
    assert "not_at_goal" in kinds(violations)
    assert next(v for v in violations if v.kind == "not_at_goal").detail.endswith("(0, 4)")


def test_leaving_the_goal_before_the_end_is_invalid():
    """A robot must still be on its goal at the horizon, not merely visit it."""
    starts, goals = [(0, 0), (4, 0)], [(0, 1), (4, 4)]
    paths = [
        [(0, 0), (0, 1), (0, 2)],                  # touches the goal then leaves
        [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4)],
    ]
    violations = check_plan(OPEN, starts, goals, paths)
    assert "not_at_goal" in kinds(violations)
    assert violations[0].robot == 0


def test_off_grid_is_invalid():
    violations = check_plan(OPEN, [(0, 0)], [(0, 0)], [[(0, 0), (-1, 0)]])
    assert "off_grid" in kinds(violations)


# --- conflicts against a robot parked on its goal ----------------------------


def test_conflict_with_a_parked_robot_is_caught_after_its_path_ends():
    """Short paths are padded, so a parked robot still blocks its cell."""
    starts, goals = [(0, 0), (0, 3)], [(0, 1), (0, 1)]
    paths = [[(0, 0), (0, 1)], [(0, 3), (0, 2), (0, 1)]]
    violations = check_plan(OPEN, starts, goals, paths)
    vertex = [v for v in violations if v.kind == "vertex_conflict"]
    assert vertex and vertex[0].time == 2


# --- helpers and input validation -------------------------------------------


def test_position_at_holds_the_last_cell():
    path = [(0, 0), (0, 1)]
    assert position_at(path, 0) == (0, 0)
    assert position_at(path, 1) == (0, 1)
    assert position_at(path, 99) == (0, 1)


def test_plan_horizon_is_the_longest_path():
    assert plan_horizon([[(0, 0)], [(0, 0), (0, 1), (0, 2)]]) == 2


def test_mismatched_robot_counts_raise():
    with pytest.raises(ValueError, match="mismatched robot counts"):
        check_plan(OPEN, [(0, 0)], [(0, 1), (0, 2)], [[(0, 0)]])


def test_empty_path_raises():
    with pytest.raises(ValueError, match="empty path"):
        check_plan(OPEN, [(0, 0)], [(0, 1)], [[]])


def test_assert_valid_passes_a_good_plan():
    assert_valid(OPEN, [(0, 0)], [(0, 1)], [[(0, 0), (0, 1)]])


def test_assert_valid_raises_with_detail():
    with pytest.raises(PlanInvalid, match="swap_conflict"):
        assert_valid(OPEN, [(0, 0), (0, 1)], [(0, 1), (0, 0)],
                     [[(0, 0), (0, 1)], [(0, 1), (0, 0)]], context="unit test")


def test_violations_are_ordered_by_time():
    starts, goals = [(0, 0), (0, 4)], [(0, 4), (0, 0)]
    paths = [[(0, 0), (0, 3), (0, 4)], [(0, 4), (0, 3), (0, 0)]]
    violations = check_plan(OPEN, starts, goals, paths)
    assert violations == sorted(violations, key=lambda v: (v.time, v.robot, v.kind))
