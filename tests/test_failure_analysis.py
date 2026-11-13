"""Tests for the Task 2 / Part 1 rule-based failure classifier.

Episodes are built by hand rather than loaded from real result files, so these
tests do not depend on pogema or on any committed evaluation data -- they
check the rules themselves, on grids and paths small enough to verify by eye.
"""

from __future__ import annotations

import numpy as np
import pytest

from teach.failure_analysis import (
    Failure,
    bfs_next_step,
    classify_episode,
    classify_robot,
    count_failures,
    free_neighbors,
    is_narrow_passage,
    oscillates,
)
from teach.load_rollouts import Episode, free_cells

#: A 3-cell corridor: one free row between two walls, so every free cell has
#: at most two free neighbours (left/right only).
CORRIDOR = """
###
...
###
"""

#: A fully open 3x3 room: edge cells have 3 free neighbours, the centre has 4,
#: so nothing here is a narrow passage.
ROOM = CORRIDOR_FREE = """
...
...
...
"""


def _episode(grid: str, starts, goals, paths, *, map_name="test-map", num_agents=None) -> Episode:
    free = free_cells(grid)
    n = num_agents or len(starts)
    return Episode(
        map_name=map_name,
        num_agents=n,
        seed=0,
        algorithm="student-test",
        grid=grid,
        free=free,
        starts=tuple(starts),
        goals=tuple(goals),
        actions=tuple(tuple(0 for _ in range(len(p) - 1)) for p in paths),
        paths=tuple(tuple(p) for p in paths),
        metrics={"CSR": 0.0, "ISR": 0.0},
    )


# ---------------------------------------------------------------------------
# Geometric helpers
# ---------------------------------------------------------------------------

def test_free_neighbors_respects_walls_and_bounds():
    free = free_cells(CORRIDOR)
    assert set(free_neighbors((1, 0), free)) == {(1, 1)}
    assert set(free_neighbors((1, 1), free)) == {(1, 0), (1, 2)}


def test_is_narrow_passage_true_in_corridor_false_in_room():
    corridor_free = free_cells(CORRIDOR)
    room_free = free_cells(ROOM)
    assert is_narrow_passage((1, 1), corridor_free)
    assert not is_narrow_passage((1, 1), room_free)  # centre of the room: 4 neighbours
    assert not is_narrow_passage((1, 0), room_free)  # edge of the room: 3 neighbours


def test_bfs_next_step_follows_the_corridor():
    free = free_cells(CORRIDOR)
    assert bfs_next_step((1, 0), (1, 2), free) == (1, 1)
    assert bfs_next_step((1, 2), (1, 0), free) == (1, 1)


def test_bfs_next_step_none_when_already_there_or_unreachable():
    free = free_cells(CORRIDOR)
    assert bfs_next_step((1, 0), (1, 0), free) is None
    # (0, 0) is a wall cell: not a valid start or goal.
    assert bfs_next_step((0, 0), (1, 0), free) is None


def test_oscillates_detects_a_two_cell_cycle():
    path = [(0, 0), (0, 1), (0, 0), (0, 1), (0, 0), (0, 1)]
    assert oscillates(path, window=5, min_flips=4)


def test_oscillates_false_for_a_robot_that_simply_stopped():
    path = [(0, 0), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)]
    assert not oscillates(path, window=5, min_flips=4)


def test_oscillates_false_for_three_distinct_cells():
    path = [(0, 0), (0, 1), (0, 2), (0, 1), (0, 0), (0, 1)]
    assert not oscillates(path, window=5, min_flips=4)


# ---------------------------------------------------------------------------
# classify_robot: one case per label
# ---------------------------------------------------------------------------

def test_classify_robot_back_and_forth():
    paths = [[(1, 0), (1, 1), (1, 0), (1, 1), (1, 0), (1, 1)]]
    ep = _episode(CORRIDOR, [(1, 0)], [(1, 2)], paths)
    label, detail = classify_robot(ep, 0, window=3, oscillation_window=5, min_flips=4)
    assert label == "back_and_forth"
    assert "robot 0" in detail


def test_classify_robot_goal_blocking():
    # Robot 0 is stuck one step short of its goal; robot 1 is parked on *its*
    # own goal, sitting exactly where robot 0 needs to go next.
    paths = [
        [(1, 0)] * 6,
        [(1, 1)] * 6,
    ]
    ep = _episode(ROOM, [(1, 0), (1, 1)], [(1, 2), (1, 1)], paths)
    label, detail = classify_robot(ep, 0, window=4)
    assert label == "goal_blocking"
    assert "robot 1" in detail


def test_classify_robot_head_on_in_a_narrow_corridor():
    # Two robots meet nose to nose in the corridor: each one's next step is
    # the cell the other is occupying, and both cells are narrow passages.
    paths = [
        [(1, 0)] * 6,  # robot 0: stuck at the left end, goal at the right end
        [(1, 1)] * 6,  # robot 1: stuck one cell further in, goal at the left end
    ]
    ep = _episode(CORRIDOR, [(1, 0), (1, 1)], [(1, 2), (1, 0)], paths)
    label, detail = classify_robot(ep, 0, window=4)
    assert label == "head_on"
    assert "and 1 at" in detail


def test_classify_robot_deadlock_when_not_a_narrow_face_off():
    # Same mutual-blocking shape as the head-on case, but in the open room,
    # where neither cell is a narrow passage: this is a deadlock, not head-on.
    paths = [
        [(1, 0)] * 6,
        [(1, 1)] * 6,
    ]
    ep = _episode(ROOM, [(1, 0), (1, 1)], [(1, 2), (0, 1)], paths)
    label, detail = classify_robot(ep, 0, window=4)
    assert label == "deadlock"
    assert "robot 1" in detail


def test_classify_robot_other_when_no_blocker_is_present():
    # Robot is stuck, but the cell it needs next is simply empty: nothing to
    # pin the failure on, so the fallback applies rather than a guess.
    paths = [[(1, 0)] * 6]
    ep = _episode(ROOM, [(1, 0)], [(1, 2)], paths)
    label, detail = classify_robot(ep, 0, window=4)
    assert label == "other"
    assert "empty" in detail


def test_classify_robot_other_when_goal_is_unreachable():
    # (0, 0) is a wall cell in CORRIDOR: an unreachable "goal" should never be
    # guessed at, it should fall back to "other".
    paths = [[(1, 0)] * 6]
    ep = _episode(CORRIDOR, [(1, 0)], [(0, 0)], paths)
    label, detail = classify_robot(ep, 0, window=4)
    assert label == "other"
    assert "no free shortest-path step" in detail


# ---------------------------------------------------------------------------
# classify_episode / count_failures
# ---------------------------------------------------------------------------

def test_classify_episode_skips_arrived_robots():
    # Robot 0 reaches its goal; robot 1 is stuck with no blocker. Only robot 1
    # should produce a Failure.
    paths = [
        [(0, 0), (0, 1), (0, 2)],
        [(1, 0)] * 3,
    ]
    ep = _episode(ROOM, [(0, 0), (1, 0)], [(0, 2), (1, 2)], paths)
    failures = classify_episode(ep, "mazes", window=2, model="PIBT")
    assert [f.robot for f in failures] == [1]
    assert failures[0].model == "PIBT"
    assert failures[0].map_kind == "mazes"


def test_classify_episode_model_override_beats_episode_algorithm():
    paths = [[(1, 0)] * 4]
    ep = _episode(ROOM, [(1, 0)], [(1, 2)], paths)
    failures = classify_episode(ep, "random", window=2, model="EECBS")
    assert failures and failures[0].model == "EECBS"
    assert ep.algorithm == "student-test"  # unchanged; override is per-call


def test_count_failures_tallies_by_label():
    failures = [
        Failure("m", "map", "mazes", 16, 0, 0, "deadlock", (0, 0), "x"),
        Failure("m", "map", "mazes", 16, 0, 1, "deadlock", (0, 0), "x"),
        Failure("m", "map", "mazes", 16, 0, 2, "other", (0, 0), "x"),
    ]
    counts = count_failures(failures)
    assert counts["deadlock"] == 2
    assert counts["other"] == 1
    assert counts["head_on"] == 0
