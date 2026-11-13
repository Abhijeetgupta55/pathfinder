"""Tests for the stuck-detection half of the Task 2 / Part 2 fix.

``StuckTracker`` is pure Python, independent of torch and MAPF-GPT, exactly so
it can be tested here without the Linux build. ``install()`` itself (the
torch-level patch of ``GPT.act`` / ``MAPFGPTInference.act``) needs
``third_party/MAPF-GPT``, which is gitignored and not present in every
environment this suite runs in -- it is reviewed against the pinned upstream
source in ``PATCHES.md``, not exercised here.
"""

from __future__ import annotations

import pytest

from teach.stuck_breaker import StuckTracker


def test_window_must_be_positive():
    with pytest.raises(ValueError, match="window"):
        StuckTracker(0)


def test_not_stuck_before_window_steps_have_passed():
    tracker = StuckTracker(window=3)
    assert tracker.update([(0, 0)]) == [False]
    assert tracker.update([(0, 0)]) == [False]


def test_stuck_once_the_window_is_full_and_unchanged():
    tracker = StuckTracker(window=3)
    tracker.update([(0, 0)])
    tracker.update([(0, 0)])
    assert tracker.update([(0, 0)]) == [True]


def test_a_single_move_resets_the_window():
    tracker = StuckTracker(window=3)
    tracker.update([(0, 0)])
    tracker.update([(0, 0)])
    assert tracker.update([(0, 1)]) == [False]
    # The window is full again (3 calls made), but the oldest entry just
    # aged out, so only the last 3 -- (0,0),(0,0),(0,1) -- are compared.
    assert tracker.update([(0, 1)]) == [False]
    assert tracker.update([(0, 1)]) == [True]


def test_tracks_each_robot_independently():
    tracker = StuckTracker(window=2)
    tracker.update([(0, 0), (5, 5)])
    stuck = tracker.update([(0, 0), (5, 6)])
    assert stuck == [True, False]


def test_reset_clears_history_so_a_new_episode_starts_fresh():
    tracker = StuckTracker(window=2)
    tracker.update([(0, 0)])
    assert tracker.update([(0, 0)]) == [True]
    tracker.reset()
    # Immediately after reset, one call is not enough to be stuck again.
    assert tracker.update([(0, 0)]) == [False]


def test_robot_count_must_not_change_without_a_reset():
    tracker = StuckTracker(window=2)
    tracker.update([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="robot count changed"):
        tracker.update([(0, 0)])


def test_coordinates_are_normalised_to_plain_ints():
    # A caller might hand over numpy scalars (as pogema observations do);
    # these must still compare equal across calls.
    import numpy as np

    tracker = StuckTracker(window=2)
    tracker.update([(np.int64(0), np.int64(0))])
    assert tracker.update([(0, 0)]) == [True]
