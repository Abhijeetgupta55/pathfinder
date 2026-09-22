"""Unit tests for each metric, against hand-written trajectories."""

from __future__ import annotations

import pytest

from mapf.metrics.collisions import find_edge_collisions, find_vertex_collisions
from mapf.metrics.episode import (
    arrival_times,
    collective_success_rate,
    count_stuck_agents,
    individual_success_rate,
    makespan,
    sum_of_costs,
)

# Two agents walking right along a row. Agent 0 arrives at step 2 and stays;
# agent 1 stalls one step and arrives at step 3.
#
#   t:          0       1       2       3
#   agent 0: (0,0)   (0,1)   (0,2)   (0,2)
#   agent 1: (1,0)   (1,0)   (1,1)   (1,2)
TWO_AGENTS = [
    [(0, 0), (1, 0)],
    [(0, 1), (1, 0)],
    [(0, 2), (1, 1)],
    [(0, 2), (1, 2)],
]
TWO_GOALS = [(0, 2), (1, 2)]


# --- arrival_times ----------------------------------------------------------


def test_arrival_times_reports_first_permanent_stay():
    assert arrival_times(TWO_AGENTS, TWO_GOALS) == [2, 3]


def test_arrival_time_is_none_when_agent_does_not_finish_on_goal():
    positions = [[(0, 0)], [(0, 1)]]
    assert arrival_times(positions, [(5, 5)]) == [None]


def test_touching_the_goal_then_leaving_does_not_count_as_arrival():
    """Only the final, permanent stay counts."""
    positions = [[(0, 0)], [(0, 1)], [(0, 0)], [(0, 1)]]
    assert arrival_times(positions, [(0, 1)]) == [3]


def test_agent_starting_on_its_goal_arrives_at_zero():
    positions = [[(0, 0)], [(0, 0)], [(0, 0)]]
    assert arrival_times(positions, [(0, 0)]) == [0]


def test_mismatched_agent_count_raises():
    with pytest.raises(ValueError, match="step 0 has 2 agents but 1 goals"):
        arrival_times([[(0, 0), (1, 1)]], [(0, 0)])


def test_empty_positions_raises():
    with pytest.raises(ValueError, match="at least the initial configuration"):
        arrival_times([], [(0, 0)])


# --- success rates ----------------------------------------------------------


def test_collective_success_rate_is_one_when_all_arrive():
    assert collective_success_rate(TWO_AGENTS, TWO_GOALS) == 1.0


def test_collective_success_rate_is_zero_when_any_agent_fails():
    goals = [(0, 2), (9, 9)]
    assert collective_success_rate(TWO_AGENTS, goals) == 0.0


def test_individual_success_rate_is_the_fraction_that_arrived():
    goals = [(0, 2), (9, 9)]
    assert individual_success_rate(TWO_AGENTS, goals) == 0.5


def test_individual_success_rate_over_zero_agents_raises():
    with pytest.raises(ValueError, match="zero agents"):
        individual_success_rate([[]], [])


# --- sum of costs and makespan ---------------------------------------------


def test_sum_of_costs_adds_arrival_times():
    assert sum_of_costs(TWO_AGENTS, TWO_GOALS) == 2 + 3


def test_makespan_is_the_last_arrival():
    assert makespan(TWO_AGENTS, TWO_GOALS) == 3


def test_unfinished_agents_are_charged_the_full_horizon():
    goals = [(0, 2), (9, 9)]  # agent 1 never arrives; horizon is 3
    assert sum_of_costs(TWO_AGENTS, goals) == 2 + 3
    assert makespan(TWO_AGENTS, goals) == 3


def test_makespan_over_zero_agents_raises():
    with pytest.raises(ValueError, match="zero agents"):
        makespan([[]], [])


# --- stuck agents -----------------------------------------------------------


def test_agent_standing_still_long_enough_counts_as_stuck():
    #  one agent that never moves, for 3 transitions
    positions = [[(0, 0)]] * 4
    assert count_stuck_agents(positions, [(5, 5)], threshold=3) == 1


def test_stalling_below_the_threshold_is_not_stuck():
    positions = [[(0, 0)]] * 4  # 3 unchanged transitions
    assert count_stuck_agents(positions, [(5, 5)], threshold=4) == 0


def test_a_run_of_stalls_must_be_consecutive():
    # unchanged, moved, unchanged -> longest run is 1
    positions = [[(0, 0)], [(0, 0)], [(0, 1)], [(0, 1)]]
    assert count_stuck_agents(positions, [(9, 9)], threshold=2) == 0


def test_parked_on_the_goal_is_not_stuck():
    positions = [[(0, 0)]] * 5
    assert count_stuck_agents(positions, [(0, 0)], threshold=2) == 0


def test_each_stuck_agent_is_counted_once():
    positions = [
        [(0, 0), (1, 0)],
        [(0, 0), (1, 0)],
        [(0, 0), (1, 0)],
        [(0, 1), (1, 1)],
        [(0, 1), (1, 1)],
        [(0, 1), (1, 1)],
    ]
    assert count_stuck_agents(positions, [(9, 9), (9, 9)], threshold=2) == 2


def test_stuck_threshold_must_be_positive():
    with pytest.raises(ValueError, match="threshold must be >= 1"):
        count_stuck_agents([[(0, 0)]], [(0, 0)], threshold=0)


# --- vertex collisions ------------------------------------------------------


def test_two_agents_targeting_one_cell_is_a_vertex_collision():
    assert find_vertex_collisions([(1, 1), (1, 1)]) == [(0, 1)]


def test_disjoint_targets_produce_no_vertex_collisions():
    assert find_vertex_collisions([(0, 0), (1, 1), (2, 2)]) == []


def test_three_agents_on_one_cell_produce_all_three_pairs():
    assert find_vertex_collisions([(1, 1), (1, 1), (1, 1)]) == [(0, 1), (0, 2), (1, 2)]


def test_an_agent_holding_a_cell_collides_with_one_entering_it():
    """A parked agent still conflicts -- that is why the mover gets blocked."""
    assert find_vertex_collisions([(2, 2), (2, 2)]) == [(0, 1)]


def test_vertex_collisions_are_sorted_pairs():
    collisions = find_vertex_collisions([(0, 0), (5, 5), (0, 0), (5, 5)])
    assert collisions == [(0, 2), (1, 3)]
    assert all(i < j for i, j in collisions)


# --- edge collisions --------------------------------------------------------


def test_head_on_swap_is_an_edge_collision():
    current = [(0, 0), (0, 1)]
    intended = [(0, 1), (0, 0)]
    assert find_edge_collisions(current, intended) == [(0, 1)]


def test_following_the_same_direction_is_not_an_edge_collision():
    current = [(0, 0), (0, 1)]
    intended = [(0, 1), (0, 2)]
    assert find_edge_collisions(current, intended) == []


def test_a_stationary_agent_cannot_cause_an_edge_collision():
    current = [(0, 0), (0, 1)]
    intended = [(0, 1), (0, 1)]
    assert find_edge_collisions(current, intended) == []


def test_each_swap_is_reported_once():
    current = [(0, 0), (0, 1), (5, 0), (5, 1)]
    intended = [(0, 1), (0, 0), (5, 1), (5, 0)]
    assert find_edge_collisions(current, intended) == [(0, 1), (2, 3)]


def test_edge_collisions_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="2 current positions but 1 intended"):
        find_edge_collisions([(0, 0), (0, 1)], [(0, 1)])
