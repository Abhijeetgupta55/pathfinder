"""Synthetic tests: the teachability metrics must behave on known inputs."""

from __future__ import annotations

import numpy as np
import pytest

from teach.teachability import (
    COARSEN_DROP_ACTION_HISTORY,
    COARSEN_EGO_AND_COST2GO,
    COARSEN_NONE,
    COST2GO_TOKENS,
    SLOT_TOKENS,
    WAIT,
    WAIT_ON_GOAL,
    choose_coarsening,
    coarsen,
    entropy_bits,
    equal_sample,
    group_keys,
    measure,
    normalise_actions,
)

TOKENS = 256


def obs(fill: int) -> np.ndarray:
    return np.full(TOKENS, fill, dtype=np.int8)


def stack(rows: list[np.ndarray]) -> np.ndarray:
    return np.asarray(rows, dtype=np.int8)


# --- label normalisation -----------------------------------------------------


def test_wait_on_goal_folds_into_wait():
    assert normalise_actions([0, 1, WAIT_ON_GOAL, 2]).tolist() == [WAIT, 1, WAIT, 2]


def test_normalisation_does_not_mutate_the_input():
    original = [0, WAIT_ON_GOAL]
    normalise_actions(original)
    assert original == [0, WAIT_ON_GOAL]


def test_folding_wait_removes_a_false_disagreement():
    """A teacher that waits on its goal is not disagreeing with itself."""
    tokens = stack([obs(7), obs(7)])
    perfect = measure("t", tokens, [WAIT, WAIT_ON_GOAL], ["m", "m"], "all", COARSEN_NONE)
    assert perfect.majority_agreement == 1.0
    assert perfect.conditional_entropy == 0.0


# --- entropy -----------------------------------------------------------------


def test_entropy_of_a_certain_label_is_zero():
    assert entropy_bits([10]) == 0.0


def test_entropy_of_a_coin_flip_is_one_bit():
    assert entropy_bits([5, 5]) == pytest.approx(1.0)


def test_entropy_of_four_equal_labels_is_two_bits():
    assert entropy_bits([3, 3, 3, 3]) == pytest.approx(2.0)


def test_entropy_ignores_absent_labels():
    assert entropy_bits([4, 4, 0]) == pytest.approx(1.0)


# --- agreement and coverage on constructed teachers --------------------------


def test_a_perfectly_consistent_teacher_scores_one():
    tokens = stack([obs(1)] * 6)
    result = measure("perfect", tokens, [3] * 6, ["m"] * 6, "all", COARSEN_NONE)
    assert result.majority_agreement == 1.0
    assert result.conditional_entropy == 0.0
    assert result.coverage == 1.0


def test_a_coin_flipping_teacher_scores_half():
    tokens = stack([obs(1)] * 8)
    actions = [1, 2] * 4
    result = measure("random", tokens, actions, ["m"] * 8, "all", COARSEN_NONE)
    assert result.majority_agreement == pytest.approx(0.5)
    assert result.conditional_entropy == pytest.approx(1.0)


def test_distinct_observations_give_zero_coverage_and_no_score():
    """Every observation seen once says nothing about consistency."""
    tokens = stack([obs(i) for i in range(5)])
    result = measure("t", tokens, [1, 2, 3, 4, 0], ["m"] * 5, "all", COARSEN_NONE)
    assert result.coverage == 0.0
    assert result.majority_agreement is None
    assert result.conditional_entropy is None
    assert result.repeated_groups == 0


def test_coverage_counts_only_repeated_observations():
    tokens = stack([obs(1), obs(1), obs(2)])
    result = measure("t", tokens, [1, 1, 2], ["m"] * 3, "all", COARSEN_NONE)
    assert result.coverage == pytest.approx(2 / 3)
    assert result.majority_agreement == 1.0


def test_agreement_is_weighted_by_group_size():
    """A large consistent group should outweigh a small inconsistent one."""
    tokens = stack([obs(1)] * 10 + [obs(2)] * 2)
    actions = [4] * 10 + [1, 2]
    result = measure("t", tokens, actions, ["m"] * 12, "all", COARSEN_NONE)
    # 10 lessons at 1.0 and 2 at 0.5 -> (10 + 1) / 12
    assert result.majority_agreement == pytest.approx(11 / 12)


def test_a_more_consistent_teacher_scores_higher():
    tokens = stack([obs(1)] * 8)
    consistent = measure("a", tokens, [1] * 7 + [2], ["m"] * 8, "all", COARSEN_NONE)
    erratic = measure("b", tokens, [1, 2] * 4, ["m"] * 8, "all", COARSEN_NONE)
    assert consistent.majority_agreement > erratic.majority_agreement
    assert consistent.conditional_entropy < erratic.conditional_entropy


# --- bootstrap ---------------------------------------------------------------


def test_no_interval_from_a_single_map():
    tokens = stack([obs(1)] * 4)
    result = measure("t", tokens, [1] * 4, ["only"] * 4, "all", COARSEN_NONE)
    assert result.agreement_ci is None, "one map cannot support a map-level bootstrap"


def test_interval_is_produced_across_maps_and_brackets_the_estimate():
    tokens = stack([obs(1)] * 4 + [obs(2)] * 4)
    actions = [1, 1, 1, 2, 3, 3, 3, 4]
    maps = ["m1"] * 4 + ["m2"] * 4
    result = measure("t", tokens, actions, maps, "all", COARSEN_NONE, bootstrap_iterations=500)
    assert result.agreement_ci is not None
    low, high = result.agreement_ci
    assert low <= result.majority_agreement <= high


# --- coarsening --------------------------------------------------------------


def test_coarsening_drops_action_history_tokens():
    row = np.arange(TOKENS, dtype=np.int8)
    reduced = coarsen(stack([row]), COARSEN_DROP_ACTION_HISTORY)
    # 121 cost2go tokens plus 4 coordinate tokens per slot
    assert reduced.shape[1] == COST2GO_TOKENS + 4 * 13


def test_coarsest_level_keeps_only_cost2go_and_ego_goal():
    reduced = coarsen(stack([np.arange(TOKENS, dtype=np.int8)]), COARSEN_EGO_AND_COST2GO)
    assert reduced.shape[1] == COST2GO_TOKENS + 2


def test_coarsening_makes_observations_collide():
    """Two rows differing only in action history are one group after L1."""
    a, b = np.zeros(TOKENS, dtype=np.int8), np.zeros(TOKENS, dtype=np.int8)
    b[COST2GO_TOKENS + 4] = 9  # a previous-action token
    assert len(set(group_keys(stack([a, b])))) == 2
    assert len(set(group_keys(coarsen(stack([a, b]), COARSEN_DROP_ACTION_HISTORY)))) == 1


def test_unknown_coarsening_level_raises():
    with pytest.raises(ValueError, match="unknown coarsening"):
        coarsen(stack([obs(0)]), "L9")


def test_choose_coarsening_stays_at_l0_when_coverage_is_enough():
    tokens = stack([obs(1)] * 10)
    assert choose_coarsening(tokens, [1] * 10, ["m"] * 10) == COARSEN_NONE


def test_choose_coarsening_escalates_when_observations_never_repeat():
    """All distinct at full resolution, identical once history is dropped."""
    rows = []
    for i in range(10):
        row = np.zeros(TOKENS, dtype=np.int8)
        row[COST2GO_TOKENS + 4] = i  # differ only in action history
        rows.append(row)
    tokens = stack(rows)
    assert choose_coarsening(tokens, [1] * 10, ["m"] * 10) != COARSEN_NONE


# --- equal sampling ----------------------------------------------------------


def test_equal_sample_truncates_to_the_smallest_teacher():
    per_teacher = {
        "big": (stack([obs(1)] * 100), np.ones(100, dtype=np.int64),
                ["m"] * 100, [False] * 100),
        "small": (stack([obs(1)] * 30), np.ones(30, dtype=np.int64),
                  ["m"] * 30, [False] * 30),
    }
    out = equal_sample(per_teacher)
    assert len(out["big"][1]) == len(out["small"][1]) == 30


def test_equal_sample_is_deterministic():
    per_teacher = {
        "a": (stack([obs(i % 7) for i in range(50)]), np.arange(50) % 5,
              ["m"] * 50, [False] * 50),
        "b": (stack([obs(i % 7) for i in range(20)]), np.arange(20) % 5,
              ["m"] * 20, [False] * 20),
    }
    first = equal_sample(per_teacher, seed=3)["a"][1].tolist()
    second = equal_sample(per_teacher, seed=3)["a"][1].tolist()
    assert first == second


def test_sample_size_affects_coverage_which_is_why_it_is_equalised():
    """Guards the reason equal_sample exists: coverage rises with sample size."""
    rng = np.random.default_rng(0)
    pool = [obs(int(v)) for v in rng.integers(0, 40, size=400)]
    small = measure("t", stack(pool[:40]), [1] * 40, ["m"] * 40, "all", COARSEN_NONE)
    large = measure("t", stack(pool), [1] * 400, ["m"] * 400, "all", COARSEN_NONE)
    assert large.coverage > small.coverage


# --- strata ------------------------------------------------------------------


def test_strata_can_differ_sharply():
    """Solo decisions are easy; crowded ones are where teachers disagree."""
    tokens = stack([obs(1)] * 6)
    solo = measure("t", tokens, [2] * 6, ["m"] * 6, "solo", COARSEN_NONE)
    crowded = measure("t", tokens, [2, 3, 2, 3, 2, 3], ["m"] * 6, "interaction",
                      COARSEN_NONE)
    assert solo.majority_agreement == 1.0
    assert crowded.majority_agreement == pytest.approx(0.5)
    assert solo.stratum == "solo" and crowded.stratum == "interaction"
