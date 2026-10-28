"""Teacher moves that nothing in the robot's own view can explain.

A lesson is the 256-token observation built by MAPF-GPT's encoder
(``tokenizer/encoder.cpp`` @842384e) plus the move the teacher made. The first
121 tokens are the 11x11 cost-to-go window centred on the robot, each cell
holding its distance to the goal minus the robot's own distance
(``tokenizer/cost2go.cpp::generate_cost2go_obs``). On a 4-connected unit-cost
grid every free neighbour is exactly one step closer to the goal or one step
farther, so the window alone says whether a move makes progress.

A lesson is **unexplained** when the teacher makes the robot wait off its goal,
or step to a cell farther from its goal, while no other robot is within
Manhattan distance ``near_threshold``. Every off-goal cell has a neighbour one
step closer, so such a move has no reason the student can see: the reason, if
there is one, lies with robots farther away or in the teacher's global plan.

Waiting on the goal is explained (the robot has arrived). Stepping off the goal
is a detour like any other.

Intervals bootstrap over maps, never lessons (CLAUDE.md).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from teach.teachability import COST2GO_TOKENS, SLOT_TOKENS, WAIT, WAIT_ON_GOAL
from teach.teachability_v2 import inverse_coord_vocab

#: Cost-to-go window geometry, from MAPF-GPT's InputParameters (radius 5).
COST2GO_RADIUS = 5
COST2GO_WIDTH = 2 * COST2GO_RADIUS + 1

#: POGEMA's move encoding (CLAUDE.md): action -> (d_row, d_col).
MOVES: dict[int, tuple[int, int]] = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}


def window_index(d_row: int, d_col: int) -> int:
    """Token index of the window cell at ``(d_row, d_col)`` from the robot."""
    return (COST2GO_RADIUS + d_row) * COST2GO_WIDTH + (COST2GO_RADIUS + d_col)


#: Token index of the cell each move steps into.
NEIGHBOUR_INDEX: dict[int, int] = {a: window_index(*d) for a, d in MOVES.items()}

#: Slot 0 is the robot itself: relative_pos at +0/+1, relative_goal at +2/+3.
EGO_GOAL_ROW = COST2GO_TOKENS + 2
EGO_GOAL_COL = COST2GO_TOKENS + 3

#: Move kinds. Only WAIT_OFF_GOAL and DETOUR can be unexplained.
GOAL_WAIT = 0
PROGRESS = 1
WAIT_OFF_GOAL = 2
DETOUR = 3
KIND_NAMES = {GOAL_WAIT: "goal_wait", PROGRESS: "progress",
              WAIT_OFF_GOAL: "wait", DETOUR: "detour"}


class UnexplainedError(ValueError):
    """Raised when a lesson contradicts the encoding this module relies on."""


def classify_moves(tokens: np.ndarray, actions: Sequence[int]) -> np.ndarray:
    """Label each lesson as goal_wait, progress, wait (off goal) or detour.

    Raises:
        UnexplainedError: on an unknown action, a "wait on goal" label for a
            robot that is not on its goal, or a move into a cell whose
            cost-to-go is not one step from the robot's (a wall, or a corrupt
            observation).
    """
    tokens = np.asarray(tokens)
    labels = np.asarray(actions, dtype=np.int64)
    if tokens.ndim != 2 or tokens.shape[1] < COST2GO_TOKENS + SLOT_TOKENS:
        raise UnexplainedError(f"expected (N, 256) observations, got {tokens.shape}")
    if len(tokens) != len(labels):
        raise UnexplainedError(f"{len(tokens)} observations but {len(labels)} actions")
    unknown = ~np.isin(labels, [WAIT, *MOVES, WAIT_ON_GOAL])
    if unknown.any():
        index = int(np.flatnonzero(unknown)[0])
        raise UnexplainedError(f"lesson {index}: unknown action {int(labels[index])}")

    inverse = inverse_coord_vocab()
    zero = {value: token for token, value in inverse.items()}[0]
    on_goal = (tokens[:, EGO_GOAL_ROW] == zero) & (tokens[:, EGO_GOAL_COL] == zero)

    bad_goal_wait = (labels == WAIT_ON_GOAL) & ~on_goal
    if bad_goal_wait.any():
        index = int(np.flatnonzero(bad_goal_wait)[0])
        raise UnexplainedError(
            f"lesson {index}: labelled 'wait on goal' but the robot is not on its goal")

    kinds = np.full(len(labels), -1, dtype=np.int64)
    waits = (labels == WAIT) | (labels == WAIT_ON_GOAL)
    kinds[waits & on_goal] = GOAL_WAIT
    kinds[waits & ~on_goal] = WAIT_OFF_GOAL

    for action, column in NEIGHBOUR_INDEX.items():
        rows = np.flatnonzero(labels == action)
        for index in rows:
            step = inverse.get(int(tokens[index, column]))
            if step == -1:
                kinds[index] = PROGRESS
            elif step == 1:
                kinds[index] = DETOUR
            else:
                raise UnexplainedError(
                    f"lesson {int(index)}: action {action} enters a cell with "
                    f"relative cost-to-go {step}; expected -1 or +1")
    return kinds


def unexplained_mask(
    kinds: np.ndarray, distances: np.ndarray, near_threshold: int
) -> np.ndarray:
    """Waits off goal and detours with no other robot within ``near_threshold``.

    ``distances`` is the nearest other robot's Manhattan distance, -1 if the
    window holds no other robot.
    """
    if near_threshold < 0:
        raise UnexplainedError(f"near_threshold must be >= 0, got {near_threshold}")
    near = (distances >= 0) & (distances <= near_threshold)
    return np.isin(kinds, [WAIT_OFF_GOAL, DETOUR]) & ~near


@dataclass(frozen=True)
class Summary:
    """Move-kind shares for one teacher, with map-bootstrap intervals."""

    teacher: str
    lessons: int
    maps: int
    counts: dict[str, int]
    shares: dict[str, float]
    intervals: dict[str, tuple[float, float] | None]

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"teacher": self.teacher, "lessons": self.lessons,
                               "maps": self.maps}
        for name, count in self.counts.items():
            row[f"{name}_count"] = count
        for name, share in self.shares.items():
            row[name] = round(share, 6)
            ci = self.intervals.get(name)
            if ci is not None:
                row[f"{name}_ci_low"] = round(ci[0], 6)
                row[f"{name}_ci_high"] = round(ci[1], 6)
        return row


def summarise(
    teacher: str,
    kinds: np.ndarray,
    unexplained: np.ndarray,
    alone: np.ndarray,
    map_names: Sequence[str],
    bootstrap_iterations: int,
    seed: int,
) -> Summary:
    """Counts and shares of each move kind, and of unexplained moves.

    ``alone`` marks lessons with no other robot within the near threshold. The
    ``unexplained_rate_alone`` share divides by those lessons only, so a teacher
    whose robots spend more time in crowds is not credited with fewer
    unexplained moves merely for being alone less often.
    """
    total = len(kinds)
    if total == 0:
        raise UnexplainedError(f"{teacher}: no lessons")
    if not (len(unexplained) == len(alone) == len(map_names) == total):
        raise UnexplainedError(f"{teacher}: lesson arrays differ in length")

    flags = {
        "wait": kinds == WAIT_OFF_GOAL,
        "detour": kinds == DETOUR,
        "unexplained": unexplained,
        "unexplained_wait": unexplained & (kinds == WAIT_OFF_GOAL),
        "unexplained_detour": unexplained & (kinds == DETOUR),
    }
    counts = {name: int(mask.sum()) for name, mask in flags.items()}
    counts["alone"] = int(alone.sum())

    # Per-map numerators and denominators, so the bootstrap resamples maps.
    maps = sorted(set(map_names))
    position = {name: i for i, name in enumerate(maps)}
    map_index = np.fromiter((position[m] for m in map_names), dtype=np.int64, count=total)
    per_map = {name: np.bincount(map_index[mask], minlength=len(maps))
               for name, mask in flags.items()}
    lessons_per_map = np.bincount(map_index, minlength=len(maps))
    alone_per_map = np.bincount(map_index[alone], minlength=len(maps))

    ratios = {name: (per_map[name], lessons_per_map) for name in flags}
    ratios["unexplained_rate_alone"] = (per_map["unexplained"], alone_per_map)

    shares: dict[str, float] = {}
    intervals: dict[str, tuple[float, float] | None] = {}
    rng = np.random.default_rng(seed)
    draws = (rng.integers(0, len(maps), size=(bootstrap_iterations, len(maps)))
             if len(maps) >= 2 and bootstrap_iterations > 0 else None)
    for name, (numerator, denominator) in ratios.items():
        if denominator.sum() == 0:
            raise UnexplainedError(f"{teacher}: {name} has an empty denominator")
        shares[name] = float(numerator.sum() / denominator.sum())
        intervals[name] = _interval(numerator, denominator, draws)

    return Summary(teacher=teacher, lessons=total, maps=len(maps),
                   counts=counts, shares=shares, intervals=intervals)


def _interval(
    numerator: np.ndarray, denominator: np.ndarray, draws: np.ndarray | None
) -> tuple[float, float] | None:
    """95% percentile interval of a ratio, resampling maps with ``draws``."""
    if draws is None:
        return None
    num = numerator[draws].sum(axis=1)
    den = denominator[draws].sum(axis=1)
    valid = den > 0
    if not valid.any():
        return None
    ratios = np.sort(num[valid] / den[valid])
    return (float(ratios[int(0.025 * len(ratios))]),
            float(ratios[min(len(ratios) - 1, int(0.975 * len(ratios)))]))


def kind_breakdown(kinds: np.ndarray) -> dict[str, int]:
    """Count of each move kind, by name."""
    counts: dict[str, int] = defaultdict(int)
    for code in kinds.tolist():
        counts[KIND_NAMES[code]] += 1
    return {name: counts[name] for name in KIND_NAMES.values()}


def training_lessons(
    tokens: np.ndarray,
    actions: Sequence[int],
    map_names: Sequence[str],
    train_maps: Sequence[str],
    filter_seed: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The training lessons ``build_lessons.py`` wrote, rebuilt from the raw ones.

    Same steps, same order: keep the training maps, run MAPF-GPT's dedup and
    wait cap (:func:`teach.lessons.apply_mapf_gpt_filter`) with the same seed,
    then truncate to ``count``. The filter drops map names, so each kept lesson
    is given the map of the first raw lesson with the same observation, which is
    the one dedup keeps. That lets intervals still bootstrap over maps.

    Raises:
        UnexplainedError: if no lesson is on a training map, or fewer than
            ``count`` lessons survive the filter.
    """
    from teach.lessons import apply_mapf_gpt_filter, token_hash

    train = set(train_maps)
    mask = np.array([name in train for name in map_names], dtype=bool)
    if not mask.any():
        raise UnexplainedError("no lesson lies on a training map")
    sub_tokens = np.asarray(tokens)[mask]
    sub_maps = [name for name, keep in zip(map_names, mask) if keep]

    first_map: dict[str, str] = {}
    for row, name in zip(sub_tokens, sub_maps):
        first_map.setdefault(token_hash(row), name)

    kept_tokens, kept_actions, _ = apply_mapf_gpt_filter(
        sub_tokens, np.asarray(actions)[mask], filter_seed)
    if len(kept_tokens) < count:
        raise UnexplainedError(
            f"only {len(kept_tokens)} lessons survive the filter, fewer than {count}")
    kept_tokens, kept_actions = kept_tokens[:count], kept_actions[:count]
    kept_maps = [first_map[token_hash(row)] for row in kept_tokens]
    return kept_tokens, kept_actions, kept_maps
