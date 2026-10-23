"""How learnable is a teacher's behaviour, independent of how good it is?

A teacher can solve puzzles well and still be hard to imitate. What a student
can learn from a demonstration is a function `observation -> action`, so if a
teacher answers the *same* observation with *different* actions, no student can
fit it: that ambiguity is an irreducible floor on imitation loss.

So group the lessons by identical observation and ask two things of each group:

- **majority agreement** -- the share of lessons taking the group's modal action.
  1.0 means the teacher is a function of what the student can see.
- **conditional entropy** H(action | observation), in bits, averaged over
  lessons. 0 means no ambiguity; 1 bit means a coin flip between two actions.

Both are reported only over groups seen more than once, since a singleton says
nothing about consistency. **Coverage** is the share of lessons in such groups,
and it is reported because a very high agreement over 2% of the data is a much
weaker claim than the same number over 60%.

Two strata matter separately. A robot alone in a corridor has an easy, nearly
deterministic answer; a robot in a jam does not. Teachers differ mostly in the
crowded case, so **interaction** (another robot within the observation radius)
and **solo** lessons are measured apart as well as together.

Intervals bootstrap over **maps**, never lessons: lessons from one map share its
walls and its congestion (CLAUDE.md).
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

#: The dataset writes "waiting on the goal" as 5; MAPF-GPT's own filter folds it
#: back into plain wait. Teachability must see one action, not two names for it.
WAIT_ON_GOAL = 5
WAIT = 0

#: Token layout of tokenizer/encoder.cpp::encode.
COST2GO_TOKENS = 121
SLOT_TOKENS = 10
NUM_SLOTS = 13

#: Coarsening levels, applied only when full-observation coverage is too low to
#: say anything. Each drops detail the student is unlikely to need, so more
#: lessons collide into comparable groups.
COARSEN_NONE = "L0"
COARSEN_DROP_ACTION_HISTORY = "L1"
COARSEN_EGO_AND_COST2GO = "L2"


@dataclass(frozen=True)
class Stratum:
    """One measured slice of a teacher's lessons."""

    teacher: str
    stratum: str
    coarsening: str
    lessons: int
    groups: int
    repeated_groups: int
    coverage: float
    majority_agreement: float | None
    conditional_entropy: float | None
    agreement_ci: tuple[float, float] | None

    def as_row(self) -> dict[str, Any]:
        return {
            "teacher": self.teacher,
            "stratum": self.stratum,
            "coarsening": self.coarsening,
            "lessons": self.lessons,
            "groups": self.groups,
            "repeated_groups": self.repeated_groups,
            "coverage": round(self.coverage, 6),
            "majority_agreement": (None if self.majority_agreement is None
                                   else round(self.majority_agreement, 6)),
            "conditional_entropy_bits": (None if self.conditional_entropy is None
                                         else round(self.conditional_entropy, 6)),
            "agreement_ci_low": (None if self.agreement_ci is None
                                 else round(self.agreement_ci[0], 6)),
            "agreement_ci_high": (None if self.agreement_ci is None
                                  else round(self.agreement_ci[1], 6)),
        }


def normalise_actions(actions: Sequence[int]) -> np.ndarray:
    """Fold "wait on goal" into plain wait, so one behaviour has one label."""
    out = np.asarray(actions, dtype=np.int64).copy()
    out[out == WAIT_ON_GOAL] = WAIT
    return out


def coarsen(tokens: np.ndarray, level: str) -> np.ndarray:
    """Drop detail from an observation so near-identical situations collide."""
    if level == COARSEN_NONE:
        return tokens
    if level == COARSEN_DROP_ACTION_HISTORY:
        # Keep the cost2go window and each slot's four coordinate tokens. The
        # slot range is written out rather than derived with a modulo, because
        # the trailing '!' padding at 251..255 lands on offsets 0..4 and a
        # modulo would silently keep four padding tokens as if they were
        # coordinates.
        keep = list(range(COST2GO_TOKENS))
        for slot in range(NUM_SLOTS):
            base = COST2GO_TOKENS + slot * SLOT_TOKENS
            keep.extend(range(base, base + 4))
        keep = [i for i in keep if i < tokens.shape[1]]
        return tokens[:, keep]
    if level == COARSEN_EGO_AND_COST2GO:
        keep = list(range(COST2GO_TOKENS)) + [
            COST2GO_TOKENS + 2, COST2GO_TOKENS + 3
        ]
        return tokens[:, keep]
    raise ValueError(f"unknown coarsening level {level!r}")


def group_keys(tokens: np.ndarray) -> list[str]:
    """A stable key per observation."""
    return [hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest()
            for row in np.ascontiguousarray(tokens, dtype=np.int8)]


def entropy_bits(counts: Iterable[int]) -> float:
    """Shannon entropy of a label distribution, in bits."""
    counts = [c for c in counts if c > 0]
    total = sum(counts)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts)


def measure(
    teacher: str,
    tokens: np.ndarray,
    actions: Sequence[int],
    map_names: Sequence[str],
    stratum: str,
    level: str,
    bootstrap_iterations: int = 2000,
    seed: int = 0,
) -> Stratum:
    """Agreement, entropy and coverage for one teacher, stratum and coarsening."""
    labels = normalise_actions(actions)
    keys = group_keys(coarsen(tokens, level))

    by_key: dict[str, list[int]] = defaultdict(list)
    maps_by_key: dict[str, set[str]] = defaultdict(set)
    for index, key in enumerate(keys):
        by_key[key].append(int(labels[index]))
        maps_by_key[key].add(map_names[index])

    repeated = {k: v for k, v in by_key.items() if len(v) > 1}
    covered = sum(len(v) for v in repeated.values())
    coverage = covered / len(keys) if keys else 0.0

    if not repeated:
        return Stratum(teacher, stratum, level, len(keys), len(by_key), 0,
                       coverage, None, None, None)

    agreements: list[float] = []
    entropies: list[float] = []
    weights: list[int] = []
    per_map: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for key, group in repeated.items():
        counts = Counter(group)
        agreement = max(counts.values()) / len(group)
        bits = entropy_bits(counts.values())
        agreements.append(agreement)
        entropies.append(bits)
        weights.append(len(group))
        # A group can span maps; attribute it to each so the bootstrap can
        # resample maps without losing groups.
        for name in maps_by_key[key]:
            per_map[name].append((agreement, len(group)))

    weighted_agreement = sum(a * w for a, w in zip(agreements, weights)) / sum(weights)
    weighted_entropy = sum(e * w for e, w in zip(entropies, weights)) / sum(weights)

    ci = _bootstrap_agreement(per_map, bootstrap_iterations, seed)

    return Stratum(
        teacher=teacher, stratum=stratum, coarsening=level,
        lessons=len(keys), groups=len(by_key), repeated_groups=len(repeated),
        coverage=coverage, majority_agreement=weighted_agreement,
        conditional_entropy=weighted_entropy, agreement_ci=ci,
    )


def _bootstrap_agreement(
    per_map: dict[str, list[tuple[float, int]]], iterations: int, seed: int
) -> tuple[float, float] | None:
    maps = sorted(per_map)
    if len(maps) < 2:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iterations):
        numerator = 0.0
        denominator = 0
        for _ in maps:
            for agreement, weight in per_map[rng.choice(maps)]:
                numerator += agreement * weight
                denominator += weight
        if denominator:
            means.append(numerator / denominator)
    if not means:
        return None
    means.sort()
    return (means[int(0.025 * len(means))],
            means[min(len(means) - 1, int(0.975 * len(means)))])


def choose_coarsening(
    tokens: np.ndarray, actions: Sequence[int], map_names: Sequence[str],
    minimum_coverage: float = 0.05,
) -> str:
    """The least aggressive coarsening that reaches usable coverage."""
    for level in (COARSEN_NONE, COARSEN_DROP_ACTION_HISTORY, COARSEN_EGO_AND_COST2GO):
        keys = group_keys(coarsen(tokens, level))
        counts = Counter(keys)
        covered = sum(c for c in counts.values() if c > 1)
        if covered / len(keys) >= minimum_coverage:
            return level
    return COARSEN_EGO_AND_COST2GO


def equal_sample(
    per_teacher: dict[str, tuple[np.ndarray, np.ndarray, list[str], list[bool]]],
    seed: int = 0,
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str], list[bool]]]:
    """Cut every teacher to the smallest teacher's lesson count.

    Group statistics depend on sample size -- more lessons means more collisions
    and higher coverage -- so comparing teachers at different sizes would measure
    the sample, not the teacher.
    """
    smallest = min(len(v[1]) for v in per_teacher.values())
    out = {}
    for name, (tokens, actions, maps, interaction) in per_teacher.items():
        rng = np.random.default_rng(seed)
        index = rng.permutation(len(actions))[:smallest]
        index.sort()
        out[name] = (
            tokens[index], actions[index],
            [maps[i] for i in index], [interaction[i] for i in index],
        )
    return out
