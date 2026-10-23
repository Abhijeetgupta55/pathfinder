"""Is the exact-match teachability measure blind to the cases that matter?

The v1 result -- every teacher agreeing with itself to four decimals -- is only
meaningful if the observations being compared are the interesting ones. Three
checks here:

1. **Composition.** What are the repeated groups actually made of? If they are
   mostly a parked robot waiting with nobody nearby, then near-perfect agreement
   is near-perfect agreement about nothing.
2. **Coarsening.** Exact match is the strictest possible key. Dropping the past
   -move tokens (L1), and then other robots' goals (L2), makes genuinely similar
   situations collide, so disagreement has somewhere to show up.
3. **A tighter stratum.** `interaction` means another robot within the 5-cell
   observation radius, which covers almost every lesson. `near` -- Manhattan
   distance <= 2 -- isolates the robots actually in each other's way.

Nearest-neighbour distance is read straight out of the observation. After the
Manhattan-ordering patch, agent slot 1 is by construction the closest other
robot, so its relative_pos tokens give the distance exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from teach.teachability import (  # noqa: E402
    COARSEN_NONE,
    COST2GO_TOKENS,
    NUM_SLOTS,
    SLOT_TOKENS,
    equal_sample,
    measure,
    normalise_actions,
)
from teach.run_teachability import load_raw  # noqa: E402

#: Token id -> coordinate, mirroring Encoder's vocabulary construction.
def inverse_coord_vocab(value_limit: int = 20) -> dict[int, int]:
    coords = list(range(-value_limit, value_limit + 1))
    coords += [-value_limit * 4, -value_limit * 2, value_limit * 2]
    return {index: value for index, value in enumerate(coords)}


ACTION_NAMES = {0: "wait", 1: "up", 2: "down", 3: "left", 4: "right"}


def nearest_distance(tokens: np.ndarray) -> np.ndarray:
    """Manhattan distance to the closest other robot, or -1 if alone.

    Slot 1 holds the nearest other robot because the patched encoder sorts
    neighbours by Manhattan distance; slot 0 is the ego robot itself.
    """
    inverse = inverse_coord_vocab()
    base = COST2GO_TOKENS + SLOT_TOKENS  # slot 1
    rows = np.asarray(tokens[:, base:base + 2], dtype=np.int64)
    out = np.full(len(rows), -1, dtype=np.int64)
    for index, (row_token, col_token) in enumerate(rows):
        d_row = inverse.get(int(row_token))
        d_col = inverse.get(int(col_token))
        if d_row is None or d_col is None:
            continue  # '!' padding: no second robot in the window
        out[index] = abs(d_row) + abs(d_col)
    return out


def coarsen_v2(tokens: np.ndarray, level: str) -> np.ndarray:
    """exact | L1 (drop past moves) | L2 (also drop other robots' goals)."""
    if level == "exact":
        return tokens
    keep = list(range(COST2GO_TOKENS))
    for slot in range(NUM_SLOTS):
        base = COST2GO_TOKENS + slot * SLOT_TOKENS
        if level == "L1":
            # position, goal, and the next-action hint; drop the 5 past moves.
            keep.extend([base, base + 1, base + 2, base + 3, base + 9])
        elif level == "L2":
            # position always; goal only for the ego robot (slot 0).
            keep.extend([base, base + 1])
            if slot == 0:
                keep.extend([base + 2, base + 3])
        else:
            raise ValueError(f"unknown level {level!r}")
    keep = [i for i in keep if i < tokens.shape[1]]
    return tokens[:, keep]


def composition(
    tokens: np.ndarray, actions: np.ndarray, distances: np.ndarray, label: str
) -> dict[str, Any]:
    """Label mix and nearest-robot distance profile for a set of lessons."""
    labels = normalise_actions(actions)
    counts = Counter(int(v) for v in labels)
    total = len(labels)
    waits = counts.get(0, 0)

    buckets = {"alone": int((distances < 0).sum())}
    for low, high, name in ((1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10")):
        buckets[name] = int(((distances >= low) & (distances <= high)).sum())
    buckets[">10"] = int((distances > 10).sum())

    return {
        "set": label,
        "lessons": total,
        "wait_share": waits / total if total else 0.0,
        "move_share": (total - waits) / total if total else 0.0,
        **{f"action_{ACTION_NAMES.get(a, a)}": counts.get(a, 0) / total
           for a in range(5)},
        **{f"dist_{k}_share": v / total if total else 0.0 for k, v in buckets.items()},
        "median_nearest_distance": (float(np.median(distances[distances >= 0]))
                                    if (distances >= 0).any() else None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--composition-out", type=Path, default=None)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--near-threshold", type=int, default=2)
    args = parser.parse_args(argv)

    per_teacher = {name: load_raw(args.lessons, name) for name in args.teachers}
    per_teacher = equal_sample(per_teacher, args.sample_seed)
    size = len(next(iter(per_teacher.values()))[1])
    print(f"equal sample: {size} lessons per teacher", flush=True)

    rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    for name in args.teachers:
        tokens, actions, maps, interaction = per_teacher[name]
        actions = np.asarray(actions)
        distances = nearest_distance(tokens)
        near = distances >= 0
        near &= distances <= args.near_threshold

        # 1. composition, all lessons vs lessons inside a repeated exact group
        from teach.teachability import group_keys
        keys = group_keys(tokens)
        counts = Counter(keys)
        repeated_mask = np.array([counts[k] > 1 for k in keys])
        comp_rows.append({"teacher": name,
                          **composition(tokens, actions, distances, "all")})
        comp_rows.append({"teacher": name,
                          **composition(tokens[repeated_mask], actions[repeated_mask],
                                        distances[repeated_mask], "repeated_exact")})
        print(f"{name}: composition done", flush=True)

        strata = {
            "all": np.ones(len(actions), dtype=bool),
            "interaction": np.asarray(interaction, dtype=bool),
            "solo": ~np.asarray(interaction, dtype=bool),
            "near": near,
            "not_near": ~near,
        }

        for level in ("exact", "L1", "L2"):
            reduced = coarsen_v2(tokens, level)
            for stratum, mask in strata.items():
                if mask.sum() < 2:
                    continue
                result = measure(
                    name, reduced[mask], actions[mask],
                    [m for m, keep in zip(maps, mask) if keep],
                    stratum, COARSEN_NONE, bootstrap_iterations=1000,
                )
                row = result.as_row()
                row["coarsening"] = level
                row["tokens_in_key"] = int(reduced.shape[1])
                rows.append(row)
            print(f"{name}: {level} done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")

    comp_path = args.composition_out or args.out.with_name(
        args.out.stem + "_composition.csv")
    with comp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comp_rows[0]))
        writer.writeheader()
        writer.writerows(comp_rows)
    print(f"wrote {comp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
