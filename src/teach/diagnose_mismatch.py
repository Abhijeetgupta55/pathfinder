"""Diagnose offline-vs-inference token mismatches: same neighbours, different order?

Token layout (tokenizer/encoder.cpp::encode):
    0..120    cost2go window, 11x11
    121..250  13 agent slots x 10 tokens
              offsets 0,1 = relative_pos (row, col)
              offsets 2,3 = relative_goal (row, col)
              offsets 4..8 = previous actions
              offset 9     = next-action bitmask
    251..255  '!' padding

Decoding the coordinate tokens back lets us ask the question that matters: do
the two encoders pick the *same set* of neighbouring agents and merely order
them differently, or do they see different neighbours altogether?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COST2GO_TOKENS = 121
SLOT_TOKENS = 10
NUM_SLOTS = 13
COORD_LIMIT = 20


def build_inverse_vocab(value_limit: int = COORD_LIMIT) -> dict[int, int]:
    """Token id -> integer coordinate, mirroring Encoder's constructor order."""
    coord_range = list(range(-value_limit, value_limit + 1))
    coord_range += [-value_limit * 4, -value_limit * 2, value_limit * 2]
    return {index: value for index, value in enumerate(coord_range)}


def slot_coords(row: np.ndarray, inverse: dict[int, int]) -> list[tuple[int, int, int, int]]:
    """(rel_pos_row, rel_pos_col, rel_goal_row, rel_goal_col) per agent slot."""
    out = []
    for slot in range(NUM_SLOTS):
        base = COST2GO_TOKENS + slot * SLOT_TOKENS
        quad = row[base:base + 4]
        if len(quad) < 4:
            break
        decoded = tuple(inverse.get(int(t)) for t in quad)
        if any(v is None for v in decoded):
            break  # '!' padding: slot unused
        out.append(decoded)  # type: ignore[arg-type]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", required=True, type=Path)
    parser.add_argument("--online", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args(argv)

    offline = np.load(args.offline)
    online = np.load(args.online)
    inverse = build_inverse_vocab()

    compared = min(len(offline), len(online), args.rows)
    same_set = 0
    same_order = 0
    different_set = 0
    cost2go_differs = 0
    examples = []

    for index in range(compared):
        a, b = offline[index], online[index]
        if np.array_equal(a, b):
            same_order += 1
            same_set += 1
            continue
        if not np.array_equal(a[:COST2GO_TOKENS], b[:COST2GO_TOKENS]):
            cost2go_differs += 1
        sa, sb = slot_coords(a, inverse), slot_coords(b, inverse)
        if sorted(sa) == sorted(sb):
            same_set += 1
            if len(examples) < 3:
                examples.append({"row": index, "offline": sa, "online": sb})
        else:
            different_set += 1
            if len(examples) < 3:
                examples.append({"row": index, "offline": sa, "online": sb,
                                 "note": "different neighbour SET"})

    print(f"rows compared: {compared}")
    print(f"  identical                      : {same_order}")
    print(f"  same neighbour set, diff order : {same_set - same_order}")
    print(f"  different neighbour set        : {different_set}")
    print(f"  cost2go block differs          : {cost2go_differs}")
    print()
    for example in examples:
        print(f"row {example['row']}" + (f"  [{example['note']}]" if "note" in example else ""))
        print(f"  offline slots: {example['offline'][:6]}")
        print(f"  online  slots: {example['online'][:6]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
