"""Measure teachability for each teacher and write results/teachability.csv.

    python src/teach/run_teachability.py --lessons runs/stage3/lessons \
        --out results/teachability.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()

from teach.teachability import (  # noqa: E402
    COARSEN_NONE,
    choose_coarsening,
    equal_sample,
    measure,
)


def load_raw(lessons_dir: Path, teacher: str):
    raw_dir = lessons_dir / teacher / "raw"
    payload = np.load(raw_dir / "raw_lessons.npz")
    metadata = json.loads((raw_dir / "raw_metadata.json").read_text(encoding="utf-8"))
    tokens = payload["tokens"]
    actions = payload["actions"]
    maps = [m["map_name"] for m in metadata]
    interaction = [bool(m["interaction"]) for m in metadata]
    if not (len(tokens) == len(actions) == len(maps)):
        raise ValueError(f"{teacher}: lesson/metadata length mismatch")
    return tokens, actions, maps, interaction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=0.05)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--coarsening", default=None, choices=["L0", "L1", "L2"],
        help="override the automatic choice; used for sensitivity checks",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    teachers = list(args.teachers)

    per_teacher = {name: load_raw(args.lessons, name) for name in teachers}
    for name, (tokens, _, _, _) in per_teacher.items():
        print(f"{name}: {len(tokens)} raw lessons")

    # Group statistics scale with sample size, so compare at equal size.
    per_teacher = equal_sample(per_teacher, args.sample_seed)
    size = len(next(iter(per_teacher.values()))[1])
    print(f"equal sample size: {size} lessons per teacher")

    # One coarsening for everyone, chosen from the teacher with the worst
    # coverage, so the comparison is not run at different resolutions.
    levels = []
    for name, (tokens, actions, maps, _) in per_teacher.items():
        levels.append(choose_coarsening(tokens, actions, maps, args.min_coverage))
    order = [COARSEN_NONE, "L1", "L2"]
    level = args.coarsening or max(levels, key=order.index)
    print(f"coarsening: {level}"
          + ("" if level == COARSEN_NONE
             else "  (full observations repeat too rarely to measure)"))

    rows: list[dict[str, Any]] = []
    for name in teachers:
        tokens, actions, maps, interaction = per_teacher[name]
        flags = np.asarray(interaction, dtype=bool)
        strata = {
            "all": np.ones(len(flags), dtype=bool),
            "interaction": flags,
            "solo": ~flags,
        }
        for stratum, mask in strata.items():
            if not mask.any():
                continue
            result = measure(
                name, tokens[mask], np.asarray(actions)[mask],
                [m for m, keep in zip(maps, mask) if keep],
                stratum, level,
            )
            rows.append(result.as_row())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    header = (f"{'teacher':<10}{'stratum':<13}{'lessons':>9}{'coverage':>10}"
              f"{'agreement':>11}{'95% CI':>20}{'entropy':>10}")
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        agreement = (f"{row['majority_agreement']:.4f}"
                     if row["majority_agreement"] is not None else "-")
        ci = ("-" if row["agreement_ci_low"] is None
              else f"[{row['agreement_ci_low']:.4f}, {row['agreement_ci_high']:.4f}]")
        entropy = (f"{row['conditional_entropy_bits']:.4f}"
                   if row["conditional_entropy_bits"] is not None else "-")
        print(f"{row['teacher']:<10}{row['stratum']:<13}{row['lessons']:>9}"
              f"{row['coverage']:>10.4f}{agreement:>11}{ci:>20}{entropy:>10}")
    print()
    print("agreement = share of lessons taking their group's modal action;")
    print("entropy   = H(action | observation) in bits, 0 = no ambiguity.")
    print("Both are over observations seen more than once; coverage is how much")
    print("of the data that is.")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
