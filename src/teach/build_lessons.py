"""Build matched training sets, one per teacher.

    python src/teach/build_lessons.py --runs runs/stage2 --prefix full_ \
        --puzzle-set results/stage2/full_puzzle_set --out runs/stage3/lessons

A teacher added later is built on the original set, split and lesson counts:

    python src/teach/build_lessons.py --runs runs/stage2 --prefix full_ \
        --puzzle-set results/stage2/full_puzzle_set --out runs/stage3/lessons_lacam_fast \
        --teachers LaCAM-fast --shared-teachers LaCAM EECBS PIBT \
        --train-lessons 262144 --validation-lessons 32768

Every teacher gets the same puzzles (those all three solved), the same number of
lessons, and the same held-out maps, so a student's score reflects its teacher
rather than its curriculum, its data volume, or an easier validation split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()

from teach.lessons import (  # noqa: E402
    ROWS_PER_FILE,
    LessonError,
    apply_mapf_gpt_filter,
    generate_raw_lessons,
    save_raw,
    split_maps,
    write_arrow_files,
)
from teach.provenance import collect, write_run_metadata  # noqa: E402
from teach.shared_set import key_of, load_records, solved_keys  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--prefix", default="full_")
    parser.add_argument("--puzzle-set", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    # A teacher added later must be taught on the ORIGINAL shared set and split,
    # not on a set its own failures would shrink. --shared-teachers names the
    # teachers that define the set; every --teachers entry must solve all of it.
    parser.add_argument("--shared-teachers", nargs="*", default=None,
                        help="teachers whose common solved puzzles form the set "
                             "(default: --teachers)")
    # Fixed lesson counts, to match students already trained. Without them the
    # cap is the smallest teacher in this run, which for a single new teacher
    # would be its own size, not the size the other students saw.
    parser.add_argument("--train-lessons", type=int, default=None)
    parser.add_argument("--validation-lessons", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--filter-seed", type=int, default=0)
    parser.add_argument("--rows-per-file", type=int, default=ROWS_PER_FILE)
    # Validation gets its own shard size. MAPF-GPT's loader only requires equal
    # row counts WITHIN a folder, and validation is a tenth of the maps, so a
    # 2**17 shard would not fill once.
    parser.add_argument("--validation-rows-per-file", type=int, default=2 ** 14)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    teachers = list(args.teachers)

    maps = yaml.safe_load((args.puzzle_set / "maps.yaml").read_text(encoding="utf-8"))
    instance_files = sorted(args.puzzle_set.glob("instances*.yaml"))
    env = yaml.safe_load(instance_files[0].read_text(encoding="utf-8"))["environment"]
    obs_radius = int(env["obs_radius"])

    shared_teachers = list(args.shared_teachers or teachers)
    records = {
        name: load_records(args.runs / f"{args.prefix}{name}" / f"{name}.json")
        for name in dict.fromkeys(teachers + shared_teachers)
    }
    shared = set.intersection(*(solved_keys(records[n]) for n in shared_teachers))
    if not shared:
        raise LessonError("no puzzles were solved by every teacher")
    for name in teachers:
        missed = shared - solved_keys(records[name])
        if missed:
            raise LessonError(
                f"{name} did not solve {len(missed)} of the {len(shared)} shared "
                f"puzzles (e.g. {sorted(missed)[0]}); its lessons would not match "
                f"the set defined by {shared_teachers}")
    print(f"shared solved puzzles: {len(shared)} (defined by {shared_teachers})")

    shared_maps = sorted({key[0] for key in shared})
    train_maps, validation_maps = split_maps(
        shared_maps, args.validation_fraction, args.split_seed
    )
    print(f"maps: {len(train_maps)} train / {len(validation_maps)} validation "
          f"(held out whole, never split by lesson)")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw: dict[str, Any] = {}
    for name in teachers:
        chosen = [r for r in records[name] if key_of(r) in shared]
        tokens, actions, metadata = generate_raw_lessons(name, chosen, maps, obs_radius)
        raw[name] = (tokens, actions, metadata)
        save_raw(out_dir / name / "raw", tokens, actions, metadata)
        print(f"{name}: {len(tokens)} raw lessons")

    summary: dict[str, Any] = {
        "shared_puzzles": len(shared),
        "train_maps": len(train_maps),
        "validation_maps": len(validation_maps),
        "teachers": {},
    }

    train_set = set(train_maps)
    filtered: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for name in teachers:
        tokens, actions, metadata = raw[name]
        is_train = np.array([m.map_name in train_set for m in metadata])
        parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for split, mask in (("train", is_train), ("validation", ~is_train)):
            sub_tokens, sub_actions, stats = apply_mapf_gpt_filter(
                tokens[mask], actions[mask], args.filter_seed
            )
            parts[split] = (sub_tokens, sub_actions)
            summary["teachers"].setdefault(name, {})[f"{split}_filter"] = stats
        filtered[name] = parts

    # Equal volume: truncate every teacher to the smallest, so a student cannot
    # win on data quantity.
    for split in ("train", "validation"):
        rows_per_file = (args.rows_per_file if split == "train"
                         else args.validation_rows_per_file)
        smallest = min(len(filtered[n][split][0]) for n in teachers)
        fixed = args.train_lessons if split == "train" else args.validation_lessons
        if fixed is not None:
            if fixed % rows_per_file != 0:
                raise LessonError(
                    f"{split}: {fixed} lessons is not a whole number of "
                    f"{rows_per_file}-row shards")
            if smallest < fixed:
                raise LessonError(
                    f"{split}: asked for {fixed} lessons per teacher but the "
                    f"smallest teacher has only {smallest}")
            shards = fixed // rows_per_file
        else:
            shards = smallest // rows_per_file
        if shards == 0:
            raise LessonError(
                f"{split}: smallest teacher has {smallest} lessons, fewer than one "
                f"{rows_per_file}-row shard; lower the shard size or widen the set"
            )
        capped = shards * rows_per_file
        print(f"{split}: capping every teacher to {capped} lessons "
              f"({shards} x {rows_per_file})")
        for name in teachers:
            tokens, actions = filtered[name][split]
            written = write_arrow_files(
                tokens[:capped], actions[:capped],
                out_dir / name / split, rows_per_file,
            )
            summary["teachers"][name][f"{split}_lessons"] = capped
            summary["teachers"][name][f"{split}_files"] = len(written)

    summary["train_map_names"] = train_maps
    summary["validation_map_names"] = validation_maps

    provenance = collect(REPO_ROOT, required_third_party=("MAPF-GPT",))
    write_run_metadata(
        out_dir, provenance=provenance,
        config={"teachers": teachers, "shared_teachers": shared_teachers,
                "train_lessons": args.train_lessons,
                "validation_lessons": args.validation_lessons,
                "validation_fraction": args.validation_fraction,
                "rows_per_file": args.rows_per_file},
        seeds={"split_seed": args.split_seed, "filter_seed": args.filter_seed},
        metrics=summary,
        extra={"puzzle_set": str(args.puzzle_set), "patched_encoder": True},
    )

    print()
    header = f"{'teacher':<10}{'raw':>12}{'train':>12}{'val':>10}{'files':>8}"
    print(header)
    print("-" * len(header))
    for name in teachers:
        row = summary["teachers"][name]
        print(f"{name:<10}{len(raw[name][0]):>12}{row['train_lessons']:>12}"
              f"{row['validation_lessons']:>10}"
              f"{row['train_files'] + row['validation_files']:>8}")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
