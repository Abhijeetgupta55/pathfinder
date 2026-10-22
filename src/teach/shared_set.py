"""Which puzzles every teacher solved, and what that selection costs us.

Comparing teachers on the union of what each solved is not a comparison: each
teacher is then scored on a different, self-selected set of puzzles, and the
weakest teacher is flattered most because the puzzles it failed are exactly the
hard ones. Everything comparative in this study is therefore computed on the
**shared** set -- the puzzles all three solved -- with each teacher's own
solved-rate reported beside it so the selection stays visible.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

InstanceKey = tuple[str, int, int]


def load_records(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def key_of(record: dict[str, Any]) -> InstanceKey:
    grid = record["env_grid_search"]
    return (grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))


def solved_keys(records: Iterable[dict[str, Any]]) -> set[InstanceKey]:
    """Instances the teacher solved *and* the environment agreed were solved."""
    return {
        key_of(r) for r in records
        if r["metrics"].get("solved_by_teacher") and float(r["metrics"].get("CSR", 0)) == 1.0
    }


def map_kind(map_name: str) -> str:
    return "maze" if "maze" in map_name else "random"


def shared_report(
    per_teacher: dict[str, list[dict[str, Any]]], teachers: list[str]
) -> dict[str, Any]:
    """Shared-set counts per map kind and robot count."""
    all_keys = {key_of(r) for r in per_teacher[teachers[0]]}
    solved = {name: solved_keys(per_teacher[name]) for name in teachers}
    shared = set.intersection(*(solved[name] for name in teachers))

    groups: dict[tuple[str, int], dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "shared": 0, **{name: 0 for name in teachers}}
    )
    for key in all_keys:
        kind, agents = map_kind(key[0]), key[1]
        row = groups[(kind, agents)]
        row["total"] += 1
        if key in shared:
            row["shared"] += 1
        for name in teachers:
            if key in solved[name]:
                row[name] += 1

    return {
        "teachers": teachers,
        "total_instances": len(all_keys),
        "shared_instances": len(shared),
        "per_teacher_solved": {name: len(solved[name]) for name in teachers},
        "by_kind_and_agents": {
            f"{kind}/{agents}": dict(row) for (kind, agents), row in sorted(groups.items())
        },
        "shared_keys": sorted(shared),
    }


def format_report(report: dict[str, Any]) -> str:
    teachers = report["teachers"]
    header = (f"{'group':<14}{'total':>7}{'shared':>8}{'shared%':>9}"
              + "".join(f"{name:>12}" for name in teachers))
    lines = [header, "-" * len(header)]
    for group, row in report["by_kind_and_agents"].items():
        pct = 100.0 * row["shared"] / row["total"] if row["total"] else 0.0
        lines.append(
            f"{group:<14}{row['total']:>7}{row['shared']:>8}{pct:>8.1f}%"
            + "".join(f"{row[name]:>12}" for name in teachers)
        )
    lines.append("-" * len(header))
    total, shared = report["total_instances"], report["shared_instances"]
    pct = 100.0 * shared / total if total else 0.0
    lines.append(
        f"{'all':<14}{total:>7}{shared:>8}{pct:>8.1f}%"
        + "".join(f"{report['per_teacher_solved'][name]:>12}" for name in teachers)
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--prefix", default="pilot_")
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    per_teacher = {}
    for name in args.teachers:
        path = args.runs / f"{args.prefix}{name}" / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing results for {name}: {path}")
        per_teacher[name] = load_records(path)

    report = shared_report(per_teacher, list(args.teachers))
    print(format_report(report))
    print()
    print(f"shared set: {report['shared_instances']} of {report['total_instances']} "
          f"instances ({100.0 * report['shared_instances'] / report['total_instances']:.1f}%)")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(report)
        payload["shared_keys"] = [list(k) for k in report["shared_keys"]]
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
