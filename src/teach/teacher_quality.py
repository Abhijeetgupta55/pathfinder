"""Teacher quality on the shared solved set, with coverage kept beside it.

Two numbers describe a teacher and neither is sufficient alone:

- **coverage** -- what fraction of the full set it solved at all;
- **quality** -- how close its solutions are to the sum-of-costs lower bound.

Quality must be read on the *shared* set, the puzzles every teacher solved.
Measured on each teacher's own solved puzzles instead, the weakest teacher looks
best, because the puzzles it failed are exactly the congested ones that inflate
everyone's cost. Coverage is printed alongside so the selection is never hidden.

    python src/teach/teacher_quality.py --runs runs/stage2 --prefix full_
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from teach.shared_set import key_of, load_records, map_kind, solved_keys

InstanceKey = tuple[str, int, int]


def rows_by_key(run_dir: Path) -> dict[InstanceKey, dict[str, Any]]:
    """Per-instance audited rows, keyed by instance."""
    metrics_path = run_dir / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    # write_run_metadata writes the metrics mapping directly; older runs nested
    # it under "metrics". Accept both rather than depend on which wrote it.
    block = payload.get("metrics", payload)
    try:
        rows = block["summary"]["rows"]
    except KeyError:
        raise KeyError(
            f"{metrics_path} has no summary.rows; keys are {sorted(block)}"
        ) from None
    return {(r["map_name"], int(r["num_agents"]), int(r["seed"])): r for r in rows}


def bootstrap_ci_by_map(
    rows: Sequence[dict[str, Any]], field: str, iterations: int = 2000,
    seed: int = 0, confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Bootstrap a mean, resampling MAPS rather than instances.

    Instances on one map share its layout, and in the pilot set they also share
    robot placements, so resampling instances would treat correlated readings as
    independent and understate the interval. CLAUDE.md fixes the map as the unit
    of independence; this honours it.
    """
    import random

    by_map: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is not None:
            by_map[row["map_name"]].append(float(value))
    maps = sorted(by_map)
    if len(maps) < 2:
        return None

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iterations):
        drawn = [by_map[rng.choice(maps)] for _ in maps]
        flat = [v for group in drawn for v in group]
        if flat:
            means.append(statistics.mean(flat))
    if not means:
        return None
    means.sort()
    lo = means[int((1 - confidence) / 2 * len(means))]
    hi = means[min(len(means) - 1, int((1 + confidence) / 2 * len(means)))]
    return lo, hi


def quality_report(
    runs: Path, prefix: str, teachers: list[str]
) -> dict[str, Any]:
    per_teacher_records = {
        name: load_records(runs / f"{prefix}{name}" / f"{name}.json")
        for name in teachers
    }
    per_teacher_rows = {name: rows_by_key(runs / f"{prefix}{name}") for name in teachers}

    solved = {name: solved_keys(per_teacher_records[name]) for name in teachers}
    shared = set.intersection(*(solved[name] for name in teachers))
    total = len({key_of(r) for r in per_teacher_records[teachers[0]]})

    report: dict[str, Any] = {
        "teachers": teachers,
        "total_instances": total,
        "shared_instances": len(shared),
        "per_teacher": {},
    }

    for name in teachers:
        rows = per_teacher_rows[name]
        shared_rows = [rows[k] for k in sorted(shared) if k in rows]
        ratios = [r["ratio"] for r in shared_rows if r.get("ratio") is not None]
        ci = bootstrap_ci_by_map(shared_rows, "ratio")

        by_group: dict[str, list[float]] = defaultdict(list)
        for key in sorted(shared):
            row = rows.get(key)
            if row and row.get("ratio") is not None:
                by_group[f"{map_kind(key[0])}/{key[1]}"].append(row["ratio"])

        report["per_teacher"][name] = {
            "coverage_pct": 100.0 * len(solved[name]) / total if total else 0.0,
            "solved_instances": len(solved[name]),
            "shared_n": len(shared_rows),
            "soc_over_bound_shared": statistics.mean(ratios) if ratios else None,
            "ci95": list(ci) if ci else None,
            "by_group": {g: statistics.mean(v) for g, v in sorted(by_group.items())},
            "seconds_per_puzzle": statistics.mean(
                [r["solve_seconds"] for r in rows.values()
                 if r.get("solve_seconds") is not None] or [0.0]
            ),
        }
    return report


def format_report(report: dict[str, Any]) -> str:
    teachers = report["teachers"]
    groups = sorted({g for t in teachers for g in report["per_teacher"][t]["by_group"]})

    lines = [
        f"Teacher quality on the SHARED solved set "
        f"({report['shared_instances']} of {report['total_instances']} puzzles)",
        "",
    ]
    header = (f"{'teacher':<12}{'coverage%':>11}{'shared n':>10}"
              f"{'SoC/bound':>11}{'95% CI (by map)':>22}{'s/puzzle':>10}")
    lines += [header, "-" * len(header)]
    for name in teachers:
        row = report["per_teacher"][name]
        ratio = (f"{row['soc_over_bound_shared']:.3f}"
                 if row["soc_over_bound_shared"] is not None else "-")
        ci = (f"[{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}]"
              if row["ci95"] else "-")
        lines.append(
            f"{name:<12}{row['coverage_pct']:>10.1f}%{row['shared_n']:>10}"
            f"{ratio:>11}{ci:>22}{row['seconds_per_puzzle']:>10.3f}"
        )

    lines += ["", "SoC/bound per group, shared set only", ""]
    header2 = f"{'teacher':<12}" + "".join(f"{g:>13}" for g in groups)
    lines += [header2, "-" * len(header2)]
    for name in teachers:
        by_group = report["per_teacher"][name]["by_group"]
        lines.append(
            f"{name:<12}" + "".join(
                (f"{by_group[g]:>13.3f}" if g in by_group else f"{'-':>13}")
                for g in groups
            )
        )
    lines += [
        "",
        "coverage% is over the FULL set; SoC/bound is over the shared set only.",
        "Read them together: a teacher can look efficient simply by failing the",
        "congested puzzles that make everyone's costs worse.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--prefix", default="full_")
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = quality_report(args.runs, args.prefix, list(args.teachers))
    print(format_report(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
