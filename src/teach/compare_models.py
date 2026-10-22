"""Comparison table: every model on every evaluation set, identical instances.

Reports CSR, ISR and SoC with 95% bootstrap intervals resampled over **maps**,
not instances. Instances on one map share its walls and its congestion, so
treating them as independent draws would make the intervals look tighter than
the evidence supports (CLAUDE.md: the unit of independence is the map).

Only instances that *every* listed model attempted are used, so a column can
never be flattered by a model having skipped the hard ones.

    python src/teach/compare_models.py --runs runs/stage2 --out results/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

#: Printed in this order; classical solvers first, then learned models.
DEFAULT_MODELS = [
    "LaCAM", "EECBS", "PIBT", "IndependentAStar",
    "MAPF-GPT-2M", "MAPF-GPT-2M-DDG", "MAPF-GPT-6M",
]

#: The A* baseline plans each robot independently, so "solved" on its side means
#: only that the planner returned paths. CSR is the number that counts.
PLANNER_ONLY = {"IndependentAStar"}


def load_model(runs: Path, model: str) -> dict[str, list[dict[str, Any]]] | None:
    run_dir = runs / f"eval_{model}"
    if not run_dir.is_dir():
        return None
    sets: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(run_dir.glob("*.json")):
        if path.stem in {"provenance", "metrics", "config", "pip_freeze"}:
            continue
        sets[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return sets or None


def key_of(record: dict[str, Any]) -> tuple[str, int, int]:
    grid = record["env_grid_search"]
    return (grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))


def bootstrap_ci(
    values_by_map: dict[str, list[float]], iterations: int = 2000,
    seed: int = 0, confidence: float = 0.95,
) -> tuple[float, float] | None:
    maps = sorted(values_by_map)
    if len(maps) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        flat = [v for _ in maps for v in values_by_map[rng.choice(maps)]]
        if flat:
            means.append(statistics.mean(flat))
    if not means:
        return None
    means.sort()
    return (means[int((1 - confidence) / 2 * len(means))],
            means[min(len(means) - 1, int((1 + confidence) / 2 * len(means)))])


def summarise(records: Sequence[dict[str, Any]], keys: set[tuple[str, int, int]]) -> dict[str, Any]:
    chosen = [r for r in records if key_of(r) in keys]
    by_map: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in chosen:
        metrics = record["metrics"]
        map_name = record["env_grid_search"]["map_name"]
        for field in ("CSR", "ISR", "SoC"):
            value = metrics.get(field)
            if value is not None:
                by_map[field][map_name].append(float(value))

    out: dict[str, Any] = {"n": len(chosen)}
    for field in ("CSR", "ISR", "SoC"):
        flat = [v for group in by_map[field].values() for v in group]
        out[field] = statistics.mean(flat) if flat else None
        ci = bootstrap_ci(by_map[field]) if by_map[field] else None
        out[f"{field}_ci"] = list(ci) if ci else None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    loaded = {}
    for model in args.models:
        sets = load_model(args.runs, model)
        if sets is not None:
            loaded[model] = sets
    if not loaded:
        print(f"no evaluation results under {args.runs}")
        return 1

    missing = [m for m in args.models if m not in loaded]
    set_names = sorted({s for sets in loaded.values() for s in sets})

    rows: list[dict[str, Any]] = []
    for set_name in set_names:
        present = {m: s[set_name] for m, s in loaded.items() if set_name in s}
        if not present:
            continue
        shared = set.intersection(*({key_of(r) for r in recs} for recs in present.values()))
        for model, records in present.items():
            summary = summarise(records, shared)
            rows.append({"eval_set": set_name, "model": model,
                         "shared_instances": len(shared), **summary})

    header = (f"{'eval set':<14}{'model':<18}{'n':>5}{'CSR':>8}{'CSR 95% CI':>20}"
              f"{'ISR':>8}{'ISR 95% CI':>20}{'SoC':>10}")
    print(header)
    print("=" * len(header))
    current = None
    for row in rows:
        if row["eval_set"] != current:
            if current is not None:
                print("-" * len(header))
            current = row["eval_set"]

        def cell(value, width, digits):
            return f"{value:>{width}.{digits}f}" if value is not None else f"{'-':>{width}}"

        def ci(value):
            return f"[{value[0]:.3f}, {value[1]:.3f}]" if value else "-"

        label = row["model"]
        print(f"{row['eval_set']:<14}{label:<18}{row['n']:>5}"
              f"{cell(row['CSR'], 8, 3)}{ci(row['CSR_ci']):>20}"
              f"{cell(row['ISR'], 8, 3)}{ci(row['ISR_ci']):>20}"
              f"{cell(row['SoC'], 10, 1)}")

    print()
    print("CSR = all robots on goal; ISR = fraction of robots on goal.")
    print(f"{'IndependentAStar'} plans each robot independently: its planner always")
    print("returns paths, so CSR is the column that counts for it.")
    if missing:
        print(f"not yet evaluated: {', '.join(missing)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        csv_path = args.out.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        args.out.with_suffix(".json").write_text(
            json.dumps({"rows": rows, "missing_models": missing}, indent=2),
            encoding="utf-8", newline="\n",
        )
        print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
