"""Print the Gate 2 table: every teacher, split by map kind and robot count.

    python src/teach/gate2_table.py --runs runs/stage1 --prefix pilot_
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", payload)
    return metrics.get("checks", {}), metrics.get("summary", {})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--prefix", default="pilot_")
    args = parser.parse_args(argv)

    order = ["LaCAM", "EECBS", "PIBT", "IndependentAStar"]
    found: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name in order:
        loaded = load(args.runs / f"{args.prefix}{name}")
        if loaded is not None:
            found[name] = loaded

    if not found:
        print(f"no runs under {args.runs} with prefix {args.prefix}")
        return 1

    header = (f"{'teacher':<17}{'group':<14}{'n':>5}{'solved%':>9}{'SoC':>10}"
              f"{'bound':>9}{'SoC/bound':>11}{'makespan':>10}{'s/puzzle':>10}")
    print(header)
    print("=" * len(header))

    def cell(value: Any, width: int, digits: int) -> str:
        if value is None:
            return f"{'-':>{width}}"
        return f"{value:>{width}.{digits}f}"

    for name in order:
        if name not in found:
            print(f"{name:<17}{'(not finished)':<14}")
            continue
        _, summary = found[name]
        table = summary.get("by_kind_and_agents", {})
        for key, row in table.items():
            label = name if key != "all" else f"{name}*"
            print(
                f"{label:<17}{key:<14}{row['n']:>5}{cell(row['solved_pct'], 9, 1)}"
                f"{cell(row['soc'], 10, 1)}{cell(row['lower_bound'], 9, 1)}"
                f"{cell(row['ratio'], 11, 3)}{cell(row['makespan'], 10, 1)}"
                f"{cell(row['seconds_per_puzzle'], 10, 3)}"
            )
        print("-" * len(header))

    print()
    print("GATE 2 CHECKS")
    print(f"{'teacher':<18}{'violations':>12}{'planned!=logged':>18}"
          f"{'solved,CSR!=1':>16}{'verdict':>10}")
    for name in order:
        if name not in found:
            print(f"{name:<18}{'(not finished)':>12}")
            continue
        checks, _ = found[name]
        verdict = "PASS" if checks.get("all_passed") else "FAIL"
        print(
            f"{name:<18}{len(checks.get('plan_violations', [])):>12}"
            f"{len(checks.get('planned_vs_logged_mismatches', [])):>18}"
            f"{len(checks.get('solved_but_csr_not_1', [])):>16}{verdict:>10}"
        )
    print()
    print("IndependentAStar is the uncoordinated baseline, not a teacher: its")
    print("plans collide by construction, so FAIL is the expected result and the")
    print("evidence that the three checks can actually fail.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
