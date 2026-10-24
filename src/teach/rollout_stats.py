"""Wait share and stuck share from logged student rollouts.

Two behaviours separate a policy that is genuinely solving from one that merely
looks busy: how often it chooses to stand still, and how many robots end the
episode frozen somewhere that is not their goal. Both need per-step actions,
which only exist when the episode ran under ``create_logging_env``.

A robot counts as **stuck** when it has not changed cell in the last
``window`` steps and is not on its goal. Standing on the goal is not stuck --
that is the task being finished -- and pogema's soft collision system turns a
refused move into a wait in place, so a jammed robot shows up here as a run of
identical cells rather than as any kind of error.
"""

from __future__ import annotations

import argparse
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

from teach.teacher_metrics import paths_from_actions  # noqa: E402

WAIT = 0


def episode_stats(record: dict[str, Any], window: int = 20) -> dict[str, Any] | None:
    """Wait share and stuck share for one logged episode."""
    metrics = record["metrics"]
    logged = metrics.get("made_actions")
    starts = metrics.get("init_positions")
    if not logged or not starts:
        return None

    actions = [list(map(int, row)) for row in logged]
    total_actions = sum(len(row) for row in actions)
    waits = sum(1 for row in actions for a in row if a == WAIT)

    paths = paths_from_actions(
        [tuple(int(v) for v in p) for p in starts], actions
    )
    # With on_target "nothing" a robot stays where it ends, so the final cell is
    # its goal exactly when the environment counted it as solved.
    stuck = 0
    for path in paths:
        tail = path[-(window + 1):]
        if len(tail) < 2:
            continue
        unmoved = all(tuple(c) == tuple(tail[0]) for c in tail)
        if unmoved:
            stuck += 1

    isr = float(metrics.get("ISR", 0.0))
    arrived = round(isr * len(paths))
    # A robot that is motionless *and* not on its goal is stuck; motionless on
    # the goal is simply finished.
    stuck_not_home = max(0, stuck - arrived) if stuck > arrived else 0

    return {
        "robots": len(paths),
        "steps": len(paths[0]) - 1,
        "wait_share": waits / total_actions if total_actions else 0.0,
        "motionless_share": stuck / len(paths),
        "stuck_not_on_goal_share": stuck_not_home / len(paths),
        "ISR": isr,
        "CSR": float(metrics.get("CSR", 0.0)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", nargs="*", required=True)
    parser.add_argument("--sets", nargs="*", default=["01-random", "02-mazes"])
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for model in args.models:
        for set_name in args.sets:
            path = args.runs / f"eval_{model}" / f"{set_name}.json"
            if not path.is_file():
                print(f"{model}/{set_name}: missing {path}")
                continue
            records = json.loads(path.read_text(encoding="utf-8"))
            stats = [s for s in (episode_stats(r, args.window) for r in records) if s]
            if not stats:
                print(f"{model}/{set_name}: no logged actions in {path}")
                continue
            rows.append({
                "model": model,
                "eval_set": set_name,
                "episodes": len(stats),
                "wait_share": float(np.mean([s["wait_share"] for s in stats])),
                "stuck_not_on_goal_share": float(
                    np.mean([s["stuck_not_on_goal_share"] for s in stats])),
                "motionless_share": float(
                    np.mean([s["motionless_share"] for s in stats])),
                "ISR": float(np.mean([s["ISR"] for s in stats])),
                "CSR": float(np.mean([s["CSR"] for s in stats])),
            })

    if not rows:
        print("nothing to report; were the rollouts run with --log-actions?")
        return 1

    header = (f"{'model':<22}{'set':<12}{'eps':>5}{'wait%':>9}{'stuck%':>9}"
              f"{'ISR':>8}{'CSR':>8}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['model']:<22}{row['eval_set']:<12}{row['episodes']:>5}"
              f"{100 * row['wait_share']:>8.1f}%{100 * row['stuck_not_on_goal_share']:>8.1f}%"
              f"{row['ISR']:>8.3f}{row['CSR']:>8.3f}")
    print()
    print(f"stuck% = robots motionless for the last {args.window} steps and not on goal")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
