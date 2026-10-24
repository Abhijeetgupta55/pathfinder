"""Training curves and checkpoint selection for the three students.

The reported checkpoint is the one with the lowest **validation loss on the
held-out maps** (DECISIONS.md, fixed before any student finished training).
Stage 5 benchmark scores never choose a checkpoint: the evaluation subset is
what is being measured, so selecting on it would turn the test set into a
validation set and inflate every student at once.

    python src/teach/student_curves.py --runs runs/stage4 \
        --figure results/figures/student_curves.png --out results/stage4_curves.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

#: e.g. "step 250: train loss 1.9 , val loss 2.0, train acc 0.4, val acc 0.39"
_EVAL = re.compile(
    r"step (\d+): train loss ([\d.]+), val loss ([\d.]+), "
    r"train acc ([\d.]+), val acc ([\d.]+)"
)


def parse_log(path: Path) -> list[dict[str, float]]:
    """Every evaluation point in a training log, in order."""
    rows: list[dict[str, float]] = []
    for match in _EVAL.finditer(path.read_text(encoding="utf-8", errors="replace")):
        step, train_loss, val_loss, train_acc, val_acc = match.groups()
        rows.append({
            "step": int(step),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_accuracy": float(train_acc),
            "val_accuracy": float(val_acc),
        })
    return rows


def select(rows: list[dict[str, float]], out_dir: Path, dagger_type: str = "standard"):
    """Best-by-validation-loss and final checkpoints, with their files."""
    if not rows:
        raise ValueError("no evaluation points in the log")
    best = min(rows, key=lambda r: r["val_loss"])
    final = max(rows, key=lambda r: r["step"])

    def checkpoint_for(step: int) -> str | None:
        # Absolute: the evaluator runs with its working directory set to the
        # MAPF-GPT root, so a path relative to the repo would not resolve there.
        path = (out_dir / f"ckpt_{dagger_type}_{step}.pt").resolve()
        return str(path) if path.is_file() else None

    return {
        "best": {**best, "gap": best["train_loss"] - best["val_loss"],
                 "checkpoint": checkpoint_for(int(best["step"]))},
        "final": {**final, "gap": final["train_loss"] - final["val_loss"],
                  "checkpoint": checkpoint_for(int(final["step"]))},
    }


def make_figure(curves: dict[str, list[dict[str, float]]], path: Path) -> None:
    """One figure, three students: losses on the left, accuracy on the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"LaCAM": "#1f77b4", "EECBS": "#2ca02c", "PIBT": "#d62728"}
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    for name, rows in curves.items():
        steps = [r["step"] for r in rows]
        colour = colours.get(name, None)
        left.plot(steps, [r["train_loss"] for r in rows], color=colour,
                  linestyle="--", alpha=0.6, label=f"{name} train")
        left.plot(steps, [r["val_loss"] for r in rows], color=colour,
                  linewidth=2, label=f"{name} val")
        best = min(rows, key=lambda r: r["val_loss"])
        left.scatter([best["step"]], [best["val_loss"]], color=colour,
                     marker="o", zorder=5, s=40)
        right.plot(steps, [r["val_accuracy"] for r in rows], color=colour,
                   linewidth=2, label=name)

    left.set_xlabel("step")
    left.set_ylabel("cross-entropy loss")
    left.set_title("Loss (dashed = train, solid = validation)\ncircle = lowest val loss")
    left.legend(fontsize=7, ncol=3)
    left.grid(alpha=0.3)

    right.set_xlabel("step")
    right.set_ylabel("validation accuracy")
    right.set_title("Top-1 action accuracy on held-out maps")
    right.legend(fontsize=8)
    right.grid(alpha=0.3)

    figure.suptitle(
        "Students trained on identical data volume (262,144 lessons, ~11.7 passes)",
        fontsize=9,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--figure", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    curves: dict[str, list[dict[str, float]]] = {}
    selections: dict[str, Any] = {}
    for name in args.teachers:
        out_dir = args.runs / f"student_{name}"
        log = out_dir / "train.log"
        if not log.is_file():
            print(f"{name}: no training log yet at {log}")
            continue
        rows = parse_log(log)
        if not rows:
            print(f"{name}: log has no evaluation points yet")
            continue
        curves[name] = rows
        selections[name] = select(rows, out_dir)

    if not curves:
        print("nothing to report yet")
        return 1

    header = (f"{'student':<10}{'evals':>7}{'best step':>11}{'val loss':>10}"
              f"{'train loss':>12}{'gap':>9}{'val acc':>9}{'final step':>12}"
              f"{'final val':>11}")
    print(header)
    print("-" * len(header))
    for name, rows in curves.items():
        best = selections[name]["best"]
        final = selections[name]["final"]
        print(f"{name:<10}{len(rows):>7}{int(best['step']):>11}{best['val_loss']:>10.4f}"
              f"{best['train_loss']:>12.4f}{best['gap']:>9.4f}"
              f"{best['val_accuracy']:>9.4f}{int(final['step']):>12}"
              f"{final['val_loss']:>11.4f}")
    print()
    print("gap = train loss - val loss at the best step; a large negative gap")
    print("means the model fits training maps far better than held-out ones.")

    if args.figure:
        make_figure(curves, args.figure)
        print(f"\nwrote {args.figure}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"curves": curves, "selected": selections}, indent=2),
            encoding="utf-8", newline="\n",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
