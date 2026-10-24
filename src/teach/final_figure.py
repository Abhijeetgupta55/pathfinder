"""The study's one figure: teacher quality, teachability and student outcome.

Three panels, each a teacher-level scatter with both seeds shown:

1. **Teacher quality** (SoC / lower bound on the shared solved set, lower is
   better) against student ISR.
2. **Teachability** (conditional entropy in the `near` stratum at L1, the
   stratum where the teachers actually differ) against student ISR.
3. **Student CSR by seed**, so the replication is visible rather than asserted.

Both axes in panels 1 and 2 are teacher properties measured before any student
existed, which is what makes the comparison meaningful.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

TEACHERS = ["LaCAM", "EECBS", "PIBT"]
COLOURS = {"LaCAM": "#1f77b4", "EECBS": "#2ca02c", "PIBT": "#d62728"}


def load_student_scores(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """{teacher: {seed: {ISR, CSR}}} averaged over the two primary sets."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        if row["eval_set"] not in ("01-random", "02-mazes"):
            continue
        model = row["model"]
        if not model.startswith("student-"):
            continue
        seed = "seed1" if model.endswith("-seed1") else "seed0"
        teacher = model.removeprefix("student-").removesuffix("-seed1")
        if teacher not in TEACHERS:
            continue
        bucket = out.setdefault(teacher, {}).setdefault(seed, {"ISR": [], "CSR": []})
        bucket["ISR"].append(float(row["ISR"]))
        bucket["CSR"].append(float(row["CSR"]))
    return {
        t: {s: {k: sum(v) / len(v) for k, v in vals.items()} for s, vals in seeds.items()}
        for t, seeds in out.items()
    }


def load_quality(path: Path) -> dict[str, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {t: report["per_teacher"][t]["soc_over_bound_shared"] for t in TEACHERS}


def load_teachability(path: Path) -> dict[str, float]:
    """Conditional entropy in the `near` stratum at L1."""
    out: dict[str, float] = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        if row["coarsening"] == "L1" and row["stratum"] == "near":
            out[row["teacher"]] = float(row["conditional_entropy_bits"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--teachability", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    students = load_student_scores(args.comparison)
    quality = load_quality(args.quality)
    teachability = load_teachability(args.teachability)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    for teacher in TEACHERS:
        colour = COLOURS[teacher]
        for seed, marker in (("seed0", "o"), ("seed1", "^")):
            scores = students.get(teacher, {}).get(seed)
            if not scores:
                continue
            axes[0].scatter(quality[teacher], scores["ISR"], color=colour,
                            marker=marker, s=90, zorder=5)
            axes[1].scatter(teachability[teacher], scores["ISR"], color=colour,
                            marker=marker, s=90, zorder=5)
        best = students.get(teacher, {}).get("seed0", {}).get("ISR")
        if best is not None:
            axes[0].annotate(teacher, (quality[teacher], best),
                             textcoords="offset points", xytext=(8, -4), fontsize=9)
            axes[1].annotate(teacher, (teachability[teacher], best),
                             textcoords="offset points", xytext=(8, -4), fontsize=9)

    axes[0].set_xlabel("teacher SoC / lower bound  (shared set, lower = better)")
    axes[0].set_ylabel("student ISR  (mean of random + mazes)")
    axes[0].set_title("Better teachers did NOT make better students")
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("teacher H(action | observation), near stratum, L1 (bits)")
    axes[1].set_ylabel("student ISR")
    axes[1].set_title("Less self-consistent teacher, better student")
    axes[1].grid(alpha=0.3)

    width = 0.35
    for index, teacher in enumerate(TEACHERS):
        for offset, seed in ((-width / 2, "seed0"), (width / 2, "seed1")):
            scores = students.get(teacher, {}).get(seed)
            if not scores:
                continue
            axes[2].bar(index + offset, scores["CSR"], width,
                        color=COLOURS[teacher],
                        alpha=1.0 if seed == "seed0" else 0.55,
                        label=seed if index == 0 else None)
    axes[2].set_xticks(range(len(TEACHERS)))
    axes[2].set_xticklabels(TEACHERS)
    axes[2].set_ylabel("student CSR  (mean of random + mazes)")
    axes[2].set_title("Ordering replicates across both seeds")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")

    figure.suptitle(
        "Circles = seed 0, triangles = seed 1. Teacher properties measured "
        "before any student was trained.", fontsize=9,
    )
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")

    print()
    header = f"{'teacher':<8}{'SoC/bound':>11}{'H near L1':>11}{'ISR s0':>9}{'ISR s1':>9}{'CSR s0':>9}{'CSR s1':>9}"
    print(header)
    print("-" * len(header))
    for teacher in TEACHERS:
        s0 = students.get(teacher, {}).get("seed0", {})
        s1 = students.get(teacher, {}).get("seed1", {})
        print(f"{teacher:<8}{quality[teacher]:>11.3f}{teachability[teacher]:>11.5f}"
              f"{s0.get('ISR', float('nan')):>9.3f}{s1.get('ISR', float('nan')):>9.3f}"
              f"{s0.get('CSR', float('nan')):>9.3f}{s1.get('CSR', float('nan')):>9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
