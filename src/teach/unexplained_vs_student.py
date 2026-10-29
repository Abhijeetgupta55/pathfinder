"""Unexplained teacher moves against the success of the student each one trained.

    python src/teach/unexplained_vs_student.py \
        --config configs/analysis/unexplained_vs_student.yaml

One point per teacher. x is the share of the teacher's lessons that are
unexplained (``teach.unexplained``, read from a ``run_unexplained.py`` table);
y is its student's CSR (all robots on goal), averaged over the evaluation sets
in the config with equal weight per set. The prediction is that more
unexplained moves go with a weaker student.

The y interval resamples maps within each evaluation set, independently per
set, then averages the sets: the unit of independence is the map (CLAUDE.md).
Every student must have been evaluated on exactly the same instances of each
set, or this raises; the comparison is never taken on a subset that flatters
one student.

Writes ``<out_dir>/<UTC timestamp>/``: points.csv, unexplained_vs_student.png,
metrics.json, config.json, provenance.json, pip_freeze.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()

from teach.provenance import collect, write_run_metadata  # noqa: E402
from teach.unexplained import UnexplainedError  # noqa: E402

#: Every key the config must have, and its type.
CONFIG_KEYS: dict[str, type] = {
    "unexplained_csv": str,
    "eval_dir": str,
    "teachers": list,
    "eval_sets": list,
    "bootstrap_iterations": int,
    "seed": int,
    "out_dir": str,
}

InstanceKey = tuple[str, int, int]


def load_config(path: Path) -> dict[str, Any]:
    """Read the YAML config, rejecting missing, unknown or mistyped keys."""
    if not path.is_file():
        raise UnexplainedError(f"config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise UnexplainedError(f"{path}: top level must be a mapping")
    missing = sorted(set(CONFIG_KEYS) - set(config))
    unknown = sorted(set(config) - set(CONFIG_KEYS))
    if missing or unknown:
        raise UnexplainedError(f"{path}: missing keys {missing}, unknown keys {unknown}")
    for key, expected in CONFIG_KEYS.items():
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, expected):
            raise UnexplainedError(
                f"{path}: {key} must be {expected.__name__}, got {type(value).__name__}")
    for key in ("teachers", "eval_sets"):
        names = config[key]
        if (not names or not all(isinstance(n, str) for n in names)
                or len(set(names)) != len(names)):
            raise UnexplainedError(f"{path}: {key} must be a non-empty list of distinct names")
    if config["bootstrap_iterations"] < 1:
        raise UnexplainedError(f"{path}: bootstrap_iterations must be >= 1")
    return config


def resolve(path: str) -> Path:
    """Config paths are relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def load_unexplained(path: Path, teachers: Sequence[str]) -> dict[str, dict[str, float]]:
    """Unexplained share and its interval per teacher, from ``unexplained.csv``."""
    if not path.is_file():
        raise UnexplainedError(f"unexplained table not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = {row["teacher"]: row for row in csv.DictReader(handle)}
    out: dict[str, dict[str, float]] = {}
    for teacher in teachers:
        if teacher not in rows:
            raise UnexplainedError(f"{path}: no row for {teacher}")
        row = rows[teacher]
        share = float(row["unexplained"])
        # A teacher with no unexplained move at all has a degenerate interval.
        low = float(row["unexplained_ci_low"] or share)
        high = float(row["unexplained_ci_high"] or share)
        out[teacher] = {"share": share, "low": low, "high": high}
    return out


def key_of(record: dict[str, Any]) -> InstanceKey:
    grid = record["env_grid_search"]
    return (grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))


def load_records(eval_dir: Path, teacher: str, eval_set: str) -> list[dict[str, Any]]:
    """Per-instance records of ``student-<teacher>`` on one evaluation set."""
    path = eval_dir / f"eval_student-{teacher}" / f"{eval_set}.json"
    if not path.is_file():
        raise UnexplainedError(f"evaluation not found: {path}")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        raise UnexplainedError(f"{path}: no records")
    return records


def csr_by_map(records: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    """CSR of every instance, grouped by map. Raises on a record without CSR."""
    by_map: dict[str, list[float]] = {}
    for record in records:
        value = record["metrics"].get("CSR")
        if value is None:
            raise UnexplainedError(f"{key_of(record)}: record has no CSR")
        by_map.setdefault(record["env_grid_search"]["map_name"], []).append(float(value))
    return by_map


def check_same_instances(records: dict[str, Sequence[dict[str, Any]]], eval_set: str) -> None:
    """Every student must have run exactly the same instances, once each."""
    reference: set[InstanceKey] | None = None
    for teacher, recs in records.items():
        keys = [key_of(r) for r in recs]
        if len(keys) != len(set(keys)):
            raise UnexplainedError(f"{eval_set}: student-{teacher} repeats an instance")
        if reference is None:
            reference = set(keys)
        elif set(keys) != reference:
            raise UnexplainedError(
                f"{eval_set}: student-{teacher} ran different instances from the others")


def mean_success(
    per_set: Sequence[dict[str, list[float]]], iterations: int, seed: int,
) -> tuple[float, tuple[float, float] | None]:
    """Mean CSR over sets (equal weight), with a 95% map-bootstrap interval.

    Each set is resampled over its own maps; the interval is None when any set
    has fewer than two maps.
    """
    if not per_set:
        raise UnexplainedError("no evaluation sets")
    estimate = float(np.mean([
        np.mean([v for values in by_map.values() for v in values]) for by_map in per_set
    ]))
    if any(len(by_map) < 2 for by_map in per_set):
        return estimate, None
    rng = np.random.default_rng(seed)
    tables = []
    for by_map in per_set:
        maps = sorted(by_map)
        sums = np.array([sum(by_map[m]) for m in maps])
        counts = np.array([len(by_map[m]) for m in maps])
        draws = rng.integers(0, len(maps), size=(iterations, len(maps)))
        tables.append(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))
    means = np.sort(np.mean(tables, axis=0))
    return estimate, (float(means[int(0.025 * len(means))]),
                      float(means[min(len(means) - 1, int(0.975 * len(means)))]))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation, ties given their average rank."""
    def ranks(values: Sequence[float]) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="stable")
        out = np.empty(len(values))
        out[order] = np.arange(len(values), dtype=float)
        for value in np.unique(values):
            tied = values == value
            out[tied] = out[tied].mean()
        return out

    if len(x) != len(y) or len(x) < 2:
        raise UnexplainedError("spearman needs two equal-length lists of at least 2")
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        raise UnexplainedError("spearman is undefined when one variable is constant")
    return float(np.corrcoef(rx, ry)[0, 1])


def make_figure(points: list[dict[str, Any]], eval_sets: Sequence[str], path: Path) -> None:
    """Scatter, one labelled point per teacher, 95% intervals on both axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    for point in points:
        x, y = point["unexplained"] * 100, point["csr"]
        x_err = [[x - point["unexplained_ci_low"] * 100],
                 [point["unexplained_ci_high"] * 100 - x]]
        y_err = ([[y - point["csr_ci_low"]], [point["csr_ci_high"] - y]]
                 if point["csr_ci_low"] is not None else None)
        axis.errorbar(x, y, xerr=x_err, yerr=y_err, fmt="o", capsize=4,
                      color="#4c72b0", ecolor="#4c72b0", alpha=0.9)
        axis.annotate(point["teacher"], (x, y), textcoords="offset points",
                      xytext=(8, 6), fontsize=10)
    axis.set_xlabel("teacher's unexplained moves (% of lessons)")
    axis.set_ylabel(f"student CSR, mean of {' and '.join(eval_sets)}")
    axis.set_title("Unexplained teacher moves vs student success\n"
                   "(95% CI, bootstrap over maps; one training seed per student)",
                   fontsize=10)
    axis.set_ylim(bottom=0)
    axis.set_xlim(left=-0.05)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)

    teachers, eval_sets = config["teachers"], config["eval_sets"]
    unexplained_path = resolve(config["unexplained_csv"])
    eval_dir = resolve(config["eval_dir"])
    unexplained = load_unexplained(unexplained_path, teachers)

    per_teacher: dict[str, list[dict[str, list[float]]]] = {t: [] for t in teachers}
    per_set_csr: dict[str, dict[str, float]] = {t: {} for t in teachers}
    for eval_set in eval_sets:
        records = {t: load_records(eval_dir, t, eval_set) for t in teachers}
        check_same_instances(records, eval_set)
        for teacher, recs in records.items():
            by_map = csr_by_map(recs)
            per_teacher[teacher].append(by_map)
            per_set_csr[teacher][eval_set] = float(
                np.mean([v for values in by_map.values() for v in values]))

    points: list[dict[str, Any]] = []
    for teacher in teachers:
        csr, ci = mean_success(per_teacher[teacher], config["bootstrap_iterations"],
                               config["seed"])
        points.append({
            "teacher": teacher,
            "unexplained": unexplained[teacher]["share"],
            "unexplained_ci_low": unexplained[teacher]["low"],
            "unexplained_ci_high": unexplained[teacher]["high"],
            "csr": csr,
            "csr_ci_low": ci[0] if ci else None,
            "csr_ci_high": ci[1] if ci else None,
            **{f"csr_{s}": per_set_csr[teacher][s] for s in eval_sets},
        })
    rho = spearman([p["unexplained"] for p in points], [p["csr"] for p in points])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = resolve(config["out_dir"]) / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "points.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    make_figure(points, eval_sets, out_dir / "unexplained_vs_student.png")
    write_run_metadata(
        out_dir, provenance=collect(REPO_ROOT),
        config=config,
        seeds={"bootstrap_seed": config["seed"]},
        metrics={"points": points, "spearman_unexplained_vs_csr": rho,
                 "n_points": len(points)},
        extra={"unexplained_csv": str(unexplained_path), "eval_dir": str(eval_dir)},
    )

    header = (f"{'teacher':<12}{'unexplained':>12}{'student CSR':>13}{'95% CI':>18}"
              + "".join(f"{s:>12}" for s in eval_sets))
    print(header)
    print("-" * len(header))
    for p in sorted(points, key=lambda p: p["unexplained"]):
        ci = ("-" if p["csr_ci_low"] is None
              else f"[{p['csr_ci_low']:.3f}, {p['csr_ci_high']:.3f}]")
        print(f"{p['teacher']:<12}{p['unexplained'] * 100:>11.3f}%{p['csr']:>13.3f}"
              f"{ci:>18}" + "".join(f"{p[f'csr_{s}']:>12.3f}" for s in eval_sets))
    print(f"\nSpearman rank correlation, unexplained vs CSR: {rho:+.3f} "
          f"(n = {len(points)} teachers; one training seed each)")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
