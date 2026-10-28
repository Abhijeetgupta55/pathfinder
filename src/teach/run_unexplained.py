"""Count unexplained teacher moves and write a table, a chart and provenance.

    python src/teach/run_unexplained.py --config configs/analysis/unexplained.yaml

Writes ``<out_dir>/<UTC timestamp>/``: unexplained.csv, unexplained.png,
metrics.json, config.json, provenance.json and pip_freeze.txt. See
:mod:`teach.unexplained` for the definition.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()

from teach.provenance import collect, write_run_metadata  # noqa: E402
from teach.run_teachability import load_raw  # noqa: E402
from teach.teachability_v2 import nearest_distance  # noqa: E402
from teach.unexplained import (  # noqa: E402
    Summary,
    UnexplainedError,
    classify_moves,
    kind_breakdown,
    summarise,
    unexplained_mask,
)

#: Every key the config must have, and its type.
CONFIG_KEYS: dict[str, type] = {
    "lessons_dir": str,
    "teachers": list,
    "near_threshold": int,
    "bootstrap_iterations": int,
    "seed": int,
    "out_dir": str,
}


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
    if not config["teachers"] or not all(isinstance(t, str) for t in config["teachers"]):
        raise UnexplainedError(f"{path}: teachers must be a non-empty list of names")
    if config["near_threshold"] < 0:
        raise UnexplainedError(f"{path}: near_threshold must be >= 0")
    if config["bootstrap_iterations"] < 1:
        raise UnexplainedError(f"{path}: bootstrap_iterations must be >= 1")
    return config


def resolve(path: str) -> Path:
    """Config paths are relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def make_figure(summaries: list[Summary], path: Path) -> None:
    """Left: unexplained share with 95% CI. Right: waits and detours, split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [s.teacher for s in summaries]
    x = np.arange(len(names))
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    shares = [s.shares["unexplained"] for s in summaries]
    errors = np.array([
        [share - ci[0], ci[1] - share] if (ci := s.intervals["unexplained"]) else [0, 0]
        for share, s in zip(shares, summaries)
    ]).T
    left.bar(x, shares, yerr=errors, capsize=4, color="#4c72b0")
    left.set_xticks(x, names)
    left.set_ylabel("share of all lessons")
    left.set_title("Unexplained moves (95% CI, bootstrap over maps)")
    left.grid(axis="y", alpha=0.3)

    width = 0.38
    for offset, kind, colour in ((-width / 2, "wait", "#dd8452"),
                                 (width / 2, "detour", "#55a868")):
        total = [s.shares[kind] for s in summaries]
        alone = [s.shares[f"unexplained_{kind}"] for s in summaries]
        right.bar(x + offset, total, width, color=colour, alpha=0.35,
                  label=f"{kind}, all")
        right.bar(x + offset, alone, width, color=colour,
                  label=f"{kind}, no robot nearby")
    right.set_xticks(x, names)
    right.set_ylabel("share of all lessons")
    right.set_title("Waits off goal and detours")
    right.legend(fontsize=8)
    right.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)

    lessons_dir = resolve(config["lessons_dir"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = resolve(config["out_dir"]) / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    summaries: list[Summary] = []
    breakdowns: dict[str, dict[str, int]] = {}
    for name in config["teachers"]:
        tokens, actions, maps, _ = load_raw(lessons_dir, name)
        kinds = classify_moves(tokens, actions)
        distances = nearest_distance(tokens)
        unexplained = unexplained_mask(kinds, distances, config["near_threshold"])
        alone = ~((distances >= 0) & (distances <= config["near_threshold"]))
        summaries.append(summarise(
            name, kinds, unexplained, alone, maps,
            config["bootstrap_iterations"], config["seed"],
        ))
        breakdowns[name] = kind_breakdown(kinds)
        print(f"{name}: {len(kinds)} lessons", flush=True)

    rows = [s.as_row() for s in summaries]
    with (out_dir / "unexplained.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    make_figure(summaries, out_dir / "unexplained.png")

    write_run_metadata(
        out_dir, provenance=collect(REPO_ROOT),
        config=config,
        seeds={"bootstrap_seed": config["seed"]},
        metrics={"teachers": rows, "move_kinds": breakdowns},
        extra={"lessons_dir": str(lessons_dir)},
    )

    header = (f"{'teacher':<12}{'lessons':>10}{'wait':>9}{'detour':>9}"
              f"{'unexpl.':>9}{'95% CI':>20}{'rate alone':>12}")
    print()
    print(header)
    print("-" * len(header))
    for s in summaries:
        ci = s.intervals["unexplained"]
        ci_text = "-" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        print(f"{s.teacher:<12}{s.lessons:>10}{s.shares['wait']:>9.4f}"
              f"{s.shares['detour']:>9.4f}{s.shares['unexplained']:>9.4f}"
              f"{ci_text:>20}{s.shares['unexplained_rate_alone']:>12.4f}")
    ranking = sorted(summaries, key=lambda s: s.shares["unexplained"], reverse=True)
    print("\nmost to fewest unexplained: " + " > ".join(s.teacher for s in ranking))
    print("prediction:                 EECBS > LaCAM > PIBT")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
