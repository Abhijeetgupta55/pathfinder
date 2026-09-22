"""CLI entry point: ``python -m mapf.run --config configs/phase1_astar.yaml``.

One invocation runs one episode and writes a timestamped run directory
containing the resolved config, the trace, and the metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from mapf.config import ExperimentConfig, load_config
from mapf.gitinfo import collect_git_info
from mapf.paths import PROJECT_ROOT
from mapf.runner import EpisodeResult, run_episode
from mapf.trace.writer import write_trace


def make_run_dir(base: Path, name: str, timestamp: datetime) -> Path:
    """Create and return ``base/<utc timestamp>_<name>``."""
    stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
    run_dir = base / f"{stamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_run(cfg: ExperimentConfig, result: EpisodeResult, run_dir: Path) -> None:
    """Write config, trace and metrics into ``run_dir``."""
    with (run_dir / "config.yaml").open("w", encoding="utf-8", newline="") as handle:
        yaml.safe_dump(cfg.as_dict(), handle, sort_keys=False)

    write_trace(result.trace, run_dir / "trace.json")

    payload = {"meta": result.trace["meta"], "metrics": result.metrics}
    with (run_dir / "metrics.json").open("w", encoding="utf-8", newline="") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def format_metrics(metrics: dict) -> str:
    """Render metrics as aligned ``key: value`` lines for the console."""
    width = max(len(key) for key in metrics)
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            rendered = f"{value:.6g}"
        else:
            rendered = str(value)
        lines.append(f"  {key.ljust(width)}  {rendered}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mapf.run",
        description="Run one MAPF episode and write its trace and metrics.",
    )
    parser.add_argument(
        "--config", required=True, type=Path, help="path to a YAML experiment config"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="override the output directory from the config",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="suppress per-step progress output"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cfg = load_config(args.config)
    root = PROJECT_ROOT
    git_info = collect_git_info(root)

    if git_info.dirty:
        print(
            "warning: working tree is dirty; this run is not reproducible from "
            f"commit {git_info.commit[:12]} alone",
            file=sys.stderr,
        )

    print(f"config   {args.config}")
    print(f"map      {cfg.env.map_name}  agents={cfg.env.num_agents}  seed={cfg.seed}")
    print(f"planner  {cfg.planner.name}  collisions={cfg.env.collision_system}")

    result = run_episode(cfg, git_info, verbose=not args.quiet)

    base = args.out if args.out is not None else root / cfg.output_dir
    run_dir = make_run_dir(base, cfg.name, datetime.now(timezone.utc))
    write_run(cfg, result, run_dir)

    print(f"\nmetrics ({cfg.name}):")
    print(format_metrics(result.metrics))
    print(f"\nwrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
