"""Phase 0 reference evaluation: run MAPF-GPT on its own validation maps.

This exists to prove the install is sound — LaCAM builds, the weights load, the
toolbox evaluation loop works end to end — and to record a CSR/ISR baseline we
can point at later. It is not an attempt to reproduce the paper's numbers.

MAPF-GPT resolves paths relative to its own root, so this must be invoked with
the working directory set to ``third_party/MAPF-GPT`` and given absolute paths:

    cd third_party/MAPF-GPT
    python /abs/path/src/teach/run_reference_eval.py \
        --config /abs/path/configs/eval/reference_01_random.yaml \
        --out /abs/path/runs/phase0/reference_01_random
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


class ReferenceEvalError(RuntimeError):
    """Raised when the environment is not set up as this script requires."""


def _require_mapf_gpt_cwd() -> Path:
    """Assert the working directory is the MAPF-GPT root and put it on sys.path.

    MAPF-GPT's modules import each other by top-level name (``create_env``,
    ``gpt.inference``) and read ``lacam/liblacam.so`` and ``eval_configs/``
    relative to the process working directory, so this is not negotiable.
    """
    cwd = Path.cwd().resolve()
    expected = ["create_env.py", "example.py", "gpt", "lacam", "eval_configs"]
    missing = [name for name in expected if not (cwd / name).exists()]
    if missing:
        raise ReferenceEvalError(
            f"working directory {cwd} is not the MAPF-GPT root (missing {missing}); "
            "run this with cwd=third_party/MAPF-GPT"
        )
    sys.path.insert(0, str(cwd))
    return cwd


def _add_repo_src(repo_root: Path) -> None:
    src = repo_root / "src"
    if not src.is_dir():
        raise ReferenceEvalError(f"no src/ directory under {repo_root}")
    sys.path.insert(0, str(src))


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean CSR/ISR/SoC/makespan per agent count, plus overall.

    Uses the metrics pogema-toolbox recorded; Phase 2 computes SoC in our own
    code instead of trusting these.
    """
    by_agents: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_agents[record["env_grid_search"]["num_agents"]].append(record["metrics"])

    def mean(values: list[dict[str, Any]], key: str) -> float | None:
        present = [v[key] for v in values if key in v]
        return statistics.mean(present) if present else None

    per_agents = {}
    for agents in sorted(by_agents):
        metrics = by_agents[agents]
        per_agents[agents] = {
            "n": len(metrics),
            "CSR": mean(metrics, "CSR"),
            "ISR": mean(metrics, "ISR"),
            "SoC": mean(metrics, "SoC"),
            "makespan": mean(metrics, "makespan"),
            "runtime": mean(metrics, "runtime"),
        }

    all_metrics = [m for group in by_agents.values() for m in group]
    return {
        "per_num_agents": per_agents,
        "overall": {
            "n": len(all_metrics),
            "CSR": mean(all_metrics, "CSR"),
            "ISR": mean(all_metrics, "ISR"),
        },
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Render the summary as a fixed-width table."""
    header = (
        f"{'agents':>7} {'n':>5} {'CSR':>8} {'ISR':>8} {'SoC':>10} "
        f"{'makespan':>9} {'runtime_s':>10}"
    )
    lines = [header, "-" * len(header)]

    def cell(value: float | None, width: int, digits: int) -> str:
        return (f"{value:>{width}.{digits}f}" if value is not None
                else f"{'-':>{width}}")

    for agents, row in summary["per_num_agents"].items():
        lines.append(
            f"{agents:>7} {row['n']:>5} {cell(row['CSR'], 8, 4)} {cell(row['ISR'], 8, 4)} "
            f"{cell(row['SoC'], 10, 1)} {cell(row['makespan'], 9, 1)} "
            f"{cell(row['runtime'], 10, 2)}"
        )
    lines.append("-" * len(header))
    overall = summary["overall"]
    lines.append(
        f"{'ALL':>7} {overall['n']:>5} {cell(overall['CSR'], 8, 4)} "
        f"{cell(overall['ISR'], 8, 4)}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="absolute path to the evaluation YAML")
    parser.add_argument("--out", required=True, type=Path,
                        help="absolute path to the run directory to create")
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="project root (default: inferred from this file)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = (args.repo_root or Path(__file__).resolve().parents[2]).resolve()

    mapf_gpt_root = _require_mapf_gpt_cwd()
    _add_repo_src(repo_root)

    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.evaluator import evaluation
    from pogema_toolbox.registry import ToolboxRegistry

    from create_env import create_eval_env
    from gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig

    from teach.provenance import collect, write_run_metadata

    config_path = args.config.resolve()
    if not config_path.is_file():
        raise ReferenceEvalError(f"config not found: {config_path}")
    evaluation_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    ToolboxRegistry.register_env("Environment", create_eval_env, Environment)
    ToolboxRegistry.register_algorithm("MAPF-GPT", MAPFGPTInference, MAPFGPTInferenceConfig)

    registered = 0
    for maps_file in sorted((mapf_gpt_root / "eval_configs").rglob("maps.yaml")):
        ToolboxRegistry.register_maps(yaml.safe_load(maps_file.read_text(encoding="utf-8")))
        registered += 1
    if registered == 0:
        raise ReferenceEvalError(f"no maps.yaml found under {mapf_gpt_root / 'eval_configs'}")

    run_dir = args.out.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    evaluation(evaluation_config, eval_dir=run_dir)
    wall_clock = time.monotonic() - started

    result_files = sorted(run_dir.glob("*.json"))
    algo_keys = list(evaluation_config["algorithms"])
    records: list[dict[str, Any]] = []
    for key in algo_keys:
        path = run_dir / f"{key}.json"
        if not path.is_file():
            raise ReferenceEvalError(
                f"evaluation produced no results for '{key}' (expected {path}); "
                f"found {[p.name for p in result_files]}"
            )
        records.extend(json.loads(path.read_text(encoding="utf-8")))

    summary = summarise(records)

    provenance = collect(repo_root, required_third_party=("MAPF-GPT",))
    write_run_metadata(
        run_dir,
        provenance=provenance,
        config=evaluation_config,
        seeds={"environment_seed": evaluation_config["environment"].get("seed")},
        metrics=summary,
        extra={
            "config_path": str(config_path),
            "mapf_gpt_root": str(mapf_gpt_root),
            "wall_clock_sec": wall_clock,
            "num_instances": len(records),
            "algorithms": algo_keys,
        },
    )
    (run_dir / "config.yaml").write_text(
        config_path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )

    print()
    print(format_summary(summary))
    print()
    print(f"instances: {len(records)}   wall clock: {wall_clock:.1f}s")
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
