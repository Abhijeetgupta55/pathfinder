"""Run one teacher over a puzzle set and record everything needed to judge it.

    python src/teach/run_teacher.py --teacher LaCAM \
        --puzzle-set runs/phase1/pilot --out runs/stage1/lacam

Resumable: results already present in the output directory are kept, and only
the maps with missing instances are re-run. Re-running is at map granularity,
which is also the unit of independence (see CLAUDE.md), so a resumed run and a
fresh one produce the same set of records.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_paths() -> Path:
    root = _repo_root()
    for path in (root / "src", root / "third_party" / "MAPF-GPT"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return root


REPO_ROOT = _ensure_paths()

from teach.provenance import collect, write_run_metadata  # noqa: E402
from teach.teacher_base import run_episode_recording_plan  # noqa: E402
from teach.teachers import TEACHERS  # noqa: E402

RUN_FUNC_NAME = "teacher_with_plan"


class RunnerError(RuntimeError):
    """Raised when a teacher run cannot proceed."""


def instance_key(record: dict[str, Any]) -> tuple[str, int, int]:
    grid = record["env_grid_search"]
    return (grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))


def load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunnerError(
            f"{path} exists but is not valid JSON ({exc}); move it aside to restart"
        ) from None


def maps_still_needed(
    evaluation_config: dict[str, Any], done: set[tuple[str, int, int]]
) -> list[str]:
    """Maps with at least one instance missing."""
    env = evaluation_config["environment"]
    all_maps = env["map_name"]["grid_search"]
    agent_counts = env["num_agents"]["grid_search"]
    seeds = env["seed"]["grid_search"]
    needed = []
    for map_name in all_maps:
        for agents in agent_counts:
            for seed in seeds:
                if (map_name, int(agents), int(seed)) not in done:
                    needed.append(map_name)
                    break
            else:
                continue
            break
    return needed


def _required_for(teacher: str) -> tuple[str, ...]:
    """Which pinned dependencies a given teacher actually uses."""
    if teacher in ("LaCAM", "LaCAM-fast"):
        return ("MAPF-GPT",)
    if teacher == "EECBS":
        return ("MAPF-GPT", "EECBS")
    if teacher == "PIBT":
        return ("MAPF-GPT", "pypibt")
    return ("MAPF-GPT",)


def audit(
    records: list[dict[str, Any]],
    maps: dict[str, str],
    evaluation_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute costs ourselves and run the gate checks.

    Three things must hold on every instance the teacher says it solved:
    the plan checker found nothing, the moves pogema executed are the moves we
    planned, and pogema agrees the instance was solved (CSR == 1). The second is
    the one that catches a plan that is quietly wrong: pogema's soft collision
    system turns a refused move into a wait in place, so a conflicting plan does
    not crash, it just silently becomes something else.
    """
    from teach.instances import instantiate
    from teach.teacher_metrics import (
        EpisodeCosts,
        lower_bound_sum_of_costs,
        makespan,
        paths_from_actions,
        sum_of_costs,
    )

    env = evaluation_config["environment"]
    obs_radius = int(env["obs_radius"])
    env_settings = {
        "on_target": env["on_target"],
        "collision_system": env["collision_system"],
        "observation_type": env["observation_type"],
        "obs_radius": obs_radius,
        "max_episode_steps": int(env["max_episode_steps"]),
    }
    layout_cache: dict[tuple[str, int, int], Any] = {}

    violations: list[str] = []
    mismatched: list[str] = []
    unsolved_but_csr: list[str] = []
    rows: list[dict[str, Any]] = []

    for record in records:
        key = instance_key(record)
        name = f"{key[0]}/{key[1]}a/seed{key[2]}"
        metrics = record["metrics"]

        if metrics.get("plan_violations"):
            violations.append(f"{name}: {metrics['plan_violations'][:2]}")

        solved = bool(metrics.get("solved_by_teacher"))
        csr = float(metrics.get("CSR", 0.0))

        planned = metrics.get("planned_actions") or []
        logged = metrics.get("made_actions") or []
        if solved:
            trimmed_planned = [
                list(p[: len(l)]) + [0] * max(0, len(l) - len(p))
                for p, l in zip(planned, logged)
            ]
            if trimmed_planned != [list(l) for l in logged]:
                first = next(
                    (i for i, (p, l) in enumerate(zip(trimmed_planned, logged))
                     if list(p) != list(l)), None
                )
                mismatched.append(f"{name}: first differing robot {first}")
            if csr != 1.0:
                unsolved_but_csr.append(f"{name}: CSR={csr}")

        # Our own costs, from the executed paths against the instance's real
        # goals. Taking goals from where a robot ended would be wrong for any
        # episode that did not finish -- a jammed robot's "goal" would become
        # wherever it got stuck, flattering both its cost and its lower bound.
        init = metrics.get("init_positions")
        costs = None
        if init and logged:
            padded_starts = [tuple(int(v) for v in p) for p in init]
            paths = paths_from_actions(padded_starts, logged)

            grid_rows = maps[key[0]].split()
            height, width = len(grid_rows), len(grid_rows[0])
            free = np.zeros((height + 2 * obs_radius, width + 2 * obs_radius), dtype=bool)
            for r, row in enumerate(grid_rows):
                for c, char in enumerate(row):
                    free[r + obs_radius, c + obs_radius] = char == "."

            if key not in layout_cache:
                layout_cache[key] = instantiate(
                    maps[key[0]], key[1], key[2], env_settings
                )
            layout = layout_cache[key]
            goals = [(int(r) + obs_radius, int(c) + obs_radius) for r, c in layout.goals]
            rebuilt_starts = [
                (int(r) + obs_radius, int(c) + obs_radius) for r, c in layout.starts
            ]
            if rebuilt_starts != padded_starts:
                raise RunnerError(
                    f"{name}: rebuilding the instance gave different start positions "
                    "than the run logged; the puzzle set and the results disagree"
                )

            try:
                bound = lower_bound_sum_of_costs(free, padded_starts, goals)
            except ValueError:
                bound = 0
            costs = EpisodeCosts(
                solved=solved,
                sum_of_costs=sum_of_costs(paths, goals),
                makespan=makespan(paths, goals),
                lower_bound=bound,
            )

        rows.append({
            "map_name": key[0],
            "num_agents": key[1],
            "seed": key[2],
            "solved": solved,
            "csr": csr,
            "isr": float(metrics.get("ISR", 0.0)),
            "soc": costs.sum_of_costs if costs else None,
            "makespan": costs.makespan if costs else None,
            "lower_bound": costs.lower_bound if costs else None,
            "ratio": costs.ratio if costs else None,
            "solve_seconds": metrics.get("solve_seconds"),
            "runtime": metrics.get("runtime"),
        })

    checks = {
        "plan_violations": violations,
        "planned_vs_logged_mismatches": mismatched,
        "solved_but_csr_not_1": unsolved_but_csr,
        "all_passed": not (violations or mismatched or unsolved_but_csr),
    }
    return checks, summarise_rows(rows, maps)


def summarise_rows(
    rows: list[dict[str, Any]], maps: dict[str, str]
) -> dict[str, Any]:
    """Aggregate by map kind x robot count."""
    def kind_of(map_name: str) -> str:
        return "maze" if "maze" in map_name else "random"

    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(kind_of(row["map_name"]), row["num_agents"])].append(row)

    def mean(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return sum(present) / len(present) if present else None

    table = {}
    for (kind, agents), group in sorted(groups.items()):
        solved = [r for r in group if r["solved"]]
        table[f"{kind}/{agents}"] = {
            "n": len(group),
            "solved_pct": 100.0 * len(solved) / len(group) if group else 0.0,
            "soc": mean([r["soc"] for r in solved]),
            "lower_bound": mean([r["lower_bound"] for r in solved]),
            "ratio": mean([r["ratio"] for r in solved]),
            "makespan": mean([r["makespan"] for r in solved]),
            "seconds_per_puzzle": mean([r["solve_seconds"] for r in group]),
        }

    all_solved = [r for r in rows if r["solved"]]
    table["all"] = {
        "n": len(rows),
        "solved_pct": 100.0 * len(all_solved) / len(rows) if rows else 0.0,
        "soc": mean([r["soc"] for r in all_solved]),
        "lower_bound": mean([r["lower_bound"] for r in all_solved]),
        "ratio": mean([r["ratio"] for r in all_solved]),
        "makespan": mean([r["makespan"] for r in all_solved]),
        "seconds_per_puzzle": mean([r["solve_seconds"] for r in rows]),
    }
    return {"by_kind_and_agents": table, "rows": rows}


def format_summary(teacher: str, summary: dict[str, Any]) -> str:
    table = summary["by_kind_and_agents"]
    header = (f"{teacher:<16}{'n':>5}{'solved%':>9}{'SoC':>10}{'bound':>9}"
              f"{'SoC/bound':>11}{'makespan':>10}{'s/puzzle':>10}")
    lines = [header, "-" * len(header)]

    def cell(value: Any, width: int, digits: int) -> str:
        if value is None:
            return f"{'-':>{width}}"
        return f"{value:>{width}.{digits}f}"

    for key, row in table.items():
        if key == "all":
            lines.append("-" * len(header))
        lines.append(
            f"{key:<16}{row['n']:>5}{cell(row['solved_pct'], 9, 1)}"
            f"{cell(row['soc'], 10, 1)}{cell(row['lower_bound'], 9, 1)}"
            f"{cell(row['ratio'], 11, 3)}{cell(row['makespan'], 10, 1)}"
            f"{cell(row['seconds_per_puzzle'], 10, 3)}"
        )
    return "\n".join(lines)


def format_checks(checks: dict[str, Any]) -> str:
    lines = ["GATE"]
    for label, key in (
        ("plan checker violations", "plan_violations"),
        ("planned != logged", "planned_vs_logged_mismatches"),
        ("solved but CSR != 1", "solved_but_csr_not_1"),
    ):
        items = checks[key]
        status = "PASS" if not items else f"FAIL ({len(items)})"
        lines.append(f"  {label:<28} {status}")
        for item in items[:5]:
            lines.append(f"      {item}")
    lines.append(f"  {'overall':<28} {'PASS' if checks['all_passed'] else 'FAIL'}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, choices=sorted(TEACHERS))
    parser.add_argument("--puzzle-set", required=True, type=Path,
                        help="directory holding maps.yaml and instances.yaml")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--teacher-config", type=Path, default=None,
                        help="YAML of teacher settings; defaults to configs/teachers/<name>.yaml")
    parser.add_argument("--num-process", type=int, default=None)
    parser.add_argument("--parallel-backend", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.evaluator import evaluation
    from pogema_toolbox.registry import ToolboxRegistry

    from create_env import create_logging_env

    teacher_cls, teacher_cfg_cls = TEACHERS[args.teacher]

    puzzle_set = args.puzzle_set.resolve()
    maps_path = puzzle_set / "maps.yaml"
    if not maps_path.is_file():
        raise RunnerError(f"puzzle set is missing {maps_path}")
    maps = yaml.safe_load(maps_path.read_text(encoding="utf-8"))

    # A set whose robot counts have distinct seeds ships one config per count,
    # because the toolbox's grid_search is a cross product.
    instance_paths = sorted(puzzle_set.glob("instances_*.yaml"))
    if not instance_paths:
        single = puzzle_set / "instances.yaml"
        if not single.is_file():
            raise RunnerError(
                f"puzzle set has no instances.yaml or instances_*.yaml in {puzzle_set}"
            )
        instance_paths = [single]
    configs = [
        yaml.safe_load(p.read_text(encoding="utf-8")) for p in instance_paths
    ]
    evaluation_config = configs[0]

    config_path = args.teacher_config or (
        REPO_ROOT / "configs" / "teachers" / f"{args.teacher}.yaml"
    )
    if not config_path.is_file():
        raise RunnerError(f"teacher config not found: {config_path}")
    teacher_settings = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if args.num_process is not None:
        teacher_settings["num_process"] = args.num_process
    if args.parallel_backend is not None:
        teacher_settings["parallel_backend"] = args.parallel_backend
    teacher_settings.setdefault("name", args.teacher)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{args.teacher}.json"

    existing = load_existing(results_path)
    done = {instance_key(r) for r in existing}

    def count_of(cfg: dict[str, Any]) -> int:
        env_cfg = cfg["environment"]
        return (len(env_cfg["map_name"]["grid_search"])
                * len(env_cfg["num_agents"]["grid_search"])
                * len(env_cfg["seed"]["grid_search"]))

    total = sum(count_of(cfg) for cfg in configs)
    plans = [(cfg, maps_still_needed(cfg, done)) for cfg in configs]
    remaining_maps = sum(len(needed) for _, needed in plans)
    print(f"{args.teacher}: {len(done)}/{total} instances already done across "
          f"{len(configs)} instance config(s); {remaining_maps} map-blocks still to run")

    records = list(existing)
    elapsed = 0.0

    if remaining_maps == 0:
        print("nothing to do")
    else:
        ToolboxRegistry.register_env("Environment", create_logging_env, Environment)
        ToolboxRegistry.register_algorithm(args.teacher, teacher_cls, teacher_cfg_cls)
        ToolboxRegistry.register_run_func(RUN_FUNC_NAME, run_episode_recording_plan)
        ToolboxRegistry.register_maps(maps)
        teacher_settings["run_episode_func"] = RUN_FUNC_NAME

        for cfg, needed in plans:
            if not needed:
                continue
            run_config = json.loads(json.dumps(cfg))
            run_config["environment"]["map_name"]["grid_search"] = needed
            run_config["algorithms"] = {args.teacher: teacher_settings}

            started = time.monotonic()
            fresh = evaluation(run_config, eval_dir=None)
            elapsed += time.monotonic() - started

            # Drop only the instances this block actually redid, so blocks for
            # other robot counts survive untouched.
            redone = {
                (m, int(a), int(s))
                for m in needed
                for a in cfg["environment"]["num_agents"]["grid_search"]
                for s in cfg["environment"]["seed"]["grid_search"]
            }
            records = [r for r in records if instance_key(r) not in redone]
            records.extend(fresh)

        records.sort(key=instance_key)
        results_path.write_text(json.dumps(records), encoding="utf-8", newline="\n")

    checks, summary = audit(records, maps, evaluation_config)

    provenance = collect(
        REPO_ROOT,
        required_third_party=_required_for(args.teacher),
    )
    write_run_metadata(
        out_dir,
        provenance=provenance,
        config={"instance_configs": configs},
        seeds={
            "seeds_by_robot_count": {
                str(cfg["environment"]["num_agents"]["grid_search"]):
                    cfg["environment"]["seed"]["grid_search"]
                for cfg in configs
            },
            "teacher_settings": teacher_settings,
        },
        metrics={"checks": checks, "summary": summary},
        extra={
            "teacher": args.teacher,
            "puzzle_set": str(puzzle_set),
            "wall_clock_sec": elapsed,
            "instances": len(records),
            "device": "cpu",
        },
    )

    print()
    print(format_summary(args.teacher, summary))
    print()
    print(format_checks(checks))
    print()
    print(f"wrote {out_dir}")
    return 0 if checks["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
