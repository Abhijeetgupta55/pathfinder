"""Build the shared puzzle set: maps.yaml plus a pogema-toolbox instance config.

    python src/teach/build_puzzle_set.py \
        --config configs/puzzles/pilot.yaml \
        --out runs/phase1/pilot

Writes ``maps.yaml`` (name -> map string), ``instances.yaml`` (the evaluation
config, with ``algorithms`` left for the Phase 2 runner to fill), ``summary.json``
and full provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_src_on_path() -> None:
    src = _repo_root() / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_ensure_src_on_path()

from teach.instances import (  # noqa: E402
    build_evaluation_config,
    check_map,
    summarise_counts,
)
from teach.provenance import collect, write_run_metadata  # noqa: E402
from teach.puzzles import (  # noqa: E402
    MapSpec,
    generate_maps,
    load_config,
    load_forbidden_hashes,
)


def format_counts(summary: dict[str, Any]) -> str:
    """Render the per-kind, per-robot-count table for the Gate 1 report."""
    table = summary["instances_per_kind_and_agents"]
    kinds = sorted(table)
    agent_counts = sorted({n for row in table.values() for n in row})

    header = f"{'map kind':<10} {'maps':>6}" + "".join(
        f"{str(n) + ' robots':>12}" for n in agent_counts
    ) + f"{'total':>9}"
    lines = [header, "-" * len(header)]
    for kind in kinds:
        row = table[kind]
        total = sum(row.values())
        lines.append(
            f"{kind:<10} {summary['maps_per_kind'][kind]:>6}"
            + "".join(f"{row[n]:>12}" for n in agent_counts)
            + f"{total:>9}"
        )
    lines.append("-" * len(header))
    totals = [sum(table[k][n] for k in kinds) for n in agent_counts]
    lines.append(
        f"{'all':<10} {summary['total_maps']:>6}"
        + "".join(f"{t:>12}" for t in totals)
        + f"{summary['total_instances']:>9}"
    )
    return "\n".join(lines)


def format_shapes(maps: list[MapSpec]) -> str:
    """Height x width counts per kind, to show both dimensions really vary."""
    lines = []
    for kind in sorted({m.kind for m in maps}):
        shapes: dict[tuple[int, int], int] = {}
        for m in maps:
            if m.kind == kind:
                shapes[(m.height, m.width)] = shapes.get((m.height, m.width), 0) + 1
        heights = sorted({h for h, _ in shapes})
        widths = sorted({w for _, w in shapes})
        lines.append(f"  {kind}: {len(shapes)} distinct shapes, "
                     f"heights {heights}, widths {widths}")
        lines.append("    " + ", ".join(
            f"{h}x{w}:{shapes[(h, w)]}" for h, w in sorted(shapes)
        ))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = _repo_root()

    config = load_config(args.config)
    eval_configs = repo_root / "third_party" / "MAPF-GPT" / "eval_configs"
    forbidden = load_forbidden_hashes(eval_configs)

    maps, rejected = generate_maps(
        config,
        forbidden_hashes=list(forbidden),
        validator=lambda spec: check_map(config, spec),
    )

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    maps_yaml = {m.name: m.grid for m in maps}
    (out_dir / "maps.yaml").write_text(
        yaml.safe_dump(maps_yaml, sort_keys=True, default_style="|"),
        encoding="utf-8", newline="\n",
    )

    # One instance config per robot count when they have distinct seeds, since
    # the toolbox's grid_search is a cross product and cannot pair them up.
    written_instance_files: list[str] = []
    if config.is_nested or len(config.num_agents) == 1:
        instances = build_evaluation_config(config, maps)
        (out_dir / "instances.yaml").write_text(
            yaml.safe_dump(instances, sort_keys=False), encoding="utf-8", newline="\n"
        )
        written_instance_files.append("instances.yaml")
    else:
        for num_agents in config.num_agents:
            instances = build_evaluation_config(config, maps, num_agents=num_agents)
            name = f"instances_{num_agents}.yaml"
            (out_dir / name).write_text(
                yaml.safe_dump(instances, sort_keys=False), encoding="utf-8", newline="\n"
            )
            written_instance_files.append(name)

    summary = summarise_counts(config, maps)
    summary["maps"] = [m.as_dict() for m in maps]
    summary["instance_files"] = written_instance_files
    summary["nested"] = config.is_nested
    summary["seeds_by_robot_count"] = {
        str(k): list(v) for k, v in config.seeds_by_robot_count.items()
    }
    summary["rejected_seeds"] = [
        {"seed": seed, "reason": reason} for seed, reason in rejected
    ]
    summary["forbidden_map_count"] = len(forbidden)

    provenance = collect(repo_root, required_third_party=("MAPF-GPT",))
    write_run_metadata(
        out_dir,
        provenance=provenance,
        config=json.loads(json.dumps(yaml.safe_load(
            args.config.read_text(encoding="utf-8")))),
        seeds={
            "map_seed_starts": {k: c.map_seed_start for k, c in config.kinds.items()},
            "seeds_by_robot_count": {
                str(k): list(v) for k, v in config.seeds_by_robot_count.items()
            },
        },
        metrics=summary,
        extra={"config_path": str(args.config.resolve()), "out_dir": str(out_dir)},
    )

    print(format_counts(summary))
    print()
    print("map shapes:")
    print(format_shapes(maps))
    print()
    print(f"rejected candidate seeds: {len(rejected)}")
    for seed, reason in rejected[:10]:
        print(f"  {seed}: {reason}")
    print()
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
