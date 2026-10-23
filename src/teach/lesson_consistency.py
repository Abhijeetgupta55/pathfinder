"""Check offline lessons against what the model actually sees at inference.

The dataset is encoded by ``tokenizer/encoder.cpp`` (offline, from logged
actions) while the model is fed by ``gpt/observation_generator.cpp`` (online,
from live positions). They are different implementations of the same 256-token
format. If they disagree, the student is trained on observations it will never
encounter, and every downstream number is measuring the wrong thing -- quietly,
because nothing crashes.

So: replay solved episodes, ask the *inference* encoder what each robot sees at
each step, and compare token for token against the offline lessons.

    python src/teach/lesson_consistency.py --results runs/stage2/full_LaCAM/LaCAM.json \
        --puzzle-set runs/stage2/full --episodes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class ConsistencyError(RuntimeError):
    """Raised when the comparison cannot be made at all."""


def offline_lessons_for(
    record: dict[str, Any], maps: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """Offline tokens for one instance, in (robot, timestep) order."""
    from teach.generate_observations_patched import ObservationGenerator
    from tokenizer.parameters import InputParameters

    generator = ObservationGenerator(maps, [record], InputParameters())
    tokens, actions = generator.generate_observations(0, 1)
    return np.asarray(tokens, dtype=np.int8), np.asarray(actions, dtype=np.int8)


def padded_obstacles(
    grid_text: str, num_agents: int, seed: int, environment: dict[str, Any]
) -> list[list[int]]:
    """The obstacle grid exactly as pogema hands it to the inference encoder.

    Not reconstructed by hand: pogema's artificial border is a wall *ring* at
    depth ``obs_radius - 1`` with free cells outside it, not a solid block of
    obstacles. Building it as solid changes cost2go near the edges and makes the
    encoders disagree for a reason that has nothing to do with the encoders.
    """
    from pogema import pogema_v0
    from pogema_toolbox.create_env import Environment

    env_cfg = Environment(
        map=grid_text, num_agents=num_agents, seed=seed, with_animation=False,
        **{k: environment[k] for k in
           ("on_target", "collision_system", "observation_type",
            "obs_radius", "max_episode_steps")},
    )
    env = pogema_v0(env_cfg)
    env.reset()
    return np.asarray(env.get_obstacles()).astype(int).tolist()


def inference_lessons_for(
    record: dict[str, Any], grid_text: str, obs_radius: int,
    obstacles: list[list[int]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Tokens the inference encoder produces while replaying the same episode.

    Returns:
        ``(tokens, index)`` where ``index[i]`` is the ``(robot, timestep)`` the
        i-th row belongs to, in offline order (robot-major).
    """
    import cppimport.import_hook  # noqa: F401  (registers the .cpp importer)
    from gpt.observation_generator import InputParameters as CppParams
    from gpt.observation_generator import ObservationGenerator as CppGenerator

    from teach.teacher_metrics import paths_from_actions

    metrics = record["metrics"]
    starts = [tuple(int(v) for v in p) for p in metrics["init_positions"]]
    actions_per_robot = metrics["made_actions"]
    paths = paths_from_actions(starts, actions_per_robot)
    num_robots = len(paths)
    horizon = len(paths[0])

    if obstacles is None:
        raise ConsistencyError("inference replay needs pogema's own obstacle grid")
    padded = np.asarray(obstacles, dtype=int)

    goals = [tuple(p[-1]) for p in paths]

    params = CppParams(20, 13, 5, 256, obs_radius, 5, 64, False)
    generator = CppGenerator(padded.tolist(), params)
    generator.create_agents([list(s) for s in starts], [list(g) for g in goals])

    per_step: list[np.ndarray] = []
    last_actions = [-1] * num_robots
    for time in range(horizon):
        positions = [list(paths[r][time]) for r in range(num_robots)]
        generator.update_agents(positions, [list(g) for g in goals], last_actions)
        per_step.append(np.asarray(generator.generate_observations(), dtype=np.int8))
        last_actions = [
            int(actions_per_robot[r][time]) if time < len(actions_per_robot[r]) else 0
            for r in range(num_robots)
        ]

    ordered: list[np.ndarray] = []
    index: list[tuple[int, int]] = []
    for robot in range(num_robots):
        for time in range(horizon):
            ordered.append(per_step[time][robot])
            index.append((robot, time))
    return np.asarray(ordered, dtype=np.int8), index


def _worker(mode: str, payload_path: Path, out_path: Path) -> None:
    """Encode one instance with one encoder and save the tokens.

    Run as a subprocess because ``tokenizer.encoder`` and
    ``gpt.observation_generator`` both register a pybind11 type called
    ``InputParameters``; importing the second into a process that already holds
    the first raises "generic_type: type is already registered". They are two
    independent C++ extensions that happen to share a name, so the only way to
    exercise both is one per process.
    """
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    record, maps, obs_radius = payload["record"], payload["maps"], payload["obs_radius"]
    if mode == "offline":
        tokens, _ = offline_lessons_for(record, maps)
    else:
        tokens, _ = inference_lessons_for(
            record, maps[record["env_grid_search"]["map_name"]], obs_radius,
            obstacles=payload["obstacles"],
        )
    np.save(out_path, tokens)


def _encode_in_subprocess(
    mode: str, record: dict[str, Any], maps: dict[str, str], obs_radius: int,
    obstacles: list[list[int]],
) -> np.ndarray:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"consist_{mode}_") as workdir:
        work = Path(workdir)
        payload = work / "payload.json"
        out = work / "tokens.npy"
        name = record["env_grid_search"]["map_name"]
        payload.write_text(
            json.dumps({"record": record, "maps": {name: maps[name]},
                        "obs_radius": obs_radius, "obstacles": obstacles}),
            encoding="utf-8",
        )
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()),
             "--worker-mode", mode, "--worker-payload", str(payload),
             "--worker-out", str(out)],
            capture_output=True, text=True, check=False,
            cwd=str(_repo_root() / "third_party" / "MAPF-GPT"),
            env={**__import__("os").environ,
                 "PYTHONPATH": str(_repo_root() / "src")},
        )
        if not out.is_file():
            raise ConsistencyError(
                f"{mode} encoder failed:\n{completed.stderr[-2000:]}"
            )
        return np.load(out)


def compare_instance(
    record: dict[str, Any], maps: dict[str, str], obs_radius: int,
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Match rate and mismatch profile for one instance."""
    grid_search = record["env_grid_search"]
    obstacles = padded_obstacles(
        maps[grid_search["map_name"]], int(grid_search["num_agents"]),
        int(grid_search["seed"]), environment,
    )
    offline = _encode_in_subprocess("offline", record, maps, obs_radius, obstacles)
    online = _encode_in_subprocess("inference", record, maps, obs_radius, obstacles)
    num_robots = len(record["metrics"]["made_actions"])
    horizon = len(record["metrics"]["made_actions"][0]) + 1
    index = [(r, t) for r in range(num_robots) for t in range(horizon)]

    compared = min(len(offline), len(online))
    if compared == 0:
        raise ConsistencyError("no lessons to compare")

    equal = np.all(offline[:compared] == online[:compared], axis=1)
    mismatch_positions: Counter[int] = Counter()
    for row in np.nonzero(~equal)[0]:
        differing = np.nonzero(offline[row] != online[row])[0]
        for pos in differing:
            mismatch_positions[int(pos)] += 1

    return {
        "instance": record["env_grid_search"],
        "offline_rows": int(len(offline)),
        "online_rows": int(len(online)),
        "compared": int(compared),
        "matching": int(equal.sum()),
        "match_rate": float(equal.mean()),
        "mismatch_token_positions": dict(mismatch_positions.most_common(10)),
        "first_mismatch": (
            {"row": int(np.nonzero(~equal)[0][0]),
             "robot_timestep": list(index[int(np.nonzero(~equal)[0][0])])}
            if not equal.all() else None
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--puzzle-set", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--out", type=Path, default=None)
    # Internal: this script re-invokes itself once per encoder, see _worker.
    parser.add_argument("--worker-mode", choices=["offline", "inference"], default=None)
    parser.add_argument("--worker-payload", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # The worker invocation supplies none of the normal required arguments.
    if argv is None and "--worker-mode" in sys.argv:
        known, _ = parser.parse_known_args()
        _worker(known.worker_mode, known.worker_payload, known.worker_out)
        return 0

    args = parser.parse_args(argv)

    records = json.loads(args.results.read_text(encoding="utf-8"))
    maps = yaml.safe_load((args.puzzle_set / "maps.yaml").read_text(encoding="utf-8"))
    instance_files = sorted(args.puzzle_set.glob("instances*.yaml"))
    env = yaml.safe_load(instance_files[0].read_text(encoding="utf-8"))["environment"]
    obs_radius = int(env["obs_radius"])

    solved = [r for r in records if float(r["metrics"].get("CSR", 0)) == 1.0]
    if not solved:
        raise ConsistencyError("no solved episodes in results")
    chosen = solved[: args.episodes]

    reports = []
    for record in chosen:
        reports.append(compare_instance(record, maps, obs_radius, env))

    compared = sum(r["compared"] for r in reports)
    matching = sum(r["matching"] for r in reports)
    overall = matching / compared if compared else 0.0

    print(f"{'instance':<46}{'compared':>10}{'match':>10}{'rate':>9}")
    print("-" * 75)
    for report in reports:
        grid = report["instance"]
        label = f"{grid['map_name']}/{grid['num_agents']}a/seed{grid['seed']}"
        print(f"{label:<46}{report['compared']:>10}{report['matching']:>10}"
              f"{report['match_rate']:>9.4f}")
    print("-" * 75)
    print(f"{'OVERALL':<46}{compared:>10}{matching:>10}{overall:>9.4f}")

    failures = [r for r in reports if r["match_rate"] < 1.0]
    if failures:
        print()
        print("mismatch profile (token positions that differ most often):")
        combined: Counter[int] = Counter()
        for report in failures:
            combined.update(report["mismatch_token_positions"])
        for position, count in combined.most_common(10):
            print(f"  token {position:>3}: {count} rows")
        print(f"  first mismatch: {failures[0]['first_mismatch']}")

    payload = {
        "episodes": len(reports), "compared": compared, "matching": matching,
        "match_rate": overall, "threshold": args.threshold, "reports": reports,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        print(f"\nwrote {args.out}")

    passed = overall >= args.threshold
    print(f"\nGATE: match rate {overall:.4f} "
          f"{'>=' if passed else '<'} {args.threshold} -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
