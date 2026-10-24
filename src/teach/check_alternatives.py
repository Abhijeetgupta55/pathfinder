"""Rule out two alternative explanations for the inverted student ranking.

The headline result -- the student of the worst teacher outperforming the
student of the best -- invites a mechanism. Before claiming one, two duller
explanations have to be excluded.

**Label alignment.** If a teacher's lessons were mislabelled, its student would
learn the wrong thing and the ranking would say nothing about teaching. For a
sample of lessons we rebuild where the robot actually was at t and t+1 and check
the label's move connects them. Anything but 100% invalidates that teacher's
data.

**Stochasticity.** MAPF-GPT samples its action rather than taking the argmax, so
a flatter policy explores more. If the PIBT student is simply higher-entropy, its
advantage could be exploration rather than better behaviour. Entropy is measured
both on each student's own held-out lessons and on a common pool of all three
teachers' held-out lessons, since a student's own validation set reflects its
teacher's label mix as well as its own confidence.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()

from teach.teacher_base import MOVES  # noqa: E402
from teach.teacher_metrics import paths_from_actions  # noqa: E402

WAIT_ON_GOAL = 5


# --------------------------------------------------------------------------
# check 2: label alignment
# --------------------------------------------------------------------------


def check_label_alignment(
    teacher: str, lessons_dir: Path, results: list[dict[str, Any]],
    sample: int = 1000, seed: int = 0,
) -> dict[str, Any]:
    """Does each label's move actually connect the robot's cells at t and t+1?"""
    raw = lessons_dir / teacher / "raw"
    payload = np.load(raw / "raw_lessons.npz")
    actions = payload["actions"]
    metadata = json.loads((raw / "raw_metadata.json").read_text(encoding="utf-8"))

    by_instance: dict[tuple[str, int, int], dict[str, Any]] = {}
    for record in results:
        grid = record["env_grid_search"]
        by_instance[(grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))] = record

    rng = random.Random(seed)
    indices = rng.sample(range(len(metadata)), min(sample, len(metadata)))

    checked = 0
    mismatches: list[dict[str, Any]] = []
    terminal = 0
    path_cache: dict[tuple[str, int, int], list[list[tuple[int, int]]]] = {}

    for index in indices:
        meta = metadata[index]
        key = (meta["map_name"], int(meta["num_agents"]), int(meta["seed"]))
        record = by_instance.get(key)
        if record is None:
            continue
        if key not in path_cache:
            starts = [tuple(int(v) for v in p) for p in record["metrics"]["init_positions"]]
            path_cache[key] = paths_from_actions(starts, record["metrics"]["made_actions"])
        path = path_cache[key][meta["robot"]]
        time = int(meta["timestep"])

        if time + 1 >= len(path):
            # The final lesson has no successor cell: the generator appends a
            # trailing 0 so the last cell has a label. Nothing to verify.
            terminal += 1
            continue

        label = int(actions[index])
        move = MOVES[0] if label == WAIT_ON_GOAL else MOVES[label]
        expected = (path[time][0] + move[0], path[time][1] + move[1])
        checked += 1
        if tuple(path[time + 1]) != expected:
            mismatches.append({
                "map_name": meta["map_name"], "robot": meta["robot"],
                "timestep": time, "label": label,
                "from": list(path[time]), "to": list(path[time + 1]),
                "expected": list(expected),
            })

    return {
        "teacher": teacher,
        "sampled": len(indices),
        "checked": checked,
        "terminal_skipped": terminal,
        "mismatches": len(mismatches),
        "alignment": 1.0 - (len(mismatches) / checked) if checked else None,
        "examples": mismatches[:5],
    }


# --------------------------------------------------------------------------
# check 1a: policy entropy
# --------------------------------------------------------------------------


def load_validation(lessons_dir: Path, teacher: str) -> np.ndarray:
    """Validation lessons for one teacher, straight from its .arrow shards."""
    import pyarrow as pa

    rows = []
    for path in sorted((lessons_dir / teacher / "validation").glob("*.arrow")):
        with pa.memory_map(str(path)) as source:
            table = pa.ipc.open_file(source).read_all()
            rows.append(np.stack(table["input_tensors"].to_numpy()))
    return np.concatenate(rows) if rows else np.empty((0, 256), dtype=np.int8)


def policy_entropy(
    checkpoint: Path, tokens: np.ndarray, device: str = "cpu", batch_size: int = 256,
) -> dict[str, float]:
    """Mean entropy and top-1 probability of the student's action distribution."""
    import torch
    from gpt.model import GPT, GPTConfig

    state = torch.load(checkpoint, map_location=device)
    model = GPT(GPTConfig(**state["model_args"]))
    weights = {k.removeprefix("_orig_mod."): v for k, v in state["model"].items()}
    model.load_state_dict(weights, strict=False)
    model.to(device).eval()

    entropies: list[float] = []
    top1: list[float] = []
    with torch.no_grad():
        for start in range(0, len(tokens), batch_size):
            batch = torch.tensor(
                tokens[start:start + batch_size], dtype=torch.long, device=device
            )
            logits, _ = model(batch)
            probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
            entropy = -(probs * torch.log2(probs.clamp_min(1e-12))).sum(dim=-1)
            entropies.append(entropy.mean().item() * len(batch))
            top1.append(probs.max(dim=-1).values.mean().item() * len(batch))
    total = len(tokens)
    return {
        "lessons": total,
        "mean_entropy_bits": sum(entropies) / total if total else None,
        "mean_top1_probability": sum(top1) / total if total else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--teacher-runs", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--teachers", nargs="*", default=["LaCAM", "EECBS", "PIBT"])
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--entropy-sample", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    report: dict[str, Any] = {}

    print("=== check 2: label alignment ===", flush=True)
    alignment = []
    for teacher in args.teachers:
        results = json.loads(
            (args.teacher_runs / f"full_{teacher}" / f"{teacher}.json").read_text()
        )
        row = check_label_alignment(teacher, args.lessons, results, args.sample)
        alignment.append(row)
        print(f"  {teacher:<8} checked={row['checked']:>5} "
              f"mismatches={row['mismatches']:>3} "
              f"alignment={row['alignment']:.6f} "
              f"(terminal skipped {row['terminal_skipped']})", flush=True)
    report["label_alignment"] = alignment

    print("\n=== check 1a: policy entropy (cpu) ===", flush=True)
    curves = json.loads(args.curves.read_text(encoding="utf-8"))
    own = {t: load_validation(args.lessons, t) for t in args.teachers}
    rng = np.random.default_rng(0)
    pooled = np.concatenate([own[t] for t in args.teachers])
    pooled = pooled[rng.permutation(len(pooled))[: args.entropy_sample]]

    entropy_rows = []
    for teacher in args.teachers:
        checkpoint = Path(curves["selected"][teacher]["best"]["checkpoint"])
        subset = own[teacher]
        subset = subset[rng.permutation(len(subset))[: args.entropy_sample]]
        on_own = policy_entropy(checkpoint, subset)
        on_pooled = policy_entropy(checkpoint, pooled)
        entropy_rows.append({"student": teacher, "own": on_own, "pooled": on_pooled})
        print(f"  student-{teacher:<6} own: H={on_own['mean_entropy_bits']:.4f} bits "
              f"top1={on_own['mean_top1_probability']:.4f} | "
              f"pooled: H={on_pooled['mean_entropy_bits']:.4f} bits "
              f"top1={on_pooled['mean_top1_probability']:.4f}", flush=True)
    report["policy_entropy"] = entropy_rows

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
