"""Turn teacher solutions into MAPF-GPT training lessons.

A *lesson* is one (256-token observation, ground-truth action) pair: what one
robot saw at one step, and what the teacher did. Lessons are produced by
MAPF-GPT's own ``tokenizer.generate_observations.ObservationGenerator``, so the
student trains on exactly the encoding it was designed for -- we do not
reimplement the encoder.

Three things make the three teachers comparable:

- **Same puzzles.** Only instances every teacher solved. Otherwise each teacher
  is taught on a different, self-selected curriculum and the weakest teacher
  gets the easiest one.
- **Same volume.** The same number of lessons per teacher, truncated to the
  smallest. A student trained on more data would look better for that reason
  alone.
- **Same split.** Validation holds out 10% of *maps*, never 10% of lessons.
  Lessons from one map are heavily correlated -- same walls, overlapping paths --
  so a lesson-level split leaks the map into validation and the number stops
  meaning generalisation (CLAUDE.md: the unit of independence is the map).

Raw lessons are kept before deduplication and the wait cap, with metadata, so
teachability can be measured on what the teacher actually did rather than on
what survived MAPF-GPT's filter.
"""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: MAPF-GPT's dataset loader pre-allocates from the first .arrow file and
#: copy_()s every later one into that buffer, so every file in a folder must
#: hold exactly the same number of rows (CLAUDE.md).
ROWS_PER_FILE = 2 ** 17

#: The action id the dataset uses for "waiting while already on the goal".
WAIT_ON_GOAL = 5


class LessonError(RuntimeError):
    """Raised when lessons cannot be built as configured."""


@dataclass(frozen=True)
class LessonMeta:
    """Where one lesson came from."""

    teacher: str
    map_name: str
    num_agents: int
    seed: int
    robot: int
    timestep: int
    #: True when another robot was within the observation radius at that step.
    interaction: bool


def instance_key(record: dict[str, Any]) -> tuple[str, int, int]:
    grid = record["env_grid_search"]
    return (grid["map_name"], int(grid["num_agents"]), int(grid["seed"]))


def lesson_counts(record: dict[str, Any]) -> list[int]:
    """Lessons each robot contributes, matching ObservationGenerator's loop.

    ``get_agent_paths`` builds paths of ``len(actions) + 1`` cells, and the
    generator then emits one lesson per cell, so a robot with ``k`` logged
    actions yields ``k + 1`` lessons.
    """
    return [len(actions) + 1 for actions in record["metrics"]["made_actions"]]


def iter_metadata(
    teacher: str, records: Sequence[dict[str, Any]], obs_radius: int
) -> Iterator[LessonMeta]:
    """Metadata for each lesson, in exactly ObservationGenerator's order.

    The generator iterates instances, then robots, then timesteps, skipping any
    instance with CSR < 1. Reproducing that order here lets raw lessons carry
    provenance the generator itself does not return.
    """
    from teach.teacher_metrics import paths_from_actions

    for record in records:
        metrics = record["metrics"]
        if float(metrics.get("CSR", 1)) < 1:
            continue
        key = instance_key(record)
        starts = [tuple(int(v) for v in p) for p in metrics["init_positions"]]
        paths = paths_from_actions(starts, metrics["made_actions"])
        horizon = max(len(p) for p in paths)

        # Who is near whom, per step, so a lesson can be labelled solo or not.
        near: list[list[bool]] = []
        for time in range(horizon):
            cells = [p[min(time, len(p) - 1)] for p in paths]
            near.append([
                any(
                    other != robot
                    and abs(cells[robot][0] - cells[other][0]) <= obs_radius
                    and abs(cells[robot][1] - cells[other][1]) <= obs_radius
                    for other in range(len(cells))
                )
                for robot in range(len(cells))
            ])

        for robot, path in enumerate(paths):
            for time in range(len(path)):
                yield LessonMeta(
                    teacher=teacher, map_name=key[0], num_agents=key[1], seed=key[2],
                    robot=robot, timestep=time,
                    interaction=near[min(time, horizon - 1)][robot],
                )


def generate_raw_lessons(
    teacher: str,
    records: Sequence[dict[str, Any]],
    maps: dict[str, str],
    obs_radius: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[LessonMeta]]:
    """Run MAPF-GPT's encoder over solved instances, keeping provenance.

    Returns:
        ``(tokens, actions, metadata)`` before any deduplication or wait
        balancing, so teachability sees what the teacher actually did.
    """
    from teach.generate_observations_patched import ObservationGenerator
    from tokenizer.parameters import InputParameters

    usable = [r for r in records if float(r["metrics"].get("CSR", 1)) >= 1]
    if not usable:
        raise LessonError(f"{teacher}: no solved instances to build lessons from")

    # The generator caches cost2go per map and only rebuilds it when the map
    # name changes, so feeding it map-major order keeps that cache useful.
    usable = sorted(usable, key=instance_key)

    # Metadata first, and the generator gets its own copy. generate_observations
    # MUTATES what it is handed: it appends a trailing 0 to every made_actions
    # list, to give the final cell an action. Computing metadata afterwards
    # would see that extra action and count one lesson too many per robot, and a
    # second call on the same records would append again.
    metadata = list(iter_metadata(teacher, usable, obs_radius))
    generator = ObservationGenerator(maps, deepcopy(usable), InputParameters())
    tokens, actions = generator.generate_observations(0, len(usable))
    if len(metadata) != len(tokens):
        raise LessonError(
            f"{teacher}: metadata/lesson mismatch ({len(metadata)} vs {len(tokens)}); "
            "ObservationGenerator's iteration order has changed"
        )
    return np.asarray(tokens, dtype=np.int8), np.asarray(actions, dtype=np.int8), metadata


def token_hash(tokens: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int8).tobytes()).hexdigest()


def split_maps(
    map_names: Sequence[str], validation_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Hold out whole maps for validation, never individual lessons."""
    import random

    unique = sorted(set(map_names))
    if len(unique) < 2:
        raise LessonError("need at least two maps to hold one out")
    rng = random.Random(seed)
    shuffled = unique[:]
    rng.shuffle(shuffled)
    held = max(1, round(len(shuffled) * validation_fraction))
    validation = sorted(shuffled[:held])
    train = sorted(shuffled[held:])
    if not train:
        raise LessonError("validation fraction leaves no training maps")
    return train, validation


def apply_mapf_gpt_filter(
    tokens: np.ndarray, actions: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """MAPF-GPT's own dedup and wait balancing, from generate_dataset.py.

    Reimplemented rather than imported because ``generate_dataset.py`` runs the
    whole pipeline on import-time constants. The logic mirrors
    ``balance_and_filter_tensors``: drop duplicate observations, then cap
    "wait on goal" (action 5) so waits cannot exceed a fifth of the set,
    relabelling the survivors to plain wait (0).
    """
    seen: set[str] = set()
    kept_tokens: list[np.ndarray] = []
    kept_actions: list[int] = []
    duplicates = 0
    for row, action in zip(tokens, actions):
        digest = token_hash(row)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        kept_tokens.append(row)
        kept_actions.append(int(action))

    counts = [0] * 6
    for action in kept_actions:
        counts[action] += 1

    discarded = 0
    for index in range(len(kept_actions) - 1, -1, -1):
        if kept_actions[index] != WAIT_ON_GOAL:
            continue
        if (counts[0] + counts[WAIT_ON_GOAL]) > len(kept_tokens) // 5:
            kept_actions.pop(index)
            kept_tokens.pop(index)
            counts[WAIT_ON_GOAL] -= 1
            discarded += 1
        else:
            kept_actions[index] = 0

    if not kept_tokens:
        raise LessonError("filter removed every lesson")

    out_tokens = np.asarray(kept_tokens, dtype=np.int8)
    out_actions = np.asarray(kept_actions, dtype=np.int8)
    order = np.arange(len(out_tokens))
    np.random.default_rng(seed).shuffle(order)
    stats = {
        "duplicates_dropped": duplicates,
        "wait_on_goal_dropped": discarded,
        "kept": len(out_tokens),
    }
    return out_tokens[order], out_actions[order], stats


def write_arrow_files(
    tokens: np.ndarray, actions: np.ndarray, out_dir: Path, rows_per_file: int = ROWS_PER_FILE
) -> list[Path]:
    """Write .arrow shards that all hold exactly ``rows_per_file`` rows.

    A short final shard is dropped rather than padded: MAPF-GPT's loader
    pre-allocates from the first file and ``copy_()``s the rest into it, so a
    ragged file would raise, and padding would invent lessons nobody taught.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    out_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("input_tensors", pa.list_(pa.int8())),
        ("gt_actions", pa.int8()),
    ])

    num_files = len(tokens) // rows_per_file
    if num_files == 0:
        raise LessonError(
            f"only {len(tokens)} lessons, fewer than one {rows_per_file}-row shard"
        )

    written: list[Path] = []
    for index in range(num_files):
        start = index * rows_per_file
        chunk_tokens = tokens[start:start + rows_per_file]
        chunk_actions = actions[start:start + rows_per_file]
        table = pa.Table.from_arrays(
            [
                pa.array(chunk_tokens.tolist(), type=pa.list_(pa.int8())),
                pa.array(chunk_actions),
            ],
            schema=schema,
        )
        path = out_dir / f"part_{index:04d}.arrow"
        with path.open("wb") as handle:
            with ipc.new_file(handle, schema) as writer:
                writer.write(table)
        written.append(path)
    return written


def save_raw(
    out_dir: Path, tokens: np.ndarray, actions: np.ndarray, metadata: Sequence[LessonMeta]
) -> None:
    """Persist raw lessons plus their provenance for teachability."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "raw_lessons.npz", tokens=tokens, actions=actions)
    rows = [
        {
            "teacher": m.teacher, "map_name": m.map_name, "num_agents": m.num_agents,
            "seed": m.seed, "robot": m.robot, "timestep": m.timestep,
            "interaction": m.interaction,
        }
        for m in metadata
    ]
    (out_dir / "raw_metadata.json").write_text(
        json.dumps(rows), encoding="utf-8", newline="\n"
    )
