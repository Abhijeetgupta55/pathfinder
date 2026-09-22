"""Assembly, validation and serialisation of episode traces.

Trace format (stable -- a separate web viewer replays it)::

    {
      "meta": {
        "schema_version": 1,
        "map_name": str, "height": int, "width": int,
        "num_agents": int, "seed": int, "git_commit": str, "git_dirty": bool,
        "planner": str, "collision_system": str, "on_target": str,
        "max_episode_steps": int
      },
      "obstacles": [[row, col], ...],
      "goals":     [[row, col], ...],          # one per agent
      "steps": [
        {"t": 0, "positions": [[row, col], ...], "collisions": [[i, j], ...]},
        ...
      ],
      "metrics": {...}
    }

Every coordinate is map-local ``[row, col]``.  ``steps[0]`` is the starting
configuration and carries no collisions.  ``collisions`` on step ``t`` are the
conflicts the agents' intended moves attempted while entering step ``t``; see
:mod:`mapf.metrics.collisions` for why these are attempts rather than overlaps.

The file contains no wall-clock timings, so two runs with the same seed produce
byte-identical traces.  Timing lives in ``metrics.json`` beside it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

TRACE_SCHEMA_VERSION = 1

_META_FIELDS: dict[str, type | tuple[type, ...]] = {
    "schema_version": int,
    "map_name": str,
    "height": int,
    "width": int,
    "num_agents": int,
    "seed": int,
    "git_commit": str,
    "git_dirty": bool,
    "planner": str,
    "collision_system": str,
    "on_target": str,
    "max_episode_steps": int,
}

_TOP_LEVEL_KEYS = ("meta", "obstacles", "goals", "steps", "metrics")


class TraceError(ValueError):
    """Raised when a trace does not match the documented schema."""


def build_trace(
    *,
    meta: Mapping[str, Any],
    obstacles: Sequence[Sequence[int]],
    goals: Sequence[Sequence[int]],
    steps: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble a trace dict and validate it against the schema."""
    trace = {
        "meta": dict(meta),
        "obstacles": [[int(r), int(c)] for r, c in obstacles],
        "goals": [[int(r), int(c)] for r, c in goals],
        "steps": [
            {
                "t": int(step["t"]),
                "positions": [[int(r), int(c)] for r, c in step["positions"]],
                "collisions": [[int(i), int(j)] for i, j in step["collisions"]],
            }
            for step in steps
        ],
        "metrics": dict(metrics),
    }
    validate_trace(trace)
    return trace


def _check_coordinate_list(value: Any, where: str, length: int | None = None) -> None:
    if not isinstance(value, list):
        raise TraceError(f"{where}: expected a list, got {type(value).__name__}")
    if length is not None and len(value) != length:
        raise TraceError(f"{where}: expected {length} entries, got {len(value)}")
    for idx, pair in enumerate(value):
        if not isinstance(pair, list) or len(pair) != 2:
            raise TraceError(f"{where}[{idx}]: expected a [row, col] pair, got {pair!r}")
        for coord in pair:
            if not isinstance(coord, int) or isinstance(coord, bool):
                raise TraceError(f"{where}[{idx}]: coordinates must be ints, got {pair!r}")


def validate_trace(trace: Any) -> None:
    """Check ``trace`` against the documented schema.

    Raises:
        TraceError: describing the first violation found.
    """
    if not isinstance(trace, dict):
        raise TraceError(f"trace must be an object, got {type(trace).__name__}")

    missing = [key for key in _TOP_LEVEL_KEYS if key not in trace]
    if missing:
        raise TraceError(f"trace is missing top-level key(s): {missing}")
    extra = sorted(set(trace) - set(_TOP_LEVEL_KEYS))
    if extra:
        raise TraceError(f"trace has unknown top-level key(s): {extra}")

    meta = trace["meta"]
    if not isinstance(meta, dict):
        raise TraceError(f"meta: expected an object, got {type(meta).__name__}")
    for field, expected in _META_FIELDS.items():
        if field not in meta:
            raise TraceError(f"meta: missing required field '{field}'")
        value = meta[field]
        if expected is not bool and isinstance(value, bool):
            raise TraceError(f"meta.{field}: expected {expected}, got bool")
        if not isinstance(value, expected):
            raise TraceError(
                f"meta.{field}: expected {expected.__name__}, "  # type: ignore[union-attr]
                f"got {type(value).__name__}"
            )
    meta_extra = sorted(set(meta) - set(_META_FIELDS))
    if meta_extra:
        raise TraceError(f"meta has unknown field(s): {meta_extra}")

    if meta["schema_version"] != TRACE_SCHEMA_VERSION:
        raise TraceError(
            f"meta.schema_version: expected {TRACE_SCHEMA_VERSION}, got {meta['schema_version']}"
        )

    num_agents = meta["num_agents"]
    height, width = meta["height"], meta["width"]

    _check_coordinate_list(trace["obstacles"], "obstacles")
    _check_coordinate_list(trace["goals"], "goals", length=num_agents)

    for label in ("obstacles", "goals"):
        for idx, (row, col) in enumerate(trace[label]):
            if not (0 <= row < height and 0 <= col < width):
                raise TraceError(
                    f"{label}[{idx}]: {[row, col]} is outside the {height}x{width} grid"
                )

    steps = trace["steps"]
    if not isinstance(steps, list) or not steps:
        raise TraceError("steps: expected a non-empty list")

    for idx, step in enumerate(steps):
        where = f"steps[{idx}]"
        if not isinstance(step, dict):
            raise TraceError(f"{where}: expected an object, got {type(step).__name__}")
        step_extra = sorted(set(step) - {"t", "positions", "collisions"})
        if step_extra:
            raise TraceError(f"{where}: unknown key(s) {step_extra}")
        if step.get("t") != idx:
            raise TraceError(f"{where}.t: expected {idx}, got {step.get('t')!r}")

        _check_coordinate_list(step["positions"], f"{where}.positions", length=num_agents)
        for agent_idx, (row, col) in enumerate(step["positions"]):
            if not (0 <= row < height and 0 <= col < width):
                raise TraceError(
                    f"{where}.positions[{agent_idx}]: {[row, col]} is outside the "
                    f"{height}x{width} grid"
                )

        collisions = step["collisions"]
        if not isinstance(collisions, list):
            raise TraceError(f"{where}.collisions: expected a list")
        if idx == 0 and collisions:
            raise TraceError(
                f"{where}.collisions: the initial configuration cannot contain collisions"
            )
        for pair_idx, pair in enumerate(collisions):
            if not isinstance(pair, list) or len(pair) != 2:
                raise TraceError(
                    f"{where}.collisions[{pair_idx}]: expected an [i, j] pair, got {pair!r}"
                )
            first, second = pair
            for agent_idx in pair:
                if not isinstance(agent_idx, int) or isinstance(agent_idx, bool):
                    raise TraceError(
                        f"{where}.collisions[{pair_idx}]: agent indices must be ints"
                    )
                if not 0 <= agent_idx < num_agents:
                    raise TraceError(
                        f"{where}.collisions[{pair_idx}]: agent index {agent_idx} "
                        f"out of range for {num_agents} agents"
                    )
            if first >= second:
                raise TraceError(
                    f"{where}.collisions[{pair_idx}]: expected i < j, got {pair!r}"
                )

    if not isinstance(trace["metrics"], dict):
        raise TraceError(
            f"metrics: expected an object, got {type(trace['metrics']).__name__}"
        )


def dump_trace(trace: Mapping[str, Any]) -> str:
    """Serialise a trace to its canonical JSON text.

    Key order follows insertion order, not sorting, so the file reads in the
    order the schema documents.  The output is a pure function of ``trace``.
    """
    return json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_trace(trace: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and write ``trace`` to ``path`` as UTF-8 JSON with LF newlines."""
    validate_trace(trace)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" keeps json's "\n" from becoming "\r\n" on Windows, so traces are
    # byte-identical across platforms.
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(dump_trace(trace))
    return path


def read_trace(path: str | Path) -> dict[str, Any]:
    """Read and validate a trace file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        trace = json.load(handle)
    validate_trace(trace)
    return trace
