"""Collect real pipeline outputs into viewer/data/ for the demo viewer.

Nothing here computes a result. It finds replay traces and result tables that
already exist under ``results/``, validates them, copies them, and writes a
manifest recording where every item came from and what was missing. The viewer
shows only what this script found, and names the source file for each number.

Replay traces follow the schema written by ``src/teach/to_replay.py``:

    {"meta": {...}, "obstacles": [[r, c], ...], "goals": [[r, c], ...],
     "steps": [{"t": 0, "positions": [[r, c], ...], "collisions": []}, ...],
     "metrics": {...}}

Coordinates are map-local ``(row, col)`` with pogema's ``obs_radius`` padding
already stripped by the writer, so a position must land inside the grid and off
a wall. A file that fails any check is reported and skipped, never repaired:
a silently corrected replay would misrepresent what the planner did.

Standard library only; runs the same on Windows and Linux.

    python scripts/build_viewer_data.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
VIEWER_DATA = REPO_ROOT / "viewer" / "data"

#: Where replay traces live. Every tree is optional.
REPLAY_DIRS = (
    RESULTS / "replays",
    RESULTS / "stage6" / "failure_analysis" / "replays",
    RESULTS / "replays" / "demo",
)

#: Result tables the viewer reads, by the name it looks them up under.
RESULT_FILES = {
    "comparison": RESULTS / "comparison.csv",
    "comparison_seeds": RESULTS / "comparison_seeds.csv",
    "comparison_four": RESULTS / "comparison_four.csv",
    "teachability": RESULTS / "teachability.csv",
    "teachability_v2": RESULTS / "teachability_v2.csv",
    "failure_counts": RESULTS / "stage6" / "failure_analysis" / "counts.json",
    "teacher_quality": RESULTS / "stage2" / "teacher_quality_full.json",
    "unexplained": RESULTS / "unexplained" / "unexplained.csv",
    "unexplained_vs_student": RESULTS / "unexplained_vs_student" / "points.csv",
}

#: Failure labels Anya's classifier emits, longest first so the regex is greedy
#: in the right order (``back_and_forth`` must not match as ``other``).
FAILURE_LABELS = ("back_and_forth", "goal_blocking", "head_on", "deadlock", "other")

LABEL_LETTERS = {"deadlock": "D", "goal_blocking": "G",
                 "head_on": "H", "back_and_forth": "B", "other": "O"}


class ReplayInvalid(ValueError):
    """Raised when a replay file does not match the trace schema."""


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_replay(trace: Any, name: str = "<replay>") -> dict[str, Any]:
    """Check one parsed trace against the schema and the map it claims.

    Raises:
        ReplayInvalid: on a missing key, a step whose robot count differs from
            the first step's, a position outside the grid, or a position on a
            wall. The message names the offending step and robot.
    """
    if not isinstance(trace, dict):
        raise ReplayInvalid(f"{name}: expected an object, got {type(trace).__name__}")
    for key in ("meta", "obstacles", "goals", "steps"):
        if key not in trace:
            raise ReplayInvalid(f"{name}: missing top-level key {key!r}")

    meta = trace["meta"]
    for key in ("map_name", "height", "width", "num_agents"):
        if key not in meta:
            raise ReplayInvalid(f"{name}: meta is missing {key!r}")
    height, width = int(meta["height"]), int(meta["width"])
    if height <= 0 or width <= 0:
        raise ReplayInvalid(f"{name}: map is {height}x{width}")

    walls = {(int(r), int(c)) for r, c in trace["obstacles"]}
    for row, col in walls:
        if not (0 <= row < height and 0 <= col < width):
            raise ReplayInvalid(f"{name}: obstacle ({row}, {col}) is outside the map")

    steps = trace["steps"]
    if not steps:
        raise ReplayInvalid(f"{name}: no steps")
    robots = len(steps[0].get("positions", []))
    if robots == 0:
        raise ReplayInvalid(f"{name}: step 0 has no positions")
    if int(meta["num_agents"]) != robots:
        raise ReplayInvalid(
            f"{name}: meta.num_agents is {meta['num_agents']} but step 0 has "
            f"{robots} robots")

    goals = trace["goals"]
    if len(goals) != robots:
        raise ReplayInvalid(f"{name}: {len(goals)} goals for {robots} robots")
    for index, (row, col) in enumerate((int(r), int(c)) for r, c in goals):
        if not (0 <= row < height and 0 <= col < width):
            raise ReplayInvalid(
                f"{name}: goal of robot {index} at ({row}, {col}) is outside the "
                f"{height}x{width} map")
        if (row, col) in walls:
            raise ReplayInvalid(
                f"{name}: goal of robot {index} at ({row}, {col}) is on a wall")

    for step in steps:
        time = step.get("t")
        positions = step.get("positions")
        if positions is None:
            raise ReplayInvalid(f"{name}: step {time} has no positions")
        if len(positions) != robots:
            raise ReplayInvalid(
                f"{name}: step {time} has {len(positions)} robots, step 0 had {robots}")
        for index, cell in enumerate(positions):
            row, col = int(cell[0]), int(cell[1])
            if not (0 <= row < height and 0 <= col < width):
                raise ReplayInvalid(
                    f"{name}: step {time}, robot {index} at ({row}, {col}) is "
                    f"outside the {height}x{width} map")
            if (row, col) in walls:
                raise ReplayInvalid(
                    f"{name}: step {time}, robot {index} at ({row}, {col}) is on a wall")
    return trace


# ---------------------------------------------------------------------------
# describing a replay
# ---------------------------------------------------------------------------

def parse_name(stem: str) -> dict[str, Any]:
    """Pull model, failure label, map, robot count and seed out of a file name.

    Two naming conventions are in use, both produced by our own code:
    ``<planner>_<map>_<N>a_seed<S>`` from Stage 1, and
    ``<model>_<label>_<map>_<N>a_seed<S>`` from the failure exemplars.
    """
    out: dict[str, Any] = {"model": None, "failure_label": None,
                           "map_name": None, "num_agents": None, "seed": None}
    match = re.search(r"_(\d+)a_seed(\d+)$", stem)
    if match:
        out["num_agents"] = int(match.group(1))
        out["seed"] = int(match.group(2))
        stem = stem[: match.start()]
    for label in FAILURE_LABELS:
        token = f"_{label}_"
        if token in stem:
            head, _, tail = stem.partition(token)
            out["model"] = head
            out["failure_label"] = label
            out["map_name"] = tail
            return out
    model, _, rest = stem.partition("_")
    out["model"] = model or None
    out["map_name"] = rest or None
    return out


def map_kind(map_name: str | None) -> str:
    if not map_name:
        return "unknown"
    lowered = map_name.lower()
    for kind in ("maze", "random", "warehouse", "puzzle"):
        if kind in lowered:
            return kind
    return "other"


def teacher_of(model: str | None) -> str | None:
    """The teacher behind a model name, or None when it is a planner itself."""
    if not model:
        return None
    if model.startswith("student-"):
        return model[len("student-"):]
    return None


def arrived_count(trace: dict[str, Any]) -> int:
    """Robots standing on their goal at the final step."""
    final = trace["steps"][-1]["positions"]
    goals = trace["goals"]
    return sum(1 for cell, goal in zip(final, goals)
               if int(cell[0]) == int(goal[0]) and int(cell[1]) == int(goal[1]))


def describe(path: Path, trace: dict[str, Any]) -> dict[str, Any]:
    """One manifest entry for a validated replay."""
    meta = trace["meta"]
    metrics = trace.get("metrics") or {}
    named = parse_name(path.stem)
    model = named["model"]
    # meta.planner is "unknown" in the failure exemplars, so the file name is
    # the more reliable source for the model; meta wins when it says something.
    planner = meta.get("planner")
    if planner and planner != "unknown":
        model = planner if named["failure_label"] is None else model
    robots = len(trace["steps"][0]["positions"])
    return {
        "id": path.stem,
        "file": f"replays/{path.name}",
        "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "model": model,
        "teacher": teacher_of(model),
        "map_name": meta.get("map_name") or named["map_name"],
        "map_kind": map_kind(meta.get("map_name") or named["map_name"]),
        "num_agents": robots,
        "seed": int(meta.get("seed", named["seed"] or 0)),
        "steps": len(trace["steps"]),
        "arrived": arrived_count(trace),
        "CSR": metrics.get("CSR"),
        "ISR": metrics.get("ISR"),
        "failure_label": named["failure_label"],
        "failure_letter": LABEL_LETTERS.get(named["failure_label"] or ""),
        "height": int(meta["height"]),
        "width": int(meta["width"]),
    }


def instance_key(entry: dict[str, Any]) -> tuple:
    return (entry["map_name"], entry["num_agents"], entry["seed"])


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

def _pick(entries: Iterable[dict[str, Any]], model: str,
          key: tuple | None = None) -> dict[str, Any] | None:
    for entry in entries:
        if entry["model"] != model:
            continue
        if key is not None and instance_key(entry) != key:
            continue
        return entry
    return None


def build_scenes(entries: list[dict[str, Any]]) -> tuple[list[dict], list[str]]:
    """Curated side-by-side scenes, only where every replay is real.

    A scene is only emitted when all of its replays exist AND share one
    instance (map, robot count, seed) -- otherwise the panels would be showing
    different puzzles side by side, which would be worse than showing nothing.
    """
    scenes: list[dict[str, Any]] = []
    missing: list[str] = []

    def by_instance(models: list[str]) -> list[tuple]:
        """Instances where every one of ``models`` has a replay."""
        keys: list[tuple] = []
        for entry in entries:
            key = instance_key(entry)
            if key in keys:
                continue
            if all(_pick(entries, m, key) for m in models):
                keys.append(key)
        return keys

    def add(scene_id: str, title: str, note: str, models: list[str]) -> None:
        keys = by_instance(models)
        if not keys:
            missing.append(f"{scene_id}: no single instance has all of {models}")
            return
        key = keys[0]
        scenes.append({
            "id": scene_id, "title": title, "note": note,
            "instance": {"map_name": key[0], "num_agents": key[1], "seed": key[2]},
            "replays": [_pick(entries, m, key)["id"] for m in models],
        })

    add("no-coordination", "No coordination vs a planner",
        "Independent A* plans each robot as if alone; LaCAM plans them together. "
        "Same map, same robots, same seed.",
        ["IndependentAStar", "LaCAM"])
    add("worst-vs-best", "Worst teacher's student vs best teacher's student",
        "EECBS was the strongest teacher by solution quality and produced the "
        "weakest student; PIBT the reverse.",
        ["student-EECBS", "student-PIBT"])
    add("teacher-vs-student", "Teacher vs its student",
        "LaCAM sees the whole map; its student sees 5 cells.",
        ["LaCAM", "student-LaCAM"])

    for label in FAILURE_LABELS:
        tagged = [e for e in entries if e["failure_label"] == label]
        grouped: dict[tuple, list[dict]] = {}
        for entry in tagged:
            grouped.setdefault(instance_key(entry), []).append(entry)
        shared = [(k, v) for k, v in grouped.items() if len(v) >= 2]
        chosen = max(shared, key=lambda kv: len(kv[1]), default=None)
        if chosen is None:
            if tagged:
                entry = tagged[0]
                scenes.append({
                    "id": f"failure-{label}", "title": f"Failure: {label.replace('_', ' ')}",
                    "note": "Only one student has an exemplar on this instance.",
                    "instance": {"map_name": entry["map_name"],
                                 "num_agents": entry["num_agents"], "seed": entry["seed"]},
                    "replays": [entry["id"]],
                })
            else:
                missing.append(f"failure-{label}: no exemplar replay found")
            continue
        key, group = chosen
        scenes.append({
            "id": f"failure-{label}", "title": f"Failure: {label.replace('_', ' ')}",
            "note": "Same instance, one panel per student.",
            "instance": {"map_name": key[0], "num_agents": key[1], "seed": key[2]},
            "replays": [e["id"] for e in group[:3]],
        })
    return scenes, missing


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def collect_replays(out_dir: Path, verbose: bool = True) -> tuple[list[dict], list[str]]:
    entries: list[dict[str, Any]] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for directory in REPLAY_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            if path.stem in seen:
                continue
            try:
                trace = json.loads(path.read_text(encoding="utf-8"))
                validate_replay(trace, path.name)
            except (ReplayInvalid, json.JSONDecodeError, OSError) as exc:
                rejected.append(f"{path.relative_to(REPO_ROOT)}: {exc}")
                continue
            seen.add(path.stem)
            entries.append(describe(path, trace))
            shutil.copyfile(path, out_dir / path.name)
    if verbose:
        print(f"replays: {len(entries)} valid, {len(rejected)} rejected")
        for line in rejected:
            print(f"  REJECTED {line}")
    return entries, rejected


def collect_results(out_dir: Path, verbose: bool = True) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, path in RESULT_FILES.items():
        if path.is_file():
            shutil.copyfile(path, out_dir / path.name)
            found[name] = {
                "file": f"results/{path.name}",
                "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            }
        else:
            found[name] = None
    if verbose:
        for name, value in found.items():
            print(f"  {'found  ' if value else 'MISSING'} {name}"
                  f"{'' if value else f'  ({RESULT_FILES[name].relative_to(REPO_ROOT)})'}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=VIEWER_DATA)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    verbose = not args.quiet

    replay_dir = args.out / "replays"
    results_dir = args.out / "results"
    for directory in (replay_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("*"):
            if stale.is_file():
                stale.unlink()

    if verbose:
        print("scanning results/ ...")
    entries, rejected = collect_replays(replay_dir, verbose)
    if verbose:
        print("result tables:")
    results = collect_results(results_dir, verbose)
    scenes, missing_scenes = build_scenes(entries)

    manifest = {
        "generated_from": "results/ (this repository)",
        "replays": entries,
        "scenes": scenes,
        "results": results,
        "rejected": rejected,
        "missing_scenes": missing_scenes,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")

    if verbose:
        print(f"\nscenes built: {len(scenes)}")
        for scene in scenes:
            inst = scene["instance"]
            print(f"  {scene['id']:28s} {len(scene['replays'])} panel(s)  "
                  f"{inst['map_name']} {inst['num_agents']}a seed {inst['seed']}")
        for line in missing_scenes:
            print(f"  NOT BUILT {line}")
        print(f"\nwrote {(args.out / 'manifest.json').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
