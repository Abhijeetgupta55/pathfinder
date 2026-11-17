"""Tests for the viewer data build.

The viewer's one promise is that every number on screen came from a file in
``results/``. These tests cover the two ways that promise could break: a replay
that does not describe what it claims to, and a manifest that points at
something which is not there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_viewer_data import (  # noqa: E402
    ReplayInvalid,
    arrived_count,
    build_scenes,
    collect_replays,
    describe,
    instance_key,
    map_kind,
    parse_name,
    teacher_of,
    validate_replay,
)

#: A 4x4 map with one wall block, two robots, three steps.
def make_trace(**overrides):
    trace = {
        "meta": {"schema_version": 1, "map_name": "teach-maze-seed-1", "height": 4,
                 "width": 4, "num_agents": 2, "seed": 0, "planner": "LaCAM"},
        "obstacles": [[1, 1]],
        "goals": [[3, 3], [0, 3]],
        "steps": [
            {"t": 0, "positions": [[0, 0], [3, 0]], "collisions": []},
            {"t": 1, "positions": [[0, 1], [2, 0]], "collisions": []},
            {"t": 2, "positions": [[3, 3], [0, 3]], "collisions": []},
        ],
        "metrics": {"CSR": 1.0, "ISR": 1.0},
    }
    trace.update(overrides)
    return trace


# --------------------------------------------------------------------------
# validation accepts what our pipeline writes
# --------------------------------------------------------------------------

def test_accepts_a_wellformed_trace():
    assert validate_replay(make_trace()) is not None


def test_accepts_every_committed_replay(tmp_path):
    """Every replay in results/ must pass, or the viewer would drop real data."""
    entries, rejected = collect_replays(tmp_path, verbose=False)
    assert rejected == [], rejected
    assert entries, "no replays found under results/"


# --------------------------------------------------------------------------
# validation rejects, and never repairs
# --------------------------------------------------------------------------

def test_rejects_position_outside_the_map():
    trace = make_trace()
    trace["steps"][1]["positions"][0] = [9, 9]
    with pytest.raises(ReplayInvalid, match="outside the 4x4 map"):
        validate_replay(trace)


def test_rejects_negative_position():
    trace = make_trace()
    trace["steps"][1]["positions"][0] = [-1, 0]
    with pytest.raises(ReplayInvalid, match="outside"):
        validate_replay(trace)


def test_rejects_position_on_a_wall():
    trace = make_trace()
    trace["steps"][1]["positions"][0] = [1, 1]
    with pytest.raises(ReplayInvalid, match="on a wall"):
        validate_replay(trace)


def test_rejects_changing_robot_count():
    trace = make_trace()
    trace["steps"][1]["positions"] = [[0, 1]]
    with pytest.raises(ReplayInvalid, match="step 1 has 1 robots, step 0 had 2"):
        validate_replay(trace)


def test_rejects_meta_disagreeing_with_the_steps():
    trace = make_trace()
    trace["meta"]["num_agents"] = 5
    with pytest.raises(ReplayInvalid, match="num_agents is 5"):
        validate_replay(trace)


def test_rejects_missing_goals():
    trace = make_trace()
    del trace["goals"]
    with pytest.raises(ReplayInvalid, match="missing top-level key 'goals'"):
        validate_replay(trace)


def test_rejects_wrong_number_of_goals():
    trace = make_trace()
    trace["goals"] = [[3, 3]]
    with pytest.raises(ReplayInvalid, match="1 goals for 2 robots"):
        validate_replay(trace)


def test_rejects_goal_on_a_wall():
    trace = make_trace()
    trace["goals"][0] = [1, 1]
    with pytest.raises(ReplayInvalid, match="goal of robot 0 .* is on a wall"):
        validate_replay(trace)


def test_rejects_empty_steps():
    with pytest.raises(ReplayInvalid, match="no steps"):
        validate_replay(make_trace(steps=[]))


# --------------------------------------------------------------------------
# describing
# --------------------------------------------------------------------------

def test_parses_the_stage1_naming_convention():
    out = parse_name("LaCAM_teach-maze-seed-1000000_16a_seed0")
    assert out["model"] == "LaCAM"
    assert out["map_name"] == "teach-maze-seed-1000000"
    assert out["num_agents"] == 16 and out["seed"] == 0
    assert out["failure_label"] is None


def test_parses_the_failure_exemplar_naming_convention():
    out = parse_name("student-EECBS_back_and_forth_validation-random-seed-001_16a_seed0")
    assert out["model"] == "student-EECBS"
    assert out["failure_label"] == "back_and_forth"
    assert out["map_name"] == "validation-random-seed-001"
    assert out["num_agents"] == 16


def test_back_and_forth_is_not_read_as_other():
    out = parse_name("student-PIBT_other_validation-random-seed-000_64a_seed0")
    assert out["failure_label"] == "other"


def test_teacher_and_map_kind():
    assert teacher_of("student-PIBT") == "PIBT"
    assert teacher_of("LaCAM") is None
    assert map_kind("validation-random-seed-000") == "random"
    assert map_kind("teach-maze-seed-1") == "maze"
    assert map_kind(None) == "unknown"


def test_arrived_counts_only_robots_on_their_goal():
    assert arrived_count(make_trace()) == 2
    trace = make_trace()
    trace["steps"][-1]["positions"][0] = [2, 2]
    assert arrived_count(trace) == 1


# --------------------------------------------------------------------------
# scenes
# --------------------------------------------------------------------------

def entry(model, map_name="m", agents=4, seed=0, label=None, id_=None):
    return {"id": id_ or f"{model}_{map_name}_{agents}a_seed{seed}",
            "model": model, "teacher": teacher_of(model), "map_name": map_name,
            "num_agents": agents, "seed": seed, "failure_label": label}


def test_scene_is_built_only_when_the_instance_matches():
    entries = [entry("IndependentAStar", "m", 4, 0), entry("LaCAM", "m", 4, 0)]
    scenes, missing = build_scenes(entries)
    built = {s["id"]: s for s in scenes}
    assert "no-coordination" in built
    assert len(built["no-coordination"]["replays"]) == 2


def test_scene_is_skipped_when_the_instances_differ():
    """Two planners on different seeds must not be shown side by side."""
    entries = [entry("IndependentAStar", "m", 4, 0), entry("LaCAM", "m", 4, 1)]
    scenes, missing = build_scenes(entries)
    assert "no-coordination" not in {s["id"] for s in scenes}
    assert any("no-coordination" in line for line in missing)


def test_every_scene_replay_shares_one_instance():
    entries = [entry("IndependentAStar", "m", 4, 0), entry("LaCAM", "m", 4, 0),
               entry("student-EECBS", "r", 8, 0), entry("student-PIBT", "r", 8, 0)]
    scenes, _ = build_scenes(entries)
    by_id = {e["id"]: e for e in entries}
    for scene in scenes:
        keys = {instance_key(by_id[r]) for r in scene["replays"]}
        assert len(keys) == 1, f"{scene['id']} mixes instances: {keys}"
        inst = scene["instance"]
        assert keys.pop() == (inst["map_name"], inst["num_agents"], inst["seed"])


# --------------------------------------------------------------------------
# the manifest describes only what exists
# --------------------------------------------------------------------------

def test_manifest_lists_only_files_that_exist():
    manifest_path = REPO_ROOT / "viewer" / "data" / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("run scripts/build_viewer_data.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent

    for item in manifest["replays"]:
        assert (base / item["file"]).is_file(), item["file"]
        assert (REPO_ROOT / item["source"]).is_file(), item["source"]

    for name, value in manifest["results"].items():
        if value is None:
            continue
        assert (base / value["file"]).is_file(), value["file"]
        assert (REPO_ROOT / value["source"]).is_file(), value["source"]


def test_manifest_scenes_reference_known_replays():
    manifest_path = REPO_ROOT / "viewer" / "data" / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("run scripts/build_viewer_data.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    known = {item["id"]: item for item in manifest["replays"]}
    for scene in manifest["scenes"]:
        assert scene["replays"], scene["id"]
        keys = set()
        for replay_id in scene["replays"]:
            assert replay_id in known, f"{scene['id']} -> unknown replay {replay_id}"
            keys.add(instance_key(known[replay_id]))
        assert len(keys) == 1, f"{scene['id']} mixes instances: {keys}"
