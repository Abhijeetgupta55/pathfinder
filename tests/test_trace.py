"""Tests for the trace schema, serialisation and round-tripping."""

from __future__ import annotations

import copy
import json

import pytest

from mapf.trace.writer import (
    TRACE_SCHEMA_VERSION,
    TraceError,
    build_trace,
    dump_trace,
    read_trace,
    validate_trace,
    write_trace,
)

META = {
    "schema_version": TRACE_SCHEMA_VERSION,
    "map_name": "tiny",
    "height": 3,
    "width": 3,
    "num_agents": 2,
    "seed": 7,
    "git_commit": "a" * 40,
    "git_dirty": False,
    "planner": "a_star",
    "collision_system": "priority",
    "on_target": "nothing",
    "max_episode_steps": 8,
}


def make_trace(**overrides):
    trace = build_trace(
        meta=META,
        obstacles=[[1, 1]],
        goals=[[0, 2], [2, 0]],
        steps=[
            {"t": 0, "positions": [[0, 0], [2, 2]], "collisions": []},
            {"t": 1, "positions": [[0, 1], [2, 1]], "collisions": [[0, 1]]},
            {"t": 2, "positions": [[0, 2], [2, 0]], "collisions": []},
        ],
        metrics={"success": 1.0, "makespan": 2},
    )
    trace.update(overrides)
    return trace


def test_build_trace_produces_the_documented_shape():
    trace = make_trace()
    assert set(trace) == {"meta", "obstacles", "goals", "steps", "metrics"}
    assert trace["steps"][1]["positions"] == [[0, 1], [2, 1]]
    assert trace["goals"] == [[0, 2], [2, 0]]


def test_valid_trace_passes_validation():
    validate_trace(make_trace())


def test_round_trips_through_a_file(tmp_path):
    trace = make_trace()
    path = write_trace(trace, tmp_path / "trace.json")
    assert read_trace(path) == trace


def test_written_file_uses_lf_newlines(tmp_path):
    """Byte-identical traces across platforms means no CRLF, even on Windows."""
    path = write_trace(make_trace(), tmp_path / "trace.json")
    assert b"\r\n" not in path.read_bytes()


def test_serialisation_is_a_pure_function_of_the_trace():
    trace = make_trace()
    assert dump_trace(trace) == dump_trace(copy.deepcopy(trace))


def test_written_file_is_valid_json(tmp_path):
    path = write_trace(make_trace(), tmp_path / "trace.json")
    json.loads(path.read_text(encoding="utf-8"))


# --- schema violations ------------------------------------------------------


def test_missing_top_level_key_raises():
    trace = make_trace()
    del trace["goals"]
    with pytest.raises(TraceError, match="missing top-level key"):
        validate_trace(trace)


def test_unknown_top_level_key_raises():
    trace = make_trace()
    trace["extra"] = 1
    with pytest.raises(TraceError, match="unknown top-level key"):
        validate_trace(trace)


def test_missing_meta_field_raises():
    trace = make_trace()
    del trace["meta"]["git_commit"]
    with pytest.raises(TraceError, match="missing required field 'git_commit'"):
        validate_trace(trace)


def test_wrong_schema_version_raises():
    trace = make_trace()
    trace["meta"]["schema_version"] = TRACE_SCHEMA_VERSION + 1
    with pytest.raises(TraceError, match="schema_version"):
        validate_trace(trace)


def test_goal_count_must_match_num_agents():
    trace = make_trace()
    trace["goals"] = [[0, 2]]
    with pytest.raises(TraceError, match="goals: expected 2 entries"):
        validate_trace(trace)


def test_out_of_step_index_raises():
    trace = make_trace()
    trace["steps"][1]["t"] = 5
    with pytest.raises(TraceError, match=r"steps\[1\].t: expected 1"):
        validate_trace(trace)


def test_position_outside_the_grid_raises():
    trace = make_trace()
    trace["steps"][1]["positions"][0] = [0, 99]
    with pytest.raises(TraceError, match="outside the 3x3 grid"):
        validate_trace(trace)


def test_collision_pair_must_be_ordered():
    trace = make_trace()
    trace["steps"][1]["collisions"] = [[1, 0]]
    with pytest.raises(TraceError, match="expected i < j"):
        validate_trace(trace)


def test_collision_index_must_reference_a_real_agent():
    trace = make_trace()
    trace["steps"][1]["collisions"] = [[0, 9]]
    with pytest.raises(TraceError, match="out of range"):
        validate_trace(trace)


def test_initial_step_cannot_have_collisions():
    trace = make_trace()
    trace["steps"][0]["collisions"] = [[0, 1]]
    with pytest.raises(TraceError, match="initial configuration cannot contain"):
        validate_trace(trace)


def test_empty_steps_raises():
    trace = make_trace()
    trace["steps"] = []
    with pytest.raises(TraceError, match="non-empty list"):
        validate_trace(trace)


def test_write_trace_rejects_an_invalid_trace(tmp_path):
    trace = make_trace()
    trace["meta"]["num_agents"] = 3
    with pytest.raises(TraceError):
        write_trace(trace, tmp_path / "bad.json")
