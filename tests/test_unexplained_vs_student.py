"""Synthetic tests: the unexplained-vs-student chart's numbers."""

from __future__ import annotations

from pathlib import Path

import pytest

from teach.unexplained import UnexplainedError
from teach.unexplained_vs_student import (
    check_same_instances,
    csr_by_map,
    load_config,
    load_unexplained,
    mean_success,
    spearman,
)


def record(map_name: str, seed: int, csr: float | None, agents: int = 16) -> dict:
    return {"env_grid_search": {"map_name": map_name, "num_agents": agents, "seed": seed},
            "metrics": {"CSR": csr}}


def test_csr_groups_by_map():
    by_map = csr_by_map([record("a", 0, 1.0), record("a", 1, 0.0), record("b", 0, 1.0)])
    assert by_map == {"a": [1.0, 0.0], "b": [1.0]}


def test_missing_csr_raises():
    with pytest.raises(UnexplainedError, match="no CSR"):
        csr_by_map([record("a", 0, None)])


def test_mean_success_weights_sets_equally():
    # Set one: 1 of 4 solved; set two: 1 of 2 solved. Mean of sets, not pooled.
    first = {"a": [1.0, 0.0], "b": [0.0, 0.0]}
    second = {"c": [1.0], "d": [0.0]}
    estimate, ci = mean_success([first, second], 500, 0)
    assert estimate == pytest.approx((0.25 + 0.5) / 2)
    assert ci is not None and ci[0] <= estimate <= ci[1]


def test_mean_success_is_seeded():
    sets = [{"a": [1.0, 0.0], "b": [0.0], "c": [1.0]}]
    assert mean_success(sets, 300, 7) == mean_success(sets, 300, 7)


def test_one_map_has_no_interval():
    assert mean_success([{"a": [1.0, 0.0]}], 100, 0) == (0.5, None)


def test_different_instances_raise():
    records = {"A": [record("a", 0, 1.0)], "B": [record("a", 1, 1.0)]}
    with pytest.raises(UnexplainedError, match="different instances"):
        check_same_instances(records, "01-random")


def test_repeated_instance_raises():
    records = {"A": [record("a", 0, 1.0), record("a", 0, 0.0)]}
    with pytest.raises(UnexplainedError, match="repeats"):
        check_same_instances(records, "01-random")


def test_same_instances_pass():
    records = {"A": [record("a", 0, 1.0), record("b", 0, 0.0)],
               "B": [record("b", 0, 1.0), record("a", 0, 0.0)]}
    check_same_instances(records, "01-random")


@pytest.mark.parametrize("x, y, expected", [
    ([0.0, 0.4, 0.6], [0.4, 0.3, 0.1], -1.0),
    ([0.0, 0.4, 0.6], [0.1, 0.3, 0.4], 1.0),
])
def test_spearman_extremes(x, y, expected):
    assert spearman(x, y) == pytest.approx(expected)


def test_spearman_averages_ties():
    # x ranks (0, 1.5, 1.5, 3) against y ranks (3, 2, 1, 0).
    assert spearman([0, 1, 1, 2], [4, 3, 2, 1]) == pytest.approx(-0.9486833)


def test_spearman_constant_raises():
    with pytest.raises(UnexplainedError):
        spearman([1, 1, 1], [1, 2, 3])


def test_unexplained_table_needs_every_teacher(tmp_path: Path):
    path = tmp_path / "u.csv"
    path.write_text("teacher,unexplained,unexplained_ci_low,unexplained_ci_high\n"
                    "PIBT,0.0,,\nLaCAM,0.004,0.0037,0.0044\n", encoding="utf-8")
    table = load_unexplained(path, ["PIBT", "LaCAM"])
    assert table["PIBT"] == {"share": 0.0, "low": 0.0, "high": 0.0}
    assert table["LaCAM"]["high"] == pytest.approx(0.0044)
    with pytest.raises(UnexplainedError, match="EECBS"):
        load_unexplained(path, ["EECBS"])


def test_repository_config_loads():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "analysis" / "unexplained_vs_student.yaml")
    assert config["eval_sets"] == ["01-random", "02-mazes"]


def test_unknown_config_key_raises(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    text = (root / "configs" / "analysis" / "unexplained_vs_student.yaml").read_text(
        encoding="utf-8")
    path = tmp_path / "c.yaml"
    path.write_text(text + "extra: 1\n", encoding="utf-8")
    with pytest.raises(UnexplainedError, match="unknown keys"):
        load_config(path)
