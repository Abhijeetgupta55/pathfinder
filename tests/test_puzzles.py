"""Gate 1 tests for the shared puzzle set."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from teach.instances import (
    build_evaluation_config,
    environment_settings,
    instantiate,
    iter_instances,
    layout_violations,
    summarise_counts,
)
from teach.puzzles import (
    MAX_MAP_SIDE,
    MapSpec,
    PuzzleError,
    generate_maps,
    load_config,
    load_forbidden_hashes,
    map_dimensions,
    map_hash,
    normalise_map,
    parse_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_CONFIG = REPO_ROOT / "configs" / "puzzles" / "pilot.yaml"
EVAL_CONFIGS = REPO_ROOT / "third_party" / "MAPF-GPT" / "eval_configs"


# A small set, so the suite stays fast. Same code path as the pilot.
SMALL = {
    "name": "unit",
    "maps": {
        "maze": {"count": 4, "size_min": 17, "size_max": 21,
                 "map_seed_start": 900_000,
                 "wall_components_min": 4, "wall_components_max": 8},
        "random": {"count": 4, "size_min": 17, "size_max": 21,
                   "map_seed_start": 950_000},
    },
    "instances": {"num_agents": [16], "instance_seeds": [0],
                  "max_regenerations": 50},
    "environment": {"on_target": "nothing", "collision_system": "soft",
                    "observation_type": "MAPF", "obs_radius": 5,
                    "max_episode_steps": 256},
}


@pytest.fixture(scope="module")
def small_config():
    return parse_config(SMALL)


@pytest.fixture(scope="module")
def forbidden():
    return load_forbidden_hashes(EVAL_CONFIGS)


@pytest.fixture(scope="module")
def small_maps(small_config, forbidden):
    maps, _ = generate_maps(small_config, forbidden_hashes=list(forbidden))
    return maps


# --- required test 1: disjoint from MAPF-GPT's evaluation maps ---------------


def test_no_generated_map_matches_a_mapf_gpt_eval_map(small_maps, forbidden):
    """Training on a map MAPF-GPT is evaluated on would leak the test set."""
    for spec in small_maps:
        assert map_hash(spec.grid) not in forbidden, (
            f"{spec.name} duplicates eval map {forbidden.get(map_hash(spec.grid))}"
        )


def test_forbidden_set_is_actually_populated(forbidden):
    """Guards the test above: an empty forbidden set would make it vacuous."""
    assert len(forbidden) > 100
    assert any("01-random" in name for name in forbidden.values())
    assert any("02-mazes" in name for name in forbidden.values())


def test_hashing_ignores_whitespace_only_differences():
    a = ".#.\n##.\n..."
    b = "  .#.  \n  ##.  \n  ...  "
    assert map_hash(a) == map_hash(b)
    assert normalise_map(b) == a


def test_hashing_separates_genuinely_different_maps():
    assert map_hash(".#.\n...") != map_hash("..#\n...")


# --- required test 2: size cap ----------------------------------------------


def test_every_map_is_within_the_size_cap(small_maps):
    for spec in small_maps:
        assert spec.height <= MAX_MAP_SIDE, f"{spec.name} is {spec.height} tall"
        assert spec.width <= MAX_MAP_SIDE, f"{spec.name} is {spec.width} wide"


def test_reported_dimensions_match_the_grid(small_maps):
    for spec in small_maps:
        assert map_dimensions(spec.grid) == (spec.height, spec.width)


def test_config_rejects_a_size_over_the_cap():
    bad = {**SMALL, "maps": {"random": {"count": 1, "size_min": 17,
                                        "size_max": MAX_MAP_SIDE + 1,
                                        "map_seed_start": 1}}}
    with pytest.raises(PuzzleError, match="size_min <= size_max"):
        parse_config(bad)


# --- required test 3: per-instance starts and goals --------------------------


def test_starts_and_goals_are_distinct_and_separate(small_config, small_maps):
    settings = environment_settings(small_config)
    for spec in small_maps:
        for num_agents in small_config.num_agents:
            for seed in small_config.seeds_by_robot_count[num_agents]:
                layout = instantiate(spec.grid, num_agents, seed, settings)
                assert layout_violations(layout, num_agents) == [], (
                    f"{spec.name} / {num_agents} agents / seed {seed}"
                )


def test_layout_violations_detects_each_fault():
    from teach.instances import InstanceLayout

    ok = InstanceLayout(starts=((0, 0), (1, 1)), goals=((2, 2), (3, 3)))
    assert layout_violations(ok, 2) == []

    dup_starts = InstanceLayout(starts=((0, 0), (0, 0)), goals=((2, 2), (3, 3)))
    assert any("duplicate start" in p for p in layout_violations(dup_starts, 2))

    dup_goals = InstanceLayout(starts=((0, 0), (1, 1)), goals=((2, 2), (2, 2)))
    assert any("duplicate goal" in p for p in layout_violations(dup_goals, 2))

    on_goal = InstanceLayout(starts=((0, 0), (1, 1)), goals=((0, 0), (3, 3)))
    assert any("starts on its goal" in p for p in layout_violations(on_goal, 2))

    wrong_count = InstanceLayout(starts=((0, 0),), goals=((2, 2),))
    assert any("expected 2 starts" in p for p in layout_violations(wrong_count, 2))


# --- required test 4: reproducibility ---------------------------------------


def test_building_an_instance_twice_gives_identical_starts_and_goals(
    small_config, small_maps
):
    settings = environment_settings(small_config)
    spec = small_maps[0]
    first = instantiate(spec.grid, 16, 0, settings)
    second = instantiate(spec.grid, 16, 0, settings)
    assert first.starts == second.starts
    assert first.goals == second.goals


def test_map_generation_is_reproducible(small_config, forbidden):
    first, _ = generate_maps(small_config, forbidden_hashes=list(forbidden))
    second, _ = generate_maps(small_config, forbidden_hashes=list(forbidden))
    assert [m.name for m in first] == [m.name for m in second]
    assert [m.grid for m in first] == [m.grid for m in second]


def test_a_rejected_map_is_replaced_not_fatal(small_config, forbidden):
    """The validator path must draw another seed, not crash the build.

    The pilot set happens to reject nothing, so this drives the path directly by
    failing the first two candidates of each kind.
    """
    seen: list[str] = []

    def reject_first_two(spec: MapSpec) -> list[str]:
        seen.append(spec.name)
        offset = spec.map_seed - small_config.kinds[spec.kind].map_seed_start
        return ["synthetic rejection"] if offset < 2 else []

    maps, rejected = generate_maps(
        small_config, forbidden_hashes=list(forbidden), validator=reject_first_two
    )

    assert len(maps) == small_config.num_maps, "build must still reach full count"
    assert len(rejected) == 4, f"expected 2 rejects per kind, got {rejected}"
    assert all(reason == "synthetic rejection" for _, reason in rejected)
    for kind, cfg in small_config.kinds.items():
        kept = [m.map_seed for m in maps if m.kind == kind]
        assert min(kept) == cfg.map_seed_start + 2, (
            f"{kind} should have skipped the first two reserved seeds, got {kept}"
        )


def test_build_raises_when_regenerations_are_exhausted(forbidden):
    """If every candidate is rejected, fail loudly rather than return a short set."""
    config = parse_config({**SMALL, "instances": {**SMALL["instances"],
                                                  "max_regenerations": 3}})
    with pytest.raises(PuzzleError, match="only produced"):
        generate_maps(config, forbidden_hashes=list(forbidden),
                      validator=lambda spec: ["always rejected"])


def test_different_seeds_give_different_layouts(small_config, small_maps):
    settings = environment_settings(small_config)
    spec = small_maps[0]
    assert (instantiate(spec.grid, 16, 0, settings).starts
            != instantiate(spec.grid, 16, 1, settings).starts)


# --- added: shape distribution varies in BOTH dimensions ---------------------


@pytest.fixture(scope="module")
def pilot_maps():
    """The real pilot set, which is large enough to show the shape spread."""
    config = load_config(PILOT_CONFIG)
    forbidden = load_forbidden_hashes(EVAL_CONFIGS)
    maps, _ = generate_maps(config, forbidden_hashes=list(forbidden))
    return maps


def test_both_dimensions_vary(pilot_maps):
    """The MAPF-GPT generator pins height to size_max; ours must not."""
    heights = {m.height for m in pilot_maps}
    widths = {m.width for m in pilot_maps}
    assert len(heights) > 1, f"height never varies: {heights}"
    assert len(widths) > 1, f"width never varies: {widths}"


def test_shapes_are_not_all_square(pilot_maps):
    """Varying both dimensions independently must produce non-square maps."""
    non_square = [m for m in pilot_maps if m.height != m.width]
    assert non_square, "every map is square; dimensions are not independent"


def test_dimensions_stay_in_the_configured_range(pilot_maps):
    for spec in pilot_maps:
        assert 17 <= spec.height <= 21
        assert 17 <= spec.width <= 21


def test_mazes_are_odd_sized_in_both_dimensions(pilot_maps):
    """MazeGenerator rounds each dimension up to odd; pin that behaviour."""
    mazes = [m for m in pilot_maps if m.kind == "maze"]
    assert mazes
    for spec in mazes:
        assert spec.height % 2 == 1, f"{spec.name} height {spec.height} is even"
        assert spec.width % 2 == 1, f"{spec.name} width {spec.width} is even"


def test_random_maps_use_even_sizes_too(pilot_maps):
    """Random maps are not restricted to odd sizes, unlike mazes."""
    randoms = [m for m in pilot_maps if m.kind == "random"]
    assert randoms
    sizes = {m.height for m in randoms} | {m.width for m in randoms}
    assert any(s % 2 == 0 for s in sizes), f"no even dimension among {sorted(sizes)}"


# --- map content and set structure ------------------------------------------


def test_maps_use_only_free_and_obstacle_characters(small_maps):
    for spec in small_maps:
        assert set(spec.grid) <= {".", "#", "\n"}


def test_map_names_are_unique_and_namespaced(pilot_maps):
    names = [m.name for m in pilot_maps]
    assert len(set(names)) == len(names)
    assert all(n.startswith("teach-") for n in names)


def test_generated_maps_are_mutually_distinct(pilot_maps):
    hashes = [map_hash(m.grid) for m in pilot_maps]
    assert len(set(hashes)) == len(hashes)


def test_map_seeds_come_from_the_reserved_ranges(pilot_maps):
    config = load_config(PILOT_CONFIG)
    for spec in pilot_maps:
        start = config.kinds[spec.kind].map_seed_start
        assert start <= spec.map_seed < start + config.kinds[spec.kind].count \
            + config.max_regenerations


def test_pilot_instance_count_matches_the_config():
    config = load_config(PILOT_CONFIG)
    assert config.num_instances == config.num_maps * 3
    assert config.num_agents == (16, 24, 32)


def test_counts_table_adds_up(pilot_maps):
    config = load_config(PILOT_CONFIG)
    summary = summarise_counts(config, pilot_maps)
    assert summary["total_maps"] == len(pilot_maps)
    assert summary["total_instances"] == len(list(iter_instances(config, pilot_maps)))


# --- the evaluation config we hand to pogema-toolbox -------------------------


def test_evaluation_config_has_the_fixed_environment(pilot_maps):
    config = load_config(PILOT_CONFIG)
    built = build_evaluation_config(config, pilot_maps)
    env = built["environment"]
    assert env["on_target"] == "nothing"
    assert env["collision_system"] == "soft"
    assert env["observation_type"] == "MAPF"
    assert env["obs_radius"] == 5
    assert env["max_episode_steps"] == 256
    assert env["num_agents"]["grid_search"] == [16, 24, 32]
    assert env["map_name"]["grid_search"] == [m.name for m in pilot_maps]
    assert built["algorithms"] == {}


def test_evaluation_config_round_trips_through_yaml(pilot_maps):
    config = load_config(PILOT_CONFIG)
    built = build_evaluation_config(config, pilot_maps)
    assert yaml.safe_load(yaml.safe_dump(built)) == built


def test_evaluation_config_rejects_an_empty_map_set():
    config = load_config(PILOT_CONFIG)
    with pytest.raises(PuzzleError, match="no maps"):
        build_evaluation_config(config, [])


# --- config validation -------------------------------------------------------


def test_unknown_config_key_raises():
    with pytest.raises(PuzzleError, match="unknown key"):
        parse_config({**SMALL, "learning_rate": 0.1})


def test_missing_config_key_raises():
    bad = {k: v for k, v in SMALL.items() if k != "environment"}
    with pytest.raises(PuzzleError, match="missing required key 'environment'"):
        parse_config(bad)


def test_unknown_map_kind_raises():
    bad = {**SMALL, "maps": {"warehouse": {"count": 1, "size_min": 17,
                                           "size_max": 21, "map_seed_start": 1}}}
    with pytest.raises(PuzzleError, match="unknown map kind"):
        parse_config(bad)


def test_overlapping_reserved_seed_ranges_raise():
    bad = {**SMALL, "maps": {
        "maze": {"count": 4, "size_min": 17, "size_max": 21, "map_seed_start": 1000},
        "random": {"count": 4, "size_min": 17, "size_max": 21, "map_seed_start": 1001},
    }}
    with pytest.raises(PuzzleError, match="overlap"):
        parse_config(bad)


def test_ragged_map_raises():
    with pytest.raises(PuzzleError, match="ragged map"):
        map_dimensions("...\n..")


def test_unsupported_character_raises():
    with pytest.raises(PuzzleError, match="unsupported character"):
        map_dimensions("..@\n...")


def test_pilot_config_is_valid():
    config = load_config(PILOT_CONFIG)
    assert config.name == "pilot"
    assert set(config.kinds) == {"maze", "random"}


# --- nesting: the full set must not be three readings of one sample ---------

FULL_CONFIG = REPO_ROOT / "configs" / "puzzles" / "full.yaml"


def test_pilot_is_nested_and_says_so():
    """The pilot shares one seed across robot counts, so it IS nested."""
    assert load_config(PILOT_CONFIG).is_nested is True


def test_full_set_is_not_nested():
    config = load_config(FULL_CONFIG)
    assert config.is_nested is False
    seeds = [config.seeds_by_robot_count[n] for n in config.num_agents]
    assert len(set(seeds)) == len(seeds), "each robot count needs its own seed"


def test_full_set_sizing():
    config = load_config(FULL_CONFIG)
    assert config.num_maps == 400
    assert config.num_instances == 1200
    assert config.kinds["maze"].count == config.kinds["random"].count, "50/50 split"


def test_full_set_map_seeds_are_disjoint_from_the_pilot():
    pilot, full = load_config(PILOT_CONFIG), load_config(FULL_CONFIG)
    for kind in ("maze", "random"):
        p, f = pilot.kinds[kind], full.kinds[kind]
        pilot_span = range(p.map_seed_start,
                           p.map_seed_start + p.count + pilot.max_regenerations)
        full_span = range(f.map_seed_start,
                          f.map_seed_start + f.count + full.max_regenerations)
        assert not (set(pilot_span) & set(full_span)), f"{kind} seed ranges overlap"


def test_sharing_seeds_across_robot_counts_is_rejected():
    bad = {**SMALL, "instances": {"num_agents": [16, 24],
                                  "seeds_by_robot_count": {16: [7], 24: [7]},
                                  "max_regenerations": 10}}
    with pytest.raises(PuzzleError, match="same seeds, which makes the instances nested"):
        parse_config(bad)


def test_declaring_both_seed_forms_is_rejected():
    bad = {**SMALL, "instances": {"num_agents": [16], "instance_seeds": [0],
                                  "seeds_by_robot_count": {16: [1]}}}
    with pytest.raises(PuzzleError, match="exactly one of"):
        parse_config(bad)


def test_missing_robot_count_in_seed_map_is_rejected():
    bad = {**SMALL, "instances": {"num_agents": [16, 24],
                                  "seeds_by_robot_count": {16: [1]}}}
    with pytest.raises(PuzzleError, match="missing robot count 24"):
        parse_config(bad)


def test_distinct_seeds_actually_break_the_prefix_relationship():
    """The real check: a 16-robot layout must not be the head of the 24-robot one.

    This is what nesting means in practice, and it is why bootstrapping over
    instances rather than maps would understate the variance.
    """
    config = parse_config({
        **SMALL,
        "maps": {"random": {"count": 2, "size_min": 17, "size_max": 21,
                            "map_seed_start": 960_000}},
        "instances": {"num_agents": [16, 24],
                      "seeds_by_robot_count": {16: [5000016], 24: [5000024]},
                      "max_regenerations": 20},
    })
    maps, _ = generate_maps(config)
    settings = environment_settings(config)
    for spec in maps:
        small = instantiate(spec.grid, 16, 5000016, settings)
        large = instantiate(spec.grid, 24, 5000024, settings)
        assert list(large.starts[:16]) != list(small.starts), (
            f"{spec.name}: 16-robot instance is a prefix of the 24-robot one"
        )


def test_shared_seeds_do_produce_the_prefix_relationship():
    """Confirms the test above is detecting something real, not always true."""
    config = parse_config({
        **SMALL,
        "maps": {"random": {"count": 2, "size_min": 17, "size_max": 21,
                            "map_seed_start": 970_000}},
        "instances": {"num_agents": [16, 24], "instance_seeds": [11],
                      "max_regenerations": 20},
    })
    maps, _ = generate_maps(config)
    settings = environment_settings(config)
    nested_count = sum(
        list(instantiate(s.grid, 24, 11, settings).starts[:16])
        == list(instantiate(s.grid, 16, 11, settings).starts)
        for s in maps
    )
    assert nested_count == len(maps), "a shared seed should nest every map"
