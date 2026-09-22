"""Episode execution: plan, follow, record.

Each agent plans once with A*, ignoring every other agent, then walks its path.
pogema refuses any move into an occupied cell (all of its collision systems do;
see :mod:`mapf.metrics.collisions`), so a blocked agent simply stays where it is
and re-attempts the same move on the next step.  Because pogema never displaces
an agent -- an agent moves only as a result of its own action -- an agent is
always standing on either ``path[k]`` or ``path[k + 1]``, which is what makes
this simple path-following correct without re-planning.

Conflicts are recorded, never avoided.  Re-planning around other agents is a
later phase.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from mapf.config import ExperimentConfig
from mapf.env.scenario import Position, Scenario, action_for_move, build_scenario
from mapf.gitinfo import GitInfo
from mapf.metrics.collisions import find_edge_collisions, find_vertex_collisions
from mapf.metrics.episode import (
    collective_success_rate,
    count_stuck_agents,
    individual_success_rate,
    makespan,
    sum_of_costs,
)
from mapf.planners.a_star import AStarPlanner, PlanResult
from mapf.trace.writer import TRACE_SCHEMA_VERSION, build_trace

PLANNERS = {AStarPlanner.name: AStarPlanner}


class RunnerError(RuntimeError):
    """Raised when the environment behaves outside the runner's assumptions."""


@dataclass(frozen=True)
class EpisodeResult:
    """Everything one episode produced."""

    trace: dict[str, Any]
    metrics: dict[str, Any]
    scenario: Scenario
    plans: tuple[PlanResult, ...]

    @property
    def deterministic_metrics(self) -> dict[str, Any]:
        """The subset of metrics written into the trace (no wall-clock timings)."""
        return dict(self.trace["metrics"])


def _make_planner(name: str) -> AStarPlanner:
    try:
        return PLANNERS[name]()
    except KeyError:
        raise RunnerError(
            f"unknown planner {name!r}; known planners: {sorted(PLANNERS)}"
        ) from None


def _intended_positions(
    plans: tuple[PlanResult, ...],
    path_index: list[int],
    current: tuple[Position, ...],
) -> list[Position]:
    """Where each agent tries to be next: the following cell on its path, or its goal."""
    intended: list[Position] = []
    for agent_idx, plan in enumerate(plans):
        step = path_index[agent_idx]
        if step + 1 < len(plan.path):
            intended.append(plan.path[step + 1])
        else:
            intended.append(current[agent_idx])  # finished: hold position
    return intended


def run_episode(
    cfg: ExperimentConfig, git_info: GitInfo, *, verbose: bool = False
) -> EpisodeResult:
    """Plan and execute one full episode, returning its trace and metrics."""
    scenario = build_scenario(cfg)
    planner = _make_planner(cfg.planner.name)

    plan_start = time.perf_counter()
    plans = planner.plan_all(scenario.obstacles, scenario.starts, scenario.goals)
    planning_time = time.perf_counter() - plan_start

    num_agents = scenario.num_agents
    path_index = [0] * num_agents
    current = scenario.agent_positions()
    if current != scenario.starts:
        raise RunnerError("environment start positions changed before the first step")

    positions_per_step: list[tuple[Position, ...]] = [current]
    steps: list[dict[str, Any]] = [
        {"t": 0, "positions": [list(p) for p in current], "collisions": []}
    ]
    vertex_collisions = 0
    edge_collisions = 0

    sim_start = time.perf_counter()
    for step_idx in range(1, cfg.env.max_episode_steps + 1):
        if all(pos == goal for pos, goal in zip(current, scenario.goals)):
            break

        intended = _intended_positions(plans, path_index, current)
        vertex = find_vertex_collisions(intended)
        edge = find_edge_collisions(current, intended)
        vertex_collisions += len(vertex)
        edge_collisions += len(edge)
        collisions = sorted(set(vertex) | set(edge))

        actions = [
            action_for_move(current[i], intended[i]) for i in range(num_agents)
        ]
        scenario.env.step(actions)
        new_positions = scenario.agent_positions()

        for agent_idx in range(num_agents):
            moved_to = new_positions[agent_idx]
            if moved_to == intended[agent_idx] and moved_to != current[agent_idx]:
                path_index[agent_idx] += 1
            elif moved_to != current[agent_idx]:
                raise RunnerError(
                    f"agent {agent_idx} moved to {moved_to} at step {step_idx}, but "
                    f"was at {current[agent_idx]} and intended {intended[agent_idx]}; "
                    "the environment displaced an agent, which the runner assumes "
                    "cannot happen"
                )

        current = new_positions
        positions_per_step.append(current)
        steps.append(
            {
                "t": step_idx,
                "positions": [list(p) for p in current],
                "collisions": [list(pair) for pair in collisions],
            }
        )

        if verbose and step_idx % 25 == 0:
            arrived = sum(1 for p, g in zip(current, scenario.goals) if p == g)
            print(f"  step {step_idx}: {arrived}/{num_agents} on goal")

    sim_time = time.perf_counter() - sim_start

    goals = list(scenario.goals)
    deterministic_metrics: dict[str, Any] = {
        "success": collective_success_rate(positions_per_step, goals),
        "individual_success_rate": individual_success_rate(positions_per_step, goals),
        "sum_of_costs": sum_of_costs(positions_per_step, goals),
        "makespan": makespan(positions_per_step, goals),
        "vertex_collisions": vertex_collisions,
        "edge_collisions": edge_collisions,
        "total_collisions": vertex_collisions + edge_collisions,
        "stuck_agents": count_stuck_agents(
            positions_per_step, goals, cfg.metrics.stuck_threshold
        ),
        "stuck_threshold": cfg.metrics.stuck_threshold,
        "episode_length": len(positions_per_step) - 1,
        "lower_bound_sum_of_costs": sum(plan.cost for plan in plans),
        "lower_bound_makespan": max(plan.cost for plan in plans),
    }

    meta = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "map_name": cfg.env.map_name,
        "height": scenario.height,
        "width": scenario.width,
        "num_agents": num_agents,
        "seed": cfg.seed,
        "git_commit": git_info.commit,
        "git_dirty": git_info.dirty,
        "planner": cfg.planner.name,
        "collision_system": cfg.env.collision_system,
        "on_target": cfg.env.on_target,
        "max_episode_steps": cfg.env.max_episode_steps,
    }

    trace = build_trace(
        meta=meta,
        obstacles=scenario.obstacle_cells(),
        goals=[list(g) for g in scenario.goals],
        steps=steps,
        metrics=deterministic_metrics,
    )

    metrics = dict(deterministic_metrics)
    metrics["planning_time_sec"] = planning_time
    metrics["simulation_time_sec"] = sim_time
    metrics["nodes_expanded"] = sum(plan.expanded for plan in plans)

    return EpisodeResult(trace=trace, metrics=metrics, scenario=scenario, plans=plans)
