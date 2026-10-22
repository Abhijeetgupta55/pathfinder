"""Common machinery for the teachers, mirroring ``LacamInference``'s interface.

A teacher is a pogema-toolbox algorithm: the toolbox calls ``reset_states`` then
``act`` once per step. Ours plan once, on the first ``act``, and then play the
plan back move by move.

Coordinates throughout are pogema's **padded** frame, the one
``observations[0]["global_obstacles"]`` and ``global_xy`` are expressed in
(padding = ``obs_radius``). ``LacamInference`` works in the same frame, so every
teacher sees identical input and the plan checker validates in that frame too.
Stripping the padding happens once, at the edge, in ``to_replay.py``.

Why planned moves are copied
----------------------------
pogema's ``soft`` collision system rewrites the action list **in place**: a move
it refuses becomes a 0 (see ``Pogema.move_agents`` and ``_revert_action``). The
list ``act`` returns is the same object that gets rewritten, and ``LogActions``
appends from it *after* the step, which is exactly what makes ``made_actions``
the executed moves rather than the requested ones. So a teacher that compared
its intentions against the list it handed over would be comparing a list with
itself and would always agree. ``planned_moves`` is therefore built from the
paths and stored as its own immutable copy, and ``act`` returns a fresh list
every step.
"""

from __future__ import annotations

import time
from typing import Any, Literal, Sequence

import numpy as np
from pogema_toolbox.algorithm_config import AlgoBase
from pydantic import Extra

from teach.plan_check import Path, Position, assert_valid, check_plan

#: ``MOVES[action] == (d_row, d_col)``; index 0 is "wait". This is pogema's
#: encoding (``pogema.utils.CommonSettings.MOVES``) and is asserted against it.
MOVES: tuple[Position, ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_BY_DELTA: dict[Position, int] = {delta: i for i, delta in enumerate(MOVES)}
WAIT_ACTION = 0


class TeacherError(RuntimeError):
    """Raised when a teacher cannot be run as configured."""


class TeacherConfigBase(AlgoBase, extra=Extra.forbid):
    """Settings shared by every teacher."""

    #: Checking every plan is the point of the exercise; off only for the
    #: deliberately-invalid baseline.
    check_plans: bool = True


def moves_from_path(path: Path) -> list[int]:
    """Convert a path to the action that produces each step.

    Raises:
        TeacherError: if two consecutive cells are not a wait or a single
            4-neighbour move, which means the solver returned something the
            environment cannot execute.
    """
    moves: list[int] = []
    for before, after in zip(path, path[1:]):
        delta = (after[0] - before[0], after[1] - before[1])
        try:
            moves.append(ACTION_BY_DELTA[delta])
        except KeyError:
            raise TeacherError(
                f"{tuple(before)} -> {tuple(after)} is not a legal single step"
            ) from None
    return moves


def verify_move_encoding() -> None:
    """Fail loudly if pogema's action encoding ever changes under us."""
    from pogema import GridConfig

    actual = tuple(tuple(m) for m in GridConfig().MOVES)
    if actual != MOVES:
        raise TeacherError(
            f"pogema MOVES changed: expected {MOVES}, got {actual}. "
            "teach.teacher_base must be updated."
        )


class TeacherBase:
    """Plan once, then replay the plan one step at a time."""

    #: Set by each adapter; also the key used in result files.
    name: str = "Teacher"

    def __init__(self, cfg: TeacherConfigBase) -> None:
        self.cfg = cfg
        verify_move_encoding()
        self._reset()

    # -- the solver hook ---------------------------------------------------

    def solve(
        self,
        free: np.ndarray,
        starts: Sequence[Position],
        goals: Sequence[Position],
    ) -> list[list[Position]] | None:
        """Plan for every robot, or return None if the instance is unsolved.

        Args:
            free: ``(H, W)`` boolean array, True where a robot may stand.
            starts: Start cell per robot, padded frame.
            goals: Goal cell per robot, padded frame.

        Returns:
            One path per robot, each starting at its start, or ``None`` when the
            solver failed or timed out. Returning ``None`` is the only permitted
            failure: it is recorded as unsolved, never dropped.
        """
        raise NotImplementedError

    # -- pogema-toolbox algorithm interface --------------------------------

    def reset_states(self) -> None:
        self._reset()

    def act(
        self,
        observations: Sequence[dict[str, Any]],
        rewards: Any = None,
        dones: Any = None,
        info: Any = None,
        skip_agents: Any = None,
    ) -> list[int]:
        """Return this step's action for every robot."""
        if self.planned_moves is None:
            self._plan(observations)
        assert self.planned_moves is not None  # set by _plan

        step = self._step
        self._step += 1
        # A fresh list every call: pogema rewrites whatever it is handed.
        return [
            moves[step] if step < len(moves) else WAIT_ACTION
            for moves in self.planned_moves
        ]

    def after_step(self, dones: Any) -> None:
        return None

    def after_reset(self) -> None:
        return None

    def get_additional_info(self) -> dict[str, Any]:
        """Per-episode facts the runner merges into the results."""
        return {
            "rl_used": 0.0,
            "teacher": self.name,
            "solved_by_teacher": bool(self.solved),
            "solve_seconds": self.solve_seconds,
            "planned_actions": [list(m) for m in (self.planned_moves or ())],
            "plan_violations": [str(v) for v in self.violations],
        }

    # -- internals ---------------------------------------------------------

    def _reset(self) -> None:
        self.planned_moves: tuple[tuple[int, ...], ...] | None = None
        self.paths: list[list[Position]] | None = None
        self.solved: bool | None = None
        self.solve_seconds: float | None = None
        self.violations: list[Any] = []
        self._step = 0

    @staticmethod
    def read_instance(
        observations: Sequence[dict[str, Any]]
    ) -> tuple[np.ndarray, list[Position], list[Position]]:
        """Pull the free-cell grid, starts and goals out of a MAPF observation."""
        try:
            obstacles = np.asarray(observations[0]["global_obstacles"])
            starts = [tuple(int(v) for v in o["global_xy"]) for o in observations]
            goals = [tuple(int(v) for v in o["global_target_xy"]) for o in observations]
        except KeyError as exc:
            raise TeacherError(
                f"observation is missing {exc}; teachers need observation_type: MAPF"
            ) from None
        free = obstacles == 0
        return free, starts, goals  # type: ignore[return-value]

    def _plan(self, observations: Sequence[dict[str, Any]]) -> None:
        free, starts, goals = self.read_instance(observations)

        started = time.perf_counter()
        paths = self.solve(free, starts, goals)
        self.solve_seconds = time.perf_counter() - started

        if paths is None:
            # Unsolved: everybody holds position for the whole episode. Recorded,
            # not dropped.
            self.solved = False
            self.paths = [[start] for start in starts]
        else:
            self.solved = True
            self.paths = [[tuple(int(v) for v in cell) for cell in p] for p in paths]
            if self.cfg.check_plans:
                assert_valid(free, starts, goals, self.paths,
                             context=f"{self.name} plan")
            else:
                self.violations = check_plan(free, starts, goals, self.paths)

        self.planned_moves = tuple(tuple(moves_from_path(p)) for p in self.paths)


def run_episode_recording_plan(env: Any, algo: TeacherBase) -> dict[str, Any]:
    """Run one episode, merging the teacher's own record into the results.

    The toolbox's default ``run_episode`` only keeps what the environment puts in
    ``infos``, which loses the teacher's planned moves -- and those are exactly
    what the planned-vs-logged check needs.
    """
    from pogema_toolbox.results_holder import ResultsHolder

    algo.reset_states()
    holder = ResultsHolder()
    observations, _ = env.reset(seed=env.grid_config.seed)
    while True:
        observations, _, terminated, truncated, infos = env.step(algo.act(observations))
        holder.after_step(infos)
        if all(terminated) or all(truncated):
            break
    results = holder.get_final()
    results.update(algo.get_additional_info())
    return results
