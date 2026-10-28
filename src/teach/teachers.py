"""The three teachers, plus an independent-A* baseline that is not one.

Every adapter only implements ``solve``; planning once, plan checking, move
conversion and the planned-moves copy all live in :mod:`teach.teacher_base`.

None of these reimplement their algorithm. LaCAM is the shared library MAPF-GPT
builds, EECBS is the upstream binary driven over files, PIBT is the vendored
reference implementation.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path as FsPath
from typing import Literal, Sequence

import numpy as np

from teach.plan_check import Position
from teach.teacher_base import TeacherBase, TeacherConfigBase, TeacherError


def grid_to_movingai(free: np.ndarray) -> str:
    """Render a free-cell grid as a MovingAI ``.map`` file.

    Byte-for-byte the format ``LacamInference.act`` builds: ``@`` for blocked,
    ``.`` for free, with the height/width header.
    """
    rows = ["".join("@" if not cell else "." for cell in row) for row in free]
    return f"type octile\nheight {free.shape[0]}\nwidth {free.shape[1]}\nmap\n" + "\n".join(rows)


def scenario_to_movingai(
    starts: Sequence[Position], goals: Sequence[Position], shape: tuple[int, int]
) -> str:
    """Render a scenario as a MovingAI ``.scen`` file.

    Copied from ``LacamAgent.format_task_string``, including two quirks:

    - the start and goal are written column-first (``xy[1]`` then ``xy[0]``),
      because the format's x is a column;
    - ``shape[0]`` (the height) is written into the field the spec calls width,
      and vice versa. Harmless for both consumers here -- LaCAM reads the map
      from the .map file, and EECBS's ``Instance.cpp`` explicitly skips those two
      columns -- but it is wrong by the spec, and it only shows on non-square
      maps, which ours are.
    """
    lines = ["version 1"]
    for index, (start, goal) in enumerate(zip(starts, goals)):
        lines.append(
            f"{index}\ttmp.map\t{shape[0]}\t{shape[1]}\t"
            f"{start[1]}\t{start[0]}\t{goal[1]}\t{goal[0]}\t1"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# LaCAM
# ---------------------------------------------------------------------------


class LacamTeacherConfig(TeacherConfigBase):
    """LaCAM settings. ``timeouts`` is tried in order until one succeeds."""

    name: Literal["LaCAM"] = "LaCAM"
    timeouts: list = [10.0]
    lacam_lib_path: str = "lacam/liblacam.so"


class LacamTeacher(TeacherBase):
    """Wraps MAPF-GPT's ``LacamInference`` without editing it.

    We call the shared library and its parser directly rather than
    ``LacamInference.act``, because ``act`` consumes the paths as it converts
    them to actions and we need the paths themselves for the plan checker.

    LaCAM is from Okumura, "LaCAM: Search-Based Algorithm for Quick Multi-Agent
    Pathfinding", AAAI 2023; the bundled solver is lacam3.
    """

    name = "LaCAM"

    def __init__(self, cfg: LacamTeacherConfig) -> None:
        super().__init__(cfg)
        self.cfg: LacamTeacherConfig = cfg
        _ensure_mapf_gpt_importable()
        from lacam.inference import LacamInference, LacamInferenceConfig

        # ctypes.CDLL resolves a relative path against the working directory,
        # and the dask workers do not share ours. Resolve it here instead.
        lib_path = FsPath(cfg.lacam_lib_path)
        if not lib_path.is_absolute():
            lib_path = _repo_root() / lib_path
        if not lib_path.is_file():
            raise TeacherError(
                f"liblacam.so not found at {lib_path}; it is built on first import "
                "of lacam.inference inside third_party/MAPF-GPT"
            )

        self._inference = LacamInference(
            LacamInferenceConfig(
                timeouts=list(cfg.timeouts), lacam_lib_path=str(lib_path)
            )
        )

    def solve(
        self, free: np.ndarray, starts: Sequence[Position], goals: Sequence[Position]
    ) -> list[list[Position]] | None:
        map_text = grid_to_movingai(free)
        scen_text = scenario_to_movingai(starts, goals, free.shape)
        solved, raw = self._inference.lacam_lib.run_lacam(
            map_text, scen_text, len(starts), list(self.cfg.timeouts)
        )
        if not solved:
            return None
        parsed = self._inference._parse_data(raw)
        if parsed is None:
            return None
        return [[(int(r), int(c)) for r, c in path] for path in parsed]


class LacamFastTeacherConfig(LacamTeacherConfig):
    """LaCAM with a 1-second budget instead of 10.

    lacam3 is anytime: it finds a first solution quickly and spends the rest of
    its budget refining it, so a shorter budget gives rougher plans from the
    same algorithm, which still sees the whole map.
    """

    name: Literal["LaCAM-fast"] = "LaCAM-fast"
    timeouts: list = [1.0]


class LacamFastTeacher(LacamTeacher):
    """The fourth teacher: :class:`LacamTeacher` under a 1-second budget."""

    name = "LaCAM-fast"


# ---------------------------------------------------------------------------
# EECBS
# ---------------------------------------------------------------------------

_AGENT_LINE = re.compile(r"^Agent\s+(\d+)\s*:\s*(.*)$")
_CELL = re.compile(r"\((\d+)\s*,\s*(\d+)\)")


class EecbsTeacherConfig(TeacherConfigBase):
    """EECBS settings. ``suboptimality`` is the bounded-suboptimality factor w."""

    name: Literal["EECBS"] = "EECBS"
    binary: str = "third_party/EECBS/eecbs"
    time_limit: float = 60.0
    suboptimality: float = 1.2


class EecbsTeacher(TeacherBase):
    """Drives the upstream EECBS binary over temporary files.

    EECBS is from Li, Ruml and Koenig, "EECBS: A Bounded-Suboptimal Search for
    Multi-Agent Path Finding", AAAI 2021.

    Each puzzle gets its own temporary directory. EECBS writes ``paths.txt``
    only when it solves the instance, so a stale file from a previous puzzle
    would otherwise be read as a solution for this one.
    """

    name = "EECBS"

    def __init__(self, cfg: EecbsTeacherConfig) -> None:
        super().__init__(cfg)
        self.cfg: EecbsTeacherConfig = cfg
        self._binary = FsPath(cfg.binary)
        if not self._binary.is_absolute():
            self._binary = _repo_root() / cfg.binary
        if not self._binary.is_file():
            raise TeacherError(
                f"EECBS binary not found at {self._binary}; build it with "
                "cmake . && make in third_party/EECBS"
            )

    def solve(
        self, free: np.ndarray, starts: Sequence[Position], goals: Sequence[Position]
    ) -> list[list[Position]] | None:
        with tempfile.TemporaryDirectory(prefix="eecbs_") as workdir:
            work = FsPath(workdir)
            map_path = work / "instance.map"
            scen_path = work / "instance.scen"
            paths_path = work / "paths.txt"
            stats_path = work / "stats.csv"

            map_path.write_text(grid_to_movingai(free), encoding="utf-8")
            scen_path.write_text(
                scenario_to_movingai(starts, goals, free.shape), encoding="utf-8"
            )

            command = [
                str(self._binary),
                "-m", str(map_path),
                "-a", str(scen_path),
                "-o", str(stats_path),
                f"--outputPaths={paths_path}",
                "-k", str(len(starts)),
                "-t", str(self.cfg.time_limit),
                f"--suboptimality={self.cfg.suboptimality}",
            ]
            subprocess.run(
                command, capture_output=True, text=True, check=False,
                timeout=self.cfg.time_limit + 30,
            )

            # The only signal that matters: EECBS writes paths.txt iff it solved.
            if not paths_path.is_file():
                return None
            return parse_eecbs_paths(
                paths_path.read_text(encoding="utf-8"), len(starts)
            )


def parse_eecbs_paths(text: str, num_robots: int) -> list[list[Position]] | None:
    """Parse ``Agent i: (r,c)->(r,c)->...`` into one path per robot.

    Returns:
        Paths in robot-index order, or ``None`` if the file does not describe
        every robot (a truncated or partial write is not a solution).
    """
    by_robot: dict[int, list[Position]] = {}
    for line in text.splitlines():
        match = _AGENT_LINE.match(line.strip())
        if match is None:
            continue
        index = int(match.group(1))
        cells = [(int(r), int(c)) for r, c in _CELL.findall(match.group(2))]
        if not cells:
            return None
        by_robot[index] = cells

    if len(by_robot) != num_robots or set(by_robot) != set(range(num_robots)):
        return None
    return [by_robot[i] for i in range(num_robots)]


# ---------------------------------------------------------------------------
# PIBT
# ---------------------------------------------------------------------------


class PibtTeacherConfig(TeacherConfigBase):
    """PIBT settings. ``solver_seed`` drives its tie-breaking."""

    name: Literal["PIBT"] = "PIBT"
    solver_seed: int = 0
    max_timestep: int = 256


class PibtTeacher(TeacherBase):
    """Vendored pypibt, unmodified. See ``src/teach/vendor/pypibt/``.

    PIBT is from Okumura, Machida, Defago and Tamura, "Priority Inheritance with
    Backtracking for Iterative Multi-agent Path Finding", IJCAI 2019.

    PIBT always returns a sequence of configurations; it has no notion of
    failure. The instance counts as solved only when the final configuration
    equals the goals.
    """

    name = "PIBT"

    def __init__(self, cfg: PibtTeacherConfig) -> None:
        super().__init__(cfg)
        self.cfg: PibtTeacherConfig = cfg

    def solve(
        self, free: np.ndarray, starts: Sequence[Position], goals: Sequence[Position]
    ) -> list[list[Position]] | None:
        from teach.vendor.pypibt.pibt import PIBT

        solver = PIBT(
            np.asarray(free, dtype=bool),
            [tuple(s) for s in starts],
            [tuple(g) for g in goals],
            seed=self.cfg.solver_seed,
        )
        configs = solver.run(max_timestep=self.cfg.max_timestep)
        if not configs:
            return None
        if [tuple(c) for c in configs[-1]] != [tuple(g) for g in goals]:
            return None  # ran out of time before everyone arrived
        return [
            [(int(config[robot][0]), int(config[robot][1])) for config in configs]
            for robot in range(len(starts))
        ]


# ---------------------------------------------------------------------------
# baseline: independent A*, which is NOT a teacher
# ---------------------------------------------------------------------------


class IndependentAStarConfig(TeacherConfigBase):
    """The jamming baseline. Plan checking is off by design."""

    name: Literal["IndependentAStar"] = "IndependentAStar"
    check_plans: bool = False


class IndependentAStarBaseline(TeacherBase):
    """Each robot takes its own shortest path and ignores every other robot.

    This is a baseline, not a teacher: its "plans" collide by construction, so
    it deliberately skips the plan checker (``check_plans: False``) and its
    violations are recorded rather than raised. It exists to show what the
    environment does to an uncoordinated plan -- robots jam, and pogema's soft
    collision system silently turns their blocked moves into waits.

    Reuses the A* in ``src/mapf/planners`` rather than a second implementation.
    """

    name = "IndependentAStar"

    def __init__(self, cfg: IndependentAStarConfig) -> None:
        super().__init__(cfg)
        self.cfg: IndependentAStarConfig = cfg

    def solve(
        self, free: np.ndarray, starts: Sequence[Position], goals: Sequence[Position]
    ) -> list[list[Position]] | None:
        from mapf.planners.a_star import AStarPlanner, PathNotFoundError

        obstacles = (~np.asarray(free, dtype=bool)).astype(np.int64)
        planner = AStarPlanner()
        paths: list[list[Position]] = []
        for start, goal in zip(starts, goals):
            try:
                result = planner.plan(obstacles, tuple(start), tuple(goal))
            except PathNotFoundError:
                return None
            paths.append([(int(r), int(c)) for r, c in result.path])
        return paths


def _repo_root() -> FsPath:
    return FsPath(__file__).resolve().parents[2]


def _ensure_mapf_gpt_importable() -> None:
    """Put the MAPF-GPT root on sys.path so ``lacam.inference`` can be imported.

    CLAUDE.md requires MAPF-GPT *entry points* to be run with that directory as
    the working directory, because they resolve data paths relative to it. This
    is library use rather than an entry point -- we only want the module -- and
    the one path it reads, ``liblacam.so``, we pass absolutely. Adding the root
    to sys.path lets the teachers be imported from anywhere, tests included.
    """
    root = _repo_root() / "third_party" / "MAPF-GPT"
    if not (root / "lacam" / "inference.py").is_file():
        raise TeacherError(
            f"MAPF-GPT not found at {root}; run scripts/setup_third_party.sh"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


#: Every adapter, by the name used in configs and result files.
TEACHERS: dict[str, tuple[type[TeacherBase], type[TeacherConfigBase]]] = {
    "LaCAM": (LacamTeacher, LacamTeacherConfig),
    "LaCAM-fast": (LacamFastTeacher, LacamFastTeacherConfig),
    "EECBS": (EecbsTeacher, EecbsTeacherConfig),
    "PIBT": (PibtTeacher, PibtTeacherConfig),
    "IndependentAStar": (IndependentAStarBaseline, IndependentAStarConfig),
}
