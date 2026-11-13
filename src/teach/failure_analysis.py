"""Rule-based classifier for why a MAPF-GPT student failed to solve an episode.

Part 1 of Task 2 (see ``results/README.md``): four failure types, each written
as an if-then rule over positional facts recoverable from a reconstructed
episode (``teach.load_rollouts.Episode``). No action log beyond what already
produced ``episode.paths`` is used: the students' ``-sampled`` records carry
only ``made_actions`` (the moves pogema actually executed, after its soft
collision system rewrites a refused move to a wait), never a separate
"intended" move, so a rule that needed the robot's original intention would
have nothing to read. This matches ``results/README.md``'s own framing of
Part 1: all four categories are decidable from ``ep.paths``, ``ep.goals`` and
``ep.free`` alone.

Facts every rule below is built from:

- ``Episode.stuck_robots(window)`` -- hasn't moved for the last ``window``
  steps and is not on its goal.
- ``oscillates`` -- moves, but only between the same two cells, for the whole
  tail window: motion without progress, which is why it needs its own test
  rather than reusing the unmoved-window rule.
- the robot's *blocking neighbour* -- the cell it would need to step into next
  to get closer to its goal, found by BFS on the free grid rather than guessed
  from a straight line (a straight-line guess can point into a wall), and
  whoever is sitting there at the end of the episode.
- ``is_narrow_passage`` -- a cell with at most two free orthogonal neighbours:
  the structural fact that turns a face-off into a corridor stand-off rather
  than two robots that could simply route around each other.

Priority order below (first match wins, matching an if-then expert system
rather than a learned classifier):

1. ``back_and_forth`` -- moving, not arrived, oscillating. Checked first
   because an oscillating robot is, by definition, not "unmoved", and would
   never be reached by the stuck-robot rules that follow.
2. ``goal_blocking`` -- stuck, and the blocking neighbour is itself stationary
   and standing on *its own* goal ("the robot in front is on its goal").
3. ``head_on`` -- stuck, the blocking neighbour is also stuck and not on its
   own goal ("a neighbour is also waiting"), the two face each other
   symmetrically (each blocks the other's next step), and both cells are
   narrow passages.
4. ``deadlock`` -- stuck, blocking neighbour also stuck and not on its own
   goal, but the symmetric/narrow conditions above do not both hold -- covers
   chains and junctions, not only a single corridor stand-off.
5. ``other`` -- stuck (or simply unfinished) with no identifiable blocking
   neighbour. The fallback every expert system needs; not a fifth category
   from the brief, and expected to be rare.

A robot that is on its goal at the end of the episode is not a failure and is
skipped (``Episode.arrived()``). ``on_target: nothing`` means arrival is an
end-of-episode property, not "ever touched the goal" -- the same convention
``Episode`` itself uses.

    python src/teach/failure_analysis.py --out results/stage6/failure_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from teach.load_rollouts import EVAL_ENVIRONMENT, OBS_RADIUS, Episode, load_episodes, load_maps  # noqa: E402

Position = tuple[int, int]

Label = Literal["deadlock", "back_and_forth", "head_on", "goal_blocking", "other"]

#: In priority order, matching the if-then chain in ``classify_robot``.
LABELS: tuple[Label, ...] = ("back_and_forth", "goal_blocking", "head_on", "deadlock", "other")

_STEP_DELTAS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

#: The three students and the two map kinds Part 1 of Task 2 covers.
STUDENT_MODELS: tuple[str, ...] = ("LaCAM", "EECBS", "PIBT")
EVAL_SET_KIND: dict[str, str] = {"01-random": "random", "02-mazes": "mazes"}


@dataclass(frozen=True)
class Failure:
    """One robot's classified failure in one episode."""

    model: str
    map_name: str
    map_kind: str
    num_agents: int
    seed: int
    robot: int
    label: Label
    cell: Position
    detail: str


def free_neighbors(cell: Position, free: np.ndarray) -> list[Position]:
    """The up-to-4 orthogonal neighbours of ``cell`` that are on the grid and free."""
    row, col = cell
    height, width = free.shape
    out: list[Position] = []
    for d_row, d_col in _STEP_DELTAS:
        r, c = row + d_row, col + d_col
        if 0 <= r < height and 0 <= c < width and free[r, c]:
            out.append((r, c))
    return out


def is_narrow_passage(cell: Position, free: np.ndarray) -> bool:
    """True when ``cell`` has at most two free neighbours: a corridor, not a junction.

    A robot stuck at a cell with three or more free neighbours has a way
    around; a face-off there is not the cornered situation "head-on" describes.
    """
    return len(free_neighbors(cell, free)) <= 2


def bfs_next_step(start: Position, goal: Position, free: np.ndarray) -> Position | None:
    """The first cell of a shortest free-grid path from ``start`` to ``goal``.

    Used instead of a straight-line direction because the straight-line
    neighbour toward the goal can be a wall; this gives the cell the robot
    would actually need to step into next. Returns ``None`` if already at the
    goal, if either cell is not free, or if no path exists -- never a guess.
    """
    if start == goal:
        return None
    height, width = free.shape
    for cell in (start, goal):
        r, c = cell
        if not (0 <= r < height and 0 <= c < width) or not free[cell]:
            return None

    parent: dict[Position, Position] = {}
    frontier: deque[Position] = deque([start])
    visited = {start}
    found = False
    while frontier:
        current = frontier.popleft()
        if current == goal:
            found = True
            break
        for neighbor in free_neighbors(current, free):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                frontier.append(neighbor)
    if not found:
        return None

    step = goal
    while parent[step] != start:
        step = parent[step]
    return step


def oscillates(path: Sequence[Position], window: int = 20, min_flips: int = 4) -> bool:
    """True when the last ``window`` steps of ``path`` move between exactly two cells.

    A robot doing this is not "stuck" by ``Episode.stuck_robots`` -- it keeps
    changing cell -- but it is not making progress either, so back-and-forth
    needs its own test rather than reusing the unmoved-window rule.
    ``min_flips`` keeps a robot that merely moved once into a new cell and
    then stopped (which the stuck rule already catches) from being counted as
    oscillating just because the window spans two cells.
    """
    tail = path[-(window + 1):]
    if len(tail) < min_flips + 1:
        return False
    if len(set(tail)) != 2:
        return False
    flips = sum(1 for a, b in zip(tail, tail[1:]) if a != b)
    return flips >= min_flips


def classify_robot(
    episode: Episode,
    robot: int,
    window: int = 20,
    oscillation_window: int = 20,
    min_flips: int = 4,
) -> tuple[Label, str]:
    """Classify one non-arrived robot's failure. See the module docstring for the rules."""
    path = episode.paths[robot]
    goal = episode.goals[robot]
    cell = path[-1]

    if oscillates(path, oscillation_window, min_flips):
        tail_cells = sorted(set(path[-(oscillation_window + 1):]))
        return "back_and_forth", (
            f"robot {robot}: last {oscillation_window} steps alternate between "
            f"{tail_cells}, never reaching goal {goal}"
        )

    stuck_flags = episode.stuck_robots(window)
    if not stuck_flags[robot]:
        return "other", (
            f"robot {robot}: not on goal {goal} at episode end (at {cell}), but "
            f"neither stuck nor oscillating in the last {window} steps"
        )

    next_cell = bfs_next_step(cell, goal, episode.free)
    if next_cell is None:
        return "other", (
            f"robot {robot}: stuck at {cell}, no free shortest-path step toward "
            f"goal {goal} could be found"
        )

    final_positions = [p[-1] for p in episode.paths]
    blocker = next(
        (i for i, p in enumerate(final_positions) if i != robot and p == next_cell), None
    )
    if blocker is None:
        return "other", (
            f"robot {robot}: stuck at {cell}; its next step {next_cell} is empty "
            f"at episode end, so no robot identifiably blocks it"
        )

    arrived = episode.arrived()
    blocker_goal = episode.goals[blocker]
    blocker_cell = final_positions[blocker]

    if arrived[blocker]:
        return "goal_blocking", (
            f"robot {robot}: blocked at {cell} by robot {blocker}, which is parked "
            f"on its own goal at {blocker_cell}"
        )

    if stuck_flags[blocker]:
        blocker_next = bfs_next_step(blocker_cell, blocker_goal, episode.free)
        mutual = blocker_next == cell
        narrow = is_narrow_passage(cell, episode.free) and is_narrow_passage(
            blocker_cell, episode.free
        )
        if mutual and narrow:
            return "head_on", (
                f"robots {robot} at {cell} and {blocker} at {blocker_cell} each "
                f"block the other's only next step in a narrow passage"
            )
        return "deadlock", (
            f"robot {robot}: blocked at {cell} by robot {blocker} at {blocker_cell}, "
            f"which is also stuck and not on its own goal (mutual={mutual}, "
            f"narrow={narrow})"
        )

    return "other", (
        f"robot {robot}: stuck at {cell}; blocked by robot {blocker} at "
        f"{blocker_cell}, which is neither stuck nor on its own goal"
    )


def classify_episode(
    episode: Episode,
    map_kind: str,
    window: int = 20,
    oscillation_window: int = 20,
    min_flips: int = 4,
    model: str | None = None,
) -> list[Failure]:
    """Every non-arrived robot in ``episode``, classified. Empty if it was solved.

    ``model`` overrides ``episode.algorithm`` for the returned ``Failure``
    records: the result files log it as ``"student-PIBT"`` etc., and callers
    that already know the short name (``"PIBT"``) should pass it so later
    grouping doesn't have to undo the prefix.
    """
    arrived = episode.arrived()
    failures: list[Failure] = []
    for robot, is_arrived in enumerate(arrived):
        if is_arrived:
            continue
        label, detail = classify_robot(episode, robot, window, oscillation_window, min_flips)
        failures.append(Failure(
            model=model if model is not None else episode.algorithm,
            map_name=episode.map_name,
            map_kind=map_kind,
            num_agents=episode.num_agents,
            seed=episode.seed,
            robot=robot,
            label=label,
            cell=episode.paths[robot][-1],
            detail=detail,
        ))
    return failures


def count_failures(failures: Iterable[Failure]) -> Counter[Label]:
    return Counter(f.label for f in failures)


def stuck_heatmap_by_map(
    episodes: Iterable[Episode], window: int = 20
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{map_name: (free, counts)}`` -- how many times a robot ended stuck in each cell.

    Grouped by map because the evaluation maps differ in size and layout
    (``results/maps/eval_maps.yaml``); a single grid cannot overlay all of
    them. See ``plot_stuck_heatmap`` for the per-model figure built from this.
    """
    counts_by_map: dict[str, np.ndarray] = {}
    free_by_map: dict[str, np.ndarray] = {}
    for episode in episodes:
        counts = counts_by_map.setdefault(
            episode.map_name, np.zeros_like(episode.free, dtype=int)
        )
        free_by_map.setdefault(episode.map_name, episode.free)
        for robot, stuck in enumerate(episode.stuck_robots(window)):
            if stuck:
                row, col = episode.paths[robot][-1]
                counts[row, col] += 1
    return {name: (free_by_map[name], counts_by_map[name]) for name in counts_by_map}


def plot_stuck_heatmap(
    by_map: dict[str, tuple[np.ndarray, np.ndarray]], title: str, out_path: Path
) -> None:
    """One figure per model: small multiples, one panel per map, busiest first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in by_map if by_map[name][1].sum() > 0]
    names.sort(key=lambda name: -by_map[name][1].sum())
    if not names:
        names = list(by_map)[:1]
    names = names[:16]

    # One shared scale across every panel -- otherwise each imshow normalises
    # to its own local max and the colour is not comparable map to map.
    vmax = max(int(counts.max()) for _, counts in by_map.values())

    cols = 4
    rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    im = None
    for ax, name in zip(axes.flat, names):
        free, counts = by_map[name]
        ax.imshow(np.where(free, 1.0, 0.0), cmap="gray", vmin=0, vmax=1)
        masked = np.ma.masked_equal(counts, 0)
        im = ax.imshow(masked, cmap="hot", alpha=0.85, vmin=1, vmax=vmax)
        ax.set_title(f"{name}\n(n={int(counts.sum())})", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle(title)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label="times a robot ended stuck here")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_exemplar_replay(
    failure: Failure, raw_records: list[dict[str, Any]], maps: dict[str, str], out_dir: Path
) -> Path | None:
    """Write one viewer trace for ``failure``'s episode, via ``teach.to_replay``.

    Reuses ``record_to_trace`` rather than reimplementing padding/collision
    handling a second time (project rule: wrap, don't reimplement). Returns
    ``None`` if the matching raw record cannot be found -- never invents one.
    """
    from teach.provenance import git_state
    from teach.to_replay import record_to_trace
    from mapf.trace.writer import write_trace

    record = next(
        (
            r for r in raw_records
            if r["env_grid_search"]["map_name"] == failure.map_name
            and int(r["env_grid_search"]["num_agents"]) == failure.num_agents
            and int(r["env_grid_search"]["seed"]) == failure.seed
        ),
        None,
    )
    if record is None:
        return None

    state = git_state(_repo_root())
    trace = record_to_trace(
        record, maps[failure.map_name], OBS_RADIUS, EVAL_ENVIRONMENT, state.commit, state.dirty
    )
    name = (
        f"student-{failure.model}_{failure.label}_{failure.map_name}_"
        f"{failure.num_agents}a_seed{failure.seed}.json"
    )
    return write_trace(trace, out_dir / name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/stage5"))
    parser.add_argument("--models", nargs="*", default=list(STUDENT_MODELS))
    parser.add_argument("--sets", nargs="*", default=list(EVAL_SET_KIND))
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--oscillation-window", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/stage6/failure_analysis"))
    parser.add_argument(
        "--export-replays", action="store_true",
        help="write one viewer trace per (model, label) that occurs, into --out/replays",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    maps = load_maps()

    all_failures: list[Failure] = []
    episodes_by_model: dict[str, list[Episode]] = {m: [] for m in args.models}
    raw_by_set: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for model in args.models:
        for set_name in args.sets:
            path = args.results / f"eval_student-{model}-sampled" / f"{set_name}.json"
            if not path.is_file():
                print(f"{model}/{set_name}: missing {path}")
                continue
            raw_by_set[(model, set_name)] = json.loads(path.read_text(encoding="utf-8"))
            map_kind = EVAL_SET_KIND.get(set_name, set_name)
            for episode in load_episodes(path, maps):
                episodes_by_model[model].append(episode)
                if not episode.solved:
                    all_failures.extend(
                        classify_episode(
                            episode, map_kind, args.window, args.oscillation_window,
                            model=model,
                        )
                    )

    if not all_failures and all(not v for v in episodes_by_model.values()):
        print("no evaluation records found; check --results")
        return 1

    table: dict[tuple[str, str], Counter[Label]] = {}
    for failure in all_failures:
        table.setdefault((failure.model, failure.map_kind), Counter())[failure.label] += 1

    header = f"{'model':<10}{'map_kind':<10}" + "".join(f"{label:>16}" for label in LABELS) + f"{'total':>8}"
    print(header)
    print("-" * len(header))
    for model in args.models:
        for set_name in args.sets:
            map_kind = EVAL_SET_KIND.get(set_name, set_name)
            counts = table.get((model, map_kind), Counter())
            row = f"{model:<10}{map_kind:<10}" + "".join(f"{counts.get(l, 0):>16}" for l in LABELS)
            row += f"{sum(counts.values()):>8}"
            print(row)

    args.out.mkdir(parents=True, exist_ok=True)
    failures_path = args.out / "failures.json"
    failures_path.write_text(
        json.dumps([asdict(f) for f in all_failures], indent=2), encoding="utf-8", newline="\n"
    )
    counts_path = args.out / "counts.json"
    counts_path.write_text(
        json.dumps(
            {f"{model}/{kind}": dict(counts) for (model, kind), counts in table.items()},
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nwrote {failures_path}\nwrote {counts_path}")

    for model in args.models:
        if not episodes_by_model[model]:
            continue
        by_map = stuck_heatmap_by_map(episodes_by_model[model], args.window)
        heatmap_path = args.out / f"heatmap_{model}.png"
        plot_stuck_heatmap(by_map, f"student-{model}: where robots get stuck", heatmap_path)
        print(f"wrote {heatmap_path}")

    if args.export_replays:
        replay_dir = args.out / "replays"
        seen: set[tuple[str, str]] = set()
        for failure in all_failures:
            key = (failure.model, failure.label)
            if key in seen:
                continue
            set_name = next(s for s, k in EVAL_SET_KIND.items() if k == failure.map_kind)
            raw_records = raw_by_set.get((failure.model, set_name), [])
            written = export_exemplar_replay(failure, raw_records, maps, replay_dir)
            if written is not None:
                seen.add(key)
                print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
