# results/ — what is here and how to use it

Everything in this folder was produced by `src/teach/`. It is committed so that
a plain `git clone` is enough to redo the analysis without re-running any
teacher, any training job or any GPU evaluation.

Read `results/SUMMARY.md` first for what the study found. This file is the data
dictionary, plus a per-person map of which files answer which task.

Conventions that apply to every file here:

- **Moves** are POGEMA's: `0` wait, `1` up `(-1,0)`, `2` down `(+1,0)`,
  `3` left `(0,-1)`, `4` right `(0,+1)`.
- **Coordinates** are `(row, col)`. Anything we wrote is **map-local**.
  Anything POGEMA logged (`init_positions` inside a result record) is in its
  **padded** frame, offset by `obs_radius = 5` on both axes. Use
  `teach.load_rollouts` and this is handled for you; do it by hand and you will
  be five cells out in both directions.
- **Environment** for every evaluation: `max_episode_steps: 128`,
  `on_target: nothing`, `collision_system: soft`, `obs_radius: 5`. `on_target:
  nothing` means a robot that reaches its goal keeps acting and can step off
  again, so "solved" is an *end of episode* property. `collision_system: soft`
  means POGEMA never lets a collision happen — a refused move becomes a wait in
  place, so a jam shows up as a run of identical cells, never as an error.
- **Confidence intervals** are bootstrap over **maps**, never instances.
  Instances on one map share its walls and its congestion.

---

## File map

### Headline numbers

| file | contents |
| --- | --- |
| `SUMMARY.md` | the write-up: result, excluded alternatives, mechanism, limitations |
| `comparison.csv` / `.json` | every model x evaluation set: CSR, ISR, SoC, 95% intervals |
| `comparison_seeds.csv` / `.json` | the three students at training seed 0 and seed 1 |
| `figures/teacher_vs_student.png` | the three-panel result figure |
| `figures/student_curves.png` | training curves and the chosen checkpoint |

### Teacher side (before any student existed)

| file | contents |
| --- | --- |
| `stage2/full_<TEACHER>/<TEACHER>.json` | **every plan the teacher produced**, one record per puzzle, with the paths it took. This is the raw teacher output the lessons are built from |
| `stage2/teacher_quality_full.json` | SoC / lower bound per teacher, on the shared solved set and the full set |
| `stage2/shared_set_full.json` | which of the 1200 puzzles each teacher solved, and the 851 all three solved |
| `stage2/full_puzzle_set/maps.yaml` | the 400 training maps (<= 21x21) |
| `stage2/full_puzzle_set/instances_{16,24,32}.yaml` | the puzzle set, one file per robot count |
| `stage2/comparison_baselines.csv` | classical solvers and released MAPF-GPT models on the evaluation subset |
| `stage2/device_timing.json` | the CPU-vs-GPU measurement behind the device protocol |
| `stage1/*` | the 48-puzzle pilot that sized the full run |
| `replays/*.json` | 8 viewer traces: LaCAM, EECBS, PIBT and independent A* on two maze instances |

### Lessons

| file | contents |
| --- | --- |
| `stage3/lessons_summary.json` | per teacher: lessons kept, duplicates dropped, wait-on-goal dropped, train/validation split, and the map names in each split |
| `stage3/consistency_*.json` | offline-encoder vs inference-encoder agreement per teacher (0.993-0.995 after the patch) |
| `teachability.csv` | **v1, superseded — do not cite.** Exact-match grouping; see `SUMMARY.md` |
| `teachability_v2.csv` | conditional entropy by coarsening level x stratum |
| `teachability_v2_composition.csv` | what the matched groups actually contain, which is why v1 was wrong |

### Student side

| file | contents |
| --- | --- |
| `stage4_curves.json`, `stage4_curves_seed1.json` | every `estimate_loss` evaluation, and the chosen checkpoint |
| `stage5/eval_student-<T>/` | seed 0, **best-validation checkpoint** — the reported student |
| `stage5/eval_student-<T>-final/` | seed 0, final-step checkpoint (secondary row) |
| `stage5/eval_student-<T>-seed1/` | seed 1, best-validation checkpoint |
| `stage5/eval_student-<T>-sampled/` | seed 0 best-validation, re-run **with per-step logging** |
| `stage5/eval_student-<T>-greedy/` | the same, with `do_sample=False` |
| `rollout_stats.json` | wait share and stuck share, sampled vs greedy |
| `alternatives_check.json` | label alignment and policy entropy |
| `checkpoints/student-<TEACHER>-seed{0,1}.pt` | **the six reported student weights**, 2.1 MB each, selected by lowest validation loss |

Each `eval_*` folder holds `01-random.json`, `02-mazes.json`,
`03-warehouse.json`, `05-puzzles.json` (one record per instance), plus
`config.json` and `provenance.json`. A record is:

```json
{"algorithm": "student-PIBT",
 "env_grid_search": {"map_name": "validation-mazes-seed-000", "num_agents": 16, "seed": 0},
 "metrics": {"ISR": 1.0, "CSR": 1.0, "ep_length": 41, "SoC": 334, "makespan": 41,
             "runtime": 0.255, "avg_agents_density": 0.0527}}
```

The `-sampled` and `-greedy` folders additionally carry
`metrics.made_actions` (one list of actions per robot, per step) and
`metrics.init_positions` (padded frame). **Only those folders can be replayed.**
The other folders hold aggregate metrics per instance and nothing per-step —
there is no way to recover trajectories from them, so an analysis that needs
positions must use `-sampled`, or re-run with `--log-actions`.

`-sampled` is the same weights and the same instances as the reported
`eval_student-<T>`; it exists only because logging was switched on. The two
agree on CSR to within sampling noise, not bit-for-bit, because the policy
samples its action.

### Fourth teacher and unexplained moves (Reia)

LaCAM-fast is LaCAM with a 1 s budget instead of LaCAM's, otherwise identical
(`configs/teachers/LaCAM-fast.yaml`). Its lessons were built on the original
851 shared puzzles, split and lesson counts; its student was trained with the
same settings at seed 0, on an RTX 3050 Ti (the other students: MX450; both
CUDA).

| file | contents |
| --- | --- |
| `stage2/full_LaCAM-fast/LaCAM-fast.json` | every LaCAM-fast plan, as for the other teachers |
| `stage3/lessons_summary_lacam_fast.json` | its lesson counts and split (same maps as `lessons_summary.json`) |
| `stage4_curves_lacam_fast.json` | its training curve; best validation loss at step 2750 |
| `checkpoints/student-LaCAM-fast-seed0.pt` | its student, best-validation checkpoint |
| `stage5/eval_student-LaCAM-fast/` | that student on the four evaluation sets |
| `comparison_four.csv` / `.json` | the four seed-0 students side by side |
| `unexplained/unexplained.csv` | per teacher: waits off goal, detours, and **unexplained** moves (no robot within 2 cells), with map-bootstrap intervals |
| `unexplained/unexplained_sensitivity.csv` | the same with "nearby" = 1, 2, 3, 5 cells |
| `unexplained/unexplained_training.csv` | the same on the exact 262,144 training lessons each student saw |
| `unexplained/unexplained.png` | the unexplained-move bar chart |
| `unexplained_vs_student/points.csv` | one row per teacher: unexplained share vs student CSR (mean of 01-random and 02-mazes) |
| `figures/unexplained_vs_student.png` | the four-point chart |

### Maps

`maps/eval_maps.yaml` — the 49 grids the four evaluation sets reference, keyed
by map name, copied from `third_party/MAPF-GPT/eval_configs/*/maps.yaml`
@842384e. It is committed because `third_party/` is gitignored: without it you
cannot turn a logged action sequence into cells.

---

## Reconstructing trajectories

`src/teach/load_rollouts.py` turns one result record back into grid, starts,
**goals**, and per-robot paths. Goals are not in the record — POGEMA derives
them from `(map_name, num_agents, seed)` — so the loader rebuilds the instance
and checks the rebuilt starts against the logged ones. If they disagree it
raises, rather than letting an analysis describe a different puzzle than the one
that ran.

```python
import sys; sys.path.insert(0, "src")
from teach.load_rollouts import load_maps, load_episodes

maps = load_maps()
for ep in load_episodes("results/stage5/eval_student-PIBT-sampled/02-mazes.json", maps):
    # ep.grid, ep.free (bool array), ep.starts, ep.goals
    # ep.actions[robot][step], ep.paths[robot][step] -> (row, col)
    # ep.solved, ep.arrived(), ep.stuck_robots(window=20)
    if not ep.solved:
        print(ep.map_name, ep.num_agents, "stuck:", sum(ep.stuck_robots()))
```

576 episodes (3 students x {sampled, greedy} x {01-random, 02-mazes} x 48)
reconstruct this way, all with starts matching the rebuilt instance.

---

## Task 2 — why students fail, and a fix

**Part 1, failure analysis.** Everything needed is committed.

| step | use |
| --- | --- |
| load the students' test runs | `results/stage5/eval_student-{LaCAM,EECBS,PIBT}-sampled/{01-random,02-mazes}.json` via `teach.load_rollouts` |
| label each failure | `ep.paths`, `ep.goals`, `ep.free` — all four of your categories are decidable from these |
| count per student and map type | 48 episodes per student per set, 16/32/64 robots |
| heatmap of where robots get stuck | `ep.stuck_robots()` gives the robots, `ep.paths[i][-1]` the cell, `ep.free` the grid to draw it on |
| pick one replay per failure type | `src/teach/to_replay.py` converts a logged record to a viewer trace; `results/replays/` has 8 teacher examples of the output format |

Two things to get right before you count anything:

- **Head-on and goal-blocking need the goals**, which are not in the file. Use
  the loader; do not guess a goal from where a robot stopped. A robot that never
  arrives stops somewhere that is *not* its goal, and an earlier version of our
  own audit made exactly this mistake and read a 12.04x ratio as 1.41x.
- **Deadlock is not an error state.** Under `collision_system: soft` a robot
  whose move is refused waits in place, so a deadlock is a *pattern* in
  `ep.paths` — a set of robots each unmoved for the rest of the episode — not a
  flag anywhere in the record.

Note the two seeds disagree a little on LaCAM vs PIBT but not on the ordering;
see decision 2 in `DECISIONS.md` before claiming any difference between two
students.

**Part 2, the stuck breaker.** This changes inference, so it goes in our code,
not in `third_party/` (see `CLAUDE.md`). `src/teach/run_eval.py` already has the
pattern you need: `make_greedy()` binds a different default on `GPT.act` without
editing MAPF-GPT. A stuck breaker is the same shape — wrap `MAPFGPTInference.act`,
track per-robot cell history, and raise the sampling temperature for robots that
have not moved for N steps. Add it behind a flag so the unmodified policy stays
runnable, and run the sweep as three evaluations per N:

```bash
.venv-linux/bin/python src/teach/run_eval.py \
    --model student-PIBT --weights "$PWD/results/checkpoints/student-PIBT-seed0.pt" \
    --sets 01-random 02-mazes --out runs/stage6/breaker_N5_PIBT
```

The six reported checkpoints are committed under `results/checkpoints/`, so
nothing needs to be copied from anyone. They are the ones selected by lowest
validation loss (`DECISIONS.md`), and each carries its own `iter_num` and
`best_val_loss` so you can confirm which it is:

| student | seed 0 | seed 1 |
| --- | --- | --- |
| LaCAM | step 3000, val 0.2283 | step 3000, val 0.2281 |
| EECBS | step 2500, val 0.3489 | step 2500, val 0.3317 |
| PIBT | step 2500, val 0.3403 | step 2000, val 0.3475 |

Running an evaluation *does* need the Linux setup — `run_eval.py` imports
MAPF-GPT's model code and wants CUDA. The failure analysis in Part 1 does not.

Compare against the no-breaker rows already in `comparison.csv`; do not re-run
the baseline, or the comparison picks up a different sampling draw as well as
your change.

---

## Task 3 — teacher behaviour, and a fourth teacher

**Part 1, unexplained moves.** This reads the **raw** lessons, which are the one
thing in this study too big for git: `runs/stage3/lessons/<TEACHER>/raw/`,
367 MB across the three teachers (**93 MB zipped**). Ask Abhi for

```bash
tar -czf lessons_raw.tgz -C runs/stage3/lessons */raw     # ~10 s, 93 MB
```

and unpack it into `runs/stage3/lessons/`. That is `raw_lessons.npz` (tokens and
actions) plus `raw_metadata.json` (map name and interaction flag per lesson) —
`load_raw` in `src/teach/run_teachability.py` reads both.

**This part needs no Linux setup and no compiling.** `teachability.py`,
`teachability_v2.py` and `run_teachability.py` import numpy and the standard
library only — nothing from `third_party/`, no `liblacam.so`, no GPU. It runs on
a plain Windows Python with numpy installed.

The `.arrow` shards under `train/` and `validation/` are a *different* 221 MB and
are only needed to train a model. Do not ask for those for Part 1.

Most of your Part 1 already exists in `src/teach/teachability_v2.py`:

- `nearest_distance(tokens)` returns the Manhattan distance to the closest other
  robot for each lesson — this *is* your "no other robot within 2 cells" test,
  and the `near` stratum uses exactly that with a threshold of 2.
- `inverse_coord_vocab()` decodes the goal-offset tokens, which is how you tell
  "moved away from its goal" from "moved towards it".

One thing that will skew your counts if you miss it: `build_lessons.py` already
dropped every **wait-on-goal** lesson (about 170-176k per teacher, see
`stage3/lessons_summary.json`). So waiting-while-parked is *not* in the data, and
the waits you do see are the interesting ones. State that in the report, because
it moves the absolute numbers a lot even though it is the same filter for all
three teachers.

The prediction to test is EECBS most, LaCAM fewer, PIBT fewest. Note that the
`near`-stratum entropy in `teachability_v2.csv` runs the other way round
(PIBT 0.033, LaCAM 0.0015, EECBS 0.0007), so these two measures are not the same
thing and the report should say which it is using.

**Part 2, LaCAM-fast.** The whole pipeline is parameterised, so this is a config
plus four runs. The teacher config to add is `configs/teachers/LaCAM-fast.yaml`:
copy `configs/teachers/LaCAM.yaml` and set `timeouts: [1.0]`. Then, in order:

```bash
# 1. solve the same 1200 puzzles
python src/teach/run_teacher.py --teacher LaCAM --teacher-config configs/teachers/LaCAM-fast.yaml \
    --puzzle-set results/stage2/full_puzzle_set --out runs/stage6/full_LaCAMfast

# 2. lessons — must be the same shared puzzles and the same 262,144 rows
python src/teach/build_lessons.py --runs runs/stage6 --prefix full_ \
    --puzzle-set results/stage2/full_puzzle_set --out runs/stage6/lessons

# 3. train, identical settings to the other three
cd third_party/MAPF-GPT && PYTHONPATH=.:/root/pathfinder/src \
  torchrun --standalone --nproc_per_node=1 --tee=3 /root/pathfinder/src/teach/train_student.py \
    --out_dir=/root/pathfinder/runs/stage6/student_LaCAMfast \
    --train_dir=/root/pathfinder/runs/stage6/lessons/LaCAMfast/train \
    --val_dir=/root/pathfinder/runs/stage6/lessons/LaCAMfast/validation \
    --dagger_type=standard --train_seed=0 --max_iters=3000 --lr_decay_iters=3000 \
    --warmup_iters=300 --eval_interval=250 --eval_iters=20

# 4. evaluate on the same subset
python src/teach/run_eval.py --model student-LaCAMfast \
    --weights <best-validation checkpoint> --out runs/stage6/eval_student-LaCAMfast
```

Three things that are not optional if the fourth point is to sit on the same
axis as the other three:

- **Same shared set.** `build_lessons.py` intersects the teachers it is given.
  Pointing it at a run directory containing only LaCAM-fast gives you a
  *different*, easier puzzle set, and the student is then not comparable. Keep
  the original three teachers' runs in the same `--runs` directory, or
  intersect against `results/stage2/shared_set_full.json` yourself.
- **Same 262,144 lessons, same split seed, same held-out maps.** Defaults do
  this; do not change `--split-seed`.
- **Pick the checkpoint by validation loss, never by benchmark score.** See the
  checkpoint rule in `DECISIONS.md`. Use `src/teach/student_curves.py`.

Step 3 needs the GPU for about 2 hours — agree a slot with Abhi, and do not run
step 4 while anything else is training on it.

---

## What is deliberately not committed

| not in git | why | how to get it |
| --- | --- | --- |
| `runs/stage3/lessons/*/raw/` | 367 MB (93 MB zipped) | **ask Abhi** — the only transfer anyone actually needs |
| `runs/stage3/lessons/*/{train,validation}/` | 221 MB of `.arrow` | rebuild with `build_lessons.py`, or ask |
| the other 100+ checkpoints | 162 MB, and only 6 are reported | the six reported ones are committed |
| `third_party/` | pinned clones | `bash scripts/setup_third_party.sh` |
| `.venv-linux/` | 5 GB | see the top-level `README.md` |

Everything else is committed: per-instance result records, the evaluation maps,
the teachers' own plans, and the six reported student checkpoints (51 MB in
all). That is deliberate — every number in `SUMMARY.md` is recomputable from a
clone, and the only file transfer this project needs is the raw lessons.
