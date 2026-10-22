# Teacher study — project rules

## What this is
Research code comparing three MAPF "teachers" (LaCAM, EECBS, PIBT) by training
the same MAPF-GPT student on each one's solutions. Numbers from this code go in a
report. Correctness and reproducibility beat features and speed.

## Layout
- third_party/MAPF-GPT/  pinned at commit 842384e. third_party/EECBS/ and the
  vendored pypibt are pinned to recorded commits too. All three commits go
  into every run's metadata. NEVER edit files here.
  If a change is needed, copy the file into src/teach/, put a header saying
  "copied from MAPF-GPT <path> @842384e", and list every change in PATCHES.md.
- src/teach/             our code
- configs/               every experiment setting (YAML). No hard-coded settings.
- tests/                 pytest
- runs/                  outputs (gitignored), one folder per run

## Hard rules
- Seed every source of randomness: Python random, NumPy, torch, solver seeds.
- No silent fallbacks. If something fails, raise. Never substitute a default
  and continue. The ONLY allowed "failure" path is a teacher not solving a
  puzzle, which must be recorded as unsolved, never dropped silently.
- Every run writes, into its own folder: the config used, git commit, MAPF-GPT
  commit, pip freeze, POGEMA + pogema-toolbox versions, seeds, and all metrics.
- MAPF-GPT code uses paths relative to its own root. Run its entry points with
  working directory third_party/MAPF-GPT and pass absolute paths to our files.
- Training maps must be <= 21x21. The lesson encoder does not clamp goal
  offsets; inference does. Assert map size, do not work around it.
- Every .arrow file in one folder must have exactly the same number of rows.
- Move encoding is POGEMA's: 0 wait, 1 up(-1,0), 2 down(+1,0), 3 left(0,-1),
  4 right(0,+1). Coordinates are (row, col) in POGEMA's padded grid
  (padding = obs_radius = 5).
- Evaluation device is part of the protocol. Compare runs only when the device
  type matches; record it in every run.
- Instances sharing a map and a seed are NESTED: the 16-robot instance is the
  first 16 robots of the 24- and 32-robot ones. They are not independent
  samples. The unit of independence is the MAP — split, bootstrap and hold out
  by map, never by instance.
- Every teacher plan passes our independent plan checker before it is used.
- Type hints on all functions. Docstrings cite the paper/repo for any algorithm.

## Testing
- Each phase ends at a gate. A phase is done only when its gate tests pass
  and you have shown me the real output.

## Do not
- Do not start the next phase without my go-ahead.
- Do not add dependencies without asking.
- Do not refactor code outside the current task.
- Do not reimplement LaCAM, EECBS, PIBT or MAPF-GPT internals. Wrap them.