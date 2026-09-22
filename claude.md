# Project rules

## What this is
Research codebase for a multi-agent pathfinding study. Correctness and
reproducibility matter more than features. This code produces numbers that
go in a paper.

## Hard rules
- Every random source is seeded. No unseeded randomness anywhere.
- No silent fallbacks. If something fails, raise. Never return a default
  and continue.
- All experiment parameters come from YAML config files, never hardcoded.
- Every run writes: config used, git commit hash, seed, all metrics, to a
  timestamped directory under runs/.
- Type hints on all function signatures.
- Any algorithm implemented from a paper has the paper + section in a
  docstring.

## Testing
- Every planner has tests against hand-verified tiny instances where the
  optimal solution is known by inspection.
- Tests run with pytest. A phase is not done until its tests pass.

## Do not
- Do not write training code before the planners are tested.
- Do not add dependencies without asking.
- Do not refactor code outside the scope of the current task.