# Decisions

One line per judgement call made without stopping to ask, newest last.

- **2026-10-22** Pilot set is 201 instances, not 200: 200 is not divisible by the
  three robot counts, so the grid stays balanced rather than skewing coverage.
- **2026-10-22** Map kinds split 34 maze / 33 random in the pilot (even split is
  impossible at 67 maps); the full Stage 2 set uses an exact 50/50 split.
- **2026-10-22** `claude.md` was edited on the stale Windows copy and in the WSL
  copy at the same time. Merged by hand: kept the third-party pin paragraph from
  the Windows edit and the evaluation-device rule from the WSL commit. The WSL
  copy at `~/pathfinder` is canonical from here on; `A:\pathfinder` is stale.
