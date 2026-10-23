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
- **2026-10-22** The audit took each robot's goal to be its final executed
  position. Correct only for finished episodes: a jammed robot's goal became
  wherever it stopped, flattering both its cost and its lower bound (the A*
  baseline read 1.41x instead of 12.04x). Goals now come from rebuilding the
  instance, and rebuilt starts are asserted against the logged ones.
- **2026-10-22** **The shared solved set is biased toward easy puzzles.** On the
  201-puzzle pilot all three teachers solved 133 (66.2%), and PIBT is the binding
  constraint in every single cell: it fails crowded mazes (32.4% shared at
  maze/32 against 78.8% at random/32). The shared set is therefore 46 maze / 87
  random, i.e. 35/65, even though the puzzle set is 50/50 by map. Every
  comparative number is computed on the shared set anyway, because scoring each
  teacher on its own self-selected puzzles would flatter the weakest teacher
  most -- but the shared set is easier than the full set, so absolute SoC ratios
  on it understate how hard the full distribution is. Per-teacher solved% is
  reported beside every ratio so the selection stays visible. The full set keeps
  the 50/50 maze/random mix regardless.
- **2026-10-22** Evaluation device is **cuda** (GeForce MX450 through WSL2), by
  measurement: 4.28 s/episode against 61.7 s on CPU for MAPF-GPT-2M at 32 robots.
  Caveat: the CPU figure was taken while the teachers were saturating all cores,
  so it is pessimistic. The margin is 14.4x, far too large for the contention to
  flip the choice, and what actually matters for the protocol is that every
  learned model uses the *same* device, which they do.
- **2026-10-22** Full puzzle set sized at 400 maps x 3 robot counts = 1200
  puzzles from the measured pilot timings (LaCAM at 10.4 s/puzzle is the
  bottleneck). Actual: all three teachers finished in about 2 h against the ~6 h
  budget. Three candidate maze seeds were rejected for hashing equal to a
  MAPF-GPT evaluation map, so the guard against training on their test set is
  not theoretical.
- **2026-10-23** **MAPF-GPT encodes the same observation two different ways.**
  Its offline dataset builder (`tokenizer/generate_observations.py`) orders the
  neighbouring-agent slots by cost-to-go path distance; its inference encoder
  (`gpt/observation_generator.cpp::get_agents_info`) orders them by Manhattan
  distance. The slots are positional in the 256-token sequence, so this is a
  different observation: 0.4766 token-for-token match on our pilot, with 0 rows
  differing in neighbour *set* and 108/300 differing only in *order*. The skew
  grows with crowding and with maze structure, and teachers reach those states
  at different rates (PIBT rarely survives crowded mazes), so leaving it would
  bias the teacher ranking itself. Patched the dataset side to Manhattan
  ordering (`src/teach/generate_observations_patched.py`, see PATCHES.md);
  inference is left alone because the released checkpoints were already
  evaluated through it. Match rate after the patch: 0.9942. **Our students are
  trained without this skew, the released models with it.**
- **2026-10-23 (pre-registered while the first student was at ~iter 300 of 3000;
  no student benchmark result existed yet)** **Three analysis decisions, fixed
  in advance so they cannot be chosen to suit the numbers:**
  1. **Primary comparison is 01-random and 02-mazes**, on CSR and ISR.
     03-warehouse is reported but labelled **"at ceiling"** — every baseline
     scores 1.000 there, so it cannot separate anything. 05-puzzles is reported
     but labelled **"2-4 robots, out of training range"** — the students see
     16/24/32 robots, so it measures extrapolation, not the thing taught.
  2. **With one seed, overlapping 95% intervals mean "no detectable
     difference".** Only non-overlapping intervals are reported as a
     difference. A point-estimate ordering between two students whose intervals
     overlap is noise until a second seed says otherwise.
  3. **Train and validation losses are quoted only from `estimate_loss`
     evaluations** (every 250 steps, averaged over `eval_iters` batches), never
     from the per-iteration loss printed each step, which is a single
     mini-batch and far noisier.
- **2026-10-23 (fixed before any student finished training)** **Checkpoint
  selection rule.** For each student the reported checkpoint is the one with the
  **lowest validation loss on the held-out maps**, the same rule for all three.
  Benchmark scores from Stage 5 are never used to choose a checkpoint: the
  evaluation subset is the thing being measured, and picking a checkpoint by it
  would turn the test set into a validation set and quietly inflate every
  student's result. The **final-step** checkpoint is also evaluated and reported
  as a clearly labelled secondary row, so the choice is visible rather than
  hidden. Validation loss comes from the held-out *maps* (37 of 367), not held
  out lessons, so it measures generalisation to unseen layouts.
- **2026-10-23** Training shards hold 2**17 rows as specified; **validation
  shards hold 2**14**. MAPF-GPT's loader requires equal row counts only *within*
  a folder (it pre-allocates from the first file and `copy_()`s the rest), and
  train and validation are separate folders. Validation is a tenth of the maps,
  so the smallest teacher has ~37.6k validation lessons and a 2**17 shard would
  never fill once. A short shard is dropped rather than padded, since padding
  would invent lessons no teacher taught.
- **2026-10-22** Evaluation subset is 256 instances per model (01-random 16 maps
  x {16,32,64}; 02-mazes likewise; 03-warehouse seeds 0-7 x {32,96}; 05-puzzles
  16 maps x 3 seeds x {2,3,4}), keeping each set's shipped max_episode_steps of
  128. At ~15 min/model on GPU this fits the 90-minute cap with room, so no maps
  were cut.
