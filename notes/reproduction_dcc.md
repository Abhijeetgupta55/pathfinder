# Reproducing DCC on the POGEMA warehouse benchmark

Status: **unresolved — reproduction failed.** Investigated 2026-09-23/24.

We tried to reproduce the published DCC numbers in `raw_data_MAPF/03-warehouse/DCC.json`
from the POGEMA benchmark repo, to check our own MAPF numbers against an external
baseline. Individual success rates land close; the collective success rate does not,
and no configuration we could construct reproduces the published per-episode records.

Nothing from this investigation is integrated into this repo. The benchmark clone
lives outside it, at `../pogema-benchmark`.

## Summary

| Question | Answer |
| --- | --- |
| Did the published DCC evaluation run? | Yes, after four fixes |
| Did it reproduce the published numbers? | **No — 0 of 96 episodes matched exactly** |
| Is the gap caused by our platform (Windows)? | **No** — Linux and Windows agree exactly |
| Is it caused by the three environment rules? | **No** — none of them differ |
| Is it caused by an older pogema/toolbox? | **No** — trajectories identical to the current pin |
| Is it caused by our platform shims? | **No** — shims are provably value-neutral |

## What was run

- Benchmark: `Cognitive-AI-Systems/pogema-benchmark`. **Note the hyphens** — the
  `CognitiveAISystems/pogema-benchmark` URL is an emptied stub whose git history
  shows the code was deleted, leaving only a README pointing at the real repo.
- Map set: `03-warehouse`, map `wfi_warehouse` (33x46).
- 96 episodes: agent counts {32, 64, 96, 128, 160, 192} x seeds 0-15, seed-matched
  against the published records so both sides solve *identical* instances.
- Algorithm code was never modified. A separate driver registered only DCC, because
  `algorithms/eval.py` imports all seven baselines at module scope (RHCR and LaCAM
  need C++ builds) and has DCC commented out of the warehouse config.

## Result 1: success rate, as failure rates

Comparing raw ISR near 1.0 hides the disagreement. Expressed as failure rate
(`1 - ISR`), the shape of the discrepancy is visible:

| agents | failure ours | failure published | ratio | direction |
| ---: | ---: | ---: | ---: | --- |
| 32 | 0.20% | 0.00% | — | ours worse |
| 64 | 1.07% | 0.49% | 2.20x | ours worse |
| 96 | 2.41% | 0.46% | **5.29x** | ours worse |
| 128 | 6.25% | 3.61% | 1.73x | ours worse |
| 160 | 9.41% | 11.88% | 0.79x | **ours better** |
| 192 | 14.84% | 19.01% | 0.78x | **ours better** |

**There is a crossover between 128 and 160 agents.** A uniformly weaker policy
cannot be 5x worse at 96 agents and better at 192. That pattern points at a
difference in environment rules or metric accounting, not at a different or older
policy checkpoint.

Collective success rate (CSR — all agents on goal, the definition used in this
repo's own phase-1 spec):

| agents | CSR ours | CSR published | delta | within 5pp |
| ---: | ---: | ---: | ---: | --- |
| 32 | 0.9375 | 1.0000 | -0.0625 | no |
| 64 | 0.5000 | 0.8125 | -0.3125 | no |
| 96 | 0.0625 | 0.6875 | -0.6250 | no |
| 128 | 0.0000 | 0.1250 | -0.1250 | no |
| 160 | 0.0000 | 0.0000 | +0.0000 | yes |
| 192 | 0.0000 | 0.0000 | +0.0000 | yes |
| **all** | **0.2500** | **0.4375** | **-0.1875** | **no** |

ISR passes a 5-point test everywhere (max deviation 4.2pp); CSR fails on four of
six buckets. The two metrics give opposite verdicts, so any claim about "success
rate" here has to say which one it means.

## Result 2: the platform is not the cause

The first hypothesis was that running on Windows rather than their Ubuntu container
perturbed floating-point results, and that a recurrent policy amplified this over
128 steps. It does not.

WSL2 Ubuntu 22.04.5 was installed (matching their `nvidia/cuda:12.1.1-devel-ubuntu22.04`
base), with Python 3.10.12, torch 1.13.1+cpu and the same pinned packages. The four
out-of-tolerance buckets were rerun there:

```
episodes where WSL(Linux) == Windows  : 16/16
episodes where WSL(Linux) == published:  0/16
```

Every episode matched the Windows run **exactly** on ISR, CSR, ep_length, SoC and
makespan — e.g. 96 agents / seed 1: WSL `128/4718`, Windows `128/4718`, published
`86/4492`. Not one matched published. Linux and Windows are bit-identical here, so
the platform is ruled out, and so are the platform shims below.

## Result 3: the three environment rules do not differ

Checked against the eval config and against pogema's defaults at the time. The
defaults (`on_target='finish'`, `collision_system='priority'`, `max_episode_steps=64`)
are unchanged across every pogema version examined, and the eval config explicitly
overrides all three.

| rule | config value | verdict |
| --- | --- | --- |
| `on_target` | `nothing` | **Confirmed.** `SumOfCostsAndMakespanMetric` is attached *only* for `on_target='nothing'`, and published DCC.json contains `SoC` and `makespan`. Under `finish` those keys are absent and `ep_length` becomes a float average. |
| `collision_system` | `soft` | **Confirmed unchanged.** The `soft` branch of `Pogema.move_agents` is byte-identical between 2024-06-11 and the pinned commit. |
| `max_episode_steps` | `128` | **Confirmed.** Published `ep_length` tops out at exactly 128, and 96-agent values (111, 86, 111) exceed 64. |

Each alternative was still run empirically at 96 agents, seeds 0-2 (published:
`111/5014`, `86/4492`, `111/5452`):

| variant | s0 | s1 | s2 | matches |
| --- | --- | --- | --- | ---: |
| baseline `nothing/soft/128` | 128/5100 | 128/4718 | 113/5241 | 0/3 |
| `collision=priority` | 128/5100 | 128/4718 | 113/5241 | 0/3 |
| `collision=block_both` | 128/7780 | 128/7973 | 128/7577 | 0/3 |
| `max_steps=64` | 64/3670 | 64/3763 | 64/4208 | 0/3 |
| `max_steps=256` | 256/6257 | 256/5423 | 113/5241 | 0/3 |
| `on_target=finish` | no SoC | no SoC | no SoC | 0/3 |

None reproduces the published records. Incidentally `priority` and `soft` produced
identical results on these episodes.

## Result 4: an early-2025 pin does not explain it either

Rebuilt with the 2024-09-18 pair (ICLR 2025 submission window): pogema `a655e6a`
(1.3.1) and pogema-toolbox `e351330` (0.1.1). At 96 agents, seeds 0-2:

- `ISR`, `CSR`, `SoC` and `makespan` are **identical** to the current pin.
- `ep_length` is **exactly 1 lower** in every episode (127/127/112 vs 128/128/113).

So the old stack runs the *same trajectories*; only the episode-length convention
changed by one step between pogema 1.3.1 and 1.5.0a0. Neither version matches
published. This +1 is a genuine reproducibility hazard for anyone comparing
`ep_length` across pogema versions, but it does not reconcile the gap.

## Bugs and blockers found in the benchmark repo

1. **`torch.load` has no `map_location`** (`algorithms/dcc/inference.py:70`). The
   shipped weights were serialised on CUDA, so DCC cannot load on any CPU-only
   machine — raising `RuntimeError: Attempting to deserialize object on a CUDA
   device` — even though `device: 'cpu'` is the config default. Confirmed on Linux
   as well as Windows; this is a real repo bug, not a platform artifact.
2. **`self.positions.astype(int)` is Linux-only correct** (same file). numpy's `int`
   is int32 on Windows and int64 on Linux, so on Windows the advanced indexing in
   `Network.step` raises `IndexError: tensors used as indices must be long, byte or
   bool tensors`.
3. **`obs_radius: 4` is mandatory but only mentioned in a comment.** DCC's conv stack
   is 9->7->5->3->1 with no padding, so `obs_radius: 5` fails with
   `RuntimeError: shape '[32, 32, 6, 9, 9]' is invalid for input of size 743424`.
4. **Two conflicting definitions of the same map.**
   `algorithms/experiments/03-warehouse/maps.yaml` uses `!` where
   `raw_data_MAPF/03-warehouse/maps.yaml` uses `.`. In pogema `.` joins the
   start/goal pools and `!` does not, so the same seed yields different instances.
   The `raw_data` variant is the one that reproduces the canonical scenario
   coordinates, and is what we used.
5. **The config that produced `DCC.json` is not in the repo.** Every saved
   `raw_data_MAPF/*/*.yaml` lists only `LaCAM` (plus `Follower` in one case) under
   `algorithms`, while eight algorithms' result JSONs sit beside it — these are
   last-run configs, not per-algorithm ones. None specifies `obs_radius`, yet DCC
   provably requires 4. So at least one setting used for the DCC run is unrecorded,
   and others may be too.

## The platform shims

Two shims were applied, both in our own driver — the benchmark's files were never
edited. Both are value-neutral, and this is measured rather than argued: the WSL run
applied only the first and still produced results identical to the Windows run,
which applied both.

**Shim 1 — `torch.load` defaulted to `map_location='cpu'`**
Changes only *where tensors are materialised at unpickle time*. State-dict values are
bit-identical, and `self.agent.to(self.cfg.device)` runs on the next line, so the
network ends up on CPU either way. Without it DCC does not load at all. **Required on
Linux too.**

**Shim 2 — `Network.step` coerces `pos` to int64**
Widens the position tensor from int32 to int64. Values are identical (coordinates are
at most 46, so no overflow); torch simply requires long tensors for advanced indexing.
Needed only on Windows. **Not applied in the WSL run at all**, with no change in results.

## Unexplained

The residual signature, still unaccounted for:

- Published episodes are consistently *shorter* (96 agents: 111/86/111 vs our
  128/128/113) at comparable sum-of-costs.
- Published `avg_agents_density` is systematically ~25-35% higher at every agent
  count. At reset — identical instances, no policy involved — `obs_radius=4` gives
  0.0408 at 32 agents and `obs_radius=5` gives 0.0362, but the published *episode
  average* is 0.0556. Their agents become far more crowded over an episode than ours
  do, on the same instances.
- Published DCC's density is also an outlier against its own peers at 32 agents
  (LaCAM 0.0462, SCRIMP 0.0448, IQL 0.0435, MAMBA 0.0390, DCC 0.0556).

Combined with the 128->160 crossover, this still looks like an environment-rule or
metric-accounting difference, but not one expressible through `on_target`,
`collision_system`, `max_episode_steps`, or the package versions tested.

## If someone picks this up

The next lead is the unrecorded DCC config (blocker 5). Since `obs_radius` was
demonstrably changed for the DCC run and not saved, other settings may have been too.
Worth trying: asking the authors for the exact DCC evaluation config and environment
version, or checking the ICLR 2025 supplementary material. A version bisect of the
*policy* is not worth pursuing — both shipped checkpoints (`128000.pth`, `136000.pth`)
were tested and neither matches.

## Reproducing this investigation

```
git clone https://github.com/Cognitive-AI-Systems/pogema-benchmark.git   # hyphens
pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
pip install pydantic==1.9.1 "numpy<2" PyYAML==6.0.1 \
    git+https://github.com/Cognitive-AI-Systems/pogema.git@4ca698a
pip install --no-deps git+https://github.com/Cognitive-AI-Systems/pogema-toolbox.git@aeefc2cd917
```

`--no-deps` on the toolbox is required: it depends on unpinned `pogema`, which
conflicts with the pinned direct URL and makes pip's resolution fail.

Environments used:

| | Windows | WSL2 | early-2025 |
| --- | --- | --- | --- |
| OS | Windows 11 | Ubuntu 22.04.5 | Ubuntu 22.04.5 |
| Python | 3.10.8 | 3.10.12 | 3.10.12 |
| torch | 1.13.1+cpu | 1.13.1+cpu | 1.13.1+cpu |
| pogema | 1.5.0a0 (`4ca698a`) | 1.5.0a0 (`4ca698a`) | 1.3.1 (`a655e6a`) |
| pogema-toolbox | 0.2.0 (`aeefc2cd917`) | 0.2.0 (`aeefc2cd917`) | 0.1.1 (`e351330`) |

Runtime note: the full 96-episode sweep took 9.8 hours on CPU, sequential. DCC's
`selective_comm` builds an n-by-n observation tensor every step, so cost grows
sharply with agent count — 192 agents means 36,864 conv passes per step.
