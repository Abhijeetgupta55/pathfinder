# Does a better MAPF teacher make a better learned student?

**No — on this evidence the relationship is inverted.** The weakest of the three
teachers produced the strongest student, and the strongest teacher produced the
weakest one, replicated across two training seeds.

---

## The numbers

### Teachers, measured before any student was trained

On the 851 puzzles all three solved (of 1,200), with coverage over the full set
beside each ratio, because a teacher can look efficient merely by failing the
congested puzzles that make everyone's costs worse:

| teacher | SoC / lower bound (shared set) | 95% CI | solved (full set) | s/puzzle |
| --- | ---: | --- | ---: | ---: |
| EECBS | **1.088** | [1.082, 1.095] | 96.5% | 3.7 |
| LaCAM | 1.126 | [1.116, 1.137] | 100.0% | 10.4 |
| PIBT | 1.332 | [1.315, 1.351] | 71.2% | 0.2 |

Quality ordering: **EECBS > LaCAM > PIBT.**

### Students, same lessons, same volume, same split

262,144 training lessons each, drawn only from the shared puzzles, validated on
37 held-out **maps**. Mean of the two primary sets (01-random, 02-mazes):

| student | CSR seed 0 | CSR seed 1 | ISR seed 0 | ISR seed 1 |
| --- | ---: | ---: | ---: | ---: |
| **PIBT** | **0.396** | **0.448** | **0.778** | **0.778** |
| LaCAM | 0.240 | 0.302 | 0.730 | 0.765 |
| EECBS | 0.125 | 0.115 | 0.680 | 0.688 |

Student ordering: **PIBT > LaCAM > EECBS** — the exact inverse of teacher
quality, in both seeds, on both sets (4/4).

### What survives the significance rule

With one seed, overlapping 95% intervals mean "no detectable difference"
(pre-registered). Applied per seed and per set:

- **student-PIBT > student-EECBS: detectable in every case.** Non-overlapping on
  CSR for both sets in both seeds.
- **student-PIBT vs student-LaCAM: intervals overlap.** No detectable
  difference, despite PIBT leading on all four point estimates.
- **student-LaCAM vs student-EECBS: marginal**, intervals touching.

So the claim that survives is narrow and, crucially, still contradicts the
hypothesis: **the student of the worst teacher is detectably better than the
student of the best teacher.**

---

## Why this is probably not an artefact

Four alternative explanations were tested and none holds.

**Mislabelled lessons — ruled out.** For 1,000 random lessons per teacher we
rebuilt the robot's cell at *t* and *t+1* from the instance and checked the
label's move connects them. Alignment was **1.000000** for all three teachers,
zero mismatches.

**Stochasticity — ruled out.** MAPF-GPT samples its action, so a flatter policy
explores more. On a common pool of all three teachers' held-out lessons the PIBT
student is *not* unusually high-entropy (0.4301 bits) — it sits level with LaCAM
(0.4236), while the *worst* student, EECBS, is the highest at 0.5250. The
correlation runs opposite to the alternative explanation.

**Sampling noise — ruled out.** Under greedy decoding (`do_sample=False`) the
ranking is preserved: PIBT is the only student scoring above zero
(CSR 0.083 random / 0.042 mazes) while LaCAM and EECBS both collapse to 0.000.

**Different data volume or curriculum — excluded by construction.** Identical
lesson counts, identical shared puzzles, identical held-out maps.

---

## The mechanism we can see

The rollout statistics show *how* the students differ, not merely that they do.
Share of actions that are waits, and share of robots motionless for the final 20
steps while not on their goal:

| student | wait % (rand / maze) | stuck % (rand / maze) |
| --- | ---: | ---: |
| PIBT | **71.7 / 77.2** | **6.5 / 11.3** |
| LaCAM | 79.2 / 80.0 | 5.2 / 14.1 |
| EECBS | 82.3 / 84.2 | 9.7 / 22.1 |

Stuck share tracks CSR exactly. The students do not differ much in how well they
imitate — they differ in how often imitation ends in deadlock.

A striking secondary result: **greedy decoding destroys all three students**
(wait rises to ~90%, over half the robots freeze, CSR falls to ~0). The argmax
action is overwhelmingly "wait", and once every robot waits nothing ever moves.
These policies depend on sampling to break symmetry.

### Hypothesis, not conclusion

A hypothesis consistent with these results — **not established by them** — is the
**imitation gap** (Weihs et al., *Bridging the Imitation Gap by Adaptive
Insubordination*, NeurIPS 2021, [arXiv:2007.12173](https://arxiv.org/abs/2007.12173)):
a partially-observing student cannot in general represent the policy of a
fully-observing expert, so imitation accuracy and deployed performance come
apart.

PIBT is itself a reactive, decentralised policy — the same class the student can
represent. LaCAM and EECBS are centralised search algorithms whose solutions may
simply not be realisable from a 5-cell observation window. That would explain the
otherwise odd dissociation below.

**The dissociation that motivates it:** the LaCAM student imitates far better
(validation accuracy 0.920 / loss 0.228, against ~0.83 / ~0.34 for the others)
yet does not perform best. Imitation accuracy is not the operative variable.

This remains a hypothesis. It is supported by a mechanism we measured (deadlock
rate) and by a theory that predicts it, but it has not been tested directly —
that would need, for example, a centralised teacher restricted to the student's
observation window.

---

## Teachability did not explain anything — and v1 was wrong

**The first teachability measurement was an artefact and must not be cited.**
Exact-match grouping found every teacher agreeing with itself to four decimals
(≥0.9997). The composition check showed why: repeated exact-match groups are
**100% wait actions** for LaCAM and EECBS (99.4% for PIBT), against a 50/50
wait–move split across all lessons. The measure was only ever asking "does the
teacher wait again in an identical situation?"

Coarsening (dropping past-move tokens, then other robots' goals) roughly doubles
coverage to ~0.20 and does separate the teachers, most sharply in the `near`
stratum (another robot within Manhattan 2):

| teacher | H(action \| obs), near, L1 | 95% CI |
| --- | ---: | --- |
| EECBS | 0.00073 | [0.99932, 0.99989] agreement |
| LaCAM | 0.00145 | [0.99896, 0.99952] agreement |
| PIBT | **0.03342** | [0.98118, 0.98793] agreement |

PIBT is detectably the least self-consistent under contention — it is the only
teacher with randomised tie-breaking, and it is perfectly consistent when *not*
near other robots. **Yet it produced the best student.** Teachability, as defined
here, anti-correlates with student outcome; it does not explain it.

---

## Reference points

Classical solvers and released models on the same instances and device (CSR):

| model | 01-random | 02-mazes |
| --- | ---: | ---: |
| LaCAM (solver) | 1.000 | 0.958 |
| MAPF-GPT-2M-DDG (released) | 0.979 | 0.958 |
| MAPF-GPT-6M (released) | 0.938 | 0.792 |
| MAPF-GPT-2M (released) | 0.938 | 0.708 |
| EECBS (solver) | 0.875 | 0.646 |
| PIBT (solver) | 0.708 | 0.438 |
| **best student (PIBT, seed 1)** | 0.625 | 0.271 |
| independent A* (baseline) | 0.000 | 0.000 |

Our students sit far below the released models, as expected: they saw 262k
lessons against the millions behind the released checkpoints.

---

## Limitations

- **262,144 lessons per teacher**, capped by the shared solved set (851 of 1,200
  puzzles). This is a small fraction of what the released models trained on, and
  the absolute scores reflect that.
- **~11.7 passes over that data.** Train–validation gaps stayed within ±0.018, so
  overfitting appears limited, but the data is seen many times.
- **Two seeds.** The ordering replicates 4/4, but PIBT vs LaCAM remains
  statistically indistinguishable; only PIBT vs EECBS separates.
- **Three teachers is three data points.** No regression is warranted; the
  "inverted relationship" is an ordering over three items.
- **The shared set is easier than the full set.** It is 35% maze / 65% random
  despite a 50/50 puzzle set, because PIBT fails crowded mazes. Absolute SoC
  ratios on it understate the full distribution's difficulty.
- **One architecture, one size** (MAPF-GPT 2M). Whether the inversion survives at
  6M or 85M is untested.
- **Our students are trained without a skew the released models have.**
  MAPF-GPT's offline dataset orders neighbouring agents by cost-to-go distance
  while its inference encoder uses Manhattan distance — a 0.48 token-for-token
  match on our pilot. We patched the dataset side to match inference
  (see `PATCHES.md`), raising the match to 0.993–0.995. The released checkpoints
  were trained *with* that skew; ours were not. This makes our students and the
  released models not strictly comparable as learned models.
- **03-warehouse is at ceiling** (every classical and released model scores
  1.000) and **05-puzzles is out of training range** (2–4 robots against the
  16/24/32 taught), so neither set discriminates. Both are reported, neither is
  primary.
- **Evaluation device was CUDA for every learned model**, measured as 14.4x
  faster than CPU. Classical solvers ran on CPU, which is irrelevant to their
  solution quality but makes runtime columns non-comparable across families.

---

## Artefacts

| file | contents |
| --- | --- |
| `results/comparison.csv` | every model x eval set, CSR/ISR/SoC with 95% intervals |
| `results/comparison_seeds.csv` | students, both seeds |
| `results/teachability.csv` | v1 (exact match) — **superseded, see v2** |
| `results/teachability_v2.csv` | coarsening x stratum, with composition |
| `results/alternatives_check.json` | label alignment, policy entropy |
| `results/rollout_stats.json` | wait share, stuck share, sampled vs greedy |
| `results/stage4_curves.json`, `..._seed1.json` | training curves, checkpoint choice |
| `results/figures/student_curves.png` | loss and accuracy, three students |
| `results/figures/teacher_vs_student.png` | the three-panel result figure |
| `DECISIONS.md` | every judgement call, timestamped |
| `PATCHES.md` | the one change made to third-party code |

All intervals bootstrap over **maps**, never instances: instances on one map
share its walls and congestion, and in the pilot set they also share robot
placements, so resampling instances would understate the variance.
