# Patches to third-party code

`third_party/` is never edited. When a change is unavoidable the file is copied
into `src/teach/` with a provenance header naming its origin and commit, and
every change is listed here.

---

## `src/teach/generate_observations_patched.py`

Copied from `MAPF-GPT tokenizer/generate_observations.py @842384e`.

### Change 1 — neighbour ordering in `generate_agent_proximity`

**What.** Neighbouring agents are ordered by Manhattan distance from the ego
robot, ties broken by agent index, ascending. Upstream orders them by
cost-to-go (true shortest-path) distance.

```python
# upstream
distance = self.cost2go_data[tuple(coordinates[i])][coordinates[j][0]][coordinates[j][1]]
if distance >= 0:
    distances.append((j, distance))

# patched
distance = dx + dy
distances.append((j, distance))
```

**Why.** MAPF-GPT encodes an observation twice, with two different
implementations:

| | file | neighbour order |
| --- | --- | --- |
| dataset (offline) | `tokenizer/generate_observations.py` | cost-to-go distance |
| inference (online) | `gpt/observation_generator.cpp::get_agents_info` | Manhattan distance |

The agent slots are positional in the 256-token sequence, so a different order
is a different observation. Measured on 3 solved LaCAM episodes from our pilot:
**0.4766 token-for-token match**. Of 300 sampled rows, 192 were identical, 108
had the *same neighbour set in a different order*, 0 had a different set, and 0
differed in the cost2go block — the divergence is entirely ordering.

The two agree in open space, where the shortest path equals the straight line,
and diverge inside mazes where walls make them differ. So the skew is not
uniform: it grows with crowding and with maze structure, and those conditions
are reached at different rates by different teachers (PIBT rarely survives
crowded mazes at all). Leaving it in place would therefore bias the very
teacher ranking this study exists to measure, which is why it is patched rather
than documented and tolerated.

Inference is the side that cannot change: the released checkpoints have already
been evaluated through it, and altering it would make our students
incomparable with them. So the dataset side moves.

**Scope.** The neighbour *set* is unchanged — the same square window of radius
`agents_radius`. The upstream reachability guard (`if distance >= 0`) is dropped
because Manhattan distance is never negative and because inference applies no
such filter; our diagnosis found the two sets already identical, so this only
removes a latent divergence rather than changing behaviour we observed.

Nothing else differs from upstream. The patched module still calls MAPF-GPT's
own C++ encoder (`tokenizer/encoder.cpp`) to produce the tokens.

**Consequence for the results.** Our three students are trained without this
skew; the released MAPF-GPT checkpoints were trained with it. That is a genuine
difference between the two groups of learned models and is recorded in
`results/SUMMARY.md`.
