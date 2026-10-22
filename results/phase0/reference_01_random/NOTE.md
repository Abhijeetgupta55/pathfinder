# Reference run — smoke only, not a comparable baseline

## Device

**CPU.** Two independent pieces of evidence:

- `config.json` records the algorithm config as `"device": "cpu"` — explicitly set in
  `configs/eval/reference_01_random.yaml`, not left to the `"cuda"` default.
- The run log contains no occurrence of `cuda` at all. `MAPFGPTInference` emits
  `"<device> is not available, using cpu instead!"` whenever the configured device
  cannot be used; it never fired, which is consistent with `cpu` being honoured as
  requested rather than reached by fallback.

The host does have a usable GPU — WSL2 exposes an NVIDIA MX450 through `/dev/dxg`,
and the venv reports `cuda_available: True, device_count: 1` — so CPU here was a
choice, not a constraint.

## Torch build

```
torch 2.1.2+cu121   (cuda_version 12.1, cuda_available True, device_count 1)
```

The CUDA wheel was used on the CPU device. Note that `provenance.json` for this run
records only `"torch": "2.1.2"`: neither `importlib.metadata.version` nor
`pip freeze` preserves the local version suffix, so the CUDA and CPU wheels are
indistinguishable there. `src/teach/provenance.py` was fixed afterwards to record
`torch.__version__`, `cuda_version`, `cuda_available` and `device_count` separately;
this run predates that fix and was deliberately **not** re-run or retro-edited.

## Why this is not a comparable baseline

Evaluation device is part of the protocol: throughput, and therefore anything derived
from wall-clock, is not comparable across device types, and inference on CPU and GPU
is not guaranteed to be numerically identical. This run exists only to prove the
install is sound — LaCAM builds, the weights load, the toolbox evaluation loop works
end to end — and to give a sane CSR/ISR shape.

**The comparable reference is re-run in Phase 7, on the same device type as the
students.** Do not cite these numbers against student results.

## What it measured

MAPF-GPT-2M, 32 of the 128 `01-random` validation maps x 6 agent counts = 192
instances, `max_episode_steps: 128`, `seed: 0`, `collision_system: soft`,
`on_target: nothing`. Wall clock 10 517 s (2.9 h), `balanced_dask`, 4 processes.

| agents | n | CSR | ISR | SoC | makespan |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 32 | 1.0000 | 1.0000 | 124.0 | 27.1 |
| 16 | 32 | 1.0000 | 1.0000 | 273.8 | 32.7 |
| 24 | 32 | 1.0000 | 1.0000 | 443.7 | 36.0 |
| 32 | 32 | 1.0000 | 1.0000 | 651.7 | 40.5 |
| 48 | 32 | 0.9688 | 0.9980 | 1246.7 | 50.4 |
| 64 | 32 | 0.9062 | 0.9775 | 2175.4 | 64.0 |
| **all** | **192** | **0.9792** | **0.9959** | | |
