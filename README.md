# pathfinder

Two things live in this repository:

- `src/mapf/` — the group project's MAPF engine (environment, A* planner, metrics,
  JSON traces). Unrelated to the teacher study below; see its own tests.
- `src/teach/` — the **teacher study**: does a better MAPF teacher produce a better
  learned student? Teachers are LaCAM, EECBS and PIBT; the student is MAPF-GPT (2M).
  Project rules are in `CLAUDE.md`.

## Where the results are

- **`results/SUMMARY.md`** — what the teacher study found.
- **`results/README.md`** — the data dictionary: every committed result file,
  the move and coordinate conventions, and which files each follow-on task
  needs. **Start there if you are picking up a piece of this work.**
- `DECISIONS.md` — every judgement call, timestamped, including the
  pre-registered analysis rules.
- `PATCHES.md` — the one change made to third-party code.

Per-instance result records are committed (14 MB). `runs/` is not: it holds the
lessons (587 MB of `.arrow`) and the student checkpoints, and lives on the WSL
box only. `results/README.md` says how to rebuild each one.

## Demo viewer

A static page that plays our recorded replays side by side and shows the result
tables. Every number on screen is read from a file under `results/`, and the
page prints the source path beside it; anything absent shows "not available"
rather than a filled-in value.

```bash
python scripts/build_viewer_data.py     # collect + validate into viewer/data/
python scripts/serve_viewer.py          # http://localhost:8000
```

The build step must be re-run after new results land. It validates every replay
against the schema `src/teach/to_replay.py` writes (robot count constant across
steps, one goal per robot, every position inside the map and off a wall) and
skips invalid files with a message instead of repairing them. A scene is only
built when all of its replays are on the *same* instance.

Serving is needed because ES modules will not load over `file://`. Opening
`viewer/index.html` directly still works for drag-and-drop: drop a replay JSON
onto a panel.

Keys: <kbd>Space</kbd> play, arrows step, <kbd>Home</kbd> restart,
<kbd>1</kbd>/<kbd>2</kbd>/<kbd>3</kbd> panels, <kbd>F</kbd> fullscreen.

**Record** captures the visible panels to MP4 where the browser supports it and
WebM otherwise. To convert:

```bash
ffmpeg -i scene.webm -c:v libx264 -crf 20 -pix_fmt yuv420p scene.mp4
```

## Teacher study setup

Everything in `src/teach/` runs on **Linux**. This is not a preference:
`third_party/MAPF-GPT/lacam/inference.py` hard-codes `liblacam.so` and shells out to
`cmake . && make -j8` on import, and EECBS needs Boost and a POSIX toolchain. On
Windows, use WSL2 with Ubuntu 22.04.

### 1. System packages

```bash
sudo apt-get install -y cmake libboost-all-dev g++ git
```

Verified with cmake 3.22.1, g++ 11.4.0, Boost 1.74.

**On the cluster there is no sudo**, so apt is not available. Get the same tools from
conda-forge instead:

```bash
conda install -c conda-forge cmake boost-cpp
```

and point EECBS's CMake at that Boost when building:

```bash
cmake -DBOOST_ROOT="$CONDA_PREFIX" .
```

### 2. Third-party sources

`third_party/` is gitignored. Clone the pinned revisions:

```bash
bash scripts/setup_third_party.sh
```

Commits are declared in `third_party_pins.json`, which is the single source of truth
shared by that script and `src/teach/provenance.py`. Every run records them, so any
number can be traced back to the exact external code that produced it.

| dependency | mode | pin |
| --- | --- | --- |
| MAPF-GPT | clone | `842384e` |
| EECBS | clone | `06ec7058` |
| pypibt | vendored under `src/teach/vendor/` with its MIT licence | `a3c97f60` |

### 3. Python environment

Python 3.10, created with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.10 /root/venvs/teach
VIRTUAL_ENV=/root/venvs/teach uv pip install -r third_party/MAPF-GPT/docker/requirements.txt
VIRTUAL_ENV=/root/venvs/teach uv pip install pip   # uv venv omits pip; provenance needs `pip freeze`
```

What you get: Python 3.10.12, **torch 2.1.2+cu121**, pogema 1.4.0, pogema-toolbox
0.1.1, numpy 1.26.4, pydantic 1.9.1. The venv is **5.0 GB**.

Installing a CPU-only torch first does *not* stick: `docker/requirements.txt` pins
`typing-extensions==4.5.0`, which no recent torch accepts, so the resolver walks torch
back to 2.1.2 and takes the default PyPI wheel — the one carrying the CUDA 12.1
runtime. **Keep it.** WSL2 exposes the host GPU through `/dev/dxg`, and this venv
reports `cuda_available: True, device_count: 1`, so the same environment serves the
later GPU run. Force the CPU wheel only on a genuinely CPU-only box, and only *after*
the requirements install:

```bash
VIRTUAL_ENV=/root/venvs/teach uv pip install torch==2.1.2 \
    --index-url https://download.pytorch.org/whl/cpu
```

Beware when recording versions: neither `importlib.metadata.version` nor `pip freeze`
keeps the local suffix — both say `2.1.2` for the CUDA and CPU wheels alike. That is
why `provenance.py` records `torch.__version__` (`2.1.2+cu121`) separately.

The venv lives outside the repository because it sits on the Linux filesystem;
installing thousands of small files onto a `/mnt/...` Windows mount is far slower.

### 4. Running MAPF-GPT entry points

MAPF-GPT resolves paths relative to its own root (`lacam/liblacam.so`,
`hf_weights/...`, `eval_configs/...`). Run its entry points with the working directory
set to `third_party/MAPF-GPT` and pass **absolute** paths to our files.

```bash
cd third_party/MAPF-GPT
/root/venvs/teach/bin/python example.py --model 2M \
    --map_name validation-mazes-seed-000 --num_agents 32 --device cpu
```

The first import of `lacam.inference` builds `liblacam.so` via cmake; the first run of
a model downloads its weights from HuggingFace into `hf_weights/`.

## Phase 0 reference run — smoke only

`runs/phase0/reference_01_random/` (summary committed under
`results/phase0/reference_01_random/`) holds MAPF-GPT-2M on 192 instances:
CSR 0.979, ISR 0.996 overall. It ran **on CPU**, with torch 2.1.2+cu121.

Treat it as a **smoke reference only** — proof that the install works, not a baseline
to cite. Evaluation device is part of the protocol (see `CLAUDE.md`), and these
numbers were produced on a different device type from the one the students will use.
**The comparable reference is re-run in Phase 7 on the same device type as the
students.** See that run's `NOTE.md` for the full device evidence.
