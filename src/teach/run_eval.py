"""Evaluate one model on the fixed subset, identically for every model.

Handles both kinds of competitor: the released MAPF-GPT checkpoints (and later
our students), and the classical solvers wrapped as teachers. They run on the
same instance configs, so every number in the final table comes from the same
puzzles.

    python src/teach/run_eval.py --model MAPF-GPT-2M --out runs/stage2/eval_2M

Resumable per evaluation set: a set whose results file is already complete is
skipped, so an interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO_ROOT = _repo_root()
SUBSET_DIR = REPO_ROOT / "configs" / "eval" / "subset"

#: Released checkpoints, by the name used in result files.
RELEASED_MODELS = {
    "MAPF-GPT-2M": "hf_weights/model-2M.pt",
    "MAPF-GPT-2M-DDG": "hf_weights/model-2M-DDG.pt",
    "MAPF-GPT-6M": "hf_weights/model-6M.pt",
}


class EvalError(RuntimeError):
    """Raised when an evaluation cannot be run as asked."""


def is_learned(model: str) -> bool:
    return model in RELEASED_MODELS or model.startswith("student-")


def make_greedy() -> None:
    """Make the student take its most likely action instead of sampling.

    ``MAPFGPTInference.act`` calls ``GPT.act`` without passing ``do_sample``,
    which defaults to True, so there is no configuration route to greedy
    decoding. Rather than edit MAPF-GPT, bind the default here: same weights,
    same observations, only the tie between sampling and argmax changes.
    """
    from gpt.model import GPT

    original = GPT.act

    def greedy_act(self, idx, do_sample=True, generator=None):
        return original(self, idx, do_sample=False, generator=generator)

    GPT.act = greedy_act


def register(
    model: str, device: str, num_process: int, weights: str | None,
    log_actions: bool = False,
) -> dict[str, Any]:
    """Register the environment and the algorithm; return its toolbox settings."""
    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.registry import ToolboxRegistry

    from create_env import create_eval_env, create_logging_env

    env_factory = create_logging_env if log_actions else create_eval_env
    ToolboxRegistry.register_env("Environment", env_factory, Environment)

    if is_learned(model):
        from gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig

        ToolboxRegistry.register_algorithm(
            "MAPF-GPT", MAPFGPTInference, MAPFGPTInferenceConfig
        )
        path = weights or RELEASED_MODELS.get(model)
        if path is None:
            raise EvalError(f"no weights known for {model}; pass --weights")
        # One process on GPU: the workers would contend for the same device.
        return {
            "name": "MAPF-GPT",
            "path_to_weights": path,
            "device": device,
            "parallel_backend": "sequential" if device.startswith("cuda") else "balanced_dask",
            "num_process": 1 if device.startswith("cuda") else num_process,
        }

    from teach.teacher_base import run_episode_recording_plan
    from teach.teachers import TEACHERS

    if model not in TEACHERS:
        raise EvalError(f"unknown model {model!r}; known: "
                        f"{sorted(RELEASED_MODELS) + sorted(TEACHERS)}")
    cls, cfg_cls = TEACHERS[model]
    ToolboxRegistry.register_algorithm(model, cls, cfg_cls)
    ToolboxRegistry.register_run_func("teacher_with_plan", run_episode_recording_plan)

    settings_path = REPO_ROOT / "configs" / "teachers" / f"{model}.yaml"
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    settings["run_episode_func"] = "teacher_with_plan"
    settings["num_process"] = num_process
    # Classical solvers are CPU-bound; the device field is irrelevant to them.
    return settings


def load_subset_maps() -> dict[str, str]:
    """Every map the subset references, from MAPF-GPT's own maps.yaml files."""
    maps: dict[str, str] = {}
    root = REPO_ROOT / "third_party" / "MAPF-GPT" / "eval_configs"
    for maps_file in sorted(root.rglob("maps.yaml")):
        maps.update(yaml.safe_load(maps_file.read_text(encoding="utf-8")))
    if not maps:
        raise EvalError(f"no maps found under {root}")
    return maps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default=None,
                        help="default: the device recorded by time_device.py")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--num-process", type=int, default=8)
    parser.add_argument("--sets", nargs="*", default=None)
    parser.add_argument(
        "--greedy", action="store_true",
        help="take the argmax action instead of sampling, to test whether "
             "sampling noise drives the ranking",
    )
    parser.add_argument(
        "--stuck-breaker", action="store_true",
        help="raise the sampling temperature for a robot that has not "
             "changed cell in --stuck-window steps (Task 2, Part 2)",
    )
    parser.add_argument(
        "--stuck-window", type=int, default=5,
        help="steps without a cell change before the breaker kicks in; "
             "results/README.md asks for the sweep 3, 5, 10 (default: 5)",
    )
    parser.add_argument(
        "--stuck-temperature", type=float, default=2.0,
        help="softmax temperature applied to a stuck robot's next action "
             "(default: 2.0; only read when --stuck-breaker is set)",
    )
    parser.add_argument(
        "--log-actions", action="store_true",
        help="use create_logging_env so made_actions and init_positions are "
             "recorded; needed for wait-share and stuck-share analysis",
    )
    return parser


def chosen_device(explicit: str | None) -> str:
    if explicit:
        return explicit
    timing = REPO_ROOT / "runs" / "stage2" / "device_timing.json"
    if timing.is_file():
        return json.loads(timing.read_text(encoding="utf-8"))["chosen_device"]
    raise EvalError(
        "no device given and runs/stage2/device_timing.json is missing; "
        "run src/teach/time_device.py first so the device is measured, not assumed"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from pogema_toolbox.evaluator import evaluation
    from pogema_toolbox.registry import ToolboxRegistry

    from teach.provenance import collect, write_run_metadata

    device = chosen_device(args.device)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    set_names = args.sets or sorted(p.stem for p in SUBSET_DIR.glob("*.yaml"))
    settings = register(args.model, device, args.num_process, args.weights,
                        log_actions=args.log_actions)
    if args.greedy:
        if not is_learned(args.model):
            raise EvalError("--greedy only applies to learned models")
        make_greedy()
        print("greedy decoding: do_sample=False")
    if args.stuck_breaker:
        if not is_learned(args.model):
            raise EvalError("--stuck-breaker only applies to learned models")
        if args.greedy:
            raise EvalError(
                "--stuck-breaker raises *sampling* temperature; it has no effect "
                "under --greedy (do_sample=False never reaches softmax sampling)"
            )
        from teach.stuck_breaker import install as install_stuck_breaker

        install_stuck_breaker(window=args.stuck_window, temperature=args.stuck_temperature)
        print(f"stuck breaker: window={args.stuck_window} temperature={args.stuck_temperature}")
    ToolboxRegistry.register_maps(load_subset_maps())

    totals: dict[str, Any] = {}
    elapsed_total = 0.0
    for set_name in set_names:
        results_path = out_dir / f"{set_name}.json"
        if results_path.is_file():
            records = json.loads(results_path.read_text(encoding="utf-8"))
            print(f"{set_name}: already done ({len(records)} instances), skipping")
            totals[set_name] = len(records)
            continue

        config = yaml.safe_load((SUBSET_DIR / f"{set_name}.yaml").read_text(encoding="utf-8"))
        config["algorithms"] = {args.model: settings}

        print(f"{set_name}: running on {device} ...", flush=True)
        started = time.monotonic()
        records = evaluation(config, eval_dir=None)
        took = time.monotonic() - started
        elapsed_total += took

        results_path.write_text(json.dumps(list(records)), encoding="utf-8", newline="\n")
        print(f"{set_name}: {len(records)} instances in {took:.1f}s", flush=True)
        totals[set_name] = len(records)

    required = ("MAPF-GPT",) if is_learned(args.model) else ("MAPF-GPT",)
    provenance = collect(REPO_ROOT, required_third_party=required)
    write_run_metadata(
        out_dir,
        provenance=provenance,
        config={"sets": set_names, "algorithm_settings": settings},
        seeds={"per_set": "see configs/eval/subset/*.yaml"},
        metrics={"instances_per_set": totals},
        extra={
            "model": args.model,
            "device": device,
            "wall_clock_sec": elapsed_total,
            "total_instances": sum(totals.values()),
            "greedy": bool(args.greedy),
            "log_actions": bool(args.log_actions),
            "stuck_breaker": bool(args.stuck_breaker),
            "stuck_window": args.stuck_window if args.stuck_breaker else None,
            "stuck_temperature": args.stuck_temperature if args.stuck_breaker else None,
        },
    )
    print(f"\n{args.model}: {sum(totals.values())} instances on {device} "
          f"in {elapsed_total:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
