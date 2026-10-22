"""Time a released MAPF-GPT model on each device, to fix the evaluation device.

Evaluation device is part of the protocol (CLAUDE.md): models may only be
compared when the device type matches. This picks the faster device once, by
measurement rather than assumption, and records the result so every learned
model afterwards uses the same one.

    python src/teach/time_device.py --model 2M --num-agents 32 --episodes 3 \
        --out runs/stage2/device_timing.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def time_device(
    device: str, model: str, map_names: list[str], num_agents: int,
    max_episode_steps: int,
) -> dict[str, Any]:
    """Run one episode per map on ``device`` and report seconds per episode."""
    import torch
    import yaml
    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.registry import ToolboxRegistry
    from pogema_toolbox.run_episode import run_episode

    from create_env import create_eval_env
    from gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig

    if device.startswith("cuda") and not torch.cuda.is_available():
        return {"device": device, "available": False}

    root = _repo_root() / "third_party" / "MAPF-GPT"
    for maps_file in sorted((root / "eval_configs").rglob("maps.yaml")):
        ToolboxRegistry.register_maps(yaml.safe_load(maps_file.read_text()))

    algo = MAPFGPTInference(
        MAPFGPTInferenceConfig(
            path_to_weights=f"hf_weights/model-{model}.pt", device=device
        )
    )

    per_episode: list[float] = []
    results: list[dict[str, Any]] = []
    for map_name in map_names:
        env_cfg = Environment(
            with_animation=False, observation_type="MAPF", on_target="nothing",
            map_name=map_name, max_episode_steps=max_episode_steps,
            num_agents=num_agents, seed=0, obs_radius=5, collision_system="soft",
        )
        env = create_eval_env(env_cfg)
        algo.reset_states()
        started = time.perf_counter()
        result = run_episode(env, algo)
        per_episode.append(time.perf_counter() - started)
        results.append({"map_name": map_name, "CSR": result.get("CSR"),
                        "ISR": result.get("ISR"), "ep_length": result.get("ep_length")})

    payload = {
        "device": device,
        "available": True,
        "episodes": len(per_episode),
        "seconds_per_episode": per_episode,
        "mean_seconds": statistics.mean(per_episode),
        "total_seconds": sum(per_episode),
        "results": results,
    }
    if device.startswith("cuda"):
        payload["gpu_name"] = torch.cuda.get_device_name(0)
        payload["torch_version"] = torch.__version__
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="2M")
    parser.add_argument("--num-agents", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-episode-steps", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    map_names = [f"validation-random-seed-{i:03d}" for i in range(args.episodes)]

    measurements = {}
    for device in ("cuda", "cpu"):
        print(f"timing {device} ...", flush=True)
        measurements[device] = time_device(
            device, args.model, map_names, args.num_agents, args.max_episode_steps
        )

    usable = {d: m for d, m in measurements.items() if m.get("available")}
    chosen = min(usable, key=lambda d: usable[d]["mean_seconds"])

    print()
    header = f"{'device':<8}{'available':>11}{'mean s/episode':>17}{'total s':>10}"
    print(header)
    print("-" * len(header))
    for device, m in measurements.items():
        if not m.get("available"):
            print(f"{device:<8}{'no':>11}{'-':>17}{'-':>10}")
            continue
        print(f"{device:<8}{'yes':>11}{m['mean_seconds']:>17.2f}{m['total_seconds']:>10.2f}")
    print()
    speedup = (usable["cpu"]["mean_seconds"] / usable[chosen]["mean_seconds"]
               if "cpu" in usable else 1.0)
    print(f"chosen device: {chosen}  ({speedup:.2f}x faster than cpu)")

    payload = {
        "model": args.model,
        "num_agents": args.num_agents,
        "max_episode_steps": args.max_episode_steps,
        "measurements": measurements,
        "chosen_device": chosen,
        "speedup_vs_cpu": speedup,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
