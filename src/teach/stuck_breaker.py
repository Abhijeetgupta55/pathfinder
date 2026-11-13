"""Part 2 of Task 2: break a stuck robot out of deadlock by sampling hotter.

Copied from and modified against ``third_party/MAPF-GPT @842384e``:

- ``gpt/model.py::GPT.act`` -- extended, additively, with a ``temperature``
  argument. Omitted (the default), it reproduces the original exactly:
  masked logits straight into softmax, no division. The original has no
  temperature knob at all (confirmed by reading the pinned source), so there
  is nothing to bind a default onto the way ``run_eval.make_greedy`` does for
  ``do_sample`` -- the method has to be replaced, not just wrapped.
- ``gpt/inference.py::MAPFGPTInference.act`` -- copied whole and extended to
  (a) track each robot's recent cell history and (b) pass a per-robot
  temperature vector into ``GPT.act`` for whichever robots have gone
  ``window`` steps without changing cell. See ``PATCHES.md`` for the diff
  against upstream and the reasoning.

Both changes are additive and behind ``install()``: call it once, before
building ``MAPFGPTInference``, and the unmodified policy is bit-for-bit
unaffected until a robot actually sits still for ``window`` steps (matching
``results/README.md``'s "add it behind a flag so the unmodified policy stays
runnable").

Why this needs its own module instead of a one-line bind like
``make_greedy``: ``MAPFGPTInference.act`` builds the tensor it hands to
``GPT.act`` itself, with no parameter for a caller to influence, so raising
the temperature for specific rows means intercepting that call, not just the
arguments the toolbox passes in from outside.

    from teach.stuck_breaker import install, StuckTracker
    install(window=5, temperature=2.0)
    # ... build MAPFGPTInference as usual; its act() now carries the fix.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Sequence


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


for _p in (_repo_root() / "src", _repo_root() / "third_party" / "MAPF-GPT"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

Position = tuple[int, int]


class StuckTracker:
    """Per-robot cell history: who has not changed cell for ``window`` calls.

    Pure Python, independent of torch/MAPF-GPT, so it is unit-testable
    without the Linux build. ``reset()`` mirrors
    ``MAPFGPTInference.reset_states`` and must be called at the same point
    (a new episode), or history from the previous episode leaks in as a
    false "stuck since step 0".
    """

    def __init__(self, window: int):
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self._history: list[deque[Position]] = []

    def reset(self) -> None:
        self._history = []

    def update(self, positions: Sequence[Position]) -> list[bool]:
        """Record this step's positions; return who has been stuck ever since.

        "Stuck" here means the last ``window`` recorded positions are all the
        same cell -- the same convention as
        ``teach.load_rollouts.Episode.stuck_robots``, just computed online
        instead of from a finished path.
        """
        if not self._history:
            self._history = [deque(maxlen=self.window) for _ in positions]
        elif len(self._history) != len(positions):
            raise ValueError(
                f"robot count changed from {len(self._history)} to {len(positions)}; "
                "call reset() between episodes"
            )
        for history, position in zip(self._history, positions):
            history.append(tuple(int(c) for c in position))
        return [
            len(history) == self.window and len(set(history)) == 1
            for history in self._history
        ]


def install(window: int = 5, temperature: float = 2.0) -> None:
    """Patch ``GPT.act`` and ``MAPFGPTInference.act`` for the rest of the process.

    Args:
        window: steps without a cell change before a robot's temperature is
            raised. ``results/README.md`` asks for the sweep N = 3, 5, 10;
            pass one value per run (see ``run_eval.py --stuck-window``).
        temperature: the softmax temperature used for a stuck robot's next
            action. 1.0 would reproduce the unmodified policy even for stuck
            robots; kept a separate, explicit argument rather than folded
            into ``window`` so the two can be reported independently.

    Idempotent per temperature/window pair is not guaranteed -- call this
    once, before any ``MAPFGPTInference`` is constructed, same as
    ``run_eval.make_greedy``.
    """
    import torch
    import torch.nn.functional as F
    from gpt.inference import MAPFGPTInference
    from gpt.model import GPT
    from gpt.observation_generator import ObservationGenerator

    original_gpt_act = GPT.act

    def gpt_act(self, idx, do_sample=True, generator=None, temperature=None):
        if temperature is None:
            return original_gpt_act(self, idx, do_sample=do_sample, generator=generator)

        logits, _ = self(idx)
        logits = logits[:, -1, :]

        # Mirrors upstream: only the first 5 indices (wait + 4 moves) are
        # ever legal actions here; everything else is masked to -inf.
        mask = torch.ones_like(logits) * float("-inf")
        mask[:, :5] = logits[:, :5]

        temp = temperature
        if not torch.is_tensor(temp):
            temp = torch.full((logits.shape[0], 1), float(temp), device=logits.device)
        scaled_logits = mask / temp
        probs = F.softmax(scaled_logits, dim=-1)

        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)
        return idx_next.squeeze()

    GPT.act = gpt_act

    def inference_act(self, observations):
        tracker: StuckTracker | None = getattr(self, "_stuck_tracker", None)
        if tracker is None:
            tracker = StuckTracker(window)
            self._stuck_tracker = tracker

        stuck = None
        if isinstance(observations[0], dict):
            positions = [obs["global_xy"] for obs in observations]
            goals = [obs["global_target_xy"] for obs in observations]
            stuck = tracker.update(positions)
            if self.observation_generator is None:
                self.observation_generator = ObservationGenerator(
                    observations[0]["global_obstacles"].copy().astype(int).tolist(),
                    self.input_parameters,
                )
                self.observation_generator.create_agents(positions, goals)
                self.last_actions = [-1 for _ in range(len(observations))]
            self.observation_generator.update_agents(positions, goals, self.last_actions)
            inputs = self.observation_generator.generate_observations()
        else:
            # Pre-tokenised call (no raw env observation): nothing to track a
            # cell history from, so no robot can be marked stuck this step.
            inputs = observations

        temp_vec = None
        if stuck and any(stuck):
            temp_vec = torch.tensor(
                [temperature if s else 1.0 for s in stuck],
                device=self.cfg.device,
            ).unsqueeze(1)

        if len(inputs) > self.cfg.batch_size:
            actions: list[int] = []
            for i in range(0, len(inputs), self.cfg.batch_size):
                batch_inputs = inputs[i:i + self.cfg.batch_size]
                batch_temp = temp_vec[i:i + self.cfg.batch_size] if temp_vec is not None else None
                tensor_obs = torch.tensor(batch_inputs, dtype=torch.long, device=self.cfg.device)
                batch_actions = torch.squeeze(
                    self.net.act(tensor_obs, generator=self.torch_generator, temperature=batch_temp)
                ).tolist()
                actions.extend(batch_actions)
        else:
            tensor_obs = torch.tensor(inputs, dtype=torch.long, device=self.cfg.device)
            actions = torch.squeeze(
                self.net.act(tensor_obs, generator=self.torch_generator, temperature=temp_vec)
            ).tolist()

        if not isinstance(actions, list):
            actions = [actions]
        self.last_actions = actions.copy()
        return actions

    def reset_states(self) -> None:
        self.observation_generator = None
        self.torch_generator.manual_seed(0)
        tracker = getattr(self, "_stuck_tracker", None)
        if tracker is not None:
            tracker.reset()

    MAPFGPTInference.act = inference_act
    MAPFGPTInference.reset_states = reset_states


if __name__ == "__main__":
    raise SystemExit(
        "teach.stuck_breaker exposes install() and StuckTracker for import; "
        "run src/teach/run_eval.py --stuck-breaker to use it."
    )
