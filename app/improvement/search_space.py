"""Tunable hyper-parameter spaces for rule-based dispatch policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    """One tunable constructor argument."""

    name: str
    low: float
    high: float
    is_int: bool = False

    def clip(self, value: float) -> float | int:
        v = float(np.clip(value, self.low, self.high))
        return int(round(v)) if self.is_int else round(v, 3)

    def sample(self, rng: np.random.Generator) -> float | int:
        return self.clip(rng.uniform(self.low, self.high))

    def perturb(self, value: float, step: float, rng: np.random.Generator) -> float | int:
        """Gaussian move with std = step * (high - low); ints always move by at least 1."""
        delta = rng.normal(0.0, step * (self.high - self.low))
        moved = self.clip(value + delta)
        if self.is_int and moved == int(round(value)):
            moved = self.clip(value + (1 if delta >= 0 else -1))
        return moved


SEARCH_SPACES: dict[str, list[ParamSpec]] = {
    "greedy_cost": [
        ParamSpec("overflow_slack_minutes", 0.0, 1500.0),
        ParamSpec("defer_slack_minutes", 60.0, 1500.0),
        ParamSpec("defer_cost_threshold", 10.0, 200.0),
        ParamSpec("fixed_dispatch_penalty", 0.0, 120.0),
    ],
    "fifo_edf": [ParamSpec("overflow_slack_minutes", 0.0, 1500.0)],
    "nearest_resource": [ParamSpec("overflow_slack_minutes", 0.0, 1500.0)],
    "fixed_batch": [
        ParamSpec("batch_size", 1, 6, is_int=True),
        ParamSpec("urgency_minutes", 60.0, 600.0),
    ],
}


def tunable_policy_ids() -> list[str]:
    return list(SEARCH_SPACES)


def clip_params(policy_id: str, params: dict[str, Any]) -> dict[str, float | int]:
    return {spec.name: spec.clip(params[spec.name]) for spec in SEARCH_SPACES[policy_id]}


def sample_params(policy_id: str, rng: np.random.Generator) -> dict[str, float | int]:
    return {spec.name: spec.sample(rng) for spec in SEARCH_SPACES[policy_id]}


def perturb_params(
    policy_id: str,
    params: dict[str, Any],
    step: float,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    """Move a random non-empty subset of parameters; others are kept as-is."""
    specs = SEARCH_SPACES[policy_id]
    mask = rng.random(len(specs)) < 0.5
    if not mask.any():
        mask[rng.integers(0, len(specs))] = True
    out: dict[str, float | int] = {}
    for spec, move in zip(specs, mask, strict=True):
        cur = params[spec.name]
        out[spec.name] = spec.perturb(float(cur), step, rng) if move else spec.clip(cur)
    return out
