"""Policy factory registry mapping CLI/API policy IDs to instantiated policy objects."""

from __future__ import annotations

from pathlib import Path

from app.policies.base import BasePolicy
from app.policies.ml.risk_scorer import MLRiskDispatchPolicy
from app.policies.optimizers.ortools_dispatcher import ORToolsDispatchPolicy
from app.policies.rules.fifo_edf import FIFODispatchPolicy
from app.policies.rules.fixed_batch import FixedBatchDispatchPolicy
from app.policies.rules.greedy_cost import GreedyCostPolicy
from app.policies.rules.nearest import NearestVehiclePolicy
from app.policies.rules.replay import CurrentPolicyReplay, DoNothingPolicy

TUNED_SUFFIX = "_tuned"

_RULE_BUILDERS: dict[str, type[BasePolicy]] = {
    "do_nothing": DoNothingPolicy,
    "current_replay": CurrentPolicyReplay,
    "fifo_edf": FIFODispatchPolicy,
    "nearest_resource": NearestVehiclePolicy,
    "fixed_batch": FixedBatchDispatchPolicy,
    "greedy_cost": GreedyCostPolicy,
    "ortools_optimizer": ORToolsDispatchPolicy,
    "ml_risk_scorer": MLRiskDispatchPolicy,
}


def tuned_policy_ids() -> list[str]:
    """IDs of self-improved variants present in the tuned-parameter store."""
    from app.improvement.store import load_tuned

    return [f"{pid}{TUNED_SUFFIX}" for pid in sorted(load_tuned())]


def available_policy_ids() -> list[str]:
    """Return canonical list of all registered policy IDs (plus any `*_tuned` variants)."""
    return [*_base_policy_ids(), *tuned_policy_ids()]


def _base_policy_ids() -> list[str]:
    return [
        "do_nothing",
        "current_replay",
        "fifo_edf",
        "nearest_resource",
        "fixed_batch",
        "greedy_cost",
        "ortools_optimizer",
        "ml_risk_scorer",
        "ppo_agent",
    ]


def build_policy(
    policy_id: str,
    ppo_model_path: str | Path = "artifacts/models/ppo_reverse_dispatcher.zip",
) -> BasePolicy:
    """Instantiate a registered policy by ID (lazy-loading torch/SB3 for PPO)."""
    if policy_id == "ppo_agent":
        from app.policies.rl.ppo_policy import RLPPOPolicy

        return RLPPOPolicy(model_path=ppo_model_path)

    if policy_id.endswith(TUNED_SUFFIX):
        return _build_tuned(policy_id)

    cls = _RULE_BUILDERS.get(policy_id)
    if cls is None:
        raise ValueError(
            f"Unknown policy_id='{policy_id}'. Available: {', '.join(available_policy_ids())}"
        )
    return cls()


def build_policy_with_params(base_policy_id: str, params: dict[str, float | int]) -> BasePolicy:
    """Instantiate a rule policy with explicit constructor parameters."""
    cls = _RULE_BUILDERS.get(base_policy_id)
    if cls is None:
        raise ValueError(f"Unknown base policy_id='{base_policy_id}'")
    return cls(**params)  # type: ignore[call-arg]


def _build_tuned(policy_id: str) -> BasePolicy:
    from app.improvement.store import load_tuned

    base_id = policy_id.removesuffix(TUNED_SUFFIX)
    entry = load_tuned().get(base_id)
    if entry is None:
        raise ValueError(
            f"No tuned parameters stored for '{base_id}'. Run `logisticsbt improve -p {base_id}` first."
        )
    pol = build_policy_with_params(base_id, entry.params)
    pol.policy_id = policy_id
    pol.policy_version = f"tuned-gen{entry.generation}"
    return pol
