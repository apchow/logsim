"""Checks that currently FAIL because of a documented engine defect.

They are reported on the validation page instead of being hidden or loosened. If the engine is
fixed, the matching test in tests/test_validation.py fails and tells the maintainer to promote the
check to a normal one.
"""

from __future__ import annotations

from app.config import load_app_settings
from app.data.synthetic import generate_synthetic_dataset
from app.experiments.scenarios import load_scenarios
from app.policies.registry import build_policy
from app.simulation.env import ReverseLogisticsEnv
from app.validation.cases import Check

HOS_ISSUE = (
    "Measured, cause inferred from reading the code: ConstraintGuard estimates route time as 0.55×shortest leg + 0.45×Σ legs and only adds "
    "`worked_minutes_today` when a route ends, so a vehicle can be dispatched past its Hours-of-Service "
    "cap. `resource_utilization` is clipped to 1.0, which hides the overrun."
)


def run_known_issues() -> list[Check]:
    ds = generate_synthetic_dataset(seed=42)
    scenario = load_scenarios()["baseline_normal"]
    settings = load_app_settings()
    env = ReverseLogisticsEnv(dataset=ds, scenario=scenario, seed=101, sim_settings=settings.simulation)
    policy = build_policy("fifo_edf")
    obs, info = env.reset(seed=101)
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy.select_action(obs, info))
    sim = env.simulator
    assert sim is not None
    days = sim.settings.horizon_minutes / 1440.0
    worst = max(v.total_busy_minutes / (v.max_shift_minutes * days) for v in sim.vehicles.values())
    return [
        Check(
            "I. driver HOS (fifo_edf, baseline_normal, seed 101, 3 days)",
            "worst vehicle busy minutes ÷ (shift cap × days)",
            1.0,
            round(worst, 3),
            0.0,
            "each driver may work at most 540 min/day, so busy ÷ cap must be ≤ 1",
            relation="≤",
            known_deviation=HOS_ISSUE,
        )
    ]
