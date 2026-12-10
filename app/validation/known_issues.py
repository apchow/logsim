"""Driver Hours-of-Service (HOS) measured on full simulated runs, independently of engine counters.

Method: for every vehicle and shift day (06:00-06:00), sum the `route_minutes` reported by the
route-completion events in the immutable event log, and compare with the driver's 540-minute cap.

* I1 (must pass): undisturbed scenario, every policy that dispatches vehicles.
* I2 (known deviation, narrowed): a scenario whose disruptions switch on while routes are already
  under way. The guard plans with conditions known at dispatch and zero look-ahead, so a route that
  was legal when dispatched can overrun when weather / carrier delay / a dock-capacity cut starts
  mid-route. That residual is reported, not hidden or loosened.
"""

from __future__ import annotations

import collections

from app.config import load_app_settings
from app.data.synthetic import generate_synthetic_dataset
from app.domain.enums import EventType
from app.experiments.scenarios import load_scenarios
from app.policies.registry import build_policy
from app.simulation.env import ReverseLogisticsEnv
from app.validation.cases import Check

SEEDS = (1001, 1002, 1003)
POLICIES = ("fifo_edf", "nearest_resource", "fixed_batch", "greedy_cost", "ortools_optimizer", "ml_risk_scorer")
CAP_MIN = 540.0

STORM_NOTE = (
    "Residual after the HOS fix: the guard plans each route with transit noise at its maximum and the "
    "conditions known at dispatch, but it cannot see disruptions that start later. In `storm_tight_sla` "
    "weather (×1.5), carrier delay (×1.3) and a 60 % dock-capacity cut begin at minutes 600-900, so "
    "routes dispatched just before them overrun the plan made at dispatch. "
    "Dock queueing is likewise not predicted."
)


def worst_daily_minutes(scenario_id: str, policies: tuple[str, ...] = POLICIES) -> float:
    """Largest route-minutes any vehicle accrues in one shift day, over `policies` × SEEDS."""
    settings = load_app_settings()
    scenario = load_scenarios()[scenario_id]
    worst = 0.0
    for pid in policies:
        for seed in SEEDS:
            env = ReverseLogisticsEnv(
                dataset=generate_synthetic_dataset(seed=seed),
                scenario=scenario,
                seed=seed,
                sim_settings=settings.simulation,
            )
            policy = build_policy(pid)
            policy.reset(seed=seed)
            obs, info = env.reset(seed=seed)
            done = False
            while not done:
                obs, _, done, _, info = env.step(policy.select_action(obs, info))
            assert env.simulator is not None
            per_day: dict[tuple[str | None, int], float] = collections.defaultdict(float)
            for rec in env.simulator.event_log.records:
                if rec.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in rec.payload:
                    per_day[(rec.resource_id, int((rec.timestamp_minute - 360.0) // 1440.0))] += float(
                        rec.payload["route_minutes"]
                    )
            worst = max(worst, max(per_day.values(), default=0.0))
    return worst


def run_known_issues() -> list[Check]:
    scope = f"{len(POLICIES)} dispatching policies × seeds {SEEDS[0]}-{SEEDS[-1]}"
    calm = worst_daily_minutes("baseline_normal")
    storm = worst_daily_minutes("storm_tight_sla")
    return [
        Check(
            f"I1. driver HOS, baseline_normal ({scope})",
            "worst vehicle route-minutes in one shift day",
            CAP_MIN,
            round(calm, 1),
            0.0,
            "cap is 540 min/day; measured from route events, not engine counters",
            relation="≤",
        ),
        Check(
            f"I2. driver HOS, storm_tight_sla ({scope})",
            "worst vehicle route-minutes in one shift day",
            CAP_MIN,
            round(storm, 1),
            0.0,
            "same measurement under mid-route disruptions",
            relation="≤",
            known_deviation=STORM_NOTE,
        ),
    ]
