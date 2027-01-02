"""Overflow-carrier (3PL) daily capacity: optional cap, unlimited by default."""

from __future__ import annotations

from collections import Counter

import pytest

from app.config import SimulationSettings
from app.domain.entities import Scenario, ScenarioOverlay
from app.domain.enums import EventType, OverlayType
from app.policies.registry import build_policy_with_params
from app.simulation.env import ReverseLogisticsEnv


def _overflow_by_day(dataset, cap: int | None) -> tuple[dict[int, int], int]:
    scenario = Scenario(
        scenario_id="surge",
        version="1.0.0",
        name="Surge",
        horizon_minutes=2880.0,
        decision_interval_minutes=60.0,
        overlays=[ScenarioOverlay(overlay_type=OverlayType.DEMAND_MULTIPLIER, start_minute=0.0, value=3.0)],
        is_synthetic=True,
    )
    settings = SimulationSettings(
        horizon_minutes=2880.0, decision_interval_minutes=60.0, overflow_carrier_max_per_day=cap
    )
    policy = build_policy_with_params("nearest_resource", {"overflow_slack_minutes": 1500.0})
    env = ReverseLogisticsEnv(
        dataset=dataset, scenario=scenario, sim_settings=settings, policy_id="cap_test",
        policy_type="rule", policy_version="1", seed=1, run_id="cap_test",
    )
    obs, info = env.reset(seed=1)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy.select_action(obs, info))
        done = terminated or truncated
    records = env.simulator.event_log.records
    per_day = Counter(
        int(r.timestamp_minute // 1440)
        for r in records
        if r.event_type == EventType.SHIPMENT_DISPATCHED
        and (r.payload or {}).get("mode") == "overflow_carrier"
    )
    exhausted = sum(1 for r in records if r.entity_type == "overflow_capacity_exhausted")
    return dict(per_day), exhausted


def test_default_is_unlimited(sample_dataset) -> None:
    per_day, exhausted = _overflow_by_day(sample_dataset, None)
    assert max(per_day.values()) > 10
    assert exhausted == 0


def test_cap_limits_daily_overflow_and_logs_exhaustion(sample_dataset) -> None:
    per_day, exhausted = _overflow_by_day(sample_dataset, 5)
    assert per_day and all(n <= 5 for n in per_day.values())
    assert exhausted > 0


def test_zero_cap_disables_overflow(sample_dataset) -> None:
    per_day, _ = _overflow_by_day(sample_dataset, 0)
    assert per_day == {}


def test_negative_cap_rejected() -> None:
    with pytest.raises(ValueError):
        SimulationSettings(overflow_carrier_max_per_day=-1)
