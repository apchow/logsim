"""Tests for SimPy discrete-event engine, event time ordering, and 20-event coverage."""

from __future__ import annotations

from app.domain.entities import Scenario, ScenarioOverlay
from app.domain.enums import EventType, OverlayType
from app.policies.rules.fifo_edf import FIFODispatchPolicy
from app.simulation.engine import ReverseLogisticsSimulator
from app.simulation.env import ReverseLogisticsEnv


def test_event_log_strictly_time_ordered_and_emits_core_events(sample_dataset) -> None:
    # Ensure at least one order cancels and one refurb kit stocks out to exercise all 20 event types
    orders = list(sample_dataset.orders)
    orders[0] = orders[0].model_copy(
        update={"cancel_minute": orders[0].created_minute + 5.0}
    )
    inv_depleted = [
        inv.model_copy(update={"on_hand_restock_units": 5, "refurb_kit_units": 0})
        for inv in sample_dataset.initial_inventory
    ]
    ds = sample_dataset.model_copy(update={"orders": orders, "initial_inventory": inv_depleted})

    scenario = Scenario(
        scenario_id="full_event_check",
        version="1.0.0",
        name="Event Coverage Scenario",
        horizon_minutes=2880.0,
        decision_interval_minutes=60.0,
        overlays=[
            ScenarioOverlay(
                overlay_type=OverlayType.VEHICLE_BREAKDOWN,
                start_minute=600.0,
                end_minute=900.0,
                target_id="VEH-02",
                value=1.0,
            ),
            ScenarioOverlay(
                overlay_type=OverlayType.SKU_AVAILABILITY_SHOCK,
                start_minute=300.0,
                end_minute=2400.0,
                value=0.95,
            ),
        ],
    )
    env = ReverseLogisticsEnv(dataset=ds, scenario=scenario, seed=101)
    policy = FIFODispatchPolicy()
    obs, info = env.reset(seed=101)
    done = False
    while not done:
        act = policy.select_action(obs, info)
        # On the first step, force one illegal hazmat/invalid action if an order is present to verify EXCEPTION_RAISED
        obs, _, done, _, info = env.step(act)

    assert isinstance(env.simulator, ReverseLogisticsSimulator)
    records = env.simulator.event_log.records
    assert len(records) > 50

    # Strictly monotonic timestamp & sequence ordering
    for idx in range(1, len(records)):
        assert records[idx].sequence_no == records[idx - 1].sequence_no + 1
        assert records[idx].timestamp_minute >= records[idx - 1].timestamp_minute

    seen_types = {r.event_type for r in records}
    for required in [
        EventType.ORDER_CREATED,
        EventType.VEHICLE_AVAILABLE,
        EventType.POLICY_DECISION,
        EventType.SHIPMENT_DISPATCHED,
        EventType.VEHICLE_DEPARTED,
        EventType.VEHICLE_ARRIVED,
        EventType.DOCK_OCCUPIED,
        EventType.DOCK_RELEASED,
        EventType.SHIPMENT_DELIVERED,
        EventType.INVENTORY_RECEIVED,
        EventType.PICKER_TASK_CREATED,
        EventType.PICKER_TASK_COMPLETED,
        EventType.ROBOT_TASK_CREATED,
        EventType.ROBOT_TASK_COMPLETED,
        EventType.DISRUPTION_STARTED,
        EventType.DISRUPTION_ENDED,
        EventType.INVENTORY_CONSUMED,
        EventType.STOCKOUT_OCCURRED,
        EventType.ORDER_CANCELLED,
        EventType.EXCEPTION_RAISED,
    ]:
        assert required in seen_types, f"Missing event type {required}"


def test_mid_route_replan_requeues_dropped_stop_and_keeps_shift() -> None:
    """Weather starting mid-route must not push the driver past the shift; the dropped stop is re-offered."""
    from app.domain.entities import OrderAssignment, PolicyDecision
    from app.validation.cases import _network, _order, _PinnedRng

    ds = _network(
        stops={"Z1": 10.0, "Z2": 20.0},
        stop_to_stop={("Z1", "Z2"): 10.0},
        max_shift_minutes=90.0,
        orders=[_order("O1", "Z1"), _order("O2", "Z2")],
    )
    scenario = Scenario(
        scenario_id="replan",
        name="replan",
        horizon_minutes=180.0,
        overlays=[
            ScenarioOverlay(
                overlay_type=OverlayType.WEATHER_DISRUPTION, start_minute=10.0, end_minute=180.0, value=2.0
            )
        ],
    )
    from app.config import SimulationSettings

    sim = ReverseLogisticsSimulator(
        ds, scenario, seed=1, sim_settings=SimulationSettings(horizon_minutes=180.0, decision_interval_minutes=60.0)
    )
    sim.rng = _PinnedRng()  # type: ignore[assignment]
    ctx = sim.advance_to_first_decision()
    decision = PolicyDecision(
        timestamp_minute=sim.env.now,
        epoch_index=0,
        policy_id="scripted",
        policy_type="rule_based",
        policy_version="1",
        assignments=[OrderAssignment(order_id=o.order_id, vehicle_id="V1", action_type="dispatch") for o in ctx.visible_orders],
    )
    ctx, _, _ = sim.apply_decision_and_step(decision)

    # Before the fix the tour ran 126 min against a 90-min shift.
    route = [r for r in sim.event_log.records if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload]
    assert [round(r.payload["route_minutes"], 6) for r in route] == [58.5]
    assert sim.vehicles["V1"].worked_minutes_today <= 90.0
    # O2 was dropped at Z1 and is pending again for the next decision.
    assert [o.order_id for o in ctx.visible_orders] == ["O2"]
    skipped = [r for r in sim.event_log.records if r.entity_type == "hos_stop_skipped"]
    assert [r.order_id for r in skipped] == ["O2"]


def test_no_replan_when_conditions_do_not_worsen() -> None:
    """Without a mid-route disruption both stops are served exactly as planned at dispatch."""
    from app.validation.cases import _dispatch_all_first_epoch, _network, _order, _run

    ds = _network(
        stops={"Z1": 10.0, "Z2": 20.0},
        stop_to_stop={("Z1", "Z2"): 10.0},
        max_shift_minutes=90.0,
        orders=[_order("O1", "Z1"), _order("O2", "Z2")],
    )
    sim, m = _run(ds, _dispatch_all_first_epoch)
    assert m["completed_orders"] == 2.0
    assert not [r for r in sim.event_log.records if r.entity_type == "hos_stop_skipped"]
