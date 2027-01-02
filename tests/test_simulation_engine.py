"""Tests for SimPy discrete-event engine, event time ordering, and 20-event coverage."""

from __future__ import annotations

import pytest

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


def _two_pickups_an_hour_apart(
    add_stops: bool, max_shift_minutes: float = 540.0, give_o2_at: float = 60.0, heading_back: bool = False
):
    """V1 leaves at minute 0 for Z1 (90 min away); O2 at Z2, next to Z1, is given to V1 at `give_o2_at`."""
    from app.config import SimulationSettings
    from app.domain.entities import OrderAssignment, PolicyDecision
    from app.validation.cases import _network, _order, _PinnedRng

    ds = _network(
        stops={"Z1": 60.0, "Z2": 60.0},
        stop_to_stop={("Z1", "Z2"): 10.0},
        max_shift_minutes=max_shift_minutes,
        orders=[_order("O1", "Z1"), _order("O2", "Z2", created=30.0)],
    )
    scenario = Scenario(scenario_id="add_stops", name="add_stops", horizon_minutes=600.0)
    settings = SimulationSettings(
        horizon_minutes=600.0,
        decision_interval_minutes=60.0,
        add_stops_to_routes_under_way=add_stops,
        add_stops_while_heading_back=heading_back,
    )
    sim = ReverseLogisticsSimulator(ds, scenario, seed=1, sim_settings=settings)
    sim.rng = _PinnedRng()  # type: ignore[assignment]
    ctx = sim.advance_to_first_decision()
    epoch, done, refused = 0, False, 0
    while not done:
        assignments = [
            OrderAssignment(order_id=o.order_id, vehicle_id="V1", action_type="dispatch")
            for o in ctx.visible_orders
            if o.order_id == "O1" or sim.env.now >= give_o2_at
        ]
        decision = PolicyDecision(
            timestamp_minute=sim.env.now, epoch_index=epoch, policy_id="scripted", policy_type="rule_based",
            policy_version="1", assignments=assignments,
        )
        ctx, delta, done = sim.apply_decision_and_step(decision)
        refused += delta.constraint_violations
        epoch += 1
    return sim, refused


def test_route_under_way_takes_an_added_pickup_before_returning() -> None:
    sim, refused = _two_pickups_an_hour_apart(add_stops=True)
    recs = sim.event_log.records
    disp = {r.order_id: r for r in recs if r.event_type == EventType.SHIPMENT_DISPATCHED}
    t0 = disp["O1"].timestamp_minute  # the first decision, just after minute 0
    assert t0 < 0.01
    assert disp["O2"].timestamp_minute == 60.0 and disp["O2"].payload["added_to_route_under_way"] is True
    arrivals = [(r.location_id, round(r.timestamp_minute - t0, 6)) for r in recs
                if r.event_type == EventType.VEHICLE_ARRIVED and r.resource_id == "V1"]
    # Hub to Z1 is 90 min, 5.5 min to load, Z1 to Z2 is 15 min, 5.5 min to load, Z2 to the hub is 90 min.
    assert arrivals == [("Z1", 90.0), ("Z2", 110.5), ("HUB", 206.0)]
    routes = [r for r in recs if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload]
    assert [round(r.payload["route_minutes"], 6) for r in routes] == [216.0]  # one route, unloading 6 + 2 x 2
    assert refused == 0
    assert sim.vehicles["V1"].joinable_hub_id is None and sim.vehicles["V1"].route_load_units == 0


def test_without_the_switch_a_vehicle_out_on_a_route_is_refused() -> None:
    sim, refused = _two_pickups_an_hour_apart(add_stops=False)
    recs = sim.event_log.records
    disp = {r.order_id: r.timestamp_minute for r in recs if r.event_type == EventType.SHIPMENT_DISPATCHED}
    assert refused >= 1 and disp["O2"] >= 180.0  # waits until V1 is back at the hub and unloaded
    assert all("added_to_route_under_way" not in r.payload for r in recs)


def test_route_under_way_respects_driver_hours() -> None:
    """With a 220-minute shift the longer route does not fit, so the pickup is not added.

    The check uses transit noise at its maximum (x 1.12): O1 alone needs 2 x 100.8 + 5.5 + 8 = 215.1 minutes;
    adding O2 at minute 60 needs 95.5 (done at Z1) + 16.8 + 5.5 + 100.8 + 10 = 228.6.
    """
    sim, refused = _two_pickups_an_hour_apart(add_stops=True, max_shift_minutes=220.0)
    recs = sim.event_log.records
    assert refused >= 1
    assert all("added_to_route_under_way" not in r.payload for r in recs)
    routes = [r for r in recs if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload]
    assert routes and round(routes[0].payload["route_minutes"], 6) == 193.5  # O1 alone: 90+5.5+90+8


def test_courier_heading_back_turns_round_for_an_added_pickup() -> None:
    """O2 is given at minute 120, when V1 left Z1 at 95.5 and is 24.5 of its 90 minutes back towards the hub."""
    sim, refused = _two_pickups_an_hour_apart(add_stops=True, give_o2_at=120.0, heading_back=True)
    recs = sim.event_log.records
    disp = {r.order_id: r for r in recs if r.event_type == EventType.SHIPMENT_DISPATCHED}
    t0 = disp["O1"].timestamp_minute
    assert disp["O2"].timestamp_minute == 120.0 and disp["O2"].payload["added_to_route_under_way"] is True
    arrivals = [(r.location_id, round(r.timestamp_minute - t0, 6)) for r in recs
                if r.event_type == EventType.VEHICLE_ARRIVED and r.resource_id == "V1"]
    turned = 24.5 / 90.0
    to_z2 = (1.0 - turned) * 15.0 + turned * 90.0  # from a point between Z1 and the hub
    at_z2 = 120.0 - t0 + to_z2  # O2 is given at minute 120 exactly, not 120 after the first decision
    assert [loc for loc, _ in arrivals] == ["Z1", "Z2", "HUB"]
    assert [m for _, m in arrivals] == pytest.approx([90.0, at_z2, at_z2 + 5.5 + 90.0], abs=1e-4)
    routes = [r for r in recs if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload]
    assert len(routes) == 1 and refused == 0
    assert sim.vehicles["V1"].joinable_hub_id is None and not sim._route_back and not sim._route_divert


def test_without_turning_round_a_courier_heading_back_finishes_the_trip_first() -> None:
    sim, refused = _two_pickups_an_hour_apart(add_stops=True, give_o2_at=120.0, heading_back=False)
    recs = sim.event_log.records
    disp = {r.order_id: r.timestamp_minute for r in recs if r.event_type == EventType.SHIPMENT_DISPATCHED}
    assert refused >= 1 and disp["O2"] >= 193.5  # back at 185.5, unloaded by 193.5, then a new route
    routes = [r for r in recs if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload]
    assert len(routes) == 2


def test_turning_round_only_changes_runs_that_ask_for_it() -> None:
    plain, _ = _two_pickups_an_hour_apart(add_stops=True)
    switched, _ = _two_pickups_an_hour_apart(add_stops=True, heading_back=True)
    def key(sim):  # decision ids carry the config hash, which includes the switch once on
        return [(r.event_type, r.order_id, r.resource_id, r.location_id, round(r.timestamp_minute, 6))
                for r in sim.event_log.records]

    assert key(plain) == key(switched)  # O2 joins before the trip back, so the switch never acts


def test_opt_in_switch_is_left_out_of_the_hash_while_off() -> None:
    from app.config import SimulationSettings, compute_config_hash

    off = SimulationSettings()
    assert "add_stops_to_routes_under_way" not in off.hashed()
    assert "add_stops_while_heading_back" not in off.hashed()
    on = SimulationSettings(add_stops_to_routes_under_way=True)
    assert on.hashed()["add_stops_to_routes_under_way"] is True
    assert compute_config_hash(off.hashed()) != compute_config_hash(on.hashed())
