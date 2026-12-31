"""Hand-computed validation cases for the discrete-event engine.

Every case builds a tiny network where the correct answer can be derived with pencil and paper,
runs the *real* simulator with its two stochastic draws pinned (transit noise = 1.0, forward
demand = 0), and compares each engine output against the hand-derived number. The derivation is
kept next to each expectation so the generated validation page is auditable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from app.config import SimulationSettings
from app.domain.entities import (
    SKU,
    Driver,
    InventoryPosition,
    Lane,
    Location,
    NetworkDataset,
    Order,
    OrderAssignment,
    PolicyDecision,
    ResourceCalendar,
    Scenario,
    ScenarioOverlay,
    Vehicle,
)
from app.domain.enums import DispositionOutcome, EventType, HandlingClass, LocationType, OverlayType
from app.evaluation.kpi import compute_kpis
from app.simulation.engine import DecisionContext, ReverseLogisticsSimulator

# The engine starts the first decision epoch at t = 1e-4 min (after t=0 events are processed).
T0 = 1e-4


@dataclass(frozen=True)
class Check:
    """One expected-vs-actual comparison."""

    case: str
    quantity: str
    expected: float
    actual: float
    tolerance: float
    derivation: str
    relation: str = "≈"  # "≈" |actual-expected| ≤ tol ; "≤" actual ≤ expected+tol ; "≥" actual ≥ expected-tol
    known_deviation: str | None = None  # documented engine defect: reported, not hidden

    @property
    def ok(self) -> bool:
        if self.relation == "≤":
            return self.actual <= self.expected + self.tolerance
        if self.relation == "≥":
            return self.actual >= self.expected - self.tolerance
        return abs(self.expected - self.actual) <= self.tolerance


class _PinnedRng:
    """Replaces the engine's RNG so every stochastic draw has a known value."""

    def uniform(self, low: float, high: float) -> float:  # transit-time noise -> exactly 1.0
        return 1.0

    def poisson(self, lam: float) -> int:  # forward-channel demand -> none
        return 0


def _network(
    *,
    stops: dict[str, float],
    stop_to_stop: dict[tuple[str, str], float] | None = None,
    speed_kmph: float = 40.0,
    capacity_kg: float = 1000.0,
    hazmat_certified: bool = True,
    max_shift_minutes: float = 540.0,
    sku_weight_kg: float = 2.0,
    handling: HandlingClass = HandlingClass.STANDARD,
    orders: list[Order],
) -> NetworkDataset:
    """Hub 'HUB' plus customer zones. `stops` maps zone -> km to/from the hub (symmetric)."""
    locations = [
        Location(
            location_id="HUB",
            name="Hub",
            location_type=LocationType.RETURN_HUB,
            x_km=0.0,
            y_km=0.0,
            dock_count=1,
            inspection_bays=1,
            robot_units=1,
            storage_capacity_units=1000,
            calendar_id="cal",
        )
    ] + [
        Location(location_id=z, name=z, location_type=LocationType.CUSTOMER_ZONE, x_km=d, y_km=0.0)
        for z, d in stops.items()
    ]
    lane_km: dict[tuple[str, str], float] = {}
    for z, d in stops.items():
        lane_km[("HUB", z)] = d
        lane_km[(z, "HUB")] = d
    for (a, b), d in (stop_to_stop or {}).items():
        lane_km[(a, b)] = d
        lane_km[(b, a)] = d
    lanes = [
        Lane(
            lane_id=f"{a}>{b}",
            origin_id=a,
            destination_id=b,
            distance_km=d,
            base_transit_minutes=d / speed_kmph * 60.0,
            cost_per_km=2.0,
        )
        for (a, b), d in lane_km.items()
    ]
    sku = SKU(
        sku_id="S",
        name="S",
        category="c",
        unit_weight_kg=sku_weight_kg,
        unit_volume_m3=0.01,
        unit_value_usd=150.0,
        recovery_value_usd=100.0,
        handling_class=handling,
        inspection_minutes=10.0,
    )
    vehicle = Vehicle(
        vehicle_id="V1",
        home_hub_id="HUB",
        capacity_kg=capacity_kg,
        capacity_m3=100.0,
        capacity_units=100,
        hazmat_certified=hazmat_certified,
        speed_kmph=speed_kmph,
        cost_per_hour=30.0,
        cost_per_km=2.0,
        emission_kg_co2_per_km=0.25,
        calendar_id="cal",
    )
    return NetworkDataset(
        dataset_id="validation",
        snapshot_id="validation",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        skus=[sku],
        locations=locations,
        lanes=lanes,
        orders=orders,
        initial_inventory=[
            InventoryPosition(timestamp_minute=0.0, location_id="HUB", sku_id="S", refurb_kit_units=0)
        ],
        vehicles=[vehicle],
        drivers=[Driver(driver_id="D1", assigned_vehicle_id="V1", max_shift_minutes=max_shift_minutes)],
        pickers=[],
        robots=[],
        calendars=[ResourceCalendar(calendar_id="cal", shift_start_hour=0, shift_end_hour=24)],
        constraints=[],
    )


def _order(
    oid: str,
    zone: str,
    qty: int = 1,
    promise_end: float = 10_000.0,
    disposition: DispositionOutcome = DispositionOutcome.RESTOCK,
    created: float = 0.0,
) -> Order:
    return Order(
        order_id=oid,
        sku_id="S",
        quantity=qty,
        origin_id=zone,
        destination_hub_id="HUB",
        created_minute=created,
        promise_window_start_minute=0.0,
        promise_window_end_minute=promise_end,
        true_disposition=disposition,
    )


def _run(
    ds: NetworkDataset,
    dispatch: Callable[[DecisionContext, int], list[OrderAssignment]],
    horizon: float = 1440.0,
    overlays: list[ScenarioOverlay] | None = None,
) -> tuple[ReverseLogisticsSimulator, dict[str, float]]:
    scenario = Scenario(
        scenario_id="validation", name="validation", horizon_minutes=horizon, overlays=overlays or []
    )
    sim = ReverseLogisticsSimulator(
        ds,
        scenario,
        seed=1,
        sim_settings=SimulationSettings(horizon_minutes=horizon, decision_interval_minutes=60.0),
    )
    sim.rng = _PinnedRng()  # type: ignore[assignment]
    ctx = sim.advance_to_first_decision()
    epoch, done = 0, False
    while not done:
        decision = PolicyDecision(
            timestamp_minute=sim.env.now,
            epoch_index=epoch,
            policy_id="scripted",
            policy_type="rule_based",
            policy_version="1",
            assignments=dispatch(ctx, epoch),
        )
        ctx, _, done = sim.apply_decision_and_step(decision)
        epoch += 1
    kpi = compute_kpis(sim, "scripted")
    cum = sim._cumulative
    return sim, {
        "transport_cost": cum.transport_cost,
        "processing_cost": cum.processing_cost,
        "penalty_cost": cum.penalty_cost,
        "recovery_value": cum.recovery_value,
        "total_miles_km": cum.total_miles_km,
        "empty_miles_km": cum.empty_miles_km,
        "carbon_kg_co2": cum.carbon_kg_co2,
        "constraint_violations": float(cum.constraint_violations),
        "completed_orders": float(cum.completed_orders),
        "late_orders": float(cum.late_orders),
        "late_minutes": cum.late_minutes,
        "avg_cycle_time_minutes": kpi.avg_cycle_time_minutes,
        "on_time_delivery_rate": kpi.on_time_delivery_rate,
    }


def _dispatch_all_first_epoch(ctx: DecisionContext, epoch: int) -> list[OrderAssignment]:
    if epoch != 0:
        return []
    return [
        OrderAssignment(order_id=o.order_id, vehicle_id="V1", action_type="dispatch")
        for o in ctx.visible_orders
    ]


def case_single_pickup() -> list[Check]:
    """One order, 10 km from the hub, 40 km/h, qty 2, restock. Everything below is pencil-and-paper."""
    c = "A. single pickup"
    ds = _network(stops={"Z1": 10.0}, orders=[_order("O1", "Z1", qty=2)])
    sim, m = _run(ds, _dispatch_all_first_epoch)
    route_min = 15.0 + 7.0 + 15.0 + 8.0
    return [
        Check(c, "total_miles_km", 20.0, m["total_miles_km"], 1e-9, "10 km out + 10 km back"),
        Check(c, "empty_miles_km", 10.0, m["empty_miles_km"], 1e-9, "only the positioning leg HUB→Z1 is deadhead"),
        Check(
            c,
            "transport_cost",
            76.0,
            m["transport_cost"],
            1e-6,
            "9 + 20 km×2.00 + 10 km×0.45 + (45 min/60)×30 = 9+40+4.5+22.5; "
            "route = 15 (10km@40) + 7 (4+1.5×2 load) + 15 + 8 (6+2×1 unload) = 45 min",
        ),
        Check(
            c,
            "carbon_kg_co2",
            20 * 0.25 * (1 + 0.08 * 0.004),
            m["carbon_kg_co2"],
            1e-9,
            "20 km×0.25×(1+0.08×load_ratio), load_ratio = (2 units×2 kg)/1000 kg = 0.004",
        ),
        Check(c, "processing_cost", 7.0, m["processing_cost"], 1e-9, "3.5 × qty 2 (restock has no extra handling)"),
        Check(c, "recovery_value", 200.0, m["recovery_value"], 1e-9, "100 USD × qty 2 (restock = 100% of recovery value)"),
        Check(
            c,
            "completion minute (= cycle time, order created at 0)",
            T0 + route_min + 12.0 + 2.2,
            m["avg_cycle_time_minutes"] + 0.0,
            0.011,  # KPI rounds to 2 dp
            "dispatch at t=1e-4; +45 route; +12 inspection (10 min × max(1, 2×0.6)); +2.2 robot sort = 59.2",
        ),
        Check(c, "penalty_cost", 0.0, m["penalty_cost"], 1e-9, "done by t=59.2 ≤ promise 10000+60 → no penalty"),
        Check(c, "constraint_violations", 0.0, m["constraint_violations"], 0, "legal assignment"),
    ]


def case_late_penalty() -> list[Check]:
    """Slow vehicle (10 km/h) makes the order late; penalty is late_minutes/60 × 8 USD/h."""
    c = "B. late penalty"
    ds = _network(stops={"Z1": 10.0}, speed_kmph=10.0, orders=[_order("O1", "Z1", qty=2, promise_end=60.0)])
    sim, m = _run(ds, _dispatch_all_first_epoch)
    completion = T0 + (60 + 7 + 60 + 8) + 12.0 + 2.2  # 149.2001
    late = completion - (60.0 + 60.0)  # 60-min grace beyond promise end
    return [
        Check(c, "late_orders", 1.0, m["late_orders"], 0, "completion 149.2 > promise 60 + 60 min grace"),
        Check(
            c,
            "late_minutes",
            late,
            m["late_minutes"],
            1e-6,
            "route 60+7+60+8 = 135; +12 +2.2 → 149.2; deadline 60+60 = 120 → 29.2 late",
        ),
        Check(c, "penalty_cost", late / 60.0 * 8.0, m["penalty_cost"], 1e-6, "29.2/60 h × 8 USD/h = 3.8933"),
        Check(c, "on_time_delivery_rate", 0.0, m["on_time_delivery_rate"], 0, "1 order, 0 on time"),
    ]


def case_two_stop_tour() -> list[Check]:
    """Right-triangle 6-8-10 tour; both visiting orders have the same length, so the total is exact."""
    c = "C. two-stop tour"
    ds = _network(
        stops={"Z1": 6.0, "Z2": 10.0},
        stop_to_stop={("Z1", "Z2"): 8.0},
        speed_kmph=48.0,
        orders=[_order("O1", "Z1"), _order("O2", "Z2")],
    )
    sim, m = _run(ds, _dispatch_all_first_epoch)
    # nearest-neighbour from HUB: Z1 (6) first; legs 6, 8, 10 → 24 km; deadhead = first leg = 6 km
    route_min = 7.5 + 5.5 + 10.0 + 5.5 + 12.5 + 10.0
    return [
        Check(c, "total_miles_km", 24.0, m["total_miles_km"], 1e-9, "HUB→Z1 6 + Z1→Z2 8 + Z2→HUB 10"),
        Check(c, "empty_miles_km", 6.0, m["empty_miles_km"], 1e-9, "first leg"),
        Check(
            c,
            "transport_cost",
            9.0 + 24 * 2.0 + 6 * 0.45 + route_min / 60.0 * 30.0,
            m["transport_cost"],
            1e-6,
            "route = 7.5+5.5+10+5.5+12.5 (legs@48 + 2 loads of 5.5) + unload 6+2×2 = 10 → 51 min; "
            "9 + 48 + 2.7 + 25.5 = 85.2",
        ),
        Check(c, "completed_orders", 2.0, m["completed_orders"], 0, "both delivered"),
    ]


def case_capacity_violation() -> list[Check]:
    """Order weighs 4 kg, vehicle carries 3 kg → rejected, 35 USD violation, then never served (55 USD)."""
    c = "D. capacity violation"
    ds = _network(stops={"Z1": 10.0}, capacity_kg=3.0, orders=[_order("O1", "Z1", qty=2)])
    sim, m = _run(ds, _dispatch_all_first_epoch)
    return [
        Check(c, "constraint_violations", 1.0, m["constraint_violations"], 0, "4 kg > 3 kg, exactly one attempt"),
        Check(c, "completed_orders", 0.0, m["completed_orders"], 0, "deferred, scripted policy never retries"),
        Check(c, "penalty_cost", 35.0 + 55.0, m["penalty_cost"], 1e-9, "35 violation attempt + 55 unserved at horizon"),
        Check(c, "transport_cost", 0.0, m["transport_cost"], 1e-9, "vehicle never moved"),
    ]


def case_hazmat_mismatch() -> list[Check]:
    c = "E. hazmat mismatch"
    ds = _network(
        stops={"Z1": 10.0},
        hazmat_certified=False,
        handling=HandlingClass.HAZMAT_BATTERY,
        orders=[_order("O1", "Z1")],
    )
    sim, m = _run(ds, _dispatch_all_first_epoch)
    return [
        Check(c, "constraint_violations", 1.0, m["constraint_violations"], 0, "battery return on uncertified vehicle"),
        Check(c, "completed_orders", 0.0, m["completed_orders"], 0, "blocked"),
    ]


def case_do_nothing() -> list[Check]:
    c = "F. do-nothing baseline"
    ds = _network(stops={"Z1": 10.0}, orders=[_order("O1", "Z1"), _order("O2", "Z1")])
    sim, m = _run(ds, lambda ctx, e: [])
    return [
        Check(c, "penalty_cost", 110.0, m["penalty_cost"], 1e-9, "2 unserved × 55"),
        Check(c, "transport_cost", 0.0, m["transport_cost"], 1e-9, "no movement"),
        Check(c, "completed_orders", 0.0, m["completed_orders"], 0, "nothing dispatched"),
    ]


def case_hos_boundary() -> list[Check]:
    """HOS must use the real route time; the guard plans with worst-case (×1.12) transit noise."""
    c = "J. HOS plan"
    # out 10 km @40 km/h = 15 min ×1.12 = 16.8; stop dwell 4+1.5×1 = 5.5; back 16.8; unload 6+2×1 = 8
    plan = 16.8 + 5.5 + 16.8 + 8.0  # 47.1 min
    out: list[Check] = []
    for shift in (47.0, 48.0):
        ds = _network(stops={"Z1": 10.0}, max_shift_minutes=shift, orders=[_order("O1", "Z1")])
        _, m = _run(ds, _dispatch_all_first_epoch)
        blocked = shift < plan
        out.append(
            Check(
                c,
                f"constraint_violations with a {shift:g}-min shift",
                1.0 if blocked else 0.0,
                m["constraint_violations"],
                0,
                f"planned route 16.8 + 5.5 + 16.8 + 8 = {plan:.1f} min → "
                + ("does not fit, refused" if blocked else "fits, accepted"),
            )
        )
    return out


def case_no_double_booking() -> list[Check]:
    """Vehicle is still unloading at the 60-min epoch (arrives 53.5, unloads until 61.5): must be refused."""
    c = "K. no double-booking"
    ds = _network(
        stops={"Z1": 8.0},
        speed_kmph=20.0,
        orders=[_order("O1", "Z1"), _order("O2", "Z1")],
    )

    def script(ctx: DecisionContext, epoch: int) -> list[OrderAssignment]:
        want = {0: "O1", 1: "O2"}.get(epoch)
        return (
            [OrderAssignment(order_id=want, vehicle_id="V1", action_type="dispatch")]
            if want and any(o.order_id == want for o in ctx.visible_orders)
            else []
        )

    sim, m = _run(ds, script)
    return [
        Check(c, "constraint_violations", 1.0, m["constraint_violations"], 0,
              "route 1: out 24 + load 5.5 + back 24 = arrives 53.5; unload 8 → busy until 61.5; the t=60 dispatch of O2 is refused"),
        Check(c, "completed_orders", 1.0, m["completed_orders"], 0, "only O1 is served; O2 is never re-dispatched by the script"),
        Check(c, "penalty_cost", 35.0 + 55.0, m["penalty_cost"], 1e-9, "35 refused-dispatch attempt + 55 unserved O2"),
    ]


def case_hos_replan() -> list[Check]:
    """Weather doubles transit times while the vehicle is on its first leg: the second stop must be dropped."""
    c = "L. HOS re-plan mid-route"
    # HUB→Z1 10 km, Z1→Z2 10 km, Z2→HUB 20 km, 40 km/h. Plan at dispatch (×1.12 noise):
    # 16.8 + 5.5 + 16.8 + 5.5 + 33.6 + 10 (unload 6+2×2) = 88.2 min, so a 90-min shift accepts it.
    ds = _network(
        stops={"Z1": 10.0, "Z2": 20.0},
        stop_to_stop={("Z1", "Z2"): 10.0},
        max_shift_minutes=90.0,
        orders=[_order("O1", "Z1"), _order("O2", "Z2")],
    )
    weather = ScenarioOverlay(
        overlay_type=OverlayType.WEATHER_DISRUPTION, start_minute=10.0, end_minute=1440.0, value=2.0
    )
    sim, m = _run(ds, _dispatch_all_first_epoch, overlays=[weather])
    route_minutes = [
        float(r.payload["route_minutes"])
        for r in sim.event_log.records
        if r.event_type == EventType.VEHICLE_AVAILABLE and "route_minutes" in r.payload
    ]
    skipped = [
        r.order_id
        for r in sim.event_log.records
        if r.event_type == EventType.EXCEPTION_RAISED and r.entity_type == "hos_stop_skipped"
    ]
    return [
        Check(c, "constraint_violations", 0.0, m["constraint_violations"], 0,
              "planned tour 88.2 min fits the 90-min shift, so the dispatch is accepted"),
        Check(c, "stops skipped by the re-plan", 1.0, float(len(skipped)), 0,
              "at Z1 (t=20.5) weather is ×2: 20.5 + Z1→Z2 33.6 + 5.5 + Z2→HUB 67.2 + 10 = 136.8 > 90, so O2 is dropped"),
        Check(c, "route minutes", 58.5, route_minutes[0] if route_minutes else 0.0, 1e-6,
              "15 out (before the weather) + 5.5 load + 30 back (10 km at ×2) + 8 unload (6+2×1); "
              "without the re-plan it would be 126 min, 36 over the shift"),
        Check(c, "completed_orders", 1.0, m["completed_orders"], 0,
              "O1 served; O2 returns to the queue and the script never re-dispatches it"),
    ]


def run_hand_cases() -> list[Check]:
    out: list[Check] = []
    for fn in (
        case_single_pickup,
        case_late_penalty,
        case_two_stop_tour,
        case_capacity_violation,
        case_hazmat_mismatch,
        case_do_nothing,
        case_hos_boundary,
        case_no_double_booking,
        case_hos_replan,
    ):
        out.extend(fn())
    return out
