"""Indian cash-on-delivery (COD) and returns pack: synthetic bundles for return-to-origin (RTO) and reverse pickup.

In Indian e-commerce two return flows reach a seller's returns hub:

* **RTO (return to origin):** the forward delivery failed. A COD buyer refused the parcel at the door, the
  buyer couldn't be reached, or the address was wrong. After the courier's attempts the parcel sits, unopened,
  at the last-mile delivery centre and has to go back to the seller's hub. Many RTO parcels wait at the same
  few delivery centres, so they can be collected in batches.
* **RVP (reverse pickup):** a buyer who kept the parcel asks for a return (wrong size, damaged, wrong item).
  A vehicle collects it from the buyer's area and the hub grades it.

logsim already simulates "collect at ``origin_id``, take to ``destination_hub_id``, inspect, disposition", so the
pack maps both flows onto that model, with no new engine concepts:

==========================  ==============================================  ===================================
                            RTO parcel                                      RVP return
==========================  ==============================================  ===================================
``origin_id``               last-mile delivery centre (``dropoff_point``)   buyer's area (``customer_zone``)
``created_minute``          end-of-day RTO scan at the delivery centre       when the buyer asks for the return
``reported_condition``      ``rto_sealed`` (short seal and label check)      opened_good, minor_wear, ...
``return_reason``           cod_refused, customer_unavailable, address_issue size_or_fit, damaged_in_transit, ...
==========================  ==============================================  ===================================

The generator first plays out the forward deliveries (which are COD, which are refused at the door, which fail
after three attempts, which are delivered and later returned) and writes only the returns that reach the
returns network inside the horizon. Every rate it uses is an **assumption** listed in :data:`ASSUMPTIONS` and in
each bundle's ``bundle.json``; none is measured from a real company.

Only the standard library is used (``random.Random(seed)``), so the same seed writes byte-identical CSVs on any
machine. ``tests/test_india_cod_pack.py`` checks the committed bundles against a fresh run.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.rto import RTO_SEALED_CONDITION, RTO_SEALED_INSPECTION_FACTOR

PACK_ID = "india_cod_rto"
PACK_VERSION = "1.0.0"
DEFAULT_SEED = 7
CURRENCY = "INR"

# Courier attempts before an undeliverable parcel is marked RTO (one attempt a day). A door refusal of a
# COD parcel is marked RTO the same evening.
DELIVERY_ATTEMPTS = 3
# Customer returns are asked for 1 to 6 days after delivery, earlier days more likely.
_RVP_LAG_DAYS = (1, 2, 3, 4, 5, 6)
_RVP_LAG_WEIGHTS = (30, 25, 18, 12, 9, 6)
# Road distance over straight-line distance in a dense Indian metro, and the average city speed used for lanes.
ROAD_CIRCUITY = 1.4
CITY_SPEED_KMPH = 20.0


@dataclass(frozen=True)
class PackScenario:
    """One operating situation. Rates are shares of forward shipments (assumptions, not measurements)."""

    name: str
    description: str
    days: int
    forward_per_day: int
    cod_share: float
    cod_refusal_rate: float
    cod_undeliverable_rate: float
    prepaid_undeliverable_rate: float
    rvp_rate: float
    rto_sla_hours: float = 36.0
    day_multipliers: tuple[float, ...] = ()

    def multiplier(self, day: int) -> float:
        """Forward volume multiplier for a day of the horizon (days before it run at 1.0)."""
        if 0 <= day < len(self.day_multipliers):
            return self.day_multipliers[day]
        return 1.0


SCENARIOS: dict[str, PackScenario] = {
    s.name: s
    for s in (
        PackScenario(
            name="normal",
            description="An ordinary week: a little over half of forward shipments are COD.",
            days=3,
            forward_per_day=600,
            cod_share=0.55,
            cod_refusal_rate=0.15,
            cod_undeliverable_rate=0.05,
            prepaid_undeliverable_rate=0.03,
            rvp_rate=0.07,
        ),
        PackScenario(
            name="festive_surge",
            description=(
                "A festive sale: forward volume 1.8x and 2.2x on the second and third day, more COD, more "
                "impulse orders refused at the door and more customer returns."
            ),
            days=3,
            forward_per_day=600,
            cod_share=0.62,
            cod_refusal_rate=0.20,
            cod_undeliverable_rate=0.07,
            prepaid_undeliverable_rate=0.04,
            rvp_rate=0.09,
            day_multipliers=(1.0, 1.8, 2.2),
        ),
        PackScenario(
            name="high_rto",
            description=(
                "A COD-heavy seller in tier-2 and tier-3 pin codes: three quarters COD and a high refusal rate."
            ),
            days=3,
            forward_per_day=600,
            cod_share=0.75,
            cod_refusal_rate=0.28,
            cod_undeliverable_rate=0.08,
            prepaid_undeliverable_rate=0.04,
            rvp_rate=0.06,
        ),
    )
}

ASSUMPTIONS: tuple[str, ...] = (
    "Network, products, fleet and every rate are synthetic; nothing comes from a real company or courier.",
    "COD share, door refusal and undeliverable rates are per scenario (see parameters); they are assumptions "
    "chosen to span ordinary, festive and COD-heavy operations, not measured values.",
    f"A COD door refusal is marked RTO the same evening; any other failed delivery after {DELIVERY_ATTEMPTS} "
    "attempts, one a day.",
    "RTO parcels are scanned in at the delivery centre between 18:30 and 21:30.",
    "RTO parcels go back to the seller's hub that shipped them: the nearest hub 65 % of the time, the other 35 %.",
    "RTO promise: the parcel should be inspected at the seller's hub within the scenario's rto_sla_hours of the scan.",
    "Customer returns (RVP) are asked for 1 to 6 days after delivery, and promised for pickup the next day 09:00-21:00.",
    f"An unopened RTO parcel takes {RTO_SEALED_INSPECTION_FACTOR:g} of the SKU's full inspection time "
    "(seal and label check, app/rto.py).",
    "RTO dispositions: 93 % restock, 5 % refurbish (transit damage), 2 % liquidate.",
    f"Road distance is {ROAD_CIRCUITY:g} x straight-line; lanes assume {CITY_SPEED_KMPH:g} km/h city traffic.",
    "Money is in INR: vehicle hourly and per-km costs, SKU values and the bundle's cost_rates are assumptions. "
    "The engine's own fixed amounts (9 per route, 1.65 per km for the overflow carrier) are not rescaled.",
)

# Assumed INR cost rates written to bundle.json (see docs/india-cod-rto.md for what each prices).
COST_RATES_INR: dict[str, float] = {
    "empty_mile_cost_factor": 0.45,
    "holding_cost_per_unit_hour": 0.1,
    "late_penalty_per_hour": 20.0,
    "overflow_carrier_cost_per_order": 110.0,
    "stockout_penalty_per_unit": 150.0,
    "unserved_penalty_per_order": 400.0,
    "violation_penalty_per_attempt": 300.0,
}

# ----------------------------------------------------------------------------------------------------------
# Network: one synthetic metro, planar km around the city centre.

_HUBS = (
    # id, name, x, y, docks, inspection bays, robots, storage
    ("RPC-NORTH", "Returns processing centre north", 5.0, 15.0, 3, 4, 2, 3000),
    ("RPC-SOUTH", "Returns processing centre south", -6.0, -14.0, 2, 3, 1, 2500),
)
_DELIVERY_CENTRES = (
    ("DC-CENTRAL", "Last-mile delivery centre central", 0.0, 0.0),
    ("DC-EAST", "Last-mile delivery centre east", 11.0, 3.0),
    ("DC-WEST", "Last-mile delivery centre west", -12.0, 1.0),
    ("DC-NORTH", "Last-mile delivery centre north", 2.0, 10.0),
    ("DC-SOUTH", "Last-mile delivery centre south", -3.0, -9.0),
    ("DC-OUTER-EAST", "Last-mile delivery centre outer east", 19.0, -7.0),
)
_ZONES = (
    # id, name, x, y, share of forward shipments
    ("ZN-01", "Old city core", -1.0, 2.0, 0.14),
    ("ZN-02", "IT corridor east", 13.0, 5.0, 0.13),
    ("ZN-03", "Outer ring road east", 18.0, -4.0, 0.08),
    ("ZN-04", "Lake-side layouts", 8.0, -3.0, 0.10),
    ("ZN-05", "Cantonment", 3.0, 6.0, 0.10),
    ("ZN-06", "University area", 1.0, 13.0, 0.08),
    ("ZN-07", "West market district", -10.0, 4.0, 0.11),
    ("ZN-08", "Industrial estate west", -15.0, -3.0, 0.07),
    ("ZN-09", "New township south", -5.0, -12.0, 0.09),
    ("ZN-10", "South suburbs", 2.0, -10.0, 0.10),
)
_VEHICLES = (
    # Six vehicles: the evaluation environment exposes at most
    # SimulationSettings.max_vehicles_in_obs (default 6) dispatchable vehicles.
    # id, home hub, kg, m3, units, hazmat, km/h, INR/hour, INR/km, kg CO2/km
    ("3W-01", "RPC-NORTH", 300.0, 1.6, 45, True, 20.0, 180.0, 3.5, 0.03),
    ("3W-02", "RPC-NORTH", 300.0, 1.6, 45, False, 20.0, 180.0, 3.5, 0.03),
    ("3W-03", "RPC-SOUTH", 300.0, 1.6, 45, False, 20.0, 180.0, 3.5, 0.03),
    ("3W-04", "RPC-SOUTH", 300.0, 1.6, 45, True, 20.0, 180.0, 3.5, 0.03),
    ("LCV-01", "RPC-NORTH", 750.0, 3.6, 110, True, 22.0, 260.0, 9.0, 0.18),
    ("LCV-02", "RPC-SOUTH", 750.0, 3.6, 110, True, 22.0, 260.0, 9.0, 0.18),
)
_SKUS = (
    # id, name, category, kg, m3, value INR, recovery INR, handling, inspection min, refurbishable, kit, mix share
    ("APP-KURTA", "Cotton kurta", "apparel", 0.35, 0.003, 899.0, 720.0, "standard", 4.0, True, "", 0.22),
    ("APP-SAREE", "Printed saree", "apparel", 0.6, 0.004, 1499.0, 1150.0, "standard", 5.0, True, "", 0.12),
    ("FTW-SNEAKER", "Running sneakers", "footwear", 0.9, 0.012, 2499.0, 1900.0, "standard", 5.0, True, "", 0.14),
    ("BTY-KIT", "Skincare kit", "beauty", 0.4, 0.002, 799.0, 640.0, "standard", 3.0, False, "", 0.14),
    ("ELC-EARBUDS", "Wireless earbuds", "electronics", 0.15, 0.001, 1999.0, 1500.0, "hazmat_battery", 8.0, True, "KIT-ELC", 0.12),
    ("ELC-PHONE", "Budget smartphone", "electronics", 0.45, 0.002, 12999.0, 10400.0, "hazmat_battery", 12.0, True, "KIT-ELC", 0.06),
    ("HOM-MIXER", "Mixer grinder", "home_kitchen", 3.2, 0.02, 3299.0, 2400.0, "fragile", 9.0, True, "KIT-HOM", 0.07),
    ("HOM-BEDSHEET", "Double bedsheet", "home_furnishing", 1.1, 0.006, 1199.0, 900.0, "standard", 4.0, True, "", 0.13),
)

_CALENDARS = (
    # Same ids as the bundle loader's defaults, with Indian last-mile hours.
    ("cal_driver_day", 9, 21, 10.0),
    ("cal_hub_shift", 8, 22, 14.0),
    ("cal_standard", 0, 24, 24.0),
)
DRIVER_SHIFT_MINUTES = 540.0

_RVP_REASONS = ("size_or_fit", "quality_not_as_expected", "damaged_in_transit", "wrong_item", "changed_mind")
_RVP_REASON_WEIGHTS = (38, 22, 12, 12, 16)
_SIZED = {"apparel", "footwear"}

# ----------------------------------------------------------------------------------------------------------


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _fmt(x: float) -> str:
    return repr(round(float(x), 2))


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


@dataclass
class _Return:
    kind: str  # "RTO" or "RVP"
    created: float
    sku: str
    quantity: int
    origin: str
    hub: str
    start: float
    end: float
    reason: str
    condition: str
    disposition: str
    priority: int
    hazmat: bool
    cancel: float | None


def _pick(rng: random.Random, items: tuple[Any, ...], weights: tuple[float, ...]) -> Any:
    return rng.choices(items, weights=weights, k=1)[0]


def _rvp_condition_and_disposition(
    rng: random.Random, reason: str, category: str, refurbishable: bool
) -> tuple[str, str]:
    if reason == "wrong_item":
        cond = "unopened_new" if rng.random() < 0.6 else "opened_good"
    elif reason == "damaged_in_transit":
        cond = "damaged_box" if rng.random() < 0.7 else "minor_wear"
    elif reason in ("size_or_fit", "changed_mind"):
        cond = "opened_good" if rng.random() < 0.75 else "minor_wear"
    else:
        u = rng.random()
        cond = "opened_good" if u < 0.4 else ("minor_wear" if u < 0.85 else "damaged_box")
    u = rng.random()
    if category == "beauty" and cond != "unopened_new":
        # opened personal-care items are not resold
        return cond, "liquidate" if u < 0.5 else "recycle"
    if cond == "unopened_new":
        return cond, "restock"
    if cond == "opened_good":
        if u < 0.7:
            return cond, "restock"
        return cond, "refurbish" if refurbishable else "liquidate"
    if refurbishable and u < 0.72:
        return cond, "refurbish"
    return cond, "liquidate" if rng.random() < 0.6 else "recycle"


def generate_returns(scenario: PackScenario, seed: int = DEFAULT_SEED) -> tuple[list[_Return], dict[str, Any]]:
    """Play out forward deliveries and return the RTO and RVP returns inside the horizon, plus statistics."""
    rng = random.Random(f"{PACK_ID}|{scenario.name}|{seed}")
    loc = {h[0]: (h[2], h[3]) for h in _HUBS}
    loc.update({d[0]: (d[2], d[3]) for d in _DELIVERY_CENTRES})
    loc.update({z[0]: (z[2], z[3]) for z in _ZONES})
    hub_ids = tuple(h[0] for h in _HUBS)
    dc_ids = tuple(d[0] for d in _DELIVERY_CENTRES)
    zone_ids = tuple(z[0] for z in _ZONES)
    zone_w = tuple(z[4] for z in _ZONES)
    sku_ids = tuple(s[0] for s in _SKUS)
    sku_w = tuple(s[11] for s in _SKUS)
    sku = {s[0]: s for s in _SKUS}

    def nearest(node: str, candidates: tuple[str, ...]) -> str:
        return min(candidates, key=lambda c: (_dist(loc[node], loc[c]), c))

    def nearest_hub(node: str) -> str:
        return nearest(node, hub_ids)

    dc_of_zone = {z: nearest(z, dc_ids) for z in zone_ids}

    rto_sla = scenario.rto_sla_hours * 60.0
    lag_reach = max(_RVP_LAG_DAYS)
    first_day = -max(lag_reach, DELIVERY_ATTEMPTS - 1)
    out: list[_Return] = []
    window: Counter[str] = Counter()

    for day in range(first_day, scenario.days):
        n = int(round(scenario.forward_per_day * scenario.multiplier(day)))
        in_window = 0 <= day < scenario.days
        for _ in range(n):
            zone = _pick(rng, zone_ids, zone_w)
            sku_id = _pick(rng, sku_ids, sku_w)
            dc = dc_of_zone[zone]
            cod = rng.random() < scenario.cod_share
            u = rng.random()
            outcome = "delivered"
            if cod and u < scenario.cod_refusal_rate:
                outcome = "cod_refused"
            elif (cod and u < scenario.cod_refusal_rate + scenario.cod_undeliverable_rate) or (
                not cod and u < scenario.prepaid_undeliverable_rate
            ):
                outcome = "undeliverable"
            if in_window:
                window["forward_shipments"] += 1
                window["cod_shipments"] += int(cod)
                window[outcome] += 1
            info = sku[sku_id]
            value, category, refurbishable = info[5], info[2], info[9]
            hazmat = info[7] == "hazmat_battery"
            qty = 2 if rng.random() < 0.08 else 1
            if outcome == "delivered":
                if rng.random() >= scenario.rvp_rate:
                    continue
                req_day = day + int(_pick(rng, _RVP_LAG_DAYS, _RVP_LAG_WEIGHTS))
                reason = str(_pick(rng, _RVP_REASONS, _RVP_REASON_WEIGHTS))
                if reason == "size_or_fit" and category not in _SIZED:
                    reason = "quality_not_as_expected"
                cond, disp = _rvp_condition_and_disposition(rng, reason, category, refurbishable)
                created = req_day * 1440.0 + rng.uniform(480.0, 1320.0)
                cancel = created + rng.uniform(30.0, 600.0) if rng.random() < 0.06 else None
                if not 0 <= req_day < scenario.days:
                    continue
                if reason in ("damaged_in_transit", "wrong_item"):
                    priority = 3
                else:
                    priority = 2 if value >= 2000 else 1
                out.append(_Return(
                    kind="RVP", created=created, sku=sku_id, quantity=qty, origin=zone, hub=nearest_hub(zone),
                    start=(req_day + 1) * 1440.0 + 540.0, end=(req_day + 1) * 1440.0 + 1260.0, reason=reason,
                    condition=cond, disposition=disp, priority=priority, hazmat=hazmat, cancel=cancel,
                ))
                continue
            if outcome == "cod_refused":
                rto_day, reason = day, "cod_refused"
            else:
                rto_day = day + DELIVERY_ATTEMPTS - 1
                reason = "customer_unavailable" if rng.random() < 0.7 else "address_issue"
            created = rto_day * 1440.0 + rng.uniform(1110.0, 1290.0)
            near = nearest_hub(dc)
            hub = near if rng.random() < 0.65 else next(h for h in hub_ids if h != near)
            u = rng.random()
            disp = "restock" if u < 0.93 else ("refurbish" if u < 0.98 and refurbishable else "liquidate")
            cancel = created + rng.uniform(60.0, 720.0) if rng.random() < 0.03 else None
            if not 0 <= rto_day < scenario.days:
                continue
            out.append(_Return(
                kind="RTO", created=created, sku=sku_id, quantity=qty, origin=dc, hub=hub, start=created + 30.0,
                end=created + rto_sla, reason=reason, condition=RTO_SEALED_CONDITION, disposition=disp,
                priority=3 if value >= 5000 else 2, hazmat=hazmat, cancel=cancel,
            ))

    out.sort(key=lambda r: (round(r.created, 2), r.kind, r.origin, r.sku))
    fwd = window["forward_shipments"]
    rto_from_window = window["cod_refused"] + window["undeliverable"]
    kinds = Counter(r.kind for r in out)
    stats: dict[str, Any] = {
        "forward_shipments_in_horizon": fwd,
        "cod_shipments_in_horizon": window["cod_shipments"],
        "cod_share": round(window["cod_shipments"] / fwd, 4) if fwd else 0.0,
        "cod_refused_at_door": window["cod_refused"],
        "undeliverable_after_attempts": window["undeliverable"],
        "rto_rate_of_forward_shipments": round(rto_from_window / fwd, 4) if fwd else 0.0,
        "returns_in_bundle": len(out),
        "rto_orders": kinds["RTO"],
        "rvp_orders": kinds["RVP"],
        "rto_share_of_returns": round(kinds["RTO"] / len(out), 4) if out else 0.0,
        "return_reasons": dict(sorted(Counter(r.reason for r in out).items())),
        "orders_per_day": [
            sum(1 for r in out if int(r.created // 1440) == d) for d in range(scenario.days)
        ],
        "note": (
            "rto_orders also counts parcels shipped before the horizon whose third attempt falls inside it, "
            "so rto_orders differs from cod_refused_at_door + undeliverable_after_attempts."
        ),
    }
    return out, stats


def write_bundle(out_dir: str | Path, scenario: str = "normal", seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Write one scenario as a logsim bundle (CSV tables + bundle.json); return the pack statistics."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown pack scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[scenario]
    returns, stats = generate_returns(sc, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    loc_rows: list[list[Any]] = []
    for hid, name, x, y, docks, bays, robots, storage in _HUBS:
        loc_rows.append([hid, name, "return_hub", _fmt(x), _fmt(y), docks, bays, robots, storage, "cal_hub_shift"])
    for did, name, x, y in _DELIVERY_CENTRES:
        loc_rows.append([did, name, "dropoff_point", _fmt(x), _fmt(y), 0, 0, 0, 0, "cal_standard"])
    for zid, name, x, y, _w in _ZONES:
        loc_rows.append([zid, name, "customer_zone", _fmt(x), _fmt(y), 0, 0, 0, 0, "cal_standard"])
    _write_csv(
        out / "locations.csv",
        ["location_id", "name", "location_type", "x_km", "y_km", "dock_count", "inspection_bays", "robot_units",
         "storage_capacity_units", "calendar_id"],
        loc_rows,
    )

    _write_csv(
        out / "vehicles.csv",
        ["vehicle_id", "home_hub_id", "capacity_kg", "capacity_m3", "capacity_units", "hazmat_certified",
         "speed_kmph", "cost_per_hour", "cost_per_km", "emission_kg_co2_per_km", "calendar_id"],
        [[v[0], v[1], _fmt(v[2]), _fmt(v[3]), v[4], v[5], _fmt(v[6]), _fmt(v[7]), _fmt(v[8]), _fmt(v[9]),
          "cal_driver_day"] for v in _VEHICLES],
    )
    _write_csv(
        out / "drivers.csv",
        ["driver_id", "assigned_vehicle_id", "max_shift_minutes", "calendar_id"],
        [[f"DRV-{v[0]}", v[0], _fmt(DRIVER_SHIFT_MINUTES), "cal_driver_day"] for v in _VEHICLES],
    )
    _write_csv(
        out / "calendars.csv",
        ["calendar_id", "shift_start_hour", "shift_end_hour", "max_continuous_hours"],
        [[c[0], c[1], c[2], _fmt(c[3])] for c in _CALENDARS],
    )
    _write_csv(
        out / "skus.csv",
        ["sku_id", "name", "category", "unit_weight_kg", "unit_volume_m3", "unit_value_usd", "recovery_value_usd",
         "handling_class", "inspection_minutes", "restockable", "refurbishable", "refurb_kit_sku_id"],
        [[s[0], s[1], s[2], _fmt(s[3]), repr(s[4]), _fmt(s[5]), _fmt(s[6]), s[7], _fmt(s[8]), True, s[9], s[10]]
         for s in _SKUS],
    )

    nodes = [(h[0], h[2], h[3]) for h in _HUBS] + [(d[0], d[2], d[3]) for d in _DELIVERY_CENTRES]
    nodes += [(z[0], z[2], z[3]) for z in _ZONES]
    lane_rows: list[list[Any]] = []
    for a, ax, ay in nodes:
        for b, bx, by in nodes:
            if a == b:
                continue
            km = round(max(1.5, _dist((ax, ay), (bx, by)) * ROAD_CIRCUITY), 2)
            lane_rows.append([f"{a}>{b}", a, b, _fmt(km), _fmt(km / CITY_SPEED_KMPH * 60.0), "0.0"])
    _write_csv(
        out / "lanes.csv",
        ["lane_id", "origin_id", "destination_id", "distance_km", "base_transit_minutes", "cost_per_km"],
        lane_rows,
    )

    counters: Counter[str] = Counter()
    order_rows: list[list[Any]] = []
    for r in returns:
        counters[r.kind] += 1
        order_rows.append([
            f"{r.kind}-{counters[r.kind]:05d}", r.sku, r.quantity, r.origin, r.hub, _fmt(r.created),
            _fmt(r.start), _fmt(r.end), r.reason, r.condition, r.disposition, r.priority, r.hazmat,
            "" if r.cancel is None else _fmt(r.cancel),
        ])
    _write_csv(
        out / "orders.csv",
        ["order_id", "sku_id", "quantity", "origin_id", "destination_hub_id", "created_minute",
         "promise_window_start_minute", "promise_window_end_minute", "return_reason", "reported_condition",
         "true_disposition", "priority", "requires_safety_segregation", "cancel_minute"],
        order_rows,
    )

    params = asdict(sc)
    params["day_multipliers"] = list(sc.day_multipliers)
    manifest = {
        "name": f"{PACK_ID}_{scenario}",
        "synthetic": True,
        "generated_by": f"logisticsbt cod-pack --scenario {scenario} --seed {seed}",
        "currency": CURRENCY,
        "cost_rates": COST_RATES_INR,
        "pack": {
            "pack_id": PACK_ID,
            "version": PACK_VERSION,
            "scenario": scenario,
            "seed": seed,
            "parameters": params,
            "statistics": stats,
            "assumptions": list(ASSUMPTIONS),
        },
    }
    (out / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return stats


def write_all(out_dir: str | Path, seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Write every pack scenario under ``out_dir/<scenario>/``."""
    root = Path(out_dir)
    return {name: write_bundle(root / name, name, seed) for name in SCENARIOS}
