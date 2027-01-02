"""Gamified loop-breaker engine: failure -> workarounds -> BREAKING_LOOP or CLEARED.

Feasibility is checked against a live GameNetwork (multi-hub, vehicle fleet, lanes)
rather than a static lookup table. Each workaround that fails mutates network state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.domain.entities import NetworkDataset
from app.domain.enums import HandlingClass
from app.game.failures import (
    TERMINAL_FAILURE_KINDS,
    FailureKind,
    FailureSpec,
    WorkaroundKind,
    split_order_into_lines,
)
from app.game.network import GameNetwork

DEFAULT_WORKAROUND_LADDER: tuple[WorkaroundKind, ...] = (
    WorkaroundKind.REASSIGN_VEHICLE,
    WorkaroundKind.SPLIT_MULTI_LINE,
    WorkaroundKind.REROUTE_HUB,
    WorkaroundKind.OVERFLOW_CARRIER,
    WorkaroundKind.WHITE_GLOVE_3PL,
    WorkaroundKind.HOLD_ORDER,
)


@dataclass(frozen=True)
class GameConfig:
    seed: int = 42
    horizon_minutes: float = 4320.0
    decision_interval_minutes: float = 60.0
    workaround_ladder: tuple[WorkaroundKind, ...] = DEFAULT_WORKAROUND_LADDER
    overflow_carrier_enabled: bool = True  # False = carrier fleet disabled globally
    overflow_carrier_cap_per_order: int = 3


@dataclass
class GameReport:
    experiment_id: str
    seed: int
    scenario_id: str
    status: str  # "BREAKING_LOOP" | "CLEARED" | "HORIZON_REACHED"
    loop_reason: str | None = None
    failed_order_id: str | None = None
    failed_node_id: str | None = None
    failures_injected: list[dict[str, Any]] = field(default_factory=list)
    workarounds_attempted: list[dict[str, Any]] = field(default_factory=list)
    resolving_workarounds: list[str] = field(default_factory=list)
    unsolved_failures: list[str] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    multi_line_splits: list[dict[str, Any]] = field(default_factory=list)


def run_game(
    dataset: NetworkDataset,
    specs: Sequence[FailureSpec],
    seed: int = 42,
    scenario_id: str = "baseline_normal",
    experiment_id: str = "game",
    config: GameConfig | None = None,
) -> GameReport:
    """Inject specs sorted by trigger_minute; try workaround ladder at each; stop on first loop."""
    cfg = config or GameConfig(seed=seed)
    network = GameNetwork(dataset)
    ordered = sorted(specs, key=lambda s: s.trigger_minute)

    report = GameReport(
        experiment_id=experiment_id, seed=seed, scenario_id=scenario_id, status="CLEARED"
    )

    for spec in ordered:
        report.failures_injected.append(
            {
                "kind": str(spec.kind),
                "entity_id": spec.entity_id,
                "minute": spec.trigger_minute,
                "severity": spec.severity,
            }
        )
        report.timeline.append(
            {
                "minute": spec.trigger_minute,
                "event": "FAILURE",
                "kind": str(spec.kind),
                "entity_id": spec.entity_id,
                "severity": spec.severity,
            }
        )
        _apply_failure(network, spec)

        # Terminal failure: structurally unresolvable
        if spec.kind in TERMINAL_FAILURE_KINDS:
            _mark_loop(report, spec, reason="terminal node: no workaround exists")
            return report

        resolved_by: str | None = None
        for workaround in cfg.workaround_ladder:
            ok, why = _feasible(workaround, spec, network, cfg)
            report.workarounds_attempted.append(
                {
                    "kind": workaround.value,
                    "against": str(spec.kind),
                    "minute": spec.trigger_minute,
                    "result": "OK" if ok else f"NO:{why}",
                }
            )
            if ok:
                resolved_by = workaround.value
                report.resolving_workarounds.append(workaround.value)
                _apply_workaround(network, spec, workaround, report)
                report.timeline.append(
                    {
                        "minute": spec.trigger_minute,
                        "event": "WORKAROUND_OK",
                        "kind": workaround.value,
                        "against": str(spec.kind),
                    }
                )
                break

        if resolved_by is None:
            _mark_loop(report, spec, reason="no workaround resolved the order")
            return report

    return report


def _mark_loop(report: GameReport, spec: FailureSpec, reason: str) -> None:
    report.status = "BREAKING_LOOP"
    report.loop_reason = str(spec.kind)
    report.failed_node_id = spec.entity_id
    report.failed_order_id = spec.affected_order_ids[0] if spec.affected_order_ids else None
    report.unsolved_failures.append(str(spec.kind))
    report.timeline.append(
        {
            "minute": spec.trigger_minute,
            "event": "BREAKING_LOOP",
            "kind": str(spec.kind),
            "reason": reason,
        }
    )


def _apply_failure(network: GameNetwork, spec: FailureSpec) -> None:
    """Mutate network state to reflect the failure hitting its node."""
    k = spec.kind
    if k in {
        FailureKind.VEHICLE_BREAKDOWN,
        FailureKind.DRIVER_ILLNESS,
        FailureKind.VEHICLE_SWAP,
        FailureKind.DRIVER_CERT_EXPIRY,
    }:
        veh = network.vehicles.get(spec.entity_id or "")
        if veh is not None:
            if k == FailureKind.VEHICLE_BREAKDOWN:
                veh.broken_down = True
            elif k == FailureKind.DRIVER_CERT_EXPIRY:
                veh.available = False
            elif k == FailureKind.DRIVER_ILLNESS:
                veh.driver_ill = True
            elif k == FailureKind.VEHICLE_SWAP:
                veh.available = False
    elif k == FailureKind.WAREHOUSE_CAPACITY_REDUCTION:
        hub = network.hubs.get(spec.entity_id or "")
        if hub is not None:
            factor = {"minor": 0.8, "moderate": 0.5, "severe": 0.3}.get(spec.severity, 0.5)
            hub.storage_capacity_units = int(hub.storage_capacity_units * factor)
    elif k == FailureKind.DOCK_MALFUNCTION:
        hub = network.hubs.get(spec.entity_id or "")
        if hub is not None:
            hub.dock_count = max(0, hub.dock_count - 1)
    elif k == FailureKind.RETURNS_QUARANTINE_OVERFLOW:
        hub = network.hubs.get(spec.entity_id or "")
        if hub is not None:
            hub.storage_used_units = hub.storage_capacity_units  # fill to cap
    elif k == FailureKind.INTER_HUB_LANE_BLOCKED:
        # Block the lane in both directions
        src = spec.entity_id
        if src is not None and "->" in src:
            a, b = src.split("->", 1)
            network.lanes.pop((a, b), None)
            network.lanes.pop((b, a), None)
    elif k == FailureKind.LABOR_ABSENCE:
        hub = network.hubs.get(spec.entity_id or "")
        if hub is not None:
            hub.inspection_busy = True
    elif k == FailureKind.CARRIER_DELAY:
        # Carrier is not modelled as network state; feasibility reads cfg.overflow_carrier_enabled
        pass
    elif k in _DELAY_MINUTES_BY_KIND:
        # Weather, customs and lead-time failures eat into every order's promise slack.
        network.delay_minutes += _DELAY_MINUTES_BY_KIND[k][_severity(spec)]
    elif k == FailureKind.DEMAND_MIX_SHIFT:
        # A surge of returns fills a share of the remaining free storage (one hub, or all).
        share = {"minor": 0.15, "moderate": 0.35, "severe": 0.6}[_severity(spec)]
        hubs = [network.hubs[spec.entity_id]] if spec.entity_id in network.hubs else network.hubs.values()
        for hub in hubs:
            hub.storage_used_units += int(hub.free_units() * share)
    elif k == FailureKind.NEW_CUSTOMER_PROMISE_POLICY:
        # Tighter promise windows for every order.
        cut = {"minor": 120.0, "moderate": 360.0, "severe": 720.0}[_severity(spec)]
        for order in network.orders.values():
            order["promise_window_end_minute"] -= cut
    elif k == FailureKind.PICKUP_REFUSAL:
        # A refused pickup must be re-attempted, costing 4h of the order's promise window.
        targets = spec.affected_order_ids or tuple(list(network.orders)[:1])
        for oid in targets:
            if oid in network.orders:
                network.orders[oid]["promise_window_end_minute"] -= 240.0
    elif k == FailureKind.SKU_AVAILABILITY_SHOCK and spec.entity_id:
        network.sku_shortages.add(spec.entity_id)
    # sku_recall_hold and address_fail are terminal and handled before any workaround runs.


_DELAY_MINUTES_BY_KIND: dict[FailureKind, dict[str, float]] = {
    FailureKind.WEATHER_DISRUPTION: {"minor": 60.0, "moderate": 180.0, "severe": 360.0},
    FailureKind.PORT_CUSTOMS_DELAY: {"minor": 120.0, "moderate": 360.0, "severe": 720.0},
    FailureKind.LEAD_TIME_INCREASE: {"minor": 60.0, "moderate": 240.0, "severe": 480.0},
}


def _severity(spec: FailureSpec) -> str:
    return spec.severity if spec.severity in {"minor", "moderate", "severe"} else "moderate"


def _feasible(
    workaround: WorkaroundKind,
    spec: FailureSpec,
    network: GameNetwork,
    cfg: GameConfig,
) -> tuple[bool, str]:
    """Return (feasible, reason_if_not). Reads live GameNetwork state."""
    # Pick target order(s)
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"

    if workaround == WorkaroundKind.REASSIGN_VEHICLE:
        return _feasible_reassign(spec, network)
    if workaround == WorkaroundKind.SPLIT_MULTI_LINE:
        return _feasible_split(spec, network)
    if workaround == WorkaroundKind.REROUTE_HUB:
        return _feasible_reroute(spec, network)
    if workaround == WorkaroundKind.OVERFLOW_CARRIER:
        if not cfg.overflow_carrier_enabled:
            return False, "carrier_disabled"
        return _feasible_overflow(spec, network, cfg)
    if workaround == WorkaroundKind.WHITE_GLOVE_3PL:
        # Bypasses fleet + hub; always feasible for non-terminal failures
        return True, ""
    if workaround == WorkaroundKind.HOLD_ORDER:
        return _feasible_hold(spec, network)
    if workaround == WorkaroundKind.CANCEL_ORDER:
        return True, ""
    return False, "unknown_workaround"


def _order_needs_hazmat(order: dict[str, Any]) -> bool:
    return bool(order.get("requires_safety_segregation")) or (
        order.get("handling_class") == HandlingClass.HAZMAT_BATTERY.value
    )


def _pick_reassign_vehicle(order: dict[str, Any], network: GameNetwork) -> str | None:
    """Return the vehicle id a REASSIGN_VEHICLE workaround would dispatch, or None.

    Shared by the feasibility check and the state mutation so both always agree.
    """
    needs_hazmat = _order_needs_hazmat(order)
    home = order["destination_hub_id"]
    for vid, veh in sorted(network.vehicles.items()):
        if not veh.usable():
            continue
        if veh.location_id != home and network.lane_minutes(veh.location_id, order["origin_id"]) is None:
            continue
        if needs_hazmat and not veh.hazmat_certified:
            continue
        if veh.capacity_units >= order["quantity"]:
            return vid
    return None


def _feasible_reassign(spec: FailureSpec, network: GameNetwork) -> tuple[bool, str]:
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"
    order = network.orders[order_ids[0]]
    if _pick_reassign_vehicle(order, network) is not None:
        return True, ""
    return False, "no_usable_vehicle"


def _feasible_split(spec: FailureSpec, network: GameNetwork) -> tuple[bool, str]:
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"
    order = network.orders[order_ids[0]]
    lines = split_order_into_lines(order["quantity"])
    if len(lines) <= 1:
        return False, "single_line_cannot_split"
    # At least two vehicles needed with combined capacity
    usable = [v for v in network.vehicles.values() if v.usable()]
    if len(usable) < 2:
        return False, "not_enough_vehicles"
    total_cap = sum(v.capacity_units for v in usable)
    if total_cap >= order["quantity"]:
        return True, ""
    return False, "insufficient_combined_capacity"


def _feasible_reroute(spec: FailureSpec, network: GameNetwork) -> tuple[bool, str]:
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"
    order = network.orders[order_ids[0]]
    src_hub = order["destination_hub_id"]
    qty = order["quantity"]
    for alt_hub in network.alternative_hubs(src_hub):
        alt = network.hubs.get(alt_hub)
        if alt is None:
            continue
        if alt.free_units() >= qty:
            return True, ""
    return False, "no_alt_hub_with_free_storage"


def _feasible_overflow(spec: FailureSpec, network: GameNetwork, cfg: GameConfig) -> tuple[bool, str]:
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"
    order = network.orders[order_ids[0]]
    # Carrier cannot exceed per-order line split
    lines = split_order_into_lines(order["quantity"])
    if len(lines) > cfg.overflow_carrier_cap_per_order:
        return False, "carrier_line_limit"
    # Carrier bypasses fleet; only blocked if hub unreachable entirely (ignored here)
    return True, ""


def _feasible_hold(spec: FailureSpec, network: GameNetwork) -> tuple[bool, str]:
    # Holding resolves iff the promise window still has >= 6h of slack after accumulated
    # delays, and the SKU's replacement stock is not short (waiting would not help).
    order_ids = spec.affected_order_ids or list(network.orders)[:1]
    if not order_ids:
        return False, "no_orders"
    order = network.orders[order_ids[0]]
    if order["sku_id"] in network.sku_shortages:
        return False, f"sku_shortage:{order['sku_id']}"
    slack = order["promise_window_end_minute"] - spec.trigger_minute - network.delay_minutes
    if slack >= 360.0:
        return True, ""
    return False, f"promise_too_tight:{slack:.0f}m"


def _apply_workaround(
    network: GameNetwork, spec: FailureSpec, workaround: WorkaroundKind, report: GameReport
) -> None:
    """Apply state change for a successful workaround."""
    if workaround == WorkaroundKind.REASSIGN_VEHICLE:
        order_ids = spec.affected_order_ids or list(network.orders)[:1]
        if order_ids:
            order = network.orders[order_ids[0]]
            # Dispatch exactly the vehicle the feasibility check selected
            vid = _pick_reassign_vehicle(order, network)
            if vid is not None:
                veh = network.vehicles[vid]
                veh.location_id = order["destination_hub_id"]
                veh.available = False  # on route
    elif workaround == WorkaroundKind.REROUTE_HUB:
        order_ids = spec.affected_order_ids or list(network.orders)[:1]
        if order_ids:
            order = network.orders[order_ids[0]]
            src = order["destination_hub_id"]
            src_hub = network.hubs.get(src)
            for alt_hub in network.alternative_hubs(src):
                alt = network.hubs.get(alt_hub)
                if alt is not None and alt.free_units() >= order["quantity"]:
                    if src_hub is not None:
                        src_hub.storage_used_units = max(0, src_hub.storage_used_units - order["quantity"])
                    alt.storage_used_units += order["quantity"]
                    order["destination_hub_id"] = alt_hub
                    report.timeline.append(
                        {
                            "minute": spec.trigger_minute,
                            "event": "REROUTED",
                            "from": src,
                            "to": alt_hub,
                        }
                    )
                    break
    elif workaround == WorkaroundKind.SPLIT_MULTI_LINE:
        order_ids = spec.affected_order_ids or list(network.orders)[:1]
        if order_ids:
            order = network.orders[order_ids[0]]
            lines = split_order_into_lines(order["quantity"])
            report.multi_line_splits.append(
                {
                    "order_id": order["order_id"],
                    "quantity": order["quantity"],
                    "lines": lines,
                }
            )
    elif workaround == WorkaroundKind.WHITE_GLOVE_3PL:
        # Dedicate a courier; no state change (bypasses fleet/hub in this model)
        pass


def run_seeds(
    dataset: NetworkDataset,
    specs: Sequence[FailureSpec],
    seeds: Sequence[int] = (42,),
    scenario_id: str = "baseline_normal",
    experiment_id: str = "game",
    config: GameConfig | None = None,
) -> list[GameReport]:
    return [
        run_game(
            dataset,
            specs,
            seed=s,
            scenario_id=scenario_id,
            experiment_id=experiment_id,
            config=config,
        )
        for s in seeds
    ]


def summarize(reports: list[GameReport]) -> dict[str, Any]:
    n = len(reports)
    if n == 0:
        return {"runs": 0}
    broken = [r for r in reports if r.status == "BREAKING_LOOP"]
    cleared = [r for r in reports if r.status == "CLEARED"]
    reason_counts: dict[str, int] = {}
    for r in broken:
        if r.loop_reason:
            reason_counts[r.loop_reason] = reason_counts.get(r.loop_reason, 0) + 1
    most_common = max(reason_counts, key=reason_counts.__getitem__) if reason_counts else None
    resolution_by_kind: dict[str, dict[str, Any]] = {}
    for kind in FailureKind:
        k = kind.value
        runs_with = [r for r in reports if any(f["kind"] == k for f in r.failures_injected)]
        if not runs_with:
            continue
        resolved = [r for r in runs_with if k not in r.unsolved_failures]
        resolution_by_kind[k] = {
            "runs": len(runs_with),
            "resolved_rate": round(len(resolved) / len(runs_with), 2),
        }
    workaround_success: dict[str, int] = {}
    for r in reports:
        for w in r.resolving_workarounds:
            workaround_success[w] = workaround_success.get(w, 0) + 1
    return {
        "runs": n,
        "breaking_loops": len(broken),
        "cleared": len(cleared),
        "most_common_loop_reason": most_common,
        "reason_counts": reason_counts,
        "avg_workarounds_attempted": round(
            sum(len(r.workarounds_attempted) for r in reports) / n, 2
        ),
        "avg_multi_line_splits": round(sum(len(r.multi_line_splits) for r in reports) / n, 2),
        "resolution_by_kind": resolution_by_kind,
        "workaround_success_count": workaround_success,
    }
