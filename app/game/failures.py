"""Failure kinds, workaround kinds, and failure specs for the gamified loop-breaker."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class FailureKind(StrEnum):
    """Exact failure reason codes; each is a node in the logistics flow."""

    VEHICLE_BREAKDOWN = "vehicle_breakdown"
    WEATHER_DISRUPTION = "weather_disruption"
    CARRIER_DELAY = "carrier_delay"
    LABOR_ABSENCE = "labor_absence"
    WAREHOUSE_CAPACITY_REDUCTION = "warehouse_capacity_reduction"
    SKU_AVAILABILITY_SHOCK = "sku_availability_shock"
    PORT_CUSTOMS_DELAY = "port_customs_delay"
    LEAD_TIME_INCREASE = "lead_time_increase"
    DEMAND_MIX_SHIFT = "demand_mix_shift"
    NEW_CUSTOMER_PROMISE_POLICY = "new_customer_promise_policy"
    DRIVER_ILLNESS = "driver_illness"
    VEHICLE_SWAP = "vehicle_swap"
    PICKUP_REFUSAL = "pickup_refusal"
    ADDRESS_FAIL = "address_fail"
    # Reasoner-suggested additions (Phase 2 full build)
    DRIVER_CERT_EXPIRY = "driver_cert_expiry"
    DOCK_MALFUNCTION = "dock_malfunction"
    RETURNS_QUARANTINE_OVERFLOW = "returns_quarantine_overflow"
    SKU_RECALL_HOLD = "sku_recall_hold"
    INTER_HUB_LANE_BLOCKED = "inter_hub_lane_blocked"


FAILURE_KINDS: tuple[FailureKind, ...] = tuple(FailureKind)


class WorkaroundKind(StrEnum):
    """Recovery actions a policy can attempt when a failure node fires."""

    REASSIGN_VEHICLE = "reassign_vehicle"
    OVERFLOW_CARRIER = "overflow_carrier"
    REROUTE_HUB = "reroute_hub"
    HOLD_ORDER = "hold_order"
    CANCEL_ORDER = "cancel_order"
    SPLIT_MULTI_LINE = "split_multi_line"
    # New: dedicated white-glove/3PL courier that bypasses fleet + hub
    WHITE_GLOVE_3PL = "white_glove_3pl"


WORKAROUND_KINDS: tuple[WorkaroundKind, ...] = tuple(WorkaroundKind)


# Structurally terminal: no workaround exists in the current network.
TERMINAL_FAILURE_KINDS: frozenset[FailureKind] = frozenset(
    {
        FailureKind.ADDRESS_FAIL,
        FailureKind.SKU_RECALL_HOLD,
    }
)

# Failure nodes where a workaround typically exists.
RECOVERABLE_FAILURE_KINDS: frozenset[FailureKind] = frozenset(FAILURE_KINDS) - TERMINAL_FAILURE_KINDS


@dataclass(frozen=True)
class FailureSpec:
    """A single failure injection: what kind, when, where, how severe."""

    kind: FailureKind
    entity_id: str | None  # vehicle_id / hub_id / lane / sku_id / None = global
    trigger_minute: float  # simulation minute at which to fire
    severity: str = "moderate"  # "minor" | "moderate" | "severe"
    description: str = ""
    affected_order_ids: tuple[str, ...] = field(default_factory=tuple)  # empty = all in-scope


def split_order_into_lines(quantity: int, *, pallet_units: int = 6, case_units: int = 2) -> list[str]:
    """Return line types for a multi-line split of an order of `quantity` units.

    Greedy: pack pallets first, then cases, then each.
    Line labels: "pallet", "case", "each".
    """
    lines: list[str] = []
    remaining = int(quantity)
    if remaining <= 0:
        return []
    while remaining >= pallet_units:
        lines.append("pallet")
        remaining -= pallet_units
    while remaining >= case_units:
        lines.append("case")
        remaining -= case_units
    while remaining >= 1:
        lines.append("each")
        remaining -= 1
    return lines
