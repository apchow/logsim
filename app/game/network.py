"""Gamified network state: multi-hub capacity, vehicle availability, inter-hub lane graph.

Workaround feasibility is checked against THIS state, not a static lookup table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.entities import NetworkDataset
from app.domain.enums import LocationType

HUB_TYPES = {
    LocationType.RETURN_HUB,
    LocationType.HUB,
    LocationType.DEPOT,
    LocationType.WAREHOUSE,
}


@dataclass
class HubState:
    location_id: str
    storage_capacity_units: int
    storage_used_units: int = 0
    dock_count: int = 1
    quarantine_units: int = 0
    inspection_bays: int = 1
    inspection_busy: bool = False
    refurb_kit_units: dict[str, int] = field(default_factory=dict)

    def free_units(self) -> int:
        return max(0, self.storage_capacity_units - self.storage_used_units)


@dataclass
class VehicleState:
    vehicle_id: str
    home_hub_id: str
    location_id: str
    capacity_units: int
    hazmat_certified: bool
    available: bool = True
    broken_down: bool = False
    driver_ill: bool = False

    def usable(self) -> bool:
        return self.available and not self.broken_down and not self.driver_ill


class GameNetwork:
    """Mutable network snapshot used by workaround feasibility checks."""

    def __init__(self, dataset: NetworkDataset) -> None:
        self.hubs: dict[str, HubState] = {}
        self.vehicles: dict[str, VehicleState] = {}
        self.lanes: dict[tuple[str, str], float] = {}
        self.orders: dict[str, dict] = {}
        # Global transit delay accumulated from weather / customs / lead-time failures.
        self.delay_minutes: float = 0.0
        # SKUs whose replacement stock is unavailable (sku_availability_shock).
        self.sku_shortages: set[str] = set()

        for loc in dataset.locations:
            self.lanes.setdefault((loc.location_id, loc.location_id), 0.0)
            if loc.location_type in HUB_TYPES:
                self.hubs[loc.location_id] = HubState(
                    location_id=loc.location_id,
                    storage_capacity_units=loc.storage_capacity_units,
                    dock_count=max(1, loc.dock_count),
                    inspection_bays=max(1, loc.inspection_bays or 1),
                )
        self.hub_ids = sorted(self.hubs)

        for v in dataset.vehicles:
            self.vehicles[v.vehicle_id] = VehicleState(
                vehicle_id=v.vehicle_id,
                home_hub_id=v.home_hub_id,
                location_id=v.home_hub_id,
                capacity_units=v.capacity_units,
                hazmat_certified=v.hazmat_certified,
            )

        for lane in dataset.lanes:
            self.lanes[(lane.origin_id, lane.destination_id)] = lane.base_transit_minutes
            self.lanes.setdefault((lane.destination_id, lane.origin_id), lane.base_transit_minutes)

        for inv in dataset.initial_inventory:
            hub = self.hubs.get(inv.location_id)
            if hub is not None:
                hub.refurb_kit_units[inv.sku_id] = inv.refurb_kit_units

        for o in dataset.orders:
            self.orders[o.order_id] = {
                "order_id": o.order_id,
                "sku_id": o.sku_id,
                "quantity": o.quantity,
                "origin_id": o.origin_id,
                "destination_hub_id": o.destination_hub_id,
                "promise_window_end_minute": o.promise_window_end_minute,
                "requires_safety_segregation": o.requires_safety_segregation,
                "handling_class": None,
            }
            hub = self.hubs.get(o.destination_hub_id)
            if hub is not None:
                hub.storage_used_units += o.quantity
                hub.quarantine_units += o.quantity
            sku = next((s for s in dataset.skus if s.sku_id == o.sku_id), None)
            if sku is not None:
                self.orders[o.order_id]["handling_class"] = str(sku.handling_class)

    def lane_minutes(self, origin: str, dest: str) -> float | None:
        if (origin, dest) in self.lanes:
            return self.lanes[(origin, dest)]
        return None

    def alternative_hubs(self, hub_id: str) -> list[str]:
        """Hubs reachable from this hub via a known inter-hub lane, nearest first."""
        candidates = []
        for other in self.hub_ids:
            if other == hub_id:
                continue
            minutes = self.lane_minutes(hub_id, other)
            if minutes is not None:
                candidates.append((minutes, other))
        return [h for _, h in sorted(candidates)]
