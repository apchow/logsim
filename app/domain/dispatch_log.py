"""A company's recorded dispatch decisions, shared by the bundle loader and the replay policy."""

from __future__ import annotations

from dataclasses import dataclass

OVERFLOW = "overflow"  # vehicle_id meaning "sent to the third-party overflow carrier"


@dataclass(frozen=True)
class LoggedDispatch:
    vehicle_id: str  # a vehicle id from the bundle, or OVERFLOW
    minute: float  # simulation minute the dispatch happened
    delay: float = 0.0  # minutes between the order's creation and its dispatch


# Scenario overlays that add demand clone real orders as "<order_id>-AUG<n>" (see app.simulation.disruptions).
AUGMENT_MARK = "-AUG"
