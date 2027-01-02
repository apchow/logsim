"""Named failure presets and `kind:entity:minute[:severity]` spec parsing, shared by every front end."""

from __future__ import annotations

from typing import Any

from app.game.failures import FailureKind, FailureSpec

PRESETS: dict[str, list[dict[str, Any]]] = {
    # Structurally terminal node -> BREAKING_LOOP immediately.
    "address_fail": [
        {"kind": "address_fail", "entity_id": None, "trigger_minute": 0.0, "severity": "severe"}
    ],
    # Fleet-only failure: resolves by reassigning another vehicle.
    "vehicle_breakdown": [
        {"kind": "vehicle_breakdown", "entity_id": "VEH-02", "trigger_minute": 60.0, "severity": "moderate"}
    ],
    "warehouse_capacity_reduction": [
        {
            "kind": "warehouse_capacity_reduction",
            "entity_id": "HUB-NORTH",
            "trigger_minute": 60.0,
            "severity": "severe",
        }
    ],
    "port_customs_delay": [
        {"kind": "port_customs_delay", "entity_id": None, "trigger_minute": 120.0, "severity": "moderate"}
    ],
    # Terminal -> BREAKING_LOOP.
    "sku_recall_hold": [
        {"kind": "sku_recall_hold", "entity_id": "SKU-ELC-01", "trigger_minute": 60.0, "severity": "severe"}
    ],
    "driver_illness": [
        {"kind": "driver_illness", "entity_id": "VEH-03", "trigger_minute": 60.0, "severity": "moderate"}
    ],
    "driver_cert_expiry": [
        {"kind": "driver_cert_expiry", "entity_id": "VEH-04", "trigger_minute": 60.0, "severity": "moderate"}
    ],
    "dock_malfunction": [
        {"kind": "dock_malfunction", "entity_id": "HUB-NORTH", "trigger_minute": 60.0, "severity": "severe"}
    ],
    "returns_quarantine_overflow": [
        {
            "kind": "returns_quarantine_overflow",
            "entity_id": "HUB-SOUTH",
            "trigger_minute": 60.0,
            "severity": "severe",
        }
    ],
    "inter_hub_lane_blocked": [
        {
            "kind": "inter_hub_lane_blocked",
            "entity_id": "HUB-NORTH->HUB-SOUTH",
            "trigger_minute": 60.0,
            "severity": "severe",
        }
    ],
    "weather_disruption": [
        {"kind": "weather_disruption", "entity_id": None, "trigger_minute": 90.0, "severity": "severe"}
    ],
    "demand_mix_shift": [
        {"kind": "demand_mix_shift", "entity_id": "HUB-NORTH", "trigger_minute": 90.0, "severity": "severe"}
    ],
    "pickup_refusal": [
        {"kind": "pickup_refusal", "entity_id": None, "trigger_minute": 90.0, "severity": "moderate"}
    ],
    # Escalating stack: each failure erodes the options the next one needs.
    "white_glove_escalation": [
        {"kind": "vehicle_breakdown", "entity_id": "VEH-01", "trigger_minute": 30.0, "severity": "severe"},
        {"kind": "driver_illness", "entity_id": "VEH-04", "trigger_minute": 45.0, "severity": "severe"},
        {"kind": "dock_malfunction", "entity_id": "HUB-NORTH", "trigger_minute": 60.0, "severity": "severe"},
    ],
}


def specs_from_preset(name: str) -> list[FailureSpec]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Options: {', '.join(PRESETS)}")
    return [
        FailureSpec(kind=FailureKind(kw["kind"]), **{k: v for k, v in kw.items() if k != "kind"})
        for kw in PRESETS[name]
    ]


def parse_spec_string(spec: str) -> FailureSpec:
    """Parse `kind:entity:minute[:severity]`; entity may be empty (e.g. `address_fail::0`)."""
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(
            "Spec format is kind:entity:minute[:severity] (entity may be empty, e.g. address_fail::0)"
        )
    kind_raw = parts[0].strip()
    try:
        kind = FailureKind(kind_raw)
    except ValueError:
        valid = ", ".join(k.value for k in FailureKind)
        raise ValueError(f"Unknown failure kind '{kind_raw}'. Valid: {valid}") from None
    entity = parts[1].strip() or None
    minute = float(parts[2]) if len(parts) > 2 and parts[2].strip() else 0.0
    severity = parts[3].strip() if len(parts) > 3 and parts[3].strip() else "moderate"
    return FailureSpec(kind=kind, entity_id=entity, trigger_minute=minute, severity=severity)


def resolve_specs(preset: str, spec: str | None = None) -> tuple[str, list[FailureSpec]]:
    """A raw spec string overrides the preset. Returns (label, specs); raises ValueError."""
    if spec:
        return "custom", [parse_spec_string(spec)]
    return preset, specs_from_preset(preset)
