"""Tests for the gamified failure-node loop-breaker (network-driven)."""

from __future__ import annotations

import pytest

from app.data.synthetic import generate_synthetic_dataset
from app.game import (
    FailureKind,
    FailureSpec,
    run_game,
    run_seeds,
    split_order_into_lines,
    summarize,
)
from app.game.network import GameNetwork
from app.game.reasoner import suggest_from_loop


@pytest.fixture
def ds():
    return generate_synthetic_dataset(seed=42)


def test_terminal_failure_stops_immediately(ds):
    spec = FailureSpec(kind=FailureKind.ADDRESS_FAIL, entity_id=None, trigger_minute=0.0)
    report = run_game(ds, [spec], seed=42)
    assert report.status == "BREAKING_LOOP"
    assert report.loop_reason == "address_fail"
    assert report.workarounds_attempted == []


def test_sku_recall_is_terminal(ds):
    spec = FailureSpec(kind=FailureKind.SKU_RECALL_HOLD, entity_id="SKU-ELC-01", trigger_minute=60.0)
    report = run_game(ds, [spec], seed=42)
    assert report.status == "BREAKING_LOOP"
    assert report.loop_reason == "sku_recall_hold"


def test_vehicle_breakdown_resolves(ds):
    spec = FailureSpec(kind=FailureKind.VEHICLE_BREAKDOWN, entity_id="VEH-02", trigger_minute=60.0)
    report = run_game(ds, [spec], seed=42)
    assert report.status == "CLEARED"
    assert "reassign_vehicle" in report.resolving_workarounds


def test_hub_capacity_reduction_attempts_workaround(ds):
    spec = FailureSpec(
        kind=FailureKind.WAREHOUSE_CAPACITY_REDUCTION,
        entity_id="HUB-NORTH",
        trigger_minute=60.0,
        severity="severe",
    )
    report = run_game(ds, [spec], seed=42)
    kinds_attempted = [w["kind"] for w in report.workarounds_attempted]
    # Severe reduction: reroute_hub is on the ladder and must be attempted unless
    # an earlier rung (reassign_vehicle) already resolved the order.
    assert kinds_attempted
    if report.status == "BREAKING_LOOP":
        assert report.loop_reason == "warehouse_capacity_reduction"
        assert "reroute_hub" in kinds_attempted


def test_dock_malfunction_downgrades_dock_count(ds):
    net = GameNetwork(ds)
    before = net.hubs["HUB-NORTH"].dock_count
    spec = FailureSpec(kind=FailureKind.DOCK_MALFUNCTION, entity_id="HUB-NORTH", trigger_minute=0.0)
    from app.game.engine import _apply_failure

    _apply_failure(net, spec)
    assert net.hubs["HUB-NORTH"].dock_count == before - 1


def test_split_multi_line_pallet_case_each():
    assert split_order_into_lines(1) == ["each"]
    assert split_order_into_lines(2) == ["case"]
    assert split_order_into_lines(6) == ["pallet"]
    assert split_order_into_lines(7) == ["pallet", "each"]
    assert split_order_into_lines(10) == ["pallet", "case", "case"]
    assert split_order_into_lines(13) == ["pallet", "pallet", "each"]
    assert split_order_into_lines(0) == []


def test_seeds_are_deterministic(ds):
    spec = FailureSpec(kind=FailureKind.WEATHER_DISRUPTION, entity_id=None, trigger_minute=30.0)
    r1 = run_game(ds, [spec], seed=7)
    r2 = run_game(ds, [spec], seed=7)
    assert r1.status == r2.status
    assert r1.workarounds_attempted == r2.workarounds_attempted


def test_batch_summarize_counts_breaking_loops(ds):
    specs = [
        FailureSpec(kind=FailureKind.VEHICLE_BREAKDOWN, entity_id="VEH-02", trigger_minute=0.0),
    ]
    reports = run_seeds(ds, specs, seeds=(42, 101, 202))
    summary = summarize(reports)
    assert summary["runs"] == 3
    assert summary["breaking_loops"] == 0
    assert summary["resolution_by_kind"]["vehicle_breakdown"]["resolved_rate"] == 1.0


def test_reasoner_fallback_without_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_OAUTH_TOKEN", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res = suggest_from_loop({"loop_reason": "address_fail", "failed_node_id": None})
    assert res["source"] == "deterministic_fallback"
    assert "address_fail" in res["markdown"]


def test_reasoner_timeout_returns_fallback(monkeypatch):
    import time

    import app.game.reasoner as reasoner

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_OAUTH_TOKEN", "")

    def _slow(*args, **kwargs):
        time.sleep(5)
        return "late"

    monkeypatch.setattr(reasoner, "_call_gemini", _slow)
    res = suggest_from_loop(
        {"loop_reason": "vehicle_breakdown", "failed_node_id": "VEH-02"}, timeout=0.2
    )
    assert res["source"] == "deterministic_fallback"
    assert "timeout" in res["markdown"].lower()


def test_network_multi_hub_interhub_lanes(ds):
    net = GameNetwork(ds)
    # At least two hubs, with inter-hub lane connecting them
    assert len(net.hubs) >= 2
    alt = net.alternative_hubs("HUB-NORTH")
    assert "HUB-SOUTH" in alt


def test_inter_hub_lane_blocked_breaks_reroute(ds):
    spec = FailureSpec(
        kind=FailureKind.INTER_HUB_LANE_BLOCKED,
        entity_id="HUB-NORTH->HUB-SOUTH",
        trigger_minute=0.0,
    )
    net = GameNetwork(ds)
    from app.game.engine import _apply_failure

    _apply_failure(net, spec)
    # After blocking, alt hubs from HUB-NORTH exclude HUB-SOUTH
    assert "HUB-SOUTH" not in net.alternative_hubs("HUB-NORTH")


def _hazmat_order_id(network: GameNetwork, hub_id: str) -> str:
    return next(
        oid
        for oid, o in sorted(network.orders.items())
        if o["handling_class"] == "hazmat_battery" and o["destination_hub_id"] == hub_id
    )


def test_reassign_detects_hazmat_from_handling_class_alone(ds):
    """A hazmat SKU must require a certified vehicle even if the segregation flag is unset."""
    from app.game.engine import _feasible_reassign

    network = GameNetwork(ds)
    oid = _hazmat_order_id(network, "HUB-NORTH")
    network.orders[oid]["requires_safety_segregation"] = False
    for veh in network.vehicles.values():
        if veh.hazmat_certified:
            veh.broken_down = True
    spec = FailureSpec(
        kind=FailureKind.VEHICLE_BREAKDOWN,
        entity_id="VEH-01",
        trigger_minute=60.0,
        affected_order_ids=(oid,),
    )
    ok, reason = _feasible_reassign(spec, network)
    assert not ok
    assert reason == "no_usable_vehicle"


def test_reassign_apply_dispatches_the_vehicle_feasibility_selected(ds):
    """Apply must not dispatch a non-certified vehicle the feasibility check rejected."""
    from app.game.engine import GameReport, WorkaroundKind, _apply_workaround, _feasible_reassign

    network = GameNetwork(ds)
    oid = _hazmat_order_id(network, "HUB-NORTH")
    network.vehicles["VEH-01"].broken_down = True  # first certified vehicle at HUB-NORTH
    spec = FailureSpec(
        kind=FailureKind.VEHICLE_BREAKDOWN,
        entity_id="VEH-01",
        trigger_minute=60.0,
        affected_order_ids=(oid,),
    )
    assert _feasible_reassign(spec, network) == (True, "")
    report = GameReport(experiment_id="t", seed=42, scenario_id="t", status="RUNNING")
    _apply_workaround(network, spec, WorkaroundKind.REASSIGN_VEHICLE, report)
    assert network.vehicles["VEH-03"].available is False  # certified, dispatched
    assert network.vehicles["VEH-02"].available is True  # not certified, untouched
