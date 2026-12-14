"""Indian COD and returns pack: reproducible bundles, the RTO model, and the committed pilot reports."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from app.cli.main import app
from app.config import SimulationSettings
from app.data.bundle import load_bundle
from app.domain.entities import NetworkDataset, Scenario
from app.experiments.evaluate import EvaluateConfig, run_evaluation, verify_pilot
from app.packs.india_cod import SCENARIOS, generate_returns, write_all, write_bundle
from app.rto import RTO_SEALED_CONDITION, RTO_SEALED_INSPECTION_FACTOR
from app.simulation.env import ReverseLogisticsEnv

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "examples/india_cod_rto"
RTO_REASONS = {"cod_refused", "customer_unavailable", "address_issue"}
runner = CliRunner()


def _stats(name: str) -> dict:
    return json.loads((PACK / name / "bundle.json").read_text(encoding="utf-8"))["pack"]["statistics"]


def test_committed_bundles_match_the_generator(tmp_path: Path) -> None:
    """The example bundles are exactly what `logisticsbt cod-pack` writes (stdlib RNG, so any machine)."""
    write_all(tmp_path)
    for name in SCENARIOS:
        committed = {p.name for p in (PACK / name).iterdir()}
        assert {p.name for p in (tmp_path / name).iterdir()} == committed
        for fname in sorted(committed):
            assert (tmp_path / name / fname).read_bytes() == (PACK / name / fname).read_bytes(), (
                f"{name}/{fname} differs; regenerate with `uv run logisticsbt cod-pack --out examples/india_cod_rto`"
            )


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_bundle_loads_with_its_own_tables_and_inr_rates(name: str) -> None:
    ds, rep = load_bundle(PACK / name)
    assert rep.synthetic is True and ds.is_synthetic is True
    assert rep.tables_loaded == ["locations", "vehicles", "skus", "orders", "lanes", "drivers", "calendars"]
    assert {d.split(":")[0] for d in rep.defaults} == {"inventory"}
    assert rep.cost_rates["unserved_penalty_per_order"] == 400.0
    stats = _stats(name)
    assert rep.counts["orders"] == stats["returns_in_bundle"]
    kinds = {
        loc.location_id: loc.location_type.value for loc in ds.locations
    }
    n_rto = 0
    for o in ds.orders:
        if o.order_id.startswith("RTO-"):
            n_rto += 1
            assert kinds[o.origin_id] == "dropoff_point"  # waits at the last-mile delivery centre
            assert o.reported_condition == RTO_SEALED_CONDITION
            assert o.return_reason in RTO_REASONS
        else:
            assert o.order_id.startswith("RVP-")
            assert kinds[o.origin_id] == "customer_zone"
            assert o.reported_condition != RTO_SEALED_CONDITION
            assert o.return_reason not in RTO_REASONS
        assert kinds[o.destination_hub_id] == "return_hub"
    assert n_rto == stats["rto_orders"]


def test_scenarios_differ_as_described() -> None:
    normal, festive, high = _stats("normal"), _stats("festive_surge"), _stats("high_rto")
    per_day = SCENARIOS["normal"].forward_per_day
    assert normal["forward_shipments_in_horizon"] == 3 * per_day
    assert festive["forward_shipments_in_horizon"] == round(SCENARIOS["festive_surge"].forward_per_day * (1.0 + 1.8 + 2.2))
    assert festive["returns_in_bundle"] > 1.6 * normal["returns_in_bundle"]
    assert high["cod_share"] > normal["cod_share"] + 0.15
    assert high["rto_rate_of_forward_shipments"] > 2 * normal["rto_rate_of_forward_shipments"]
    assert high["rto_share_of_returns"] > normal["rto_share_of_returns"]


def test_realised_rates_track_the_parameters() -> None:
    """Over a long horizon the generator reproduces its own COD share and RTO rate (the process, not the sample)."""
    sc = dataclasses.replace(SCENARIOS["normal"], days=20)
    _, st = generate_returns(sc, seed=1)
    expected_rto = sc.cod_share * (sc.cod_refusal_rate + sc.cod_undeliverable_rate) + (
        1 - sc.cod_share
    ) * sc.prepaid_undeliverable_rate
    assert st["forward_shipments_in_horizon"] == 20 * sc.forward_per_day
    assert st["cod_share"] == pytest.approx(sc.cod_share, abs=0.02)
    assert st["rto_rate_of_forward_shipments"] == pytest.approx(expected_rto, abs=0.015)


def test_seed_changes_the_orders_not_the_network(tmp_path: Path) -> None:
    write_bundle(tmp_path / "a", "normal", seed=7)
    write_bundle(tmp_path / "b", "normal", seed=8)
    for table in ("locations.csv", "vehicles.csv", "skus.csv", "lanes.csv"):
        assert (tmp_path / "a" / table).read_bytes() == (tmp_path / "b" / table).read_bytes()
    assert (tmp_path / "a" / "orders.csv").read_bytes() != (tmp_path / "b" / "orders.csv").read_bytes()


def test_unknown_scenario_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown pack scenario"):
        write_bundle(tmp_path, "monsoon")
    res = runner.invoke(app, ["cod-pack", "--scenario", "monsoon", "--out", str(tmp_path)])
    assert res.exit_code == 2


def test_cli_writes_one_scenario(tmp_path: Path) -> None:
    res = runner.invoke(app, ["cod-pack", "--scenario", "high_rto", "--out", str(tmp_path / "hr")])
    assert res.exit_code == 0, res.output
    assert "RTO" in res.output
    assert (tmp_path / "hr" / "orders.csv").read_bytes() == (PACK / "high_rto" / "orders.csv").read_bytes()


def test_template_orders_load_against_the_pack_network(tmp_path: Path) -> None:
    """The courier-export template (IST timestamps) is valid input for the pack's network."""
    b = tmp_path / "bundle"
    shutil.copytree(PACK / "normal", b)
    shutil.copy(PACK / "template" / "orders.csv", b / "orders.csv")
    ds, rep = load_bundle(b)
    assert rep.counts["orders"] == 5
    by_id = {o.order_id: o for o in ds.orders}
    assert by_id["RVP-0001"].created_minute == 0.0  # earliest created_at is minute 0
    assert by_id["RTO-AWB-0001"].created_minute == pytest.approx(515.0)  # 11:05 -> 19:40 IST
    assert by_id["RTO-AWB-0001"].promise_window_end_minute == pytest.approx(515.0 + 36 * 60)
    assert by_id["RTO-AWB-0002"].reported_condition == RTO_SEALED_CONDITION


def test_sealed_rto_parcels_get_a_short_inspection(
    sample_dataset: NetworkDataset, baseline_scenario: Scenario
) -> None:
    env = ReverseLogisticsEnv(dataset=sample_dataset, scenario=baseline_scenario, seed=3)
    env.reset(seed=3)
    sim = env.simulator
    assert sim is not None
    order = next(o for o in sample_dataset.orders if o.quantity >= 2)
    assert order.reported_condition != RTO_SEALED_CONDITION
    sku = next(s for s in sample_dataset.skus if s.sku_id == order.sku_id)
    full = sim._inspection_minutes(order, sku)
    # unchanged for every other condition: the stock formula, bit for bit
    assert full == sku.inspection_minutes * max(1.0, order.quantity * 0.6) * sim.disruptions.inspection_time_multiplier
    sealed = order.model_copy(update={"reported_condition": RTO_SEALED_CONDITION})
    assert sim._inspection_minutes(sealed, sku) == pytest.approx(full * RTO_SEALED_INSPECTION_FACTOR)


def test_stock_data_never_uses_the_rto_condition(sample_dataset: NetworkDataset) -> None:
    """The short check only applies to pack data, so existing benchmark and example hashes can't move."""
    assert all(o.reported_condition != RTO_SEALED_CONDITION for o in sample_dataset.orders)
    ds, _ = load_bundle(ROOT / "examples/byod_template/example")
    assert all(o.reported_condition != RTO_SEALED_CONDITION for o in ds.orders)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_committed_pack_report_reproduces(name: str, tmp_path: Path) -> None:
    """Each committed pack report is regenerated bit for bit by `logisticsbt evaluate`."""
    committed = PACK / "reports" / name / "pilot_report.json"
    old = json.loads(committed.read_text(encoding="utf-8"))["config"]["evaluate"]
    ds, rep = load_bundle(PACK / name)
    cfg = EvaluateConfig(
        seeds=tuple(old["seeds"]),
        scenarios=tuple(old["scenarios"]),
        policies=tuple(old["policies"]),
        baseline=old["baseline"],
    )
    result = run_evaluation(ds, rep, cfg, tmp_path / "w", progress=False)
    assert verify_pilot(result, committed) == []


def test_every_pack_vehicle_is_dispatchable(tmp_path: Path) -> None:
    """The evaluation env only exposes max_vehicles_in_obs vehicles; a bigger fleet would be silently cut."""
    write_bundle(tmp_path / "normal", SCENARIOS["normal"], 7)
    ds, _ = load_bundle(tmp_path / "normal")
    assert len(ds.vehicles) <= SimulationSettings().max_vehicles_in_obs
