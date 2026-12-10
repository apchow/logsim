"""Bring-your-own-data: strict bundle loading and the reproducible pilot evaluation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from app.data.bundle import BundleError, load_bundle
from app.experiments.evaluate import (
    EvaluateConfig,
    adapt_scenarios,
    auto_horizon,
    run_evaluation,
    verify_pilot,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/byod_template/example"
EXAMPLE_REPORT = ROOT / "examples/byod_template/example_report/pilot_report.json"


def _copy_example(tmp_path: Path) -> Path:
    dst = tmp_path / "bundle"
    shutil.copytree(EXAMPLE, dst)
    return dst


def test_example_loads_and_names_every_default() -> None:
    ds, rep = load_bundle(EXAMPLE)
    assert rep.synthetic is True and ds.is_synthetic is True
    assert rep.counts["orders"] == 40 and rep.counts["return_hubs"] == 2
    assert rep.tables_loaded == ["locations", "vehicles", "skus", "orders"]
    assert {d.split(":")[0] for d in rep.defaults} == {"lanes", "drivers", "calendars", "inventory"}


def test_missing_required_table_is_rejected(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    (b / "vehicles.csv").unlink()
    with pytest.raises(BundleError, match="vehicles"):
        load_bundle(b)


def test_unknown_column_is_rejected_not_ignored(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    df = pd.read_csv(b / "vehicles.csv")
    df["capacity_lbs"] = 1
    df.to_csv(b / "vehicles.csv", index=False)
    with pytest.raises(BundleError, match="capacity_lbs"):
        load_bundle(b)


def test_outbound_shaped_orders_are_rejected_with_a_reason(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    df = pd.read_csv(b / "orders.csv", dtype=str, keep_default_na=False)
    df.loc[0, "destination_hub_id"] = df.loc[0, "origin_id"]  # delivers to a customer zone
    df.to_csv(b / "orders.csv", index=False)
    with pytest.raises(BundleError, match="logsim simulates returns"):
        load_bundle(b)


def test_bad_value_names_file_row_and_field(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    df = pd.read_csv(b / "vehicles.csv", dtype=str, keep_default_na=False)
    df.loc[2, "capacity_kg"] = "-5"
    df.to_csv(b / "vehicles.csv", index=False)
    with pytest.raises(BundleError, match=r"vehicles.csv row 4 \[capacity_kg\]"):
        load_bundle(b)


def test_timestamp_orders_load_like_minute_orders(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    df = pd.read_csv(b / "orders.csv", dtype=str, keep_default_na=False)
    start = pd.Timestamp("2026-03-02T00:00:00Z")
    first = float(df["created_minute"].astype(float).min())
    df["created_at"] = [(start + pd.Timedelta(minutes=float(m) - first)).isoformat() for m in df["created_minute"]]
    df["promise_at"] = [
        (start + pd.Timedelta(minutes=float(m) - first)).isoformat() for m in df["promise_window_end_minute"]
    ]
    df = df.drop(columns=["created_minute", "promise_window_start_minute", "promise_window_end_minute"])
    df.to_csv(b / "orders.csv", index=False)
    ds, _ = load_bundle(b)
    ref, _ = load_bundle(EXAMPLE)
    got = {o.order_id: o for o in ds.orders}
    for o in ref.orders:
        assert got[o.order_id].promise_window_end_minute == pytest.approx(o.promise_window_end_minute - first, abs=1e-3)


def test_stress_scenarios_are_fitted_to_the_network(tmp_path: Path) -> None:
    b = _copy_example(tmp_path)
    df = pd.read_csv(b / "vehicles.csv", dtype=str, keep_default_na=False)
    df["vehicle_id"] = [f"TRUCK-{i}" for i in range(len(df))]
    df.to_csv(b / "vehicles.csv", index=False)
    ds, rep = load_bundle(b)
    horizon = auto_horizon(rep)
    adapted = adapt_scenarios(("peak_surge_breakdown",), ds, horizon)
    breakdown = next(o for o in adapted.scenarios[0].overlays if o.overlay_type.value == "vehicle_breakdown")
    assert breakdown.target_id == "TRUCK-1"  # never silently a no-op on an unknown vehicle
    assert breakdown.start_minute == pytest.approx(1200 * horizon / 4320)
    assert any("TRUCK-1" in n for n in adapted.notes) and any("scaled" in n for n in adapted.notes)


def test_committed_example_report_reproduces(tmp_path: Path) -> None:
    """The example pilot report in the repo is regenerated bit-for-bit by `logisticsbt evaluate`."""
    ds, rep = load_bundle(EXAMPLE)
    result = run_evaluation(ds, rep, EvaluateConfig.default(n_seeds=5), tmp_path / "w", progress=False)
    assert verify_pilot(result, EXAMPLE_REPORT) == []
    assert result["n_runs"] == 5 * 3 * len(result["config"]["evaluate"]["policies"])


def test_baseline_must_be_evaluated(tmp_path: Path) -> None:
    ds, rep = load_bundle(EXAMPLE)
    cfg = EvaluateConfig(seeds=(1, 2), scenarios=("baseline_normal",), policies=("fifo_edf", "greedy_cost"))
    with pytest.raises(ValueError, match="Baseline"):
        run_evaluation(ds, rep, cfg, tmp_path / "w", progress=False)
