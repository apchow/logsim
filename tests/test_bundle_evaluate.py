"""Bring-your-own-data: strict bundle loading and the reproducible pilot evaluation."""

from __future__ import annotations

import math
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


# Three real places around Amsterdam, as (location_id, name, lat, lon). The ids replace
# example ids whose compass names would not fit these places.
_LATLON_SITES = {
    "HUB-NORTH": ("HUB-AMS", "Amsterdam Centraal hub", 52.3791, 4.9003),
    "ZONE-NE": ("ZONE-SCHIPHOL", "Schiphol Airport", 52.3105, 4.7683),
    "ZONE-SW": ("ZONE-UTRECHT", "Utrecht Centraal", 52.0894, 5.1100),
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _latlon_bundle(tmp_path: Path, keep_blank_xy: bool = False) -> Path:
    """The example bundle cut down to the three sites above, with lat/lon instead of x_km/y_km.

    With ``keep_blank_xy`` the x_km/y_km columns stay in the file but are left empty, as when a
    user fills in ``examples/byod_template/blank/locations.csv``.
    """
    b = _copy_example(tmp_path)
    new_id = {old: site[0] for old, site in _LATLON_SITES.items()}
    locs = pd.read_csv(b / "locations.csv", dtype=str, keep_default_na=False)
    locs = locs[locs["location_id"].isin(list(_LATLON_SITES))].copy()
    locs["name"] = [_LATLON_SITES[i][1] for i in locs["location_id"]]
    locs["lat"] = [_LATLON_SITES[i][2] for i in locs["location_id"]]
    locs["lon"] = [_LATLON_SITES[i][3] for i in locs["location_id"]]
    locs["location_id"] = locs["location_id"].map(new_id)
    if keep_blank_xy:
        locs["x_km"] = ""
        locs["y_km"] = ""
    else:
        locs = locs.drop(columns=["x_km", "y_km"])
    locs.to_csv(b / "locations.csv", index=False)
    vehicles = pd.read_csv(b / "vehicles.csv", dtype=str, keep_default_na=False)
    vehicles = vehicles[vehicles["home_hub_id"] == "HUB-NORTH"].copy()
    vehicles["home_hub_id"] = new_id["HUB-NORTH"]
    vehicles.to_csv(b / "vehicles.csv", index=False)
    orders = pd.read_csv(b / "orders.csv", dtype=str, keep_default_na=False)
    orders = orders[orders["origin_id"].isin(["ZONE-NE", "ZONE-SW"])].copy()
    orders["origin_id"] = orders["origin_id"].map(new_id)
    orders["destination_hub_id"] = new_id["HUB-NORTH"]
    orders.to_csv(b / "orders.csv", index=False)
    return b


@pytest.mark.parametrize("keep_blank_xy", [False, True], ids=["lat_lon_only", "blank_x_y_columns"])
def test_lat_lon_locations_are_projected_to_km(tmp_path: Path, keep_blank_xy: bool) -> None:
    ds, _ = load_bundle(_latlon_bundle(tmp_path, keep_blank_xy))
    by_id = {loc.location_id: loc for loc in ds.locations}
    sites = list(_LATLON_SITES.values())
    assert sorted(by_id) == sorted(site[0] for site in sites)
    # Projected around the centroid (the longitude mean is circular, so x is within metres).
    assert sum(loc.x_km for loc in ds.locations) == pytest.approx(0.0, abs=1e-3)
    assert sum(loc.y_km for loc in ds.locations) == pytest.approx(0.0, abs=1e-9)
    for i, (id_a, _, lat_a, lon_a) in enumerate(sites):
        for id_b, _, lat_b, lon_b in sites[i + 1 :]:
            a, b = by_id[id_a], by_id[id_b]
            planar = math.hypot(a.x_km - b.x_km, a.y_km - b.y_km)
            assert planar == pytest.approx(_haversine_km(lat_a, lon_a, lat_b, lon_b), rel=0.01)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda df: df.drop(columns=["lon"]), "lat and lon must be given together"),
        (lambda df: df.assign(x_km=["", "", "1.5"]), r"row 4: give either x_km/y_km or lat/lon"),
        (lambda df: df.assign(lat=["52.3791", "", "52.0894"]), r"locations.csv row 3 \[lat/lon\]"),
        (lambda df: df.assign(lon=["4.9003", "4.7683", "190"]), r"row 4 \[lat/lon\].*out of range"),
    ],
)
def test_bad_lat_lon_is_rejected(tmp_path: Path, edit, message: str) -> None:
    b = _latlon_bundle(tmp_path, keep_blank_xy=True)
    df = pd.read_csv(b / "locations.csv", dtype=str, keep_default_na=False)
    edit(df).to_csv(b / "locations.csv", index=False)
    with pytest.raises(BundleError, match=message):
        load_bundle(b)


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
