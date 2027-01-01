"""LaDe-P calibration: converter, actual figures and speed fit checked by hand on a 20-row invented sample.

``tests/fixtures/lade_p_sample.csv`` has LaDe-P's columns but invented values (no real rows). Region 7 has 14
rows (three of them unusable) by couriers 11 and 22 over two days; region 3 has 6 rows. The expected numbers
below were worked out by hand from that file.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pandas as pd
import pytest

from app.calibration import lade
from app.data.bundle import load_bundle

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests/fixtures/lade_p_sample.csv"


@pytest.fixture(scope="module")
def sl() -> lade.Slice:
    df, _ = lade.clean(lade.load_raw(SAMPLE))
    return lade.select_slice(df)


def test_cleaning_drops_and_counts_unusable_rows() -> None:
    df, st = lade.clean(lade.load_raw(SAMPLE))
    assert st.as_dict() == {
        "rows_in": 20,
        "dropped_no_time": 1,  # order 12 has no pickup time
        "dropped_pickup_before_accept": 1,  # order 13
        "dropped_bad_window": 1,  # order 14
        "rows_out": 17,
    }
    assert set(df["order_id"]) == {str(i) for i in range(1, 21)} - {"12", "13", "14"}


def test_slice_is_the_busiest_region_and_its_days(sl: lade.Slice) -> None:
    assert sl.region_id == "7"  # 11 usable rows against region 3's 6
    assert sl.as_dict() == {
        "region_id": "7",
        "first_day": "2021-08-21",
        "last_day": "2021-08-22",
        "days": 2,
        "couriers_in_region_window": 2,
        "couriers_kept": 2,
        "pickups_in_region_window": 11,
        "pickups_kept": 11,
    }


def test_slice_keeps_only_the_busiest_couriers(sl: lade.Slice) -> None:
    df, _ = lade.clean(lade.load_raw(SAMPLE))
    one = lade.select_slice(df, max_couriers=1)
    assert set(one.rows["courier_id"]) == {"11"}  # 6 usable pickups against courier 22's 5
    assert one.pickups_kept == 6 and one.couriers_in_region_window == 2


def test_slice_window_is_the_busiest_run_of_days() -> None:
    df, _ = lade.clean(lade.load_raw(SAMPLE))
    one_day = lade.select_slice(df, days=1)
    assert one_day.first_day.day == 21 and one_day.pickups_kept == 6  # Aug 21: 6 pickups, Aug 22: 5


def test_actual_figures_match_hand_count(sl: lade.Slice) -> None:
    a = lade.actual_figures(sl)
    # Late: order 4 (10:30 > 10:00) and order 9 (16:00 > 15:05). Early: order 6 (10:30 < 11:00).
    assert a["on_time_by_window_end"] == round(9 / 11, 4)
    assert a["inside_window"] == round(8 / 11, 4)
    # Courier-days: 11 on Aug 21 (4 pickups, 08:30-10:30), 22 on Aug 21 (2, 10:20-10:30),
    # 11 on Aug 22 (2, 09:00-10:00), 22 on Aug 22 (3, 14:00-16:00).
    assert a["pickups_per_courier_day"]["mean"] == 2.75 and a["pickups_per_courier_day"]["median"] == 2.5
    assert a["span_minutes_per_courier_day"]["mean"] == 77.5
    assert a["span_minutes_per_courier_day"]["median"] == 90.0
    assert a["accept_to_pickup_minutes"]["median"] == 60.0


def test_speed_fit_uses_short_legs_between_different_areas(sl: lade.Slice) -> None:
    fit = lade.fit_parameters(sl)
    # Two legs qualify: order 2 -> 3 (0.01 deg of longitude, 20 min) and order 8 -> 11 (0.01 deg of latitude,
    # 30 min). Gaps over 30 minutes are idle time; same-area pairs (1 -> 2, 5 -> 6) are stop-time samples.
    leg1 = lade.haversine_km(126.55, 43.84, 126.56, 43.84) * 1.18 / ((20 - 5.5) / 60)
    leg2 = lade.haversine_km(126.55, 43.85, 126.55, 43.84) * 1.18 / ((30 - 5.5) / 60)
    assert fit["speed_legs"] == 2
    assert fit["speed_median_kmph"] == pytest.approx((leg1 + leg2) / 2, abs=1e-3)
    assert fit["speed_fitted_kmph"] == 10.0 and fit["speed_clipped"] is True  # below the simulator's floor
    assert fit["same_aoi_gap_minutes"]["n"] == 2 and fit["same_aoi_gap_minutes"]["median"] == 10.0


@pytest.mark.parametrize(("lon", "lat"), [(126.60, 43.80), (126.50, 43.90), (126.58, 43.86), (126.40, 43.70)])
def test_projection_matches_haversine_within_one_percent(lon: float, lat: float) -> None:
    proj = lade.Projection(lon0=126.55, lat0=43.845)
    x, y = proj.to_km(lon, lat)
    true = lade.haversine_km(126.55, 43.845, lon, lat)
    assert math.hypot(x, y) == pytest.approx(true, rel=0.01)


def test_bundle_loads_and_keeps_the_record(sl: lade.Slice, tmp_path: Path) -> None:
    out = lade.write_bundle(sl, 12.5, tmp_path / "b")
    assert out["hub_id"] == "HUB-R7" and out["zones"] == 3 and out["vehicles"] == 2 and out["orders"] == 11
    ds, rep = load_bundle(tmp_path / "b")
    assert rep.synthetic is False and "dispatch_log" in rep.tables_loaded
    assert {v.vehicle_id for v in ds.vehicles} == {"C11", "C22"}
    assert all(v.speed_kmph == 12.5 for v in ds.vehicles)
    o1 = next(o for o in ds.orders if o.order_id == "P1")
    # Accepted Aug 21 08:00 local: minute 480 after local midnight of the first day; window 08:00-10:00.
    assert (o1.created_minute, o1.promise_window_start_minute, o1.promise_window_end_minute) == (480.0, 480.0, 600.0)
    assert o1.origin_id == "AOI-100" and o1.destination_hub_id == "HUB-R7"
    assert rep.dispatch_log["P1"].vehicle_id == "C11" and rep.dispatch_log["P1"].minute == 480.0
    locs = {loc.location_id: loc for loc in ds.locations}
    # The hub is the accept-GPS centroid (126.55, 43.845): AOI 101 is 0.01 deg east and 0.005 deg south.
    assert locs["AOI-101"].x_km == pytest.approx(lade.haversine_km(126.55, 43.845, 126.56, 43.845), rel=1e-3)
    assert locs["AOI-101"].y_km == pytest.approx(-lade.haversine_km(126.55, 43.845, 126.55, 43.84), rel=1e-3)


def test_bundle_gives_exact_lanes_between_every_pair_of_places(sl: lade.Slice, tmp_path: Path) -> None:
    out = lade.write_bundle(sl, 12.0, tmp_path / "b")
    # Hub and 3 zones: 4 x 3 ordered pairs.
    assert out["lanes"] == 12
    ds, _ = load_bundle(tmp_path / "b")
    locs = {loc.location_id: loc for loc in ds.locations}
    lanes = {(ln.origin_id, ln.destination_id): ln for ln in ds.lanes}
    assert len(lanes) == 12 and all((b, a) in lanes for a, b in lanes)
    for (a, b), ln in lanes.items():
        straight = math.hypot(locs[a].x_km - locs[b].x_km, locs[a].y_km - locs[b].y_km)
        assert ln.distance_km == pytest.approx(straight * lade.ROAD_CIRCUITY, abs=2e-3)
        assert ln.base_transit_minutes == pytest.approx(ln.distance_km / 12.0 * 60.0, abs=2e-3)
    # The sample's zones are about a kilometre apart, so the lanes are shorter than the simulator's
    # 1.5 km floor for hops without lanes; the lanes keep them short.
    short = [ln for ln in lanes.values() if ln.distance_km < lade.SHORT_HOP_FLOOR_KM]
    assert short and out["lanes_under_hop_floor"] == round(len(short) / 12, 4)


def test_replay_sees_the_whole_backlog() -> None:
    from app.config import SimulationSettings

    assert lade.MAX_VISIBLE_ORDERS == 1000
    assert SimulationSettings(max_visible_orders=lade.MAX_VISIBLE_ORDERS).max_visible_orders == 1000
    # The default every other run uses is unchanged, so benchmark and example hashes stay the same.
    assert SimulationSettings().max_visible_orders == 10
    with pytest.raises(ValueError):
        SimulationSettings(max_visible_orders=1001)


def test_simulated_pickups_take_the_vehicles_first_arrival_after_dispatch() -> None:
    events = pd.DataFrame([
        {"event_type": "shipment_dispatched", "timestamp_minute": 100.0, "location_id": "HUB", "order_id": "A", "resource_id": "V1"},
        {"event_type": "shipment_dispatched", "timestamp_minute": 100.0, "location_id": "HUB", "order_id": "B", "resource_id": "V1"},
        {"event_type": "vehicle_arrived", "timestamp_minute": 90.0, "location_id": "Z1", "order_id": "X", "resource_id": "V1"},
        {"event_type": "vehicle_arrived", "timestamp_minute": 120.0, "location_id": "Z1", "order_id": "A", "resource_id": "V1"},
        {"event_type": "vehicle_arrived", "timestamp_minute": 150.0, "location_id": "HUB", "order_id": None, "resource_id": "V1"},
    ])
    orders = pd.DataFrame({"order_id": ["A", "B", "C"], "origin_id": ["Z1", "Z1", "Z2"],
                           "promise_window_start_minute": [0.0, 0.0, 0.0], "promise_window_end_minute": [200.0] * 3})
    got = lade.simulated_pickups(events, orders)
    assert got["minute"].iloc[0] == 125.5 and got["minute"].iloc[1] == 125.5  # same arrival, plus 5.5 min stop
    assert math.isnan(got["minute"].iloc[2]) and got["unit"].iloc[0] == "V1"


def test_full_calibration_on_the_sample_renders_a_page(tmp_path: Path) -> None:
    res = lade.run_calibration(SAMPLE, tmp_path, seeds=(101, 202))
    fid = res["fidelity"]
    assert fid["logged"] == 22 and fid["replayed_on_time"] + fid["replayed_late"] + fid["not_replayed"] == 22
    rows = {r["metric"]: r for r in res["comparison"]}
    # Every parcel goes to its real courier, so the per-courier-day counts are reproduced exactly.
    assert rows["pickups_per_courier_day.mean"]["simulated"]["mean"] == 2.75
    assert rows["on_time_by_window_end"]["actual"] == round(9 / 11, 4)
    # Sample pickups are all between 07:00 and 16:00 and no courier-day is longer than 540 minutes.
    assert res["actual"]["pickups_outside_driver_day"] == 0.0
    assert res["actual"]["courier_days_over_shift_cap"] == 0.0
    page = lade.render_page(res)
    assert "not e-commerce returns" in page and "| Picked up by the end of the window | 81.8 % |" in page
    assert ("below the 80 % bar" in page) != fid["meets_bar"]
    again = lade.run_calibration(SAMPLE, tmp_path / "again", seeds=(101, 202))
    assert lade.results_json(again) == lade.results_json(res)  # reproducible


@pytest.mark.parametrize(("spans", "cap"), [
    ([], 540.0),             # no data: the simulator's default
    ([90.0, 90.0], 540.0),   # short days never lower the default
    ([600.0] * 19 + [700.0], 630.0),  # p95 = 605, rounded up to 30 minutes
    ([1200.0] * 5, 960.0),   # never past the 06:00 to 22:00 driver day
])
def test_shift_cap_follows_the_95th_percentile_day(spans: list[float], cap: float) -> None:
    assert lade.shift_cap_minutes(spans) == cap


def test_wait_diagnosis_does_not_change_the_replay(sl: lade.Slice, tmp_path: Path) -> None:
    """The counting replay dispatches exactly as plain history_replay, and accounts for every late parcel."""
    from app.experiments.benchmark import bench_settings
    from app.experiments.evaluate import adapt_scenarios, auto_horizon
    from app.experiments.runner import run_single_episode
    from app.policies.rules.history import HistoryReplayPolicy

    lade.write_bundle(sl, 10.0, tmp_path / "bundle")
    ds, report = load_bundle(tmp_path / "bundle")
    assert {d.max_shift_minutes for d in ds.drivers} == {540.0}
    horizon = auto_horizon(report)
    scenario = adapt_scenarios(("baseline_normal",), ds, horizon).scenarios[0]
    settings, _ = bench_settings(tmp_path / "runs")
    settings = settings.model_copy(update={"simulation": settings.simulation.model_copy(update={
        "horizon_minutes": horizon, "decision_interval_minutes": lade.DECISION_INTERVAL_MINUTES,
        "max_visible_orders": lade.MAX_VISIBLE_ORDERS, "max_vehicles_in_obs": lade.MAX_COURIERS})})
    plain = HistoryReplayPolicy(report.dispatch_log, lade.DECISION_INTERVAL_MINUTES)
    counted = lade._diagnosed_replay(report.dispatch_log, lade.DECISION_INTERVAL_MINUTES)
    for policy in (plain, counted):
        run_single_episode(dataset=ds, scenario=scenario, policy=policy, seed=101, settings=settings,
                           experiment_name="t", registry=None, persist_events_to_db=False)
    assert counted._dispatched == plain._dispatched
    assert counted.fidelity() == plain.fidelity()
    assert set(counted.waits) == {k for k, _ in lade.WAIT_REASONS}
    # Every parcel dispatched late waited at least one decision for some reason.
    assert sum(counted.waits.values()) >= counted.fidelity()["replayed_late"]
    # The replay sees the whole backlog, so no parcel ever waits because it was out of view.
    assert counted.waits["beyond_visible"] == 0 and counted.max_backlog <= lade.MAX_VISIBLE_ORDERS


def test_fetch_rejects_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    bad = lade.raw_path(tmp_path)
    bad.write_bytes(b"not the pinned file")
    with pytest.raises(lade.LadeError, match="SHA-256"):
        lade.fetch(tmp_path)


def test_fetch_reuses_a_verified_file(tmp_path: Path) -> None:
    data = b"pretend parquet"
    p = lade.raw_path(tmp_path)
    p.write_bytes(data)
    assert lade.fetch(tmp_path, url="https://invalid.example/never-used", sha256=hashlib.sha256(data).hexdigest()) == p


def test_fetch_failure_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(lade.LadeError, match="Download it by hand"):
        lade.fetch(tmp_path, url="https://127.0.0.1:9/none", timeout=2.0)
    assert not any(tmp_path.iterdir())  # no partial file left behind


@pytest.mark.parametrize("url", ["http://example.org/x.parquet", "file:///etc/passwd", "ftp://example.org/x"])
def test_fetch_only_follows_https(tmp_path: Path, url: str) -> None:
    with pytest.raises(lade.LadeError, match="only https"):
        lade.fetch(tmp_path, url=url)
    assert not any(tmp_path.iterdir())


def test_pinned_source_is_consistent() -> None:
    assert lade.DATASET_REVISION in lade.DATASET_URL and lade.DATASET_FILE in lade.DATASET_URL
    assert len(lade.DATASET_SHA256) == 64 and lade.DATASET_SIZE == 20_772_658


def test_committed_page_is_rendered_from_the_committed_results() -> None:
    """The page in docs/ is exactly what its JSON renders to, so neither was edited by hand."""
    import json

    docs = Path(__file__).resolve().parents[1] / "docs" / "calibration"
    res = json.loads((docs / "lade_jilin.json").read_text(encoding="utf-8"))
    assert lade.render_page(res) == (docs / "lade_jilin.md").read_text(encoding="utf-8")
    assert lade.results_json(res) == (docs / "lade_jilin.json").read_text(encoding="utf-8")
    assert res["source"]["sha256"] == lade.DATASET_SHA256


def test_bundle_logs_early_parcels_shortly_before_their_window(sl: lade.Slice, tmp_path: Path) -> None:
    """A parcel accepted long before its window opens is logged HOLD_LEAD_MINUTES before the window opens."""
    out = lade.write_bundle(sl, 12.0, tmp_path / "held")
    _, held = load_bundle(tmp_path / "held")
    lade.write_bundle(sl, 12.0, tmp_path / "plain", hold_lead_minutes=None)
    ds, plain = load_bundle(tmp_path / "plain")
    expected = 0
    for o in ds.orders:
        want = max(o.created_minute, o.promise_window_start_minute - lade.HOLD_LEAD_MINUTES)
        assert held.dispatch_log[o.order_id].minute == pytest.approx(want)
        assert plain.dispatch_log[o.order_id].minute == o.created_minute
        assert held.dispatch_log[o.order_id].vehicle_id == plain.dispatch_log[o.order_id].vehicle_id
        expected += want > o.created_minute
    assert out["held_until_window"] == expected and out["hold_lead_minutes"] == lade.HOLD_LEAD_MINUTES


def test_shift_cap_counts_the_hub_trips_and_unloading(sl: lade.Slice) -> None:
    """Every courier-day is counted longer than its first-to-last span by its two hub trips and one unload."""
    spans = sorted(lade._courier_day_spans(sl))
    on_duty = lade._courier_day_on_duty_minutes(sl, 10.0)
    assert len(on_duty) == len(spans)
    days = sl.rows.groupby([sl.rows["courier_id"].astype(str), [t.date() for t in sl.rows["pickup_time"]]]).size()
    # At least the fixed unload (6 + 2 per parcel) on top of the span, and the hub trips are never negative.
    assert sum(on_duty) >= sum(spans) + sum(6.0 + 2.0 * n for n in days) - 1e-6
    fit = lade.fit_parameters(sl)
    assert fit["shift_on_duty_p95_minutes"] >= fit["shift_span_p95_minutes"]
    assert fit["shift_cap_minutes"] == lade.shift_cap_minutes(lade._courier_day_on_duty_minutes(sl, fit["speed_fitted_kmph"]))
