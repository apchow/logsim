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
    assert {d.split(":")[0] for d in rep.defaults} == {"lanes", "drivers", "calendars", "inventory", "cost rates"}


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


def _committed() -> dict:
    import json

    return json.loads(EXAMPLE_REPORT.read_text(encoding="utf-8"))


def test_impact_projection_scales_paired_differences() -> None:
    from app.experiments.evaluate import Economics, _recommended, impact_projection

    result = _committed()
    hashes = (result["config_hash"], result["results_sha256"])
    econ = Economics(annual_orders=120_000, currency="USD", currency_per_cost_unit=1.2, value_per_on_time_order=4.0)
    imp = impact_projection(result, econ)
    assert (result["config_hash"], result["results_sha256"]) == hashes  # projection never touches the run
    n = result["bundle"]["counts"]["orders"]
    for row in imp["scenarios"]:
        b, best = _recommended(result, row["scenario_id"])
        assert row["recommended_policy"] == best["policy_id"]
        assert row["cost_per_order_now"] == pytest.approx(b["total_cost"]["mean"] / n * 1.2)
        if row["cost_saving"] is None:
            continue
        cost = next(c for c in result["comparison"] if c["scenario_id"] == row["scenario_id"]
                    and c["policy_id"] == best["policy_id"] and c["metric"] == "total_cost")
        assert row["cost_saving"]["mean"] == pytest.approx(cost["uplift_abs"] * 120_000 / n * 1.2)
        assert row["cost_saving"]["low"] <= row["cost_saving"]["mean"] <= row["cost_saving"]["high"]
        assert row["on_time_value"]["mean"] == pytest.approx(row["extra_on_time_orders"]["mean"] * 4.0)
        assert row["total"]["mean"] == pytest.approx(row["cost_saving"]["mean"] + row["on_time_value"]["mean"])


def test_impact_section_rendered_only_with_economics() -> None:
    from app.experiments.evaluate import Economics, impact_projection, render_pilot_markdown

    result = _committed()
    result.pop("impact", None)
    assert "_Not computed. Re-run with `--annual-orders N`" in render_pilot_markdown(result)
    result["impact"] = impact_projection(result, Economics(annual_orders=50_000, currency="EUR"))
    md = render_pilot_markdown(result)
    assert "**50,000 orders a year**" in md
    assert "EUR" in md and "value of those / year" not in md  # no on-time value column unless given
    assert "8 cost units per late hour" in md


@pytest.mark.parametrize("kwargs", [
    {"annual_orders": 0},
    {"annual_orders": 10, "currency_per_cost_unit": 0.0},
    {"annual_orders": 10, "currency_per_cost_unit": float("nan")},
    {"annual_orders": 10, "value_per_on_time_order": -1.0},
])
def test_economics_rejects_bad_input(kwargs: dict) -> None:
    from app.experiments.evaluate import Economics

    with pytest.raises(ValueError):
        Economics(**kwargs)


def test_cli_money_flags_need_annual_orders(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from app.cli.main import app

    r = CliRunner().invoke(app, ["evaluate", "--bundle", str(EXAMPLE), "--out", str(tmp_path),
                                 "--value-per-on-time-order", "3"])
    assert r.exit_code == 2
    assert "need --annual-orders" in r.output


def test_bundle_cost_rates_drive_the_run(tmp_path: Path) -> None:
    import json

    from app.experiments.evaluate import Economics, impact_projection, render_pilot_markdown

    src = _copy_example(tmp_path)
    manifest = json.loads((src / "bundle.json").read_text())
    cfg = EvaluateConfig(seeds=(1, 2), scenarios=("baseline_normal",), policies=("current_replay", "fifo_edf"))
    _, rep0 = load_bundle(src)
    assert any(d.startswith("cost rates: not provided") for d in rep0.defaults)
    manifest["cost_rates"] = {"late_penalty_per_hour": 2.0, "unserved_penalty_per_order": 140}
    (src / "bundle.json").write_text(json.dumps(manifest))
    ds, rep = load_bundle(src)
    assert rep.cost_rates == {"late_penalty_per_hour": 2.0, "unserved_penalty_per_order": 140.0}
    assert not any(d.startswith("cost rates") for d in rep.defaults)
    res = run_evaluation(ds, rep, cfg, tmp_path / "w", progress=False)
    sim = res["config"]["simulation"]
    assert sim["late_penalty_per_hour"] == 2.0 and sim["unserved_penalty_per_order"] == 140.0
    ds0, _ = load_bundle(EXAMPLE)
    res0 = run_evaluation(ds0, rep0, cfg, tmp_path / "w0", progress=False)
    assert res["config_hash"] != res0["config_hash"]  # own rates are part of the reproducible config
    res["impact"] = impact_projection(res, Economics(annual_orders=1000))
    md = render_pilot_markdown(res)
    assert "2 cost units per late hour (yours)" in md and "35 cost units per constraint breach (assumed)" in md


@pytest.mark.parametrize("rates, msg", [
    ({"fuel_per_litre": 1.0}, "unknown cost_rates"),
    ({"late_penalty_per_hour": -1}, ">= 0"),
    ({"late_penalty_per_hour": "8"}, ">= 0"),
    ({"late_penalty_per_hour": True}, ">= 0"),
    ([1, 2], "must be an object"),
])
def test_bundle_cost_rates_validated(tmp_path: Path, rates: object, msg: str) -> None:
    import json

    src = _copy_example(tmp_path)
    manifest = json.loads((src / "bundle.json").read_text())
    manifest["cost_rates"] = rates
    (src / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match=msg):
        load_bundle(src)


def test_bundle_json_must_be_an_object(tmp_path: Path) -> None:
    src = _copy_example(tmp_path)
    (src / "bundle.json").write_text("not json")
    with pytest.raises(BundleError, match="not valid JSON"):
        load_bundle(src)


# ---- dispatch_log: replay of the company's own decisions -------------------------------------------


def _record_fifo_log(scenario_id: str, seed: int, tmp: Path) -> tuple[dict, object, object]:
    """Run fifo_edf and record its dispatches as a company log would (original orders only)."""
    from app.domain.dispatch_log import OVERFLOW, LoggedDispatch
    from app.experiments.benchmark import bench_settings
    from app.experiments.runner import run_single_episode
    from app.policies.registry import build_policy

    ds, _ = load_bundle(EXAMPLE)
    settings, _ = bench_settings(tmp)
    settings = settings.model_copy(update={"simulation": settings.simulation.model_copy(update={"horizon_minutes": 2880.0})})
    sc = adapt_scenarios((scenario_id,), ds, 2880.0).scenarios[0]
    inner = build_policy("fifo_edf")
    log: dict = {}

    class Recorder(type(inner)):  # type: ignore[misc]
        def select_action(self, obs, info):  # type: ignore[no-untyped-def]
            a = super().select_action(obs, info)
            ctx, vids = info["context"], info["vehicle_ids"]
            for slot, code in enumerate(a):
                if code and slot < len(ctx.visible_orders) and "-AUG" not in ctx.visible_orders[slot].order_id:
                    o = ctx.visible_orders[slot]
                    vid = OVERFLOW if code == len(vids) + 1 else vids[code - 1]
                    log[o.order_id] = LoggedDispatch(vid, ctx.timestamp_minute, ctx.timestamp_minute - o.created_minute)
            return a

    metrics = run_single_episode(dataset=ds, scenario=sc, policy=Recorder(), seed=seed, settings=settings,
                                 experiment_name="t", registry=None, persist_events_to_db=False).metrics
    return log, metrics, (ds, sc, settings)


def test_history_replay_reproduces_a_recorded_run_exactly(tmp_path: Path) -> None:
    from app.experiments.runner import run_single_episode
    from app.policies.rules.history import HistoryReplayPolicy

    log, recorded, (ds, sc, settings) = _record_fifo_log("baseline_normal", 3, tmp_path)
    pol = HistoryReplayPolicy(log, settings.simulation.decision_interval_minutes)
    replayed = run_single_episode(dataset=ds, scenario=sc, policy=pol, seed=3, settings=settings,
                                  experiment_name="t", registry=None, persist_events_to_db=False).metrics
    for k in ("on_time_orders", "completed_orders", "total_cost", "constraint_violations"):
        assert getattr(replayed, k) == getattr(recorded, k), k
    f = pol.fidelity()
    assert f["logged"] == len(log) == f["replayed_on_time"] and f["not_replayed"] == 0


def test_history_replay_handles_scenario_added_orders(tmp_path: Path) -> None:
    from app.experiments.runner import run_single_episode
    from app.policies.rules.history import HistoryReplayPolicy

    log, recorded, (ds, sc, settings) = _record_fifo_log("peak_surge_breakdown", 3, tmp_path)
    pol = HistoryReplayPolicy(log, settings.simulation.decision_interval_minutes)
    replayed = run_single_episode(dataset=ds, scenario=sc, policy=pol, seed=3, settings=settings,
                                  experiment_name="t", registry=None, persist_events_to_db=False).metrics
    f = pol.fidelity()
    assert f["derived"] > 0 and f["derived_dispatched"] >= f["derived"] - 2  # extra surge orders get served
    assert replayed.completed_orders >= recorded.completed_orders - 2
    assert replayed.constraint_violations == 0


def _write_log(bundle: Path, log: dict) -> None:
    rows = [{"order_id": k, "vehicle_id": v.vehicle_id, "dispatch_minute": v.minute} for k, v in sorted(log.items())]
    pd.DataFrame(rows).to_csv(bundle / "dispatch_log.csv", index=False)


def test_evaluate_uses_dispatch_log_as_baseline(tmp_path: Path) -> None:
    log, _, _ = _record_fifo_log("baseline_normal", 1, tmp_path / "rec")
    src = _copy_example(tmp_path)
    _write_log(src, log)
    ds, rep = load_bundle(src)
    assert "dispatch_log" in rep.tables_loaded and len(rep.dispatch_log) == len(log)
    cfg = EvaluateConfig(seeds=(1, 2), scenarios=("baseline_normal",),
                         policies=("history_replay", "current_replay", "fifo_edf"), baseline="history_replay")
    res = run_evaluation(ds, rep, cfg, tmp_path / "w", progress=False)
    assert res["config"]["dispatch_log_sha256"] == rep.dispatch_log_sha256()
    f = res["replay_fidelity"]["baseline_normal"]
    assert f["logged"] == 2 * len(log) and f["not_replayed"] == 0
    rows = {r["policy_id"]: r for r in res["summary"]}
    # the log is fifo_edf's own run on seed 1, so the replay matches fifo_edf closely
    assert abs(rows["history_replay"]["on_time_delivery_rate"]["mean"] - rows["fifo_edf"]["on_time_delivery_rate"]["mean"]) < 0.1
    from app.experiments.evaluate import render_pilot_markdown

    md = render_pilot_markdown(res)
    assert "replays your own dispatch log" in md and "Replay fidelity, baseline_normal" in md
    # without a log the policy is refused
    _, rep0 = load_bundle(EXAMPLE)
    with pytest.raises(ValueError, match="needs a dispatch_log"):
        run_evaluation(ds, rep0, cfg, tmp_path / "w2", progress=False)


@pytest.mark.parametrize("rows, msg", [
    ([{"order_id": "nope", "vehicle_id": "overflow", "dispatch_minute": 10}], "not in orders"),
    ([{"order_id": "FIRST", "vehicle_id": "TRUCK-X", "dispatch_minute": 10}], "not in vehicles"),
    ([{"order_id": "FIRST", "vehicle_id": "overflow", "dispatch_minute": 2000}] * 2, "dispatched twice"),
    ([{"order_id": "FIRST", "vehicle_id": "overflow", "dispatch_minute": -5}], "before it was created"),
    ([{"order_id": "FIRST", "vehicle_id": "overflow", "dispatched_at": "2026-01-01T10:00:00Z"}], "created_at timestamps"),
    ([{"order_id": "FIRST", "vehicle_id": "overflow", "when": 3}], "unknown column"),
])
def test_dispatch_log_validated(tmp_path: Path, rows: list, msg: str) -> None:
    src = _copy_example(tmp_path)
    first = pd.read_csv(src / "orders.csv", dtype=str)["order_id"].iloc[0]
    for r in rows:
        if r["order_id"] == "FIRST":
            r["order_id"] = first
    pd.DataFrame(rows).to_csv(src / "dispatch_log.csv", index=False)
    with pytest.raises(BundleError, match=msg):
        load_bundle(src)
