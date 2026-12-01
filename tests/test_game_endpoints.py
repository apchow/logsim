"""Presets, tool functions, FastAPI routes and MCP registration for the loop-breaker game."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.game import PRESETS, FailureKind, parse_spec_string, resolve_specs, specs_from_preset
from app.mcp_server.server import mcp
from app.mcp_server.tools import tool_list_game_failures, tool_run_game, tool_run_game_batch

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_live_ai(monkeypatch):
    monkeypatch.setattr("app.game.reasoner._resolve_provider", lambda: None)


def test_every_preset_builds_valid_specs():
    for name in PRESETS:
        specs = specs_from_preset(name)
        assert specs
        assert all(isinstance(s.kind, FailureKind) for s in specs)


def test_parse_spec_string_variants():
    s = parse_spec_string("dock_malfunction:HUB-NORTH:120:severe")
    assert (s.kind, s.entity_id, s.trigger_minute, s.severity) == (
        FailureKind.DOCK_MALFUNCTION,
        "HUB-NORTH",
        120.0,
        "severe",
    )
    g = parse_spec_string("address_fail::0")
    assert g.entity_id is None and g.trigger_minute == 0.0 and g.severity == "moderate"


@pytest.mark.parametrize("bad", ["address_fail", "nope:VEH-01:0"])
def test_parse_spec_string_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_spec_string(bad)


def test_resolve_specs_spec_overrides_preset_and_unknown_preset_fails():
    label, specs = resolve_specs("address_fail", "vehicle_breakdown:VEH-02:60")
    assert label == "custom" and specs[0].kind == FailureKind.VEHICLE_BREAKDOWN
    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_specs("nope")


def test_tool_list_game_failures_flags_terminal_kinds():
    out = tool_list_game_failures()
    terminal = {f["kind"] for f in out["failure_kinds"] if f["terminal"]}
    assert terminal == {"address_fail", "sku_recall_hold"}
    assert out["default_ladder"][0] == "reassign_vehicle"
    assert "weather_disruption" in out["presets"]


def test_tool_run_game_cleared_and_breaking_loop():
    ok = tool_run_game(preset="vehicle_breakdown", seed=42)
    assert ok["report"]["status"] == "CLEARED"
    assert "suggestion" not in ok
    bad = tool_run_game(preset="address_fail", seed=42, ai=True)
    assert bad["report"]["status"] == "BREAKING_LOOP"
    assert bad["suggestion"]["source"] == "deterministic_fallback"


def test_tool_run_game_batch_summary():
    out = tool_run_game_batch(presets=["vehicle_breakdown", "address_fail"], seeds=[42, 101])
    assert out["summary"]["runs"] == 4
    assert out["summary"]["breaking_loops"] == 2
    with pytest.raises(ValueError):
        tool_run_game_batch(presets=["nope"])


def test_api_game_failures_and_run():
    r = client.get("/game/failures")
    assert r.status_code == 200 and "address_fail" in r.json()["presets"]

    r = client.post("/game/run", json={"preset": "address_fail", "ai": True})
    assert r.status_code == 200
    body = r.json()
    assert body["report"]["status"] == "BREAKING_LOOP"
    assert body["report"]["loop_reason"] == "address_fail"
    assert body["suggestion"]["markdown"]

    r = client.post("/game/run", json={"spec": "dock_malfunction:HUB-NORTH:120:severe"})
    assert r.status_code == 200 and body["label"] == "address_fail" and r.json()["label"] == "custom"


def test_api_game_run_errors():
    assert client.post("/game/run", json={"preset": "nope"}).status_code == 422
    assert client.post("/game/run", json={"spec": "bogus:X:0"}).status_code == 422
    assert client.post("/game/run", json={"dataset_path": "does/not/exist"}).status_code == 404
    assert client.post("/game/batch", json={"presets": ["nope"]}).status_code == 422
    assert client.post("/game/batch", json={"seeds": []}).status_code == 422


def test_api_game_batch():
    r = client.post("/game/batch", json={"presets": ["vehicle_breakdown"], "seeds": [42, 101]})
    assert r.status_code == 200
    assert r.json()["summary"]["runs"] == 2


def test_mcp_server_registers_game_tools():
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"list_game_failures", "run_game", "run_game_batch"} <= names


# --- Gradio "Failure Game" tab ---------------------------------------------------------


def test_gradio_game_handlers():
    from app.dashboard.gradio_app import _run_game_ui, build_demo

    assert build_demo() is not None

    status, ladder, timeline, report, ai_md = _run_game_ui("vehicle_breakdown", "", 42, False)
    assert status.startswith("**CLEARED**") and "reassign_vehicle" in status
    assert list(ladder["kind"]) == ["reassign_vehicle"]
    assert not timeline.empty and report["status"] == "CLEARED" and ai_md == ""

    status, ladder, _, report, ai_md = _run_game_ui("address_fail", "", 42, True)
    assert status.startswith("**BREAKING LOOP**") and "address_fail" in status
    assert ladder.empty and "deterministic_fallback" in ai_md

    _, _, _, _, ai_md = _run_game_ui("vehicle_breakdown", "", 42, True)
    assert "not called" in ai_md


def test_gradio_game_handlers_report_errors_instead_of_raising():
    from app.dashboard.gradio_app import _run_game_batch_ui, _run_game_ui

    status, ladder, timeline, report, _ = _run_game_ui("nope", "", 42, False)
    assert "Could not run game" in status and ladder.empty and timeline.empty and report == {}
    assert "Could not run game" in _run_game_ui("x", "bogus:A:0", 42, False)[0]

    assert "error" in _run_game_batch_ui([], "42")
    assert "error" in _run_game_batch_ui(["address_fail"], "")
    assert "error" in _run_game_batch_ui(["address_fail"], "abc")
    out = _run_game_batch_ui(["vehicle_breakdown", "address_fail"], "42, 101")
    assert out["summary"]["runs"] == 4
