"""Boot the real REST server and MCP stdio server, and run the Streamlit dashboard (what CI calls 'smoke')."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from app import contracts

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONUNBUFFERED": "1"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def api_url() -> Iterator[str]:
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.api.main:app", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            raise AssertionError("API server did not become healthy")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_rest_server_serves_documented_endpoints(api_url: str) -> None:
    assert httpx.get(f"{api_url}/health").json()["status"] == "ok"
    assert "ppo_agent" in httpx.get(f"{api_url}/policies").json()["policies"]
    assert len(httpx.get(f"{api_url}/scenarios").json()) >= 3
    assert httpx.get(f"{api_url}/docs").status_code == 200
    # the live server must publish exactly the committed contract
    live = httpx.get(f"{api_url}/openapi.json").json()
    committed = json.loads((contracts.CONTRACT_DIR / "openapi.json").read_text(encoding="utf-8"))
    assert live == committed
    body = {
        "origins": [{"location_id": "A", "x_km": 0, "y_km": 0}],
        "destinations": [{"location_id": "B", "x_km": 3, "y_km": 4}],
        "provider": "planar",
    }
    resp = httpx.post(f"{api_url}/routing/matrix", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.json()["distances_km"][0][0] > 0


def test_mcp_stdio_server_lists_and_calls_documented_tools() -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go() -> tuple[set[str], str]:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "app.mcp_server.server"], cwd=str(ROOT), env=ENV
        )
        async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            res = await session.call_tool(
                "get_route_matrix",
                {
                    "origins": [{"location_id": "A", "x_km": 0, "y_km": 0}],
                    "destinations": [{"location_id": "B", "x_km": 3, "y_km": 4}],
                    "provider": "planar",
                },
            )
            return names, "".join(getattr(c, "text", "") for c in res.content)

    names, text = asyncio.run(asyncio.wait_for(go(), timeout=90))
    assert names == contracts.documented_mcp_tools()
    assert "distances_km" in text, text[:300]


def test_streamlit_dashboard_renders_every_tab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    import app.config
    from app.config import AppSettings
    from app.data.synthetic import generate_synthetic_dataset
    from app.experiments.runner import run_backtest_suite
    from app.experiments.scenarios import load_scenarios

    settings = AppSettings(artifacts_dir=tmp_path / "artifacts", duckdb_path=tmp_path / "registry.duckdb")
    monkeypatch.setattr(app.config, "load_app_settings", lambda *a, **k: settings)
    monkeypatch.setattr("app.evaluation.ai_analyst._load_api_key", lambda: None)
    monkeypatch.setattr("app.dashboard.insights.API_BASE_URL", "http://127.0.0.1:9")
    script = str(ROOT / "app" / "dashboard" / "main.py")

    empty = AppTest.from_file(script, default_timeout=120).run()
    assert not empty.exception
    assert any("No backtest runs recorded yet" in i.value for i in empty.info)

    scenario = next(iter(load_scenarios().values()))
    run_backtest_suite(
        dataset=generate_synthetic_dataset(seed=42),
        scenarios=[scenario],
        policy_ids=["current_replay", "greedy_cost"],
        seeds=[1, 2],
        settings=settings,
        experiment_name="smoke_dashboard",
    )
    at = AppTest.from_file(script, default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Policy Comparison",
        "Scenario Breakdown",
        "Run Drill-Down & Events",
        "Exports & Reports",
        "AI Analyst & API Health",
    ]
    analyze = next(b for b in at.button if b.label == "Analyze Results with Gemini API")
    analyze.click().run()
    assert not at.exception
    assert any("deterministic_fallback" in m.value for m in at.markdown)
