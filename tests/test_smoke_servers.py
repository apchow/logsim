"""Boot the real REST server, MCP stdio server and Gradio UI and hit them (what CI calls 'smoke')."""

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
ENV = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", "PYTHONUNBUFFERED": "1"}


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


def test_gradio_ui_launches_and_exposes_committed_endpoints() -> None:
    from gradio_client import Client

    from app.dashboard.gradio_app import build_demo

    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    demo = build_demo()
    port = _free_port()
    demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
    try:
        assert httpx.get(f"http://127.0.0.1:{port}/", timeout=10).status_code == 200
        api = Client(f"http://127.0.0.1:{port}", verbose=False).view_api(return_format="dict")
        live = {
            name: [p["parameter_name"] for p in spec["parameters"]]
            for name, spec in sorted(api["named_endpoints"].items())
        }
        committed = json.loads((contracts.CONTRACT_DIR / "gradio_endpoints.json").read_text(encoding="utf-8"))
        assert live == committed
    finally:
        demo.close()
