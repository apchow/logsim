"""Public interfaces (REST, MCP, Gradio) must match their committed snapshots and the prose docs."""

from __future__ import annotations

import pytest

from app import contracts
from app.api.main import app as fastapi_app


def test_no_drift_between_code_and_docs() -> None:
    problems = contracts.drift_report()
    assert not problems, "\n".join(problems) + "\nIf the change is intended, update docs/api.md and run `uv run python -m app.contracts`."


def test_documented_operations_cover_every_route() -> None:
    live = contracts.live_operations(fastapi_app.openapi())
    assert len(live) >= 15
    assert contracts.documented_operations() == live


# --- the detector itself must detect drift (otherwise the test above proves nothing) -------------


def test_detector_flags_new_undocumented_endpoint() -> None:
    @fastapi_app.get("/__drift_probe__")
    def _probe() -> dict[str, str]:  # pragma: no cover - never called
        return {}

    try:
        fastapi_app.openapi_schema = None  # force regeneration
        problems = contracts.drift_report()
    finally:
        fastapi_app.router.routes = [
            r for r in fastapi_app.router.routes if getattr(r, "path", "") != "/__drift_probe__"
        ]
        fastapi_app.openapi_schema = None
    assert any("/__drift_probe__" in p for p in problems)
    assert any("stale" in p for p in problems)


def test_detector_flags_changed_mcp_tool_count_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "claimed_tool_counts", lambda: {"README.md": [10]})
    assert any("claims 10 MCP tools" in p for p in contracts.drift_report())


def test_detector_flags_documented_but_missing_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    real = contracts.documented_mcp_tools()
    monkeypatch.setattr(contracts, "documented_mcp_tools", lambda *a, **k: real | {"ghost_tool"})
    assert any("ghost_tool" in p for p in contracts.drift_report())
