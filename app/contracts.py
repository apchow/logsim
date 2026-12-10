"""Machine-readable public contracts (REST, MCP, Gradio) and drift detection against the docs.

`python -m app.contracts` rewrites docs/contracts/*.json. `tests/test_contracts.py` fails whenever the
live API differs from those snapshots or from the prose in docs/api.md, README.md and
docs/architecture.md, so an endpoint can't change without the docs changing in the same commit.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DIR = ROOT / "docs" / "contracts"
_HTTP = {"get", "post", "put", "delete", "patch"}


def api_contract() -> dict[str, Any]:
    from app.api.main import app

    return app.openapi()


def mcp_contract() -> list[dict[str, Any]]:
    from app.mcp_server.server import mcp

    tools = asyncio.run(mcp.list_tools())
    return sorted(
        (
            {
                "name": t.name,
                "description": t.description,
                # the attribute name differs between MCP SDK versions
                "inputSchema": getattr(t, "inputSchema", None) or t.input_schema,
            }
            for t in tools
        ),
        key=lambda t: t["name"],
    )


def gradio_contract() -> dict[str, list[str]]:
    """Named Gradio endpoints and their parameter names (labels are UI text, so not included)."""
    from app.dashboard.gradio_app import build_demo

    info = build_demo().get_api_info()["named_endpoints"]
    return {
        name: [p["parameter_name"] for p in spec["parameters"]] for name, spec in sorted(info.items())
    }


def collect() -> dict[str, Any]:
    return {
        "openapi.json": api_contract(),
        "mcp_tools.json": mcp_contract(),
        "gradio_endpoints.json": gradio_contract(),
    }


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_all(directory: Path = CONTRACT_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for name, obj in collect().items():
        path = directory / name
        path.write_text(_dump(obj), encoding="utf-8")
        out.append(path)
    return out


def documented_operations(api_md: Path = ROOT / "docs" / "api.md") -> set[tuple[str, str]]:
    """(METHOD, path) pairs from the endpoint table in docs/api.md."""
    pairs = re.findall(r"^\|\s*`([A-Z]+)`\s*\|\s*`(/[^`]*)`", api_md.read_text(encoding="utf-8"), re.M)
    return {(m, p) for m, p in pairs}


def live_operations(openapi: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (method.upper(), path)
        for path, item in openapi["paths"].items()
        for method in item
        if method in _HTTP
    }


def documented_mcp_tools(api_md: Path = ROOT / "docs" / "api.md") -> set[str]:
    text = api_md.read_text(encoding="utf-8")
    section = text.split("## Internal MCP Server", 1)[1]
    return set(re.findall(r"^- `([a-z_]+)`\s*$", section, re.M))


def claimed_tool_counts() -> dict[str, list[int]]:
    """Numeric 'N tool(s)' claims in prose, per file."""
    out: dict[str, list[int]] = {}
    for rel in ("README.md", "docs/api.md", "docs/architecture.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        nums = [int(n) for n in re.findall(r"\b(\d+)[- ](?:typed )?[Tt]ools?\b", text)]
        if nums:
            out[rel] = nums
    return out


def drift_report() -> list[str]:
    """Human-readable list of every mismatch between live code and committed docs (empty = in sync)."""
    problems: list[str] = []
    live = collect()
    for name, obj in live.items():
        path = CONTRACT_DIR / name
        if not path.exists():
            problems.append(f"docs/contracts/{name} missing — run `uv run python -m app.contracts`")
        elif path.read_text(encoding="utf-8") != _dump(obj):
            problems.append(f"docs/contracts/{name} is stale — run `uv run python -m app.contracts`")

    live_ops = live_operations(live["openapi.json"])
    doc_ops = documented_operations()
    for method, route in sorted(live_ops - doc_ops):
        problems.append(f"docs/api.md does not document {method} {route}")
    for method, route in sorted(doc_ops - live_ops):
        problems.append(f"docs/api.md documents {method} {route} but the API has no such operation")

    live_tools = {t["name"] for t in live["mcp_tools.json"]}
    doc_tools = documented_mcp_tools()
    for name in sorted(live_tools - doc_tools):
        problems.append(f"docs/api.md does not list MCP tool `{name}`")
    for name in sorted(doc_tools - live_tools):
        problems.append(f"docs/api.md lists MCP tool `{name}` but the server does not register it")
    for rel, nums in claimed_tool_counts().items():
        for n in nums:
            if n != len(live_tools):
                problems.append(f"{rel} claims {n} MCP tools but the server registers {len(live_tools)}")
    return problems


def main() -> int:
    if "--check" in sys.argv:
        problems = drift_report()
        for msg in problems:
            print(msg)
        return 1 if problems else 0
    for written in write_all():
        print(f"wrote {written.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
